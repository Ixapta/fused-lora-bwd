// v4 primitives and elementwise kernels. Model dimensions are multiples of 64.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define FN __device__ __forceinline__
#define FOR(i, n) _Pragma("unroll") for (int i = 0; i < (n); ++i)
#define FOR_ROW(k, D) for (int k = threadIdx.x * 8; k < (D); k += 2048)

namespace ixapta_v4 {
template <class T> using In = const T* __restrict__;
template <class T> using Out = T* __restrict__;
using i8 = int8_t;
using u8 = uint8_t;
using i64 = int64_t;
using u32 = uint32_t;
using bf16 = uint16_t;

FN i64 idx(int row, int width, int col) { return (i64)row * width + col; }
FN int global_id() { return blockIdx.x * blockDim.x + threadIdx.x; }
template <class T> FN T load(const void* p, int i = 0) { return ((const T*)p)[i]; }
template <class T> FN void store(void* p, const void* v) { *(T*)p = load<T>(v); }
FN bf16 to_bf16(float v) { __nv_bfloat16 b = __float2bfloat16(v); return load<bf16>(&b); }
FN float from_bf16(bf16 bits) { return __bfloat162float(load<__nv_bfloat16>(&bits)); }

FN u32 prmt(u32 a, u32 b, u32 c) {
	u32 d;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
	return d;
}

// A brick is four 32x32 quarters of 8x8 swizzled cells of 4x4 codes. A decoded byte is
// rint(127 * nf4) - 1; rsum (forward) or E_zp (backward) restores the 1.
__constant__ u8 kStdToPrmt[16] = {0, 2, 10, 8, 1, 3, 9, 11, 4, 6, 14, 12, 5, 7, 15, 13};
constexpr u32 TL0 = 0x1758247Fu, TL1 = 0x46133709u, TH0 = 0xFFBCF3CDu, TH1 = 0x5B1E7E2Au;

FN int cell_offset(int n, int k) { return n * 64 + (k ^ ((n & 2) << 1)) * 8; }
FN void decode_cell(const u8* cell, u32 (&row)[4]) {
	uint2 w = load<uint2>(cell);
	u32 half[4] = {w.x, w.x >> 16, w.y, w.y >> 16};
	FOR(i, 4) row[i] = prmt(TL0, TL1, half[i]) ^ prmt(TH0, TH1, half[i] ^ 0x8888u);
}

// The low byte of FP16 y * rho + 1536 (0x6600) is the int8, if y * rho rounds into [-128, 127].
FN u32 requant(u32 y, u32 rho) {
	u32 d;
	asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(y), "r"(rho), "r"(0x66006600u));
	return d;
}

// kMagicBits + i are the bits of float 3 * 2^22 + i while |i| < 2^22.
constexpr int kMagicBits = 0x4B400000;
constexpr float kMagic = 0x1.8p23f;
static_assert(64 * 127 * 128 + 64 * 127 < (1 << 22));

#define IXAPTA_MMA(name, T, IO, op) \
	FN void name(T (&d)[4], u32 (&a)[4], u32 (&b)[2]) { \
		asm volatile(op " {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};" \
				: IO(d[0]), IO(d[1]), IO(d[2]), IO(d[3]) \
				: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); \
	}
IXAPTA_MMA(mma_s8, int, "+r", "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")
IXAPTA_MMA(mma_bf16, float, "+f", "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")

FN u32 smem_ptr(const void* p) { return (u32)__cvta_generic_to_shared(p); }
FN void ldmatrix(u32 (&r)[4], const i8* src) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
			: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_ptr(src)));
}
FN void cp_async(void* dst, const void* base, i64 at, bool inside) {
	auto src = (const u8*)base + (inside ? at : 0);
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
			:: "r"(smem_ptr(dst)), "l"(src), "r"(inside ? 16 : 0));
}
FN void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> FN void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

constexpr float kGeluC = 1.5957691216f, kGeluK = 0.044715f;
FN float gelu_den(float u, float k_u2) {
	return 1 + __expf(-fmaxf(kGeluC * u * (1 + k_u2), -80.0f));
}
FN float gelu(float u) { return u / gelu_den(u, kGeluK * u * u); }
FN float gelu_grad(float u) {
	float u2 = u * u, s = 1 / gelu_den(u, kGeluK * u2);
	return s + u * s * (1 - s) * kGeluC * (1 + 3 * kGeluK * u2);
}

FN void load8(float (&v)[8], const bf16* src) {
	uint4 raw = load<uint4>(src);
	FOR(i, 8) v[i] = from_bf16(load<bf16>(&raw, i));
}
FN void store8(bf16* dst, float (&v)[8]) {
	bf16 out[8];
	FOR(i, 8) out[i] = to_bf16(v[i]);
	store<uint4>(dst, out);
}
template <class Raw, int N> FN void load_s8(
		float (&v)[N], const i8* q, const bf16* sc, int m, int K, int k) {
	Raw raw = load<Raw>(&q[idx(m, K, k)]);
	float scale = from_bf16(sc[idx(m, K >> 6, k >> 6)]);
	FOR(i, N) v[i] = load<i8>(&raw, i) * scale;
}

// Each of 8 threads owns 8 elements, from (m, k), of a block of 64.
FN bool block_of(int M, int K, int& m, int& k) {
	int id = global_id();
	m = id / (K >> 3);
	k = id % (K >> 3) * 8;
	return m < M;
}
// Shuffles within the aligned group of N lanes: other groups may be inactive.
template <int N, class T> FN T xor_lane(T v, int s) {
	return __shfl_xor_sync((~0u >> (32 - N)) << (threadIdx.x & (32 - N)), v, s);
}
template <int N, class T> FN T xor_sum(T v) {
	for (int s = N / 2; s; s /= 2) v += xor_lane<N>(v, s);
	return v;
}
FN float block_absmax(float (&v)[8]) {
	float top = 0;
	FOR(i, 8) top = fmaxf(top, fabsf(v[i]));
	FOR(i, 3) top = fmaxf(top, xor_lane<8>(top, 1 << i));
	return top;
}

// The scale is rounded to BF16 before use. |rsum| <= 64 * 127 = 8128.
FN void quantize(float (&v)[8], int m, int K, int k, i8* q8, bf16* sc, int16_t* rsum) {
	bf16 bits = to_bf16(block_absmax(v) * (1 / 127.0f));
	float scale = from_bf16(bits), inv = scale > 0 ? 1 / scale : 0;
	i8 q[8];
	int sum = 0;
	FOR(i, 8) sum += q[i] = max(-127, min(127, __float2int_rn(v[i] * inv)));
	store<uint2>(&q8[idx(m, K, k)], q);
	sum = xor_sum<8>(sum);
	if (k % 64) return;
	i64 block = idx(m, K >> 6, k >> 6);
	sc[block] = bits;
	if (rsum) rsum[block] = sum;
}

// Sum over 256 threads. Call it once per kernel: no barrier follows the reads.
FN float cta_sum(float v) {
	__shared__ float parts[8];
	v = xor_sum<32>(v);
	if (threadIdx.x % 32 == 0) parts[threadIdx.x / 32] = v;
	__syncthreads();
	return xor_sum<8>(parts[threadIdx.x % 8]);
}

__global__ void pack_nf4_bricks_kernel(In<u8> codes, Out<u8> bricks, int d_out, int d_in) {
	int k_bricks = d_in >> 6, id = global_id();
	if (id >= (d_out >> 6) * k_bricks * 256) return;
	int k_cell = id & 7, n_cell = (id >> 3) & 7, sub = (id >> 6) & 3, brick = id >> 8;
	int n0 = brick / k_bricks * 64 + (sub >> 1) * 32 + n_cell * 4;
	int k0 = brick % k_bricks * 64 + (sub & 1) * 32 + k_cell * 4;
	u8 cell[8];
	FOR(e, 8) {
		u8 pair = codes[(idx(n0 + (e >> 1), d_in, k0) >> 1) + (e & 1)];
		cell[e] = kStdToPrmt[pair >> 4] | (kStdToPrmt[pair & 15] << 4);
	}
	store<uint2>(&bricks[idx(brick, 2048, sub * 512 + cell_offset(n_cell, k_cell))], cell);
}

// W_sc = sigma * rho with one sigma per tile and rho < 1, rounded down.
__global__ void build_bwd_scales_kernel(
		In<float> W_sc, Out<float> sigma, Out<__half> rho_tiles, int d_out, int n_nb) {
	int tid = global_id();
	if (tid >= (d_out >> 6) * n_nb) return;
	auto column = &W_sc[idx(tid / n_nb * 64, n_nb, tid % n_nb)];
	float top = 0;
	for (int k = 0; k < 64; ++k) top = fmaxf(top, column[k * n_nb]);
	float sig = fmaxf(top, 1e-12f), inv = 0.9990234375f / sig;
	sigma[tid] = sig * (1 / 0.9990234375f);
	for (int k = 0; k < 64; ++k)
		rho_tiles[idx(tid, 64, k)] = __float2half_rd(__saturatef(column[k * n_nb] * inv));
}

__global__ void quantize_x_block64_v3_kernel(
		In<bf16> X, Out<i8> X_i8, Out<bf16> X_sc, Out<int16_t> X_rsum, int M, int K) {
	int m, k;
	if (!block_of(M, K, m, k)) return;
	float v[8];
	load8(v, &X[idx(m, K, k)]);
	quantize(v, m, K, k, X_i8, X_sc, X_rsum);
}

// One 256-thread CTA per row.
__global__ void rmsnorm_quant_x_i8_kernel(
		In<bf16> X, In<bf16> gamma, Out<i8> Y_i8, Out<bf16> Y_sc, Out<int16_t> Y_rsum,
		Out<float> inv_out, int M, int D, float eps) {
	int m = blockIdx.x;
	if (m >= M) return;
	float v[8], g[8], sq = 0;
	FOR_ROW(k, D) {
		load8(v, &X[idx(m, D, k)]);
		FOR(i, 8) sq += v[i] * v[i];
	}
	float inv_rms = rsqrtf(cta_sum(sq) / D + eps);
	if (threadIdx.x == 0) inv_out[m] = inv_rms;
	FOR_ROW(k, D) {
		load8(v, &X[idx(m, D, k)]);
		load8(g, &gamma[k]);
		FOR(i, 8) v[i] = v[i] * inv_rms * g[i];
		quantize(v, m, D, k, Y_i8, Y_sc, Y_rsum);
	}
}

// dx = inv_rms * (dy * gamma - y / gamma * mean(dy * y))
__global__ void rmsnorm_bwd_from_yi8_kernel(
		In<bf16> dY, In<i8> Y_i8, In<bf16> Y_sc, In<bf16> gamma, In<float> inv_rms,
		Out<bf16> dX, int M, int D) {
	int m = blockIdx.x;
	if (m >= M) return;
	float dy[8], y[8], g[8], dot = 0;
	auto load_row = [&](int k) {
		load8(dy, &dY[idx(m, D, k)]);
		load_s8<uint2>(y, Y_i8, Y_sc, m, D, k);
	};
	FOR_ROW(k, D) {
		load_row(k);
		FOR(i, 8) dot += dy[i] * y[i];
	}
	float mu = cta_sum(dot) / D;
	FOR_ROW(k, D) {
		load_row(k);
		load8(g, &gamma[k]);
		FOR(i, 8) {
			float inv_g = fabsf(g[i]) > 1e-6f ? 1 / g[i] : 0;
			dy[i] = inv_rms[m] * (dy[i] * g[i] - y[i] * inv_g * mu);
		}
		store8(&dX[idx(m, D, k)], dy);
	}
}

__global__ void quant_u_and_gelu_quant_z_kernel(
		In<bf16> U, Out<i8> U_i8, Out<bf16> U_sc, Out<i8> Z_i8, Out<bf16> Z_sc,
		Out<int16_t> Z_rsum, int M, int F) {
	int m, k;
	if (!block_of(M, F, m, k)) return;
	float v[8];
	load8(v, &U[idx(m, F, k)]);
	quantize(v, m, F, k, U_i8, U_sc, nullptr);
	FOR(i, 8) v[i] = gelu(v[i]);
	quantize(v, m, F, k, Z_i8, Z_sc, Z_rsum);
}

// |dYn| <= 127, dY_sc = max / 127^2. N_OUT = 3 reads dQ, dK, dV as one matrix.
template <int N_OUT>
__global__ void prep_dy_norm_v3_kernel(
		In<bf16> dY0, In<bf16> dY1, In<bf16> dY2, Out<__half> dYn, Out<float> dY_sc, int M, int K_sec) {
	int m, k, K = K_sec * N_OUT;
	if (!block_of(M, K, m, k)) return;
	float v[8];
	load8(v, &(k < K_sec ? dY0 : k < 2 * K_sec ? dY1 : dY2)[idx(m, K_sec, k % K_sec)]);
	float top = block_absmax(v), inv = top > 0 ? 127 / top : 0;
	__half out[8];
	FOR(i, 8) out[i] = __float2half_rn(v[i] * inv);
	store<uint4>(&dYn[idx(m, K, k)], out);
	if (k % 64 == 0) dY_sc[idx(m, K >> 6, k >> 6)] = top * (1 / 16129.0f);
}

}

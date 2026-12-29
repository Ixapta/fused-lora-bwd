// v4 Tensor Core GEMMs.
#pragma once
#include "ixapta_lora_v4_common.cuh"

namespace ixapta_v4 {
// Avoids bank conflicts.
FN int swz64(int row, int col) { return row * 64 + (col ^ ((row & 3) << 4)); }

// BF16 MMA fragment at (row, col): C = 4 words for A, 2 for B.
template <int C, int S> FN void frag(u32 (&f)[C], bf16 (*s)[S], int row, int col) {
	FOR(i, C) f[i] = load<u32>(&s[row + i % (C / 2) * 8][col + i / (C / 2) * 8]);
}

// A 128x128 CTA has 2x4 warps of 64x32, each 4x4 MMAs (wm, j) with the four j interleaved.
using Acc = float[4][4][4];
struct LoraTile { bf16 left[128][24], right[128][24]; };

struct Tile {
	int tid = threadIdx.x, warp_m = tid >> 7, warp_n = (tid >> 5) & 3;
	int g = (tid >> 2) & 7, t = tid & 3, m0, n0;
	// Groups of 8 CTA rows share X and W lines in L2.
	FN Tile(int M, int N) {
		constexpr int GROUP_M = 8;
		int span = GROUP_M * ((N + 127) / 128), group = blockIdx.x / span;
		int rem = blockIdx.x - group * span, height = min(GROUP_M, (M + 127) / 128 - GROUP_M * group);
		m0 = (GROUP_M * group + rem % height) * 128;
		n0 = rem / height * 128;
	}
	FN int row(int wm) { return warp_m * 64 + wm * 16 + g; }
	FN int col() { return n0 + warp_n * 32 + 8 * t; }
	FN void load_int8(u32 (&a)[2][4], const i8* tile, int wm) {
		int r = warp_m * 64 + wm * 16 + (tid & 15), c = tid & 16;
		FOR(ks, 2) ldmatrix(a[ks], &tile[swz64(r, c + 32 * ks)]);
	}

	// facc += left @ (scale * right)^T, 16 ranks at a time
	template <class L> FN void add_lora(
			Acc& facc, LoraTile& s, L left, const float* right, float scale, int M, int N, int R) {
		for (int kr = 0; kr < R; kr += 16) {
			__syncthreads();
			FOR(e, 8) {
				int row = tid / 16 + e * 16, col = tid & 15, r = kr + col;
				int gm = m0 + row, gn = n0 + (row & ~31) + (row & 7) * 4 + ((row >> 3) & 3);
				s.left[row][col] = gm < M && r < R ? left(gm, r) : 0;
				s.right[row][col] = gn < N && r < R ? to_bf16(scale * right[idx(gn, R, r)]) : 0;
			}
			__syncthreads();
			u32 a[4][4], b[2];
			FOR(wm, 4) frag(a[wm], s.left, row(wm), t * 2);
			FOR(j, 4) {
				frag(b, s.right, warp_n * 32 + j * 8 + g, t * 2);
				FOR(wm, 4) mma_bf16(facc[wm][j], a[wm], b);
			}
		}
	}

	template <class F> FN void write(Acc& facc, bf16* Y, int col, int M, int N, F epilogue) {
		if (col + 7 >= N) return;
		FOR(i, 8) {
			int wm = i >> 1, h = i & 1, gm = m0 + row(wm) + 8 * h;
			if (gm >= M) continue;
			float v[8];
			FOR(k, 8) v[k] = facc[wm][k & 3][2 * h + (k >> 2)];
			epilogue(gm, v);
			store8(&Y[idx(gm, N, col)], v);
		}
	}
};

// Y = X @ W^T + scale * H @ B^T, 3-stage cp.async. N_OUT = 3 (Q, K, V) needs N_sec % 128 == 0.
template <int N_OUT>
__global__ __launch_bounds__(256, 1) void i8tc_v3_fwd_kernel(
		In<i8> X_i8, In<bf16> X_sc, In<int16_t> X_rsum, In<u8> W, In<bf16> W_sc127,
		In<bf16> H, In<float> B, Out<bf16> Y0, Out<bf16> Y1, Out<bf16> Y2, float scale, int M, int K, int N_sec, int R) {
	__shared__ alignas(128) union {
		struct {
			i8 sA[3][128 * 64];
			u8 sW[3][2 * 2048];
			bf16 sWsc[3][128], sXsc[3][128];
			int16_t sRsum[3][128];
		} pipe;
		LoraTile ep;
	} smem;
	auto& p = smem.pipe;
	int N = N_sec * N_OUT, n_kb = K >> 6;
	Tile c(M, N);
	Acc facc = {};

	auto load_stage = [&](int kb) {
		int st = kb % 3, r = c.tid >> 1, i = c.tid & 127, gm = c.m0 + i, gn = c.n0 + i;
		FOR(s, 2) {
			int k = (c.tid & 1) * 16 + 32 * s;
			cp_async(&p.sA[st][swz64(r, k)], X_i8, idx(c.m0 + r, K, kb * 64 + k), c.m0 + r < M);
		}
		int nb = c.n0 / 64 + (c.tid >> 7);
		cp_async(&p.sW[st][c.tid * 16], W, idx(nb, n_kb, kb) * 2048 + i * 16, nb * 64 < N);
		if (c.tid < 128) {
			p.sXsc[st][i] = gm < M ? X_sc[idx(gm, n_kb, kb)] : 0;
			p.sRsum[st][i] = gm < M ? X_rsum[idx(gm, n_kb, kb)] : 0;
		} else {
			p.sWsc[st][i] = gn < N ? W_sc127[idx(gn, n_kb, kb)] : 0;
		}
	};

	FOR(kb, 2) {
		if (kb < n_kb) load_stage(kb);
		cp_commit();
	}
	for (int kb = 0; kb < n_kb; ++kb) {
		if (kb + 2 < n_kb) load_stage(kb + 2);
		cp_commit();
		cp_wait<2>();
		__syncthreads();
		int st = kb % 3;
		u32 b[2][4][2], a[4][2][4], w[4];
		FOR(ks, 2) FOR(h, 2) {
			auto cells = &p.sW[st][c.warp_n * 1024 + ks * 512];
			decode_cell(cells + cell_offset(c.g, c.t + 4 * h), w);
			FOR(j, 4) b[ks][j][h] = w[j];
		}
		float sx[4][2];
		int start[4][2];
		FOR(wm, 4) {
			c.load_int8(a[wm], p.sA[st], wm);
			FOR(h, 2) {
				sx[wm][h] = from_bf16(p.sXsc[st][c.row(wm) + 8 * h]);
				start[wm][h] = kMagicBits + p.sRsum[st][c.row(wm) + 8 * h];
			}
		}
		FOR(j, 4) {
			float sw[2];
			FOR(h, 2) sw[h] = from_bf16(p.sWsc[st][c.warp_n * 32 + 8 * c.t + j + 4 * h]);
			FOR(wm, 4) {
				int acc[4];
				FOR(i, 4) acc[i] = start[wm][i >> 1];
				FOR(ks, 2) mma_s8(acc, a[wm][ks], b[ks][j]);
				FOR(i, 4) {
					float s = sx[wm][i >> 1], x = fmaf(__int_as_float(acc[i]), s, -kMagic * s);
					facc[wm][j][i] = fmaf(x, sw[i & 1], facc[wm][j][i]);
				}
			}
		}
		__syncthreads();
	}
	cp_wait<0>();

	int sec = c.n0 / N_sec, col = c.col() - sec * N_sec;
	auto left = [&](int gm, int r) { return H[idx(gm, R * N_OUT, sec * R + r)]; };
	c.add_lora(facc, smem.ep, left, B, scale, M, N, R);
	c.write(facc, sec == 0 ? Y0 : sec == 1 ? Y1 : Y2, col, M, N_sec, [](int, float (&)[8]) {});
}

// dX = dY @ W + scale * P @ A^T, optionally times gelu_tanh'(u). The barrier of block kb also
// fences the reads of kb - 1, whose buffer then takes kb + 1.
template <bool GELU>
__global__ __launch_bounds__(256, 1) void i8tc_v3_dx_kernel(
		In<__half> dYn, In<float> dY_sc, In<u8> W, In<float> sigma, In<__half> rho_tiles,
		In<float> E_zp, In<float> P, In<float> A, In<i8> U_i8, In<bf16> U_sc,
		Out<bf16> dX, float scale, int M, int K, int N, int R) {
	__shared__ alignas(128) union {
		struct {
			i8 sA[2][2][128 * 64];
			u8 sW[2][2 * 2048];
			float sDySc[2][128], sSig[2][2];
		} pipe;
		LoraTile ep;
	} smem;
	auto& p = smem.pipe;
	int n_kb = K >> 6, n_nb = N >> 6;
	Tile c(M, N);
	int tid = c.tid, nb0 = c.n0 >> 6, side = c.warp_n >> 1, my_nb = nb0 + side;
	Acc facc = {};

	auto load_stage = [&](int kb) {
		int st = kb & 1, nb = nb0 + (tid >> 7), slice = (tid & 3) * 16;
		i64 tile = (i64)kb * n_nb;
		cp_async(&p.sW[st][tid * 16], W, (tile + nb) * 2048 + (tid & 127) * 16, nb < n_nb);
		cp_commit();
		if (tid < 128) p.sDySc[st][tid] = c.m0 + tid < M ? dY_sc[idx(c.m0 + tid, n_kb, kb)] : 0;
		u32 rho[2][8] = {}, y[8];
		FOR(s, 2) {
			bool inside = nb0 + s < n_nb;
			if (tid == s) p.sSig[st][s] = inside ? sigma[tile + nb0 + s] : 0;
			if (inside) FOR(h, 2)
				store<uint4>(&rho[s][4 * h], &rho_tiles[(tile + nb0 + s) * 64 + slice + 8 * h]);
		}
		FOR(r, 2) {
			int row = (tid >> 2) + r * 64, gm = c.m0 + row;
			u32 q[2][4] = {};
			if (gm < M) {
				FOR(h, 2) store<uint4>(&y[4 * h], &dYn[idx(gm, K, kb * 64 + slice + 8 * h)]);
				FOR(s, 2) FOR(i, 4) {
					int e = 2 * i;
					q[s][i] = prmt(requant(y[e], rho[s][e]), requant(y[e + 1], rho[s][e + 1]), 0x6420u);
				}
			}
			FOR(s, 2) store<uint4>(&p.sA[st][s][swz64(row, slice)], q[s]);
		}
	};

	load_stage(0);
	for (int kb = 0; kb < n_kb; ++kb) {
		cp_wait<0>();
		__syncthreads();
		if (kb + 1 < n_kb) load_stage(kb + 1);
		int st = kb & 1;
		u32 b[2][4][2], w[4];
		FOR(ks, 2) FOR(h, 2) {
			auto cells = &p.sW[st][side * 2048 + (ks * 2 + (c.warp_n & 1)) * 512];
			decode_cell(cells + cell_offset(c.t + 4 * h, c.g), w);
			FOR(j, 4) {  // transpose the 4x4 cell
				u32 sel = (j & 2) ? 0x7362u : 0x5140u, half = (j & 1) ? 0x7632u : 0x5410u;
				b[ks][j][h] = prmt(prmt(w[0], w[1], sel), prmt(w[2], w[3], sel), half);
			}
		}
		FOR(wm, 4) {
			u32 a[2][4];
			c.load_int8(a, p.sA[st][side], wm);
			float s[2];
			FOR(h, 2) s[h] = p.sDySc[st][c.row(wm) + 8 * h] * p.sSig[st][side];
			FOR(j, 4) {
				int acc[4];
				FOR(i, 4) acc[i] = kMagicBits;
				FOR(ks, 2) mma_s8(acc, a[ks], b[ks][j]);
				FOR(i, 4) facc[wm][j][i] =
						fmaf(__int_as_float(acc[i]) - kMagic, s[i >> 1], facc[wm][j][i]);
			}
		}
	}
	cp_wait<0>();
	__syncthreads();

	// E_zp = dY @ (W_sc / 127)
	FOR(wm, 4) FOR(h, 2) {
		int gm = c.m0 + c.row(wm) + 8 * h;
		float e = gm < M && my_nb < n_nb ? E_zp[idx(gm, n_nb, my_nb)] : 0;
		FOR(j, 4) FOR(i, 2) facc[wm][j][2 * h + i] += e;
	}
	auto left = [&](int gm, int r) { return to_bf16(P[idx(gm, R, r)]); };
	c.add_lora(facc, smem.ep, left, A, scale, M, N, R);
	c.write(facc, dX, c.col(), M, N, [&](int gm, float (&v)[8]) {
		if constexpr (GELU) {
			float u[8];
			load_s8<uint2>(u, U_i8, U_sc, gm, N, c.col());
			FOR(i, 8) v[i] *= gelu_grad(u[i]);
		}
	});
}

struct SmallTile { bf16 sX[64][40], sF[32][40]; };

// X @ F for 64 rows from row0 over depth k0 to k_end, on 64x32 CTAs of 2x2 warps.
template <class L, class E> FN void low_rank(
		SmallTile& s, const float* F, int k0, int k_end, int row0, int rows, int R, L load_x, E emit) {
	int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, r0 = blockIdx.x * 32;
	int row = (tid >> 6) * 32 + g, col = ((tid >> 5) & 1) * 16;
	float acc[2][2][4] = {};
	for (; k0 < k_end; k0 += 32) {
		load_x(k0);
		FOR(e, 8) {
			int k = tid / 32 + e * 4;
			bool inside = k0 + k < k_end && r0 + lane < R;
			s.sF[lane][k] = inside ? to_bf16(F[idx(k0 + k, R, r0 + lane)]) : 0;
		}
		__syncthreads();
		FOR(ks, 2) {
			u32 a[2][4], b[2];
			FOR(wm, 2) frag(a[wm], s.sX, row + wm * 16, ks * 16 + t * 2);
			FOR(wn, 2) {
				frag(b, s.sF, col + wn * 8 + g, ks * 16 + t * 2);
				FOR(wm, 2) mma_bf16(acc[wm][wn], a[wm], b);
			}
		}
		__syncthreads();
	}
	FOR(wm, 2) FOR(wn, 2) FOR(i, 4) {
		int m = row0 + row + wm * 16 + 8 * (i >> 1), r = r0 + col + wn * 8 + t * 2 + (i & 1);
		if (m < rows && r < R) emit(m, r, acc[wm][wn][i]);
	}
}

// dA += scale * act(X_i8)^T @ P. The split_k row ranges (blockIdx.z) add atomically.
template <bool GELU>
__global__ __launch_bounds__(128, 2) void splitk_da_from_xi8_v3_kernel(
		In<i8> X_i8, In<bf16> X_sc, In<float> P, Out<float> dA, float scale,
		int M, int D_in, int R, int split_k) {
	__shared__ SmallTile smem;
	int d0 = blockIdx.y * 64, row = threadIdx.x >> 2, d = (threadIdx.x & 3) * 16;
	int span = ((M + split_k - 1) / split_k + 31) & ~31;
	int begin = blockIdx.z * span, end = min(M, begin + span);
	if (begin >= end) return;
	auto load_x = [&](int m0) {
		float v[16] = {};
		if (m0 + row < end) load_s8<uint4>(v, X_i8, X_sc, m0 + row, D_in, d0 + d);
		FOR(i, 16) smem.sX[d + i][row] = to_bf16(GELU ? gelu(v[i]) : v[i]);
	};
	low_rank(smem, P, begin, end, d0, D_in, R, load_x, [&](int gd, int r, float v) {
		atomicAdd(&dA[idx(gd, R, r)], scale * v);
	});
}

// H = X_i8 @ A as BF16.
__global__ __launch_bounds__(128, 2) void h_from_xi8_kernel(
		In<i8> X_i8, In<bf16> X_sc, In<float> A, Out<bf16> H, int M, int K, int R) {
	__shared__ SmallTile smem;
	int m = blockIdx.y * 64 + (threadIdx.x >> 1), col = (threadIdx.x & 1) * 16;
	auto load_x = [&](int k0) {
		float v[16] = {};
		if (m < M) load_s8<uint4>(v, X_i8, X_sc, m, K, k0 + col);
		FOR(i, 16) smem.sX[m % 64][col + i] = to_bf16(v[i]);
	};
	low_rank(smem, A, 0, K, blockIdx.y * 64, M, R, load_x, [&](int gm, int r, float v) {
		H[idx(gm, R, r)] = to_bf16(v);
	});
}

}

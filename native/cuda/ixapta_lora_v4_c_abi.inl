#include <cuda_runtime.h>
#include <stdint.h>

namespace ixapta_v4::abi {
using Input = const void*;

// Kernel indices and block_of's thread id must fit in int.
static bool shape(i64 m, i64 k) {
	return m > 0 && m <= INT32_MAX - 127 && k > 0 && k <= INT32_MAX - 2048 && k % 64 == 0;
}
static bool blocks(i64 m, i64 k) { return shape(m, k) && m * (k / 8) <= INT32_MAX; }
static i64 up(i64 n, int d) { return (n + d - 1) / d; }

// Recover the kernel's pointer types and narrow the checked dimensions.
template<class... Params, class... Args>
static int32_t launch(void* stream, dim3 grid, int threads, void (*kernel)(Params...), Args... args) {
	kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<Params>(args)...);
	return int32_t(cudaGetLastError());
}

extern "C" int32_t ixapta_lora_v4_abi_version(void) { return 4; }

extern "C" int32_t ixapta_lora_v4_pack_nf4(Input codes, Input scales, void* w,
		void* sigma, void* rho, i64 n, i64 k, void* stream) {
	if (!codes || !scales || !w || !sigma || !rho || !shape(n, k) || n % 64) return -1;
	i64 tiles = n / 64 * (k / 64);
	if (tiles * 256 > INT32_MAX) return -1;
	auto err = launch(stream, tiles, 256, pack_nf4_bricks_kernel, codes, w, n, k);
	if (err) return err;
	return launch(stream, up(tiles, 256), 256, build_bwd_scales_kernel, scales, sigma, rho, n, k / 64);
}

extern "C" int32_t ixapta_lora_v4_quantize_x(Input x, void* q, void* sc, void* sum,
		i64 m, i64 k, void* stream) {
	if (!x || !q || !sc || !sum || !blocks(m, k)) return -1;
	return launch(stream, up(m * (k / 8), 256), 256, quantize_x_block64_v3_kernel, x, q, sc, sum, m, k);
}

extern "C" int32_t ixapta_lora_v4_rmsnorm_quant_x(Input x, Input gamma, void* q,
		void* sc, void* sum, void* inv, i64 m, i64 k, float eps, void* stream) {
	if (!x || !gamma || !q || !sc || !sum || !inv || !shape(m, k)) return -1;
	return launch(stream, m, 256, rmsnorm_quant_x_i8_kernel, x, gamma, q, sc, sum, inv, m, k, eps);
}

extern "C" int32_t ixapta_lora_v4_rmsnorm_bwd(Input dy, Input q, Input sc,
		Input gamma, Input inv, void* dx, i64 m, i64 k, void* stream) {
	if (!dy || !q || !sc || !gamma || !inv || !dx || !shape(m, k)) return -1;
	return launch(stream, m, 256, rmsnorm_bwd_from_yi8_kernel, dy, q, sc, gamma, inv, dx, m, k);
}

extern "C" int32_t ixapta_lora_v4_quant_u_gelu_z(Input u, void* uq, void* usc,
		void* zq, void* zsc, void* sum, i64 m, i64 f, void* stream) {
	if (!u || !uq || !usc || !zq || !zsc || !sum || !blocks(m, f)) return -1;
	return launch(stream, up(m * (f / 8), 256), 256, quant_u_and_gelu_quant_z_kernel,
			u, uq, usc, zq, zsc, sum, m, f);
}

extern "C" int32_t ixapta_lora_v4_h_from_xi8(Input q, Input sc, Input a,
		void* h, i64 m, i64 k, i64 r, void* stream) {
	if (!q || !sc || !a || !h || !shape(m, k) || up(m, 64) > 65535 || r <= 0 || r > INT32_MAX)
		return -1;
	return launch(stream, dim3(up(r, 32), up(m, 64)), 128, h_from_xi8_kernel, q, sc, a, h, m, k, r);
}

static bool sections_ok(int s, i64 sec, Input y1, Input y2) {
	return shape(1, sec) && (s == 1 || (s == 3 && y1 && y2 && sec % 128 == 0));
}

extern "C" int32_t ixapta_lora_v4_fwd(int32_t sections, Input q, Input sc,
		Input sum, Input w, Input wsc, Input h, Input b,
		void* y0, void* y1, void* y2, float scale, i64 m, i64 k, i64 sec, i64 r, void* stream) {
	if (!q || !sc || !sum || !w || !wsc || !h || !b || !y0 || !shape(m, k) ||
			!sections_ok(sections, sec, y1, y2) || !shape(m, sec * sections) ||
			r <= 0 || r > (INT32_MAX - 15) / sections) return -1;
	i64 grid = up(m, 128) * up(sec * sections, 128);
	if (grid > INT32_MAX) return -1;
	auto fwd = sections == 1 ? i8tc_v3_fwd_kernel<1> : i8tc_v3_fwd_kernel<3>;
	return launch(stream, grid, 256, fwd, q, sc, sum, w, wsc, h, b, y0, y1, y2, scale, m, k, sec, r);
}

extern "C" int32_t ixapta_lora_v4_prep_dy_norm(int32_t sections, Input dy0,
		Input dy1, Input dy2, void* dyn, void* sc, i64 m, i64 sec, void* stream) {
	if (!dy0 || !dyn || !sc || !sections_ok(sections, sec, dy1, dy2) ||
			!blocks(m, sec * sections)) return -1;
	auto prep = sections == 1 ? prep_dy_norm_v3_kernel<1> : prep_dy_norm_v3_kernel<3>;
	return launch(stream, up(m * (sec * sections / 8), 256), 256, prep, dy0, dy1, dy2, dyn, sc, m, sec);
}

extern "C" int32_t ixapta_lora_v4_dx_and_da(int32_t gelu, Input dyn, Input dy_sc,
		Input w, Input sigma, Input rho, Input e_zp, Input p,
		Input a, Input q, Input sc, void* dx, void* da, float scale,
		i64 m, i64 n, i64 k, i64 r, void* stream) {
	if (!dyn || !dy_sc || !w || !sigma || !rho || !e_zp || !p || !a || !q || !sc || !dx || !da ||
			(gelu != 0 && gelu != 1) || !shape(m, n) || !shape(m, k) || k / 64 > 65535 ||
			up(m, 128) * up(k, 128) > INT32_MAX || r <= 0 || r > INT32_MAX - 15) return -1;
	auto dx_fn = gelu ? i8tc_v3_dx_kernel<true> : i8tc_v3_dx_kernel<false>;
	auto err = launch(stream, up(m, 128) * up(k, 128), 256, dx_fn,
			dyn, dy_sc, w, sigma, rho, e_zp, p, a, q, sc, dx, scale, m, n, k, r);
	if (err) return err;
	auto da_fn = gelu ? splitk_da_from_xi8_v3_kernel<true> : splitk_da_from_xi8_v3_kernel<false>;
	int split_k = m >= 4096 ? 16 : (m >= 512 ? 8 : 2);
	return launch(stream, dim3(up(r, 32), k / 64, split_k), 128, da_fn,
			q, sc, p, da, scale, m, k, r, split_k);
}

}

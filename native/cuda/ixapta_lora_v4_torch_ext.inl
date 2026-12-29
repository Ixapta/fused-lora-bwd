// PyTorch bindings. setup.py also includes this file first, because g++ 11 rejects __restrict__ in
// the explicit instantiations of ixapta_lora_v4.cu.
#ifndef IXAPTA_LORA_V4_HOST_PASS
#define IXAPTA_LORA_V4_HOST_PASS
#ifndef __CUDA_ARCH__
#define __restrict__
#endif
#else
#undef __restrict__
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#define LAUNCH(kernel, grid, threads, ...) \
	[&](const auto&... v) { \
		kernel<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(arg(v)...); \
		C10_CUDA_KERNEL_LAUNCH_CHECK(); \
	}(__VA_ARGS__)

namespace ixapta_v4::ext {
using at::Tensor;
using In = const Tensor&;
using Tensors = std::vector<Tensor>;
using Shape = at::IntArrayRef;
constexpr auto kBF = at::kBFloat16, kF32 = at::kFloat, kF16 = at::kHalf;

i64 div_up(i64 a, i64 b) { return (a + b - 1) / b; }
struct raw {  // converts to any pointer type
	void* data;
	template <class T> operator T*() const { return static_cast<T*>(data); }
};
template <class T> T arg(T value) { return value; }
raw arg(In t) { return {t.defined() ? t.data_ptr() : nullptr}; }
Tensor make(In like, Shape shape, at::ScalarType type) {
	return at::empty(shape, like.options().dtype(type));
}
Tensor take(In t, at::ScalarType type, Shape shape) {
	TORCH_CHECK(t.is_cuda() && t.sizes() == shape, "want CUDA ", shape, ", got ", t.sizes());
	return t.to(type).contiguous();
}

// Row-major op(A) @ B, BF16 in and FP32 out.
Tensor gemm(In A, bool transpose, In B, float alpha) {
	int m = A.size(transpose), n = B.size(0), q = B.size(1);
	auto ld = [](In t) { return int(t.size(0) > 1 ? t.stride(0) : t.size(1)); };
	Tensor C = make(A, {m, q}, kF32);
	float beta = 0;
	TORCH_CHECK(!cublasGemmEx(at::cuda::getCurrentCUDABlasHandle(), CUBLAS_OP_N,
			transpose ? CUBLAS_OP_T : CUBLAS_OP_N, q, m, n, &alpha, B.data_ptr(), CUDA_R_16BF, ld(B),
			A.data_ptr(), CUDA_R_16BF, ld(A), &beta, C.data_ptr(), CUDA_R_32F, q,
			CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
	return C;
}

struct Quantized {
	Tensor q, sc, sum, inv_rms;
	Quantized(In x) : q(make(x, x.sizes(), at::kChar)),
			sc(make(x, {x.size(0), x.size(1) / 64}, kBF)), sum(make(sc, sc.sizes(), at::kShort)) {}
};

// S sections share X: A is [k, S * r], B is [n, r]. The BF16 scales are W_sc / 127.
struct Layer {
	c10::cuda::CUDAGuard guard;
	Tensor w, sc, sigma, rho, a, b;
	i64 n, k, r;
	Layer(int S, In w_, In sc_, In a_, In b_, In sigma_ = {}, In rho_ = {}) :
			guard(w_.device()), n(b_.size(0)), k(a_.size(0)), r(b_.size(1)) {
		TORCH_CHECK(r > 0 && k % 64 == 0 && n % (S == 1 ? 64 : 128 * S) == 0, "unaligned layer");
		w = take(w_, at::kByte, {n / 64, k / 64, 2048}), sc = take(sc_, kBF, {n, k / 64});
		a = take(a_, kF32, {k, S * r}), b = take(b_, kF32, {n, r});
		if (!sigma_.defined()) return;
		i64 tiles = n / 64 * (k / 64);
		sigma = take(sigma_, kF32, {tiles}), rho = take(rho_, kF16, {tiles, 64});
	}
};

// Returns the S outputs, then H, which is computed from the int8 X unless given.
template <int S>
Tensors project(const Quantized& x, const Layer& l, double scale, Tensor h = {}) {
	i64 m = x.q.size(0), r = S * l.r, sec = l.n / S;
	if (h.defined()) {
		h = take(h, kBF, {m, r});  // autocast may have changed its type
	} else {
		h = make(x.q, {m, r}, kBF);
		LAUNCH(h_from_xi8_kernel, dim3(div_up(r, 32), div_up(m, 64)), 128, x.q, x.sc, l.a, h, m, l.k,
				r);
	}
	Tensors y(3);
	for (int s = 0; s < S; ++s) y[s] = make(h, {m, sec}, kBF);
	LAUNCH(i8tc_v3_fwd_kernel<S>, div_up(m, 128) * div_up(l.n, 128), 256, x.q, x.sc, x.sum, l.w,
			l.sc, h, l.b, y[0], y[1], y[2], scale, m, l.k, sec, l.r);
	y.resize(S);
	y.push_back(h);
	return y;
}

// Returns dX, dA, dB. With GELU, x_q and x_sc hold U, and dX is the gradient of U.
template <int S, bool GELU>
Tensors pull(Tensors dy, In x_q, In x_sc, In h_, const Layer& l, double scale) {
	i64 m = dy[0].size(0), n = l.n, k = l.k, r = S * l.r, sec = n / S, nb = k / 64;
	Tensor q = take(x_q, at::kChar, {m, k}), sc = take(x_sc, kBF, {m, nb}), h = take(h_, kBF, {m, r});
	Tensors db, ps;
	Tensor e_zp;
	// Per section, one GEMM with [B | W_sc / 127] yields P and a term of E_zp.
	for (int s = 0; s < S; ++s) {
		dy[s] = take(dy[s], kBF, {m, sec});
		db.push_back(gemm(dy[s], true, h.narrow(1, s * l.r, l.r), scale));
		Tensor rhs_s = at::cat({l.b.narrow(0, s * sec, sec).to(kBF), l.sc.narrow(0, s * sec, sec)}, 1);
		Tensor pe_s = gemm(dy[s], false, rhs_s, 1);
		ps.push_back(pe_s.narrow(1, 0, l.r));
		e_zp = s == 0 ? pe_s.narrow(1, l.r, nb) : e_zp + pe_s.narrow(1, l.r, nb);
	}
	Tensor p = (S == 1) ? ps[0].contiguous() : at::cat(ps, 1).contiguous();
	e_zp = e_zp.contiguous();

	dy.resize(3);
	Tensor dyn = make(q, {m, n}, kF16), dy_sc = make(q, {m, n / 64}, kF32);
	LAUNCH(prep_dy_norm_v3_kernel<S>, div_up(m * (n / 8), 256), 256, dy[0], dy[1], dy[2], dyn, dy_sc,
			m, sec);
	Tensor dx = make(q, {m, k}, kBF), da = at::zeros_like(l.a);
	LAUNCH(i8tc_v3_dx_kernel<GELU>, div_up(m, 128) * div_up(k, 128), 256, dyn, dy_sc, l.w, l.sigma,
			l.rho, e_zp, p, l.a, q, sc, dx, scale, m, n, k, r);
	int split_k = (m >= 4096) ? 16 : ((m >= 512) ? 8 : 2);
	LAUNCH(splitk_da_from_xi8_v3_kernel<GELU>, dim3(div_up(r, 32), nb, split_k), 128, q, sc, p, da,
			scale, m, k, r, split_k);
	return {dx, da, S == 1 ? db[0] : at::cat(db, 0)};
}

Tensors pack_nf4_v3(In codes_, In scales, i64 n, i64 k) {
	TORCH_CHECK(n > 0 && k > 0 && n % 64 == 0 && k % 64 == 0, "unaligned weight");
	c10::cuda::CUDAGuard guard(codes_.device());
	Tensor codes = take(codes_, at::kByte, {n, k / 2}), sc = take(scales, kF32, {n, k / 64});
	i64 tiles = n / 64 * (k / 64);
	Tensor w = make(sc, {n / 64, k / 64, 2048}, at::kByte);
	Tensor sigma = make(sc, {tiles}, kF32), rho = make(sc, {tiles, 64}, kF16);
	LAUNCH(pack_nf4_bricks_kernel, tiles, 256, codes, w, n, k);
	LAUNCH(build_bwd_scales_kernel, div_up(tiles, 256), 256, sc, sigma, rho, n, k / 64);
	return {w, sc.mul(1 / 127.0f).to(kBF), sigma, rho};
}

Tensors linear_forward(In x_, In w, In sc, In a, In b, double scale) {
	Layer l(1, w, sc, a, b);
	i64 m = x_.size(0);
	Tensor x = take(x_, kBF, {m, l.k});
	Quantized q(x);
	LAUNCH(quantize_x_block64_v3_kernel, div_up(m * (l.k / 8), 256), 256, x, q.q, q.sc, q.sum, m, l.k);
	Tensor h = torch::mm(x, l.a.to(kBF)).contiguous();
	auto y = project<1>(q, l, scale, h);
	return {y[0], y[1], q.q, q.sc};
}

#define LAYER(i) In w##i, In sc##i, In sigma##i, In rho##i, In a##i, In b##i
Tensors linear_backward(In dy, In x_q, In x_sc, In h, LAYER(), double scale, bool gelu, In u_q,
		In u_sc) {
	Layer l(1, w, sc, a, b, sigma, rho);
	return gelu ? pull<1, true>({dy}, u_q, u_sc, h, l, scale)
			: pull<1, false>({dy}, x_q, x_sc, h, l, scale);
}

Quantized norm_forward(In x_, In gamma, i64 k, double eps) {
	i64 m = x_.size(0);
	Tensor x = take(x_, kBF, {m, k}), g = take(gamma, kBF, {k});
	Quantized q(x);
	q.inv_rms = make(x, {m}, kF32);
	LAUNCH(rmsnorm_quant_x_i8_kernel, m, 256, x, g, q.q, q.sc, q.sum, q.inv_rms, m, k, eps);
	return q;
}

Tensor norm_backward(In dy, In y_q, In y_sc, In gamma, In inv_rms) {
	i64 m = dy.size(0), k = dy.size(1);
	Tensor g = take(gamma, kBF, {k}), inv = take(inv_rms, kF32, {m}), dx = at::empty_like(dy);
	LAUNCH(rmsnorm_bwd_from_yi8_kernel, m, 256, dy, y_q, y_sc, g, inv, dx, m, k);
	return dx;
}

Tensors rmsnorm_qkv_forward(In x, In gamma, In w, In sc, In a, In b, double scale, double eps) {
	Layer l(3, w, sc, a, b);
	auto y = norm_forward(x, gamma, l.k, eps);
	auto out = project<3>(y, l, scale);
	out.insert(out.end(), {y.q, y.sc, y.inv_rms});
	return out;
}

Tensors rmsnorm_qkv_backward(In dq, In dk, In dv, In y_q, In y_sc, In inv, In gamma, In h, LAYER(),
		double scale) {
	Layer l(3, w, sc, a, b, sigma, rho);
	auto g = pull<3, false>({dq, dk, dv}, y_q, y_sc, h, l, scale);
	g[0] = norm_backward(g[0], y_q, y_sc, gamma, inv);
	return g;
}

Tensors rmsnorm_ffn_forward(In x, In gamma, In w1, In sc1, In a1, In b1, In w2, In sc2, In a2,
		In b2, double scale, double eps) {
	Layer fc1(1, w1, sc1, a1, b1), fc2(1, w2, sc2, a2, b2);
	i64 m = x.size(0), f = fc1.n;
	TORCH_CHECK(f == fc2.k, "fc1 and fc2 do not fit");
	auto y = norm_forward(x, gamma, fc1.k, eps);
	auto mid = project<1>(y, fc1, scale);
	Quantized z(mid[0]);
	Tensor u_q = make(mid[0], mid[0].sizes(), at::kChar), u_sc = make(mid[0], {m, f / 64}, kBF);
	LAUNCH(quant_u_and_gelu_quant_z_kernel, div_up(m * (f / 8), 256), 256, mid[0], u_q, u_sc, z.q,
			z.sc, z.sum, m, f);
	mid[0] = Tensor();
	y.sum = Tensor();
	auto out = project<1>(z, fc2, scale);
	return {out[0], y.q, y.sc, y.inv_rms, mid[1], u_q, u_sc, out[1]};
}

Tensors rmsnorm_ffn_backward(In dy, In y_q, In y_sc, In inv, In gamma, In h1, In u_q, In u_sc,
		In h2, LAYER(1), LAYER(2), double scale) {
	Layer fc1(1, w1, sc1, a1, b1, sigma1, rho1), fc2(1, w2, sc2, a2, b2, sigma2, rho2);
	auto g2 = pull<1, true>({dy}, u_q, u_sc, h2, fc2, scale);
	auto g1 = pull<1, false>({g2[0]}, y_q, y_sc, h1, fc1, scale);
	g2[0] = Tensor();
	return {norm_backward(g1[0], y_q, y_sc, gamma, inv), g1[1], g1[2], g2[1], g2[2]};
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#define DEF(name) m.def(#name, &ixapta_v4::ext::name, py::call_guard<py::gil_scoped_release>())
	DEF(pack_nf4_v3);
	DEF(linear_forward);
	DEF(linear_backward);
	DEF(rmsnorm_qkv_forward);
	DEF(rmsnorm_qkv_backward);
	DEF(rmsnorm_ffn_forward);
	DEF(rmsnorm_ffn_backward);
}
#endif

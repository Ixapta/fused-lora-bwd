// Host reference: runs the thread bodies of the CUDA kernels in a loop. One OpenMP thread computes
// each output tile, so the thread count cannot change a bit. Build without FP contraction.
#include <memory>
#include <new>

#include "../cuda/lora_bwd_kernels.cuh"
#include "../include/fused_lora_bwd.h"

namespace ixapta_lbd {
namespace {

template <class P>
void reduce(const P& product, Origin at, Lanes (&total)[kThreads]) {
  TileBuffer buffer;
  for (u32 k0 = 0; k0 < product.inner; k0 += kTerms) {
    for (u32 t = 0; t < kThreads; ++t) load_stages(buffer, product, at, k0, t);
    for (u32 t = 0; t < kThreads; ++t) add_stages(buffer, product.inner - k0, t, total[t]);
  }
}

template <class Out, class B, class L>
void run(typename Out::Cell* out, const B& base, float s, const L& low) {
#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t row = 0; row < low.rows; row += kTileN)
    for (int64_t col = 0; col < low.cols; col += kTileM) {
      const Origin at = {u32(row), u32(col)};
      Lanes base_sum[kThreads] = {}, low_sum[kThreads] = {};
      reduce(base, at, base_sum);
      reduce(low, at, low_sum);
      for (u32 t = 0; t < kThreads; ++t)
        store_lanes<Out>(out, low.rows, low.cols, at, t, base_sum[t], s, low_sum[t]);
    }
}

template <class Mode, class W>
void run_call(const ixapta_lbd_args& l, bool forward, float* p) {
  using Cell = typename Mode::Cell;
  using In = const Cell*;
  const Job<Mode> job = {In(l.x), In(l.h), In(l.dy), l.a, l.b, p, l.codes, l.block_scales,
                         u32(l.tokens), u32(l.d_in), u32(l.d_out), u32(l.rank), u32(l.block_size),
                         l.scale};
  if (forward) {
    run<Mode>(static_cast<Cell*>(l.h), job.x_a().zero(), 1.0f, job.x_a());
    run<Fp32>(l.y, job.template x_wt<W>(), job.s, job.h_bt());
    return;
  }
  if (l.d_b) run<Fp32>(l.d_b, job.dyt_h().zero(), job.s, job.dyt_h());
  if (p) run<Fp32>(p, job.dy_b().zero(), 1.0f, job.dy_b());
  if (l.d_a) run<Fp32>(l.d_a, job.xt_p().zero(), job.s, job.xt_p());
  if (l.d_x) run<Fp32>(l.d_x, job.template dy_w<W>(), job.s, job.p_at());
}

}  // namespace

// Called after validation. False means out of memory, with nothing written.
bool run_host(const ixapta_lbd_args& l, bool forward) noexcept {
  std::unique_ptr<float[]> p;  // P [tokens, rank], needed by dA and dX
  if (!forward && (l.d_a || l.d_x)) {
    p.reset(new (std::nothrow) float[l.tokens * l.rank]);
    if (!p) return false;
  }
  const bool nf4 = l.base_format == IXAPTA_LBD_BASE_NF4;
  const auto call = l.accumulation == IXAPTA_LBD_ACC_BF16
                        ? (nf4 ? run_call<Bf16, Nf4> : run_call<Bf16, Fp8E4M3>)
                        : (nf4 ? run_call<Fp32, Nf4> : run_call<Fp32, Fp8E4M3>);
  call(l, forward, p.get());
  return true;
}

}  // namespace ixapta_lbd

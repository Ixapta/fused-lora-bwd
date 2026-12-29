// CUDA kernels. Each thread block computes one output tile.
// Launch: block = kThreads x 1 x 1, grid = ceil(cols / TILE_M) x ceil(rows / TILE_N) x 1.
// Order: P before dX and dA, H before Y. Compiled and inspected so far, never run.
#include "lora_bwd_kernels.cuh"

using namespace ixapta_lbd;

template <class P>
IXAPTA_FN Lanes reduce(TileBuffer& buffer, const P& product, Origin at) {
  Lanes total;
  EACH_LANE total.v[i] = 0.0f;
  for (u32 k0 = 0; k0 < product.inner; k0 += kTerms) {
    load_stages(buffer, product, at, k0, threadIdx.x);
    __syncthreads();
    add_stages(buffer, product.inner - k0, threadIdx.x, total);
    __syncthreads();
  }
  return total;
}

template <class Out, class B, class L>
IXAPTA_FN void run(typename Out::Cell* out, const B& base, float s, const L& low) {
  __shared__ TileBuffer buffer;
  const Origin at = {blockIdx.y * kTileN, blockIdx.x * kTileM};
  const Lanes base_sum = reduce(buffer, base, at), low_sum = reduce(buffer, low, at);
  store_lanes<Out>(out, low.rows, low.cols, at, threadIdx.x, base_sum, s, low_sum);
}

#define KERNEL(name, Mode, Out, base, s, low) \
  extern "C" __global__ __launch_bounds__(kThreads) void ixapta_lbd_##name( \
      Job<Mode> job, Out::Cell* out) { \
    run<Out>(out, job.base, s, job.low); \
  }
#define MODE_KERNELS(mode, Mode) \
  KERNEL(h_##mode, Mode, Mode, x_a().zero(), 1.0f, x_a()) \
  KERNEL(p_##mode, Mode, Fp32, dy_b().zero(), 1.0f, dy_b()) \
  KERNEL(db_##mode, Mode, Fp32, dyt_h().zero(), job.s, dyt_h()) \
  KERNEL(da_##mode, Mode, Fp32, xt_p().zero(), job.s, xt_p()) \
  KERNEL(dx_fp8_##mode, Mode, Fp32, dy_w<Fp8E4M3>(), job.s, p_at()) \
  KERNEL(dx_nf4_##mode, Mode, Fp32, dy_w<Nf4>(), job.s, p_at()) \
  KERNEL(y_fp8_##mode, Mode, Fp32, x_wt<Fp8E4M3>(), job.s, h_bt()) \
  KERNEL(y_nf4_##mode, Mode, Fp32, x_wt<Nf4>(), job.s, h_bt())

MODE_KERNELS(fp32, Fp32)
MODE_KERNELS(bf16, Bf16)

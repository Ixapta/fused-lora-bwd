// Emits all 15 kernels, without PyTorch.
#include "ixapta_lora_v4_common.cuh"
#include "ixapta_lora_v4_gemm.cuh"

// GCC 11 rejects explicit instantiation with __restrict__. Host launchers infer the types.
#if !defined(IXAPTA_LORA_V4_C_ABI) || defined(__CUDA_ARCH__)
namespace ixapta_v4 {

#define IXAPTA_EMIT(kernel, a, b) \
	template __global__ decltype(kernel<a>) kernel<a>; \
	template __global__ decltype(kernel<b>) kernel<b>;
IXAPTA_EMIT(prep_dy_norm_v3_kernel, 1, 3)
IXAPTA_EMIT(i8tc_v3_fwd_kernel, 1, 3)
IXAPTA_EMIT(i8tc_v3_dx_kernel, false, true)
IXAPTA_EMIT(splitk_da_from_xi8_v3_kernel, false, true)

}
#endif

#undef FN
#undef FOR
#undef FOR_ROW
#ifdef IXAPTA_LORA_V4_TORCH_EXT
#include "ixapta_lora_v4_torch_ext.inl"
#endif
#ifdef IXAPTA_LORA_V4_C_ABI
#  include "ixapta_lora_v4_c_abi.inl"
#endif

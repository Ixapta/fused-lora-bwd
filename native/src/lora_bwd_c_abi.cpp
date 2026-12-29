// C ABI: checks headers, sizes, pointers and contents in that order, so nothing is read before its
// bounds are known or written before the last check.
#include <algorithm>
#include <cmath>
#include <span>

#include "../cuda/lora_bwd_kernels.cuh"
#include "../include/fused_lora_bwd.h"

namespace ixapta_lbd {
bool run_host(const ixapta_lbd_args& args, bool forward) noexcept;  // false: out of memory
}  // namespace ixapta_lbd

namespace {

using ixapta_lbd::u32;
using Status = ixapta_lbd_status;

#define FAIL_IF(condition, status) \
  if (condition) return IXAPTA_LBD_##status
#define TRY(expression) \
  if (const Status status = (expression); status != IXAPTA_LBD_OK) return status

template <class Struct>
Status check_header(const Struct* object) {
  FAIL_IF(object == nullptr, NULL_POINTER);
  FAIL_IF(reinterpret_cast<uintptr_t>(object) % alignof(Struct) != 0, MISALIGNED);
  FAIL_IF(object->struct_size != sizeof(Struct), BAD_STRUCT_SIZE);
  FAIL_IF(object->abi_version != IXAPTA_LBD_ABI_VERSION, BAD_ABI_VERSION);
  FAIL_IF((object->reserved[0] | object->reserved[1]) != 0, RESERVED_NONZERO);
  return IXAPTA_LBD_OK;
}

// `failure` is what a bad cell returns. OK marks an unscanned input, ALIASED_OUTPUT an output.
struct Buffer {
  const void* data;
  uint64_t extent, count, cell;
  Status failure;

  uintptr_t begin() const { return reinterpret_cast<uintptr_t>(data); }
  uintptr_t end() const { return begin() + count * cell; }

  // A cell is bad when all mask bits are set: a full exponent, or the FP8 NaN pattern.
  Status check_contents() const {
    if (failure == IXAPTA_LBD_OK || failure == IXAPTA_LBD_ALIASED_OUTPUT) return IXAPTA_LBD_OK;
    const u32 mask = cell == 4 ? 0x7F800000u : cell == 2 ? 0x7F80u : 0x7Fu;
    const u32 limit = failure == IXAPTA_LBD_BAD_BLOCK_SCALE ? 0x80000000u : UINT32_MAX;  // -0
    for (uint64_t i = 0; i < count; ++i) {
      u32 bits = 0;  // little-endian, like every CUDA host
      memcpy(&bits, static_cast<const uint8_t*>(data) + i * cell, cell);
      if ((bits & mask) == mask || bits > limit) return failure;
    }
    return IXAPTA_LBD_OK;
  }
};

#define ADD(name, ...) add(l.name, l.name##_extent, __VA_ARGS__)
Status run(const ixapta_lbd_args* args, ixapta_lbd_result* result, bool forward) {
  constexpr Status kOutput = IXAPTA_LBD_ALIASED_OUTPUT;
  TRY(check_header(args));
  TRY(check_header(result));
  const ixapta_lbd_args& l = *args;
  for (u32 value : {l.base_format, l.accumulation, l.backend})
    FAIL_IF(value != 1 && value != 2, BAD_ENUM);  // all three enums are {1, 2}
  for (uint64_t size : {l.tokens, l.d_in, l.d_out, l.block_size}) {
    FAIL_IF(size == 0, BAD_DIMENSION);
    FAIL_IF(size > INT32_MAX, SIZE_OVERFLOW);
  }
  const uint64_t weights = l.d_in * l.d_out;
  FAIL_IF(weights > UINT32_MAX, SIZE_OVERFLOW);
  FAIL_IF(l.rank == 0 || l.rank > std::min(l.d_in, l.d_out), BAD_RANK);
  FAIL_IF(!forward && !l.d_a && !l.d_b && !l.d_x, NO_OUTPUT);

  Buffer items[12], *last = items;  // at most 7 inputs, 3 outputs and 2 structs
  const auto add = [&](const void* data, uint64_t extent, uint64_t count, uint64_t cell = 4,
                       Status failure = IXAPTA_LBD_NON_FINITE_INPUT) {
    *last++ = {data, extent, count, cell, failure};
  };
  const uint64_t cell = l.accumulation == IXAPTA_LBD_ACC_BF16 ? 2 : 4;
  const bool nf4 = l.base_format == IXAPTA_LBD_BASE_NF4;
  ADD(codes, nf4 ? (weights + 1) / 2 : weights, 1, nf4 ? IXAPTA_LBD_OK : IXAPTA_LBD_NAN_BASE_CODE);
  ADD(block_scales, (weights - 1) / l.block_size + 1, 4, IXAPTA_LBD_BAD_BLOCK_SCALE);
  ADD(a, l.d_in * l.rank);
  ADD(b, l.d_out * l.rank);
  if (forward || l.d_a) ADD(x, l.tokens * l.d_in, cell);
  if (forward) {
    ADD(h, l.tokens * l.rank, cell, kOutput);
    ADD(y, l.tokens * l.d_out, 4, kOutput);
  } else {
    ADD(dy, l.tokens * l.d_out, cell);
    if (l.d_a) ADD(d_a, l.d_in * l.rank, 4, kOutput);
    if (l.d_b) ADD(h, l.tokens * l.rank, cell);
    if (l.d_b) ADD(d_b, l.d_out * l.rank, 4, kOutput);
    if (l.d_x) ADD(d_x, l.tokens * l.d_in, 4, kOutput);
  }
  add(args, sizeof(*args), sizeof(*args), 1, IXAPTA_LBD_OK);
  add(result, sizeof(*result), sizeof(*result), 1, kOutput);

  // Here count * cell <= 4 * (2^31 - 1)^2 < 2^64, so end() can wrap only once.
  const std::span buffers(items, last);
  for (auto& it : buffers) {
    FAIL_IF(it.data == nullptr, NULL_POINTER);
    FAIL_IF(it.begin() % it.cell != 0, MISALIGNED);
    FAIL_IF(it.extent < it.count, SHORT_EXTENT);
    FAIL_IF(it.end() < it.begin(), SIZE_OVERFLOW);
  }
  for (auto& out : buffers)
    for (auto& it : buffers)
      FAIL_IF(out.failure == kOutput && &out != &it && out.begin() < it.end() &&
              it.begin() < out.end(), ALIASED_OUTPUT);
  FAIL_IF(l.backend != IXAPTA_LBD_BACKEND_HOST, BACKEND_UNAVAILABLE);
  FAIL_IF(!std::isfinite(l.scale), NON_FINITE_INPUT);
  for (auto& it : buffers) TRY(it.check_contents());
  FAIL_IF(!ixapta_lbd::run_host(l, forward), OUT_OF_MEMORY);
  result->backend_used = IXAPTA_LBD_BACKEND_HOST;
  return IXAPTA_LBD_OK;
}

}  // namespace

u32 ixapta_lbd_abi_version(void) noexcept { return IXAPTA_LBD_ABI_VERSION; }

Status ixapta_lbd_query_layout(ixapta_lbd_layout* layout) noexcept {
  using namespace ixapta_lbd;
  TRY(check_header(layout));
  *layout = {sizeof(*layout), IXAPTA_LBD_ABI_VERSION, sizeof(ixapta_lbd_args), sizeof(ixapta_lbd_result),
             kTileM, kTileN, kTileK, IXAPTA_LBD_STAGES, kVecWidth, {}};
  return IXAPTA_LBD_OK;
}

Status ixapta_lbd_forward(const ixapta_lbd_args* args, ixapta_lbd_result* result) noexcept {
  return run(args, result, true);
}

Status ixapta_lbd_backward(const ixapta_lbd_args* args, ixapta_lbd_result* result) noexcept {
  return run(args, result, false);
}

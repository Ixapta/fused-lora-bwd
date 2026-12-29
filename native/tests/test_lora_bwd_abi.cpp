// Sanitized ABI test. Buffers have no slack, so an overread is reported. Constant inputs give exact
// results by hand. Only OUT_OF_MEMORY is not provoked.
#include <cstdio>
#include <set>
#include <vector>

#include "../include/fused_lora_bwd.h"

using Floats = std::vector<float>;
constexpr uint64_t N = 5, IN = 7, OUT = 9, R = 2, BLOCK = 4;

int failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) std::printf("FAILED: %s\n", what), ++failures;
}

#define DATA(vector) (vector).data(), (vector).size()
struct Case {
  Floats x = Floats(N * IN, 1), dy = Floats(N * OUT, 1), a = Floats(IN * R, 1);
  Floats b = Floats(OUT * R, 1), scales = Floats((IN * OUT - 1) / BLOCK + 1, 2);
  Floats h = Floats(N * R), y = Floats(N * OUT);
  std::vector<uint8_t> codes = std::vector<uint8_t>(IN * OUT, 0x38);  // FP8 1.0
  Floats d_a = Floats(IN * R, -77), d_b = Floats(OUT * R, -77), d_x = Floats(N * IN, -77);
  ixapta_lbd_result result{sizeof(ixapta_lbd_result), IXAPTA_LBD_ABI_VERSION, 0, {}};
  ixapta_lbd_args args{
      sizeof(args), IXAPTA_LBD_ABI_VERSION, IXAPTA_LBD_BASE_FP8_E4M3, IXAPTA_LBD_ACC_FP32,
      IXAPTA_LBD_BACKEND_HOST, 0.5f, N, IN, OUT, R, BLOCK, DATA(codes), DATA(scales), DATA(a), DATA(b),
      DATA(x), DATA(dy), DATA(h), DATA(y), DATA(d_a), DATA(d_b), DATA(d_x), {}};

  auto forward() { return ixapta_lbd_forward(&args, &result); }
  auto backward() { return ixapta_lbd_backward(&args, &result); }
  bool untouched() const {
    const Case fresh;
    return d_a == fresh.d_a && d_b == fresh.d_b && d_x == fresh.d_x && result.backend_used == 0;
  }
};

// Every weight is 2, and s = 1/2.
void check_values() {
  Case c;
  expect(c.forward() == IXAPTA_LBD_OK && c.h == Floats(N * R, 7), "forward");
  expect(c.y == Floats(N * OUT, 21), "Y");
  expect(c.backward() == IXAPTA_LBD_OK && c.result.backend_used == IXAPTA_LBD_BACKEND_HOST, "backward");
  expect(c.d_a == Floats(IN * R, 22.5f) && c.d_b == Floats(OUT * R, 17.5f), "dA and dB");
  expect(c.d_x == Floats(N * IN, 27), "dX");
  c.args.y = c.h.data();
  expect(c.forward() == IXAPTA_LBD_ALIASED_OUTPUT, "forward aliasing");
  ixapta_lbd_layout layout{sizeof(layout), ixapta_lbd_abi_version(), 0, 0, 0, 0, 0, 0, 0, {}};
  expect(ixapta_lbd_query_layout(&layout) == IXAPTA_LBD_OK, "layout");
}

template <class T>
T* shifted(T* pointer) {
  return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(pointer) + 1);
}

int main() {
  check_values();
  std::set<int> seen;
#define REJECT(status, change) \
  if (Case c; seen.insert(IXAPTA_LBD_##status), change, true) \
    expect(c.backward() == IXAPTA_LBD_##status && c.untouched(), #change);
  REJECT(BAD_STRUCT_SIZE, --c.args.struct_size)
  REJECT(BAD_ABI_VERSION, ++c.args.abi_version)
  REJECT(RESERVED_NONZERO, c.args.reserved[1] = 1)
  REJECT(BAD_ENUM, c.args.base_format = 3)
  REJECT(BAD_ENUM, c.args.backend = 9)
  REJECT(BAD_DIMENSION, c.args.block_size = 0)
  REJECT(SIZE_OVERFLOW, c.args.tokens = UINT64_MAX)
  REJECT(BAD_RANK, c.args.rank = IN + 1)
  REJECT(NULL_POINTER, c.args.x = nullptr)
  REJECT(MISALIGNED, c.args.d_x = shifted(c.d_x.data()))
  REJECT(SHORT_EXTENT, --c.args.codes_extent)
  REJECT(ALIASED_OUTPUT, c.args.d_x = c.x.data())
  REJECT(ALIASED_OUTPUT, c.args.d_a = c.d_b.data())
  REJECT(NO_OUTPUT, c.args.d_a = c.args.d_b = c.args.d_x = nullptr)
  REJECT(BACKEND_UNAVAILABLE, c.args.backend = IXAPTA_LBD_BACKEND_CUDA)
  REJECT(NON_FINITE_INPUT, c.x.back() = __builtin_nanf(""))
  REJECT(NON_FINITE_INPUT, c.args.scale = __builtin_inff())
  REJECT(BAD_BLOCK_SCALE, c.scales.back() = -1.0f)
  REJECT(NAN_BASE_CODE, c.codes.back() = 0xFF)
  expect(seen.size() == IXAPTA_LBD_BACKEND_UNAVAILABLE, "rejection coverage");
  Case c;
  expect(ixapta_lbd_backward(nullptr, &c.result) == IXAPTA_LBD_NULL_POINTER, "null args");
  expect(ixapta_lbd_backward(shifted(&c.args), &c.result) == IXAPTA_LBD_MISALIGNED, "misaligned struct");
  std::printf("%zu rejection statuses, %d failures\n", seen.size(), failures);
  return failures != 0;
}

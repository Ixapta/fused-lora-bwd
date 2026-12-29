// Math shared by the CUDA kernels and the host reference.
//
// Every result is base + s * low, where both terms are products sum_k left(k, row) right(k, col).
// The threads of an output tile stage decoded operands, then each adds up VEC_WIDTH columns. The
// summation order depends on TILE_K alone. CUDA may contract to FMA; the host does not.
#pragma once

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define IXAPTA_FN __device__ __forceinline__
#define IXAPTA_TABLE static __constant__ const
#define IXAPTA_PRAGMA(text) _Pragma(text)
#else
#define IXAPTA_FN inline
#define IXAPTA_TABLE static constexpr
#define IXAPTA_PRAGMA(text)
#endif
#define EACH_LANE IXAPTA_PRAGMA("unroll") for (u32 i = 0; i < kVecWidth; ++i)

namespace ixapta_lbd {
using u32 = uint32_t;

// The build must define all five.
#define IXAPTA_RANGE(macro, low, high) \
  static_assert((macro) >= low && (macro) <= high, #macro " range")
IXAPTA_RANGE(IXAPTA_LBD_TILE_M, 8, 128);  // output columns per tile
IXAPTA_RANGE(IXAPTA_LBD_TILE_N, 1, 64);  // output rows per tile
IXAPTA_RANGE(IXAPTA_LBD_TILE_K, 4, 128);  // terms per partial sum
IXAPTA_RANGE(IXAPTA_LBD_STAGES, 1, 4);  // partial sums staged between two barriers
IXAPTA_RANGE(IXAPTA_LBD_VEC_WIDTH, 1, 8);  // output columns per thread

constexpr u32 kTileM = IXAPTA_LBD_TILE_M, kTileN = IXAPTA_LBD_TILE_N, kTileK = IXAPTA_LBD_TILE_K;
constexpr u32 kVecWidth = IXAPTA_LBD_VEC_WIDTH, kTerms = IXAPTA_LBD_STAGES * kTileK;
constexpr u32 kThreadsPerRow = kTileM / kVecWidth, kThreads = kTileN * kThreadsPerRow;
static_assert(kTileM % kVecWidth == 0, "VEC_WIDTH must divide TILE_M");
static_assert(kThreads <= 1024, "at most 1024 threads per block");

template <class To, class From>
IXAPTA_FN To bit_copy(From from) {
  To to;
  memcpy(&to, &from, sizeof(to));
  return to;
}

// Cells of X, H and dY.
struct Fp32 {
  using Cell = float;
  static IXAPTA_FN float load(Cell cell) { return cell; }
  static IXAPTA_FN Cell store(float value) { return value; }
};

struct Bf16 {
  using Cell = uint16_t;
  static IXAPTA_FN float load(Cell cell) { return bit_copy<float>(u32(cell) << 16); }
  // Nearest, ties to even; finite inputs only.
  static IXAPTA_FN Cell store(float value) {
    const u32 bits = bit_copy<u32>(value);
    return Cell((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
  }
};

// Base formats: a weight before its block scale. The ABI rejects FP8 NaN codes.
struct Fp8E4M3 {
  static IXAPTA_FN float unit(const uint8_t* codes, u32 index) {
    const u32 code = codes[index], magnitude = code & 0x7Fu;
    const float value = magnitude < 8u ? float(magnitude) * 0.001953125f  // subnormal: 2^-9 units
                                       : bit_copy<float>((magnitude << 20) + (120u << 23));
    return code & 0x80u ? -value : value;
  }
};

IXAPTA_TABLE float kNf4Codebook[16] = {
    -1.0f, -0.6961928f, -0.52507305f, -0.3949175f, -0.28444138f, -0.18477343f, -0.091050036f, 0.0f,
    0.0795803f, 0.1609302f, 0.2461123f, 0.33791524f, 0.44070983f, 0.562617f, 0.72295684f, 1.0f};

struct Nf4 {
  static IXAPTA_FN float unit(const uint8_t* codes, u32 index) {
    const u32 pair = codes[index >> 1];
    return kNf4Codebook[index & 1u ? pair & 15u : pair >> 4];
  }
};

// Views of a matrix or its transpose, by the strides of i and j.
template <class Mode>
struct Cells {
  const typename Mode::Cell* data;
  u32 di, dj;
  IXAPTA_FN float at(u32 i, u32 j) const {
    return Mode::load(data[uint64_t(i) * di + uint64_t(j) * dj]);
  }
};

// Decodes W on the fly. The ABI keeps d_out * d_in below 2^32.
template <class Format>
struct Base {
  const uint8_t* codes;
  const float* scales;
  u32 block, di, dj;
  IXAPTA_FN float at(u32 i, u32 j) const {
    const u32 index = i * di + j * dj;
    return scales[index / block] * Format::unit(codes, index);
  }
};

template <class Left, class Right>
struct Product {
  Left left;
  Right right;
  u32 rows, inner, cols;
  IXAPTA_FN Product zero() const { return {left, right, rows, 0, cols}; }
};

// Arguments of every kernel, each of which reads only its own operands.
template <class Mode>
struct Job {
  using C = Cells<Mode>;
  using F = Cells<Fp32>;

  const typename Mode::Cell *x, *h, *dy;
  const float *a, *b, *p;  // p is P = dY B
  const uint8_t* codes;
  const float* scales;
  u32 tokens, d_in, d_out, rank, block;
  float s;

  IXAPTA_FN auto x_a() const { return Product{C{x, 1, d_in}, F{a, rank, 1}, tokens, d_in, rank}; }
  IXAPTA_FN auto dy_b() const { return Product{C{dy, 1, d_out}, F{b, rank, 1}, tokens, d_out, rank}; }
  IXAPTA_FN auto dyt_h() const { return Product{C{dy, d_out, 1}, C{h, rank, 1}, d_out, tokens, rank}; }
  IXAPTA_FN auto xt_p() const { return Product{C{x, d_in, 1}, F{p, rank, 1}, d_in, tokens, rank}; }
  IXAPTA_FN auto p_at() const { return Product{F{p, 1, rank}, F{a, 1, rank}, tokens, rank, d_in}; }
  IXAPTA_FN auto h_bt() const { return Product{C{h, 1, rank}, F{b, 1, rank}, tokens, rank, d_out}; }
  template <class Format>
  IXAPTA_FN Base<Format> w(u32 di, u32 dj) const { return {codes, scales, block, di, dj}; }
  template <class Format>
  IXAPTA_FN auto dy_w() const {
    return Product{C{dy, 1, d_out}, w<Format>(d_in, 1), tokens, d_out, d_in};
  }
  template <class Format>
  IXAPTA_FN auto x_wt() const {
    return Product{C{x, 1, d_in}, w<Format>(1, d_in), tokens, d_in, d_out};
  }
};

struct TileBuffer {
  float left[kTerms][kTileN], right[kTerms][kTileM];
};
static_assert(sizeof(TileBuffer) <= 48u * 1024u, "exceeds CUDA shared memory");

struct Origin { u32 row, col; };
struct Lanes { float v[kVecWidth]; };

// Phase 1: one thread's share of one operand. W is decoded only here, never as a dense copy.
template <u32 Side, class View>
IXAPTA_FN void stage(float (&out)[kTerms][Side], const View& view, u32 first, u32 end, u32 k0,
                  u32 inner, u32 thread) {
  IXAPTA_PRAGMA("unroll 1")  // unrolled, the NF4 Y kernels spill on sm_100a
  for (u32 slot = thread; slot < kTerms * Side; slot += kThreads) {
    const u32 k = k0 + slot / Side, at = first + slot % Side;
    out[slot / Side][slot % Side] = k < inner && at < end ? view.at(k, at) : 0.0f;
  }
}

template <class P>
IXAPTA_FN void load_stages(TileBuffer& buffer, const P& product, Origin at, u32 k0, u32 thread) {
  stage(buffer.left, product.left, at.row, product.rows, k0, product.inner, thread);
  stage(buffer.right, product.right, at.col, product.cols, k0, product.inner, thread);
}

// Phase 2: one thread adds staged terms to its lanes, one partial sum per TILE_K terms.
IXAPTA_FN void add_stages(const TileBuffer& buffer, u32 remaining, u32 thread, Lanes& total) {
  const u32 row = thread / kThreadsPerRow, col = thread % kThreadsPerRow * kVecWidth;
  for (u32 first = 0; first < kTerms && first < remaining; first += kTileK) {
    Lanes partial;
    EACH_LANE partial.v[i] = 0.0f;
    for (u32 k = first; k < first + kTileK && k < remaining; ++k)
      EACH_LANE partial.v[i] += buffer.left[k][row] * buffer.right[k][col + i];
    EACH_LANE total.v[i] += partial.v[i];
  }
}

template <class Out>
IXAPTA_FN void store_lanes(typename Out::Cell* out, u32 rows, u32 cols, Origin at, u32 thread,
                        const Lanes& base, float s, const Lanes& low) {
  const u32 row = at.row + thread / kThreadsPerRow;
  const u32 col = at.col + thread % kThreadsPerRow * kVecWidth;
  EACH_LANE
    if (row < rows && col + i < cols)
      out[uint64_t(row) * cols + col + i] = Out::store(base.v[i] + s * low.v[i]);
}

}  // namespace ixapta_lbd

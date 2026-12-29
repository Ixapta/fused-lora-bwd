/* Versioned C ABI of the quantized-base LoRA backward engine, in C11 and C++20.
 *
 * All arrays are dense and row-major:
 *   X [tokens, d_in]   W [d_out, d_in]   A [d_in, rank]   B [d_out, rank]   dY [tokens, d_out]
 *   H = X A            Y = X W^T + s H B^T
 *   dB = s dY^T H      dX = dY W + s (dY B) A^T            dA = s X^T (dY B)
 *
 * X, H and dY are "cells": float, or uint16_t bits for BF16 accumulation. The caller fills in
 * struct_size and abi_version and zeroes reserved. A failed call writes nothing.
 */
#ifndef FUSED_LORA_BWD_H
#define FUSED_LORA_BWD_H

#include <stdint.h>

#ifdef __cplusplus
#define IXAPTA_LBD_NOEXCEPT noexcept
extern "C" {
#else
#define IXAPTA_LBD_NOEXCEPT
#endif

#define IXAPTA_LBD_ABI_VERSION 1u

typedef enum ixapta_lbd_status { /* append only */
  IXAPTA_LBD_OK,
  IXAPTA_LBD_NULL_POINTER,
  IXAPTA_LBD_MISALIGNED,
  IXAPTA_LBD_SIZE_OVERFLOW, /* a dimension above INT32_MAX, or 2^32 weights */
  IXAPTA_LBD_SHORT_EXTENT,
  IXAPTA_LBD_BAD_RANK, /* 0, or above min(d_in, d_out) */
  IXAPTA_LBD_BAD_ENUM,
  IXAPTA_LBD_BAD_STRUCT_SIZE,
  IXAPTA_LBD_BAD_ABI_VERSION,
  IXAPTA_LBD_RESERVED_NONZERO,
  IXAPTA_LBD_ALIASED_OUTPUT, /* overlaps an input or another output */
  IXAPTA_LBD_NON_FINITE_INPUT,
  IXAPTA_LBD_NAN_BASE_CODE,
  IXAPTA_LBD_BAD_BLOCK_SCALE, /* negative or non-finite */
  IXAPTA_LBD_BAD_DIMENSION,   /* zero tokens, d_in, d_out or block_size */
  IXAPTA_LBD_NO_OUTPUT,
  IXAPTA_LBD_BACKEND_UNAVAILABLE,
  IXAPTA_LBD_OUT_OF_MEMORY
} ixapta_lbd_status;

enum { IXAPTA_LBD_BASE_FP8_E4M3 = 1, IXAPTA_LBD_BASE_NF4 = 2 };
enum { IXAPTA_LBD_ACC_FP32 = 1, IXAPTA_LBD_ACC_BF16 = 2 };
enum { IXAPTA_LBD_BACKEND_HOST = 1, IXAPTA_LBD_BACKEND_CUDA = 2 };

typedef struct ixapta_lbd_layout {
  uint32_t struct_size, abi_version, args_size, result_size;
  uint32_t tile_m, tile_n, tile_k, stages, vec_width;
  uint32_t reserved[2];
} ixapta_lbd_layout;

/* A pointer and the number of elements it may address. */
#define IXAPTA_SPAN(type, name) type* name; uint64_t name##_extent

/* Both calls read the base, a and b. Forward reads x and writes h and y. Backward reads dy and
 * writes the gradients that are not null, reading x only for d_a and h only for d_b. */
typedef struct ixapta_lbd_args {
  uint32_t struct_size, abi_version, base_format, accumulation, backend;
  float scale; /* s = alpha / rank */
  uint64_t tokens, d_in, d_out, rank;
  uint64_t block_size;            /* row-major weights per block scale */
  IXAPTA_SPAN(const uint8_t, codes); /* FP8: one per weight. NF4: two, high nibble first */
  IXAPTA_SPAN(const float, block_scales);
  IXAPTA_SPAN(const float, a);
  IXAPTA_SPAN(const float, b);
  IXAPTA_SPAN(const void, x);
  IXAPTA_SPAN(const void, dy);
  IXAPTA_SPAN(void, h);
  IXAPTA_SPAN(float, y);
  IXAPTA_SPAN(float, d_a);
  IXAPTA_SPAN(float, d_b);
  IXAPTA_SPAN(float, d_x);
  uint32_t reserved[2];
} ixapta_lbd_args;

typedef struct ixapta_lbd_result {
  uint32_t struct_size, abi_version, backend_used, reserved[2];
} ixapta_lbd_result;

uint32_t ixapta_lbd_abi_version(void) IXAPTA_LBD_NOEXCEPT;
ixapta_lbd_status ixapta_lbd_query_layout(ixapta_lbd_layout*) IXAPTA_LBD_NOEXCEPT;
ixapta_lbd_status ixapta_lbd_forward(const ixapta_lbd_args*, ixapta_lbd_result*) IXAPTA_LBD_NOEXCEPT;
ixapta_lbd_status ixapta_lbd_backward(const ixapta_lbd_args*, ixapta_lbd_result*) IXAPTA_LBD_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif

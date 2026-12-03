#include "matmult.h"

#include <stdlib.h>

// Row-major storage: A is MxK, B is KxN, C is MxN.
// C(i,j) += A(i,p) * B(p,j)
//
// GotoBLAS-style GEMM applied to the transposed problem C^T = B^T * A^T,
// so the outer loop blocks over rows and packed A slivers stay in L1.
//
// Multithreaded with OpenMP (compile with -fopenmp). The number of threads is
// OpenMP's default, one per core, and can be changed with OMP_NUM_THREADS.

// Micro-kernel tile: MR rows x NR columns of C
#define MR 6
#define NR 16

// Cache block sizes are upper bounds: block_size() picks the actual lengths.
// They can be overridden at compile time, e.g. -DKC=512
#ifndef KC
#define KC 512 // terms per kernel call: A + B slivers (12 + 32 KB) fit in L1
#endif
#ifndef RC
// Rows per block (multiple of MR). Packed A is only streamed, one sliver per
// kernel task, so it does not have to fit in L2: this just bounds its size.
// It is large on purpose, because every extra row block repacks all of B.
#define RC 12288
#endif
#ifndef CC
#define CC 2048 // columns per block (multiple of NR): packed B sits in L2
#endif

// Alignment of the pack buffers in bytes: one cache line on Apple Silicon.
#define CACHE_LINE 128

// Purpose: minimum of two 64-bit integers.
// Input:   a, b - the values to compare.
// Output:  the smaller of a and b.
static inline int64_t min64(const int64_t a, const int64_t b) {
  return a < b ? a : b;
}

// Purpose: choose the length of the blocks a dimension is split into. Uses the
//          fewest blocks that respect max_block and makes them about equally
//          long, so there is never a tiny tail block: n = 2050 with
//          max_block = 512 gives 5 blocks of 410, not 4 x 512 + 2.
// Input:   n         - length of the dimension (>= 1).
//          max_block - longest block allowed (the cache block size).
//          unit      - kernel tile size along this dimension (MR, NR, or 1).
// Output:  the block length, at most max_block. It is rounded up to a multiple
//          of unit when the cap allows it, so that only the last block can end
//          in an edge tile. It can therefore exceed n; callers clamp it.
static int64_t block_size(const int64_t n, const int64_t max_block,
                          const int64_t unit) {
  const int64_t count = (n + max_block - 1) / max_block;
  const int64_t even = (n + count - 1) / count;
  const int64_t whole = (even + unit - 1) / unit * unit;
  return whole <= max_block ? whole : even;
}

// Purpose: the micro-kernel. Computes C(0:6, 0:16) += a * b for one full tile.
//          Written in portable C: the tile is accumulated in the local array
//          acc, whose bounds are compile-time constants, so the compiler can
//          unroll every loop and keep all 96 entries in registers. C is read
//          once and written once.
// Input:   kc - number of terms to accumulate.
//          a  - packed A sliver: kc groups of MR floats, one group per term.
//          b  - packed B sliver: kc groups of NR floats, one group per term.
//          c  - top-left element of the tile in C. MR rows of NR floats are
//               read and written.
//          rs - row stride of c: floats between the starts of two rows.
// Output:  the 6x16 tile at c is updated in place.
static inline void kernel_6x16(const int64_t kc, const float *restrict a,
                              const float *restrict b, float *restrict c,
                              const int64_t rs) {
  float acc[MR][NR];
  for (int i = 0; i < MR; i++) {
    for (int j = 0; j < NR; j++) {
      acc[i][j] = c[i * rs + j];
    }
  }

  // Keeps clang from vectorizing over p, which would hold several partial sums
  // for each of the 96 entries and overflow the registers. The i/j loops then
  // become 24 four-wide FMAs. With this float kernel the current clang gives
  // the same speed without it, so it is only a safeguard.
#pragma clang loop vectorize(disable)
  for (int64_t p = 0; p < kc; p++) {
    // Rank-1 update: row i of the tile gains a(i) times the B row.
    for (int i = 0; i < MR; i++) {
      const float ai = a[i];
      for (int j = 0; j < NR; j++) {
        acc[i][j] += ai * b[j];
      }
    }
     
    a += MR;
    b += NR;
  }

  for (int i = 0; i < MR; i++) {
    for (int j = 0; j < NR; j++) {
      c[i * rs + j] = acc[i][j];
    }
  }
}

// Purpose: micro-kernel for a partial tile at the bottom or right edge of a
//          block, where a full 6x16 tile would write outside the valid part of
//          C. Runs the full kernel into a zeroed buffer, then adds only the
//          valid entries to C. The slivers are zero-padded by the packing
//          routines, so the unused entries of the buffer are harmless.
// Input:   mr, nr - valid rows (1..MR) and valid columns (1..NR) of the tile.
//          kc, a, b - as in kernel_6x16.
//          c  - top-left element of the tile in C. Only mr rows of nr floats
//               are read and written.
//          rs - row stride of c.
// Output:  the mr x nr tile at c is updated in place.
static void kernel_edge(const int64_t mr, const int64_t nr, const int64_t kc,
                        const float *restrict a, const float *restrict b,
                        float *restrict c, const int64_t rs) {
  float tmp[MR * NR] = {0};
  kernel_6x16(kc, a, b, tmp, NR);

  for (int64_t i = 0; i < mr; i++) {
    for (int64_t j = 0; j < nr; j++) {
      c[i * rs + j] += tmp[i * NR + j];
    }
  }
}

// Purpose: copy a rows x kc piece of A into the layout the kernel reads:
//          slivers of MR rows, each stored term by term (the MR entries of
//          column p, then those of column p + 1, ...), so the kernel walks it
//          with stride 1. A last sliver with fewer than MR rows is padded
//          with zeros.
// Input:   rows - rows to pack.
//          kc   - columns (terms) to pack.
//          src  - top-left element of the piece in A, row-major.
//          lda  - row stride of A in floats (its number of columns).
//          dst  - destination, with room for ceil(rows / MR) * MR * kc floats.
// Output:  dst is filled. Nothing is returned.
static void pack_A(const int64_t rows, const int64_t kc,
                   const float *restrict src, const int64_t lda,
                   float *restrict dst) {
  for (int64_t i = 0; i < rows; i += MR) {
    const int64_t mr = min64(MR, rows - i);
    for (int64_t p = 0; p < kc; p++) {
      for (int64_t t = 0; t < mr; t++) {
        dst[t] = src[(i + t) * lda + p];
      }
      for (int64_t t = mr; t < MR; t++) {
        dst[t] = 0.0f;
      }
      dst += MR;
    }
  }
}

// Purpose: copy a kc x cols piece of B into slivers of NR columns, each
//          stored term by term (the NR entries of row p, then those of row
//          p + 1, ...). A last sliver with fewer than NR columns is padded
//          with zeros.
// Input:   kc   - rows (terms) to pack.
//          cols - columns to pack.
//          src  - top-left element of the piece in B, row-major.
//          ldb  - row stride of B in floats (its number of columns).
//          dst  - destination, with room for kc * ceil(cols / NR) * NR floats.
// Output:  dst is filled. Nothing is returned.
static void pack_B(const int64_t kc, const int64_t cols,
                   const float *restrict src, const int64_t ldb,
                   float *restrict dst) {
  for (int64_t j = 0; j < cols; j += NR) {
    const int64_t nr = min64(NR, cols - j);
    for (int64_t p = 0; p < kc; p++) {
      for (int64_t t = 0; t < nr; t++) {
        dst[t] = src[p * ldb + j + t];
      }
      for (int64_t t = nr; t < NR; t++) {
        dst[t] = 0.0f;
      }
      dst += NR;
    }
  }
}

// Purpose: allocate a pack buffer aligned to a cache line.
// Input:   count - number of floats the buffer must hold.
// Output:  pointer to the buffer, to be released with free(). It is never
//          NULL: the program aborts if the allocation fails.
static float *alloc_pack(const int64_t count) {
  void *p = NULL;
  if (posix_memalign(&p, CACHE_LINE, count * sizeof(float)) != 0) {
    abort();
  }
  return p;
}

// Purpose: update one strip of C: up to MR rows, across every column of the
//          current block. The A sliver stays in L1 while the B slivers stream
//          past, one kernel call per tile.
// Input:   mr     - valid rows in the strip (1..MR).
//          cols   - columns in the block.
//          kc     - number of terms.
//          a      - the packed A sliver for these rows.
//          B_pack - the packed B block: one sliver of NR columns after another.
//          c      - top-left element of the strip in C.
//          ldc    - row stride of C in floats.
// Output:  adds kc terms of A * B to the strip of C.
static void update_strip(const int64_t mr, const int64_t cols, const int64_t kc,
                         const float *restrict a,
                         const float *restrict B_pack, float *restrict c,
                         const int64_t ldc) {
  for (int64_t j = 0; j < cols; j += NR) {
    const int64_t nr = min64(NR, cols - j);
    const float *const b = &B_pack[j * kc];

    if (mr == MR && nr == NR) {
      kernel_6x16(kc, a, b, &c[j], ldc);
    } else {
      kernel_edge(mr, nr, kc, a, b, &c[j], ldc);
    }
  }
}

// Purpose: C += A * B, the entry point declared in matmult.h. Splits the
//          problem into cache-sized blocks. For each block it packs A and B,
//          then runs the micro-kernel over every tile, using all cores.
//          Each parallel loop gives its iterations out one at a time
//          (schedule(dynamic)), so fast performance cores take more of them
//          than efficiency cores. Iterations write disjoint memory: their own
//          sliver of a pack buffer, or their own rows of C.
// Input:   M, N, K - the dimensions. Nothing is done unless all are positive.
//          A - M x K matrix, row-major, read only.
//          B - K x N matrix, row-major, read only.
//          C - M x N matrix, row-major. It must not overlap A or B.
// Output:  C is updated in place: C(i,j) += sum over p of A(i,p) * B(p,j).
void matmult(const int64_t M, const int64_t N, const int64_t K,
             const float *const restrict A, const float *const restrict B,
             float *const restrict C) {
  if (M <= 0 || N <= 0 || K <= 0) {
    return;
  }

  const int64_t rc = block_size(M, RC, MR);
  const int64_t kc = block_size(K, KC, 1);
  const int64_t cc = block_size(N, CC, NR);

  // Packing pads the last sliver, so round the buffers up to whole slivers.
  float *const A_pack = alloc_pack((rc + MR - 1) / MR * MR * kc);
  float *const B_pack = alloc_pack((cc + NR - 1) / NR * NR * kc);

  for (int64_t i0 = 0; i0 < M; i0 += rc) {
    const int64_t rows = min64(rc, M - i0);

    for (int64_t p0 = 0; p0 < K; p0 += kc) {
      const int64_t terms = min64(kc, K - p0);

      // Pack the rows x terms block of A, one MR-row sliver per iteration.
#pragma omp parallel for schedule(dynamic)
      for (int64_t i = 0; i < rows; i += MR) {
        pack_A(min64(MR, rows - i), terms, &A[(i0 + i) * K + p0], K,
               &A_pack[i * terms]);
      }

      for (int64_t j0 = 0; j0 < N; j0 += cc) {
        const int64_t cols = min64(cc, N - j0);

        // Pack the terms x cols block of B, one NR-column sliver per
        // iteration.
#pragma omp parallel for schedule(dynamic)
        for (int64_t j = 0; j < cols; j += NR) {
          pack_B(terms, min64(NR, cols - j), &B[p0 * N + j0 + j], N,
                 &B_pack[j * terms]);
        }

        // Update the rows x cols block of C, one MR-row strip per iteration.
#pragma omp parallel for schedule(dynamic)
        for (int64_t i = 0; i < rows; i += MR) {
          update_strip(min64(MR, rows - i), cols, terms, &A_pack[i * terms],
                       B_pack, &C[(i0 + i) * N + j0], N);
        }
      }
    }
  }

  free(A_pack);
  free(B_pack);
}

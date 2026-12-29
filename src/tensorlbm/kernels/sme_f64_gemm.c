/*
 * SME FP64 GEMM micro-kernel: row-major C[M,N] = A[M,K] @ X[K,N].
 *
 * The implementation deliberately uses inline assembly only.  Some supported
 * toolchains expose SVE but do not provide ACLE intrinsics for SME, while their
 * assemblers know the streaming-mode matrix instructions.  A packed A panel
 * makes the eight values needed by each FP64 outer product contiguous.  Each
 * OpenMP task owns a row-tile x column-band rectangle and remains in SME
 * streaming mode for the whole rectangle.
 *
 * The fast path requires a 512-bit SVE vector length, hence an 8 x 8 FP64 ZA
 * tile.  The loader checks the vector length at runtime and falls back when the
 * feature or shape contract is not met.  Column tails use a portable scalar
 * accumulation; row tails are zero-padded in the packed panel and copied back.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
static int omp_get_num_threads(void) { return 1; }
#endif

#if defined(__aarch64__)
#define SME_F64_AARCH64 1
#else
#define SME_F64_AARCH64 0
#endif

#define SME_F64_TILE 8

#if SME_F64_AARCH64

/* Process all complete 8-column tiles in [n0,n1) for one eight-row tile. */
static void sme_f64_band_f64(
    const double *packed_a,
    const double *X,
    double *C,
    long K,
    long packed_stride,
    long x_stride,
    long c_stride,
    long n0,
    long n1
) {
    const double *a = packed_a;
    const double *x = X + n0;
    double *c = C + n0;
    const long rs = packed_stride * (long)sizeof(double);
    const long xs = x_stride * (long)sizeof(double);
    const long ns = c_stride * (long)sizeof(double);
    const long tiles = (n1 - n0) / SME_F64_TILE;
    const double *a2;
    const double *x2;
    double *c2;
    long cnt;
    long tcnt;

    if (tiles <= 0) return;

    __asm__ volatile(
        ".arch_extension sme\n"
        "smstart\n"
        "ptrue p0.d\n"
        "mov %[tcnt], %[tiles]\n"
        "1:\n"
        "mov %[a2], %[a]\n"
        "mov %[x2], %[x]\n"
        "mov %[c2], %[c]\n"
        "zero {za0.d}\n"
        "mov %[cnt], %[k]\n"
        "2:\n"
        "ld1d z0.d, p0/z, [%[a2]]\n"
        "ld1d z1.d, p0/z, [%[x2]]\n"
        "fmopa za0.d, p0/m, p0/m, z0.d, z1.d\n"
        "add %[a2], %[a2], %[rs]\n"
        "add %[x2], %[x2], %[xs]\n"
        "subs %[cnt], %[cnt], #1\n"
        "b.ne 2b\n"
        "mov w12, #0\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #1\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #2\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #3\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #4\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #5\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #6\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[c2], %[c2], %[ns]\n"
        "mov w12, #7\n"
        "mov z0.d, p0/m, za0h.d[w12, 0]\n"
        "st1d {z0.d}, p0, [%[c2]]\n"
        "add %[x], %[x], #64\n"
        "add %[c], %[c], #64\n"
        "subs %[tcnt], %[tcnt], #1\n"
        "b.ne 1b\n"
        "smstop\n"
        : [a2] "=&r"(a2),
          [x2] "=&r"(x2),
          [c2] "=&r"(c2),
          [cnt] "=&r"(cnt),
          [tcnt] "=&r"(tcnt)
        : [a] "r"(a),
          [x] "r"(x),
          [c] "r"(c),
          [k] "r"(K),
          [xs] "r"(xs),
          [ns] "r"(ns),
          [rs] "r"(rs),
          [tiles] "r"(tiles)
        : "z0", "z1", "p0", "w12", "cc", "memory"
    );
}

int sme_f64_vector_lanes(void) {
    unsigned long lanes = 0;
    __asm__ volatile("cntd %0" : "=r"(lanes));
    return (int)lanes;
}

#else

int sme_f64_vector_lanes(void) { return 0; }

#endif

int sme_f64_gemm_info(void) { return SME_F64_AARCH64 ? 1 : 0; }

int sme_f64_gemm(
    const double *A,
    const double *X,
    double *C,
    int M,
    int K,
    long N,
    int threads
) {
    if (A == NULL || X == NULL || C == NULL || M < 1 || K < 1 || N < 1) return 1;
#if !SME_F64_AARCH64
    (void)threads;
    return 2;
#else
    if (sme_f64_vector_lanes() != SME_F64_TILE) return 3;

    const long Mpad = ((long)M + SME_F64_TILE - 1) & ~(long)(SME_F64_TILE - 1);
    const long row_blocks = Mpad / SME_F64_TILE;
    const long n_tiles = N / SME_F64_TILE;
    const long n_full = n_tiles * SME_F64_TILE;

    double *packed = NULL;
    if (posix_memalign((void **)&packed, 64, (size_t)K * (size_t)Mpad * sizeof(double)) != 0) {
        return 4;
    }
    for (long k = 0; k < K; ++k) {
        double *dst = packed + k * Mpad;
        for (long m = 0; m < Mpad; ++m) {
            dst[m] = m < M ? A[m * K + k] : 0.0;
        }
    }

    int nt = threads > 0 ? threads : omp_get_max_threads();
    if (nt < 1) nt = 1;
    if (n_tiles > 0) {
        long n_chunks = (nt + row_blocks - 1) / row_blocks;
        if (n_chunks < 1) n_chunks = 1;
        if (n_chunks > n_tiles) n_chunks = n_tiles;

        #pragma omp parallel for schedule(static) collapse(2) num_threads(nt)
        for (long rb = 0; rb < row_blocks; ++rb) {
            for (long nc = 0; nc < n_chunks; ++nc) {
                const long tile0 = n_tiles * nc / n_chunks;
                const long tile1 = n_tiles * (nc + 1) / n_chunks;
                const long n0 = tile0 * SME_F64_TILE;
                const long n1 = tile1 * SME_F64_TILE;
                const long rows = (M - rb * SME_F64_TILE < SME_F64_TILE)
                    ? (M - rb * SME_F64_TILE)
                    : SME_F64_TILE;
                const double *ap = packed + rb * SME_F64_TILE;
                if (rows == SME_F64_TILE) {
                    sme_f64_band_f64(
                        ap, X, C + rb * SME_F64_TILE * N, K, Mpad, N, N, n0, n1
                    );
                } else {
                    const long width = n1 - n0;
                    double *scratch = NULL;
                    if (posix_memalign(
                            (void **)&scratch,
                            64,
                            (size_t)SME_F64_TILE * (size_t)width * sizeof(double)
                        ) != 0) {
                        abort();
                    }
                    sme_f64_band_f64(ap, X + n0, scratch, K, Mpad, N, width, 0, width);
                    for (long r = 0; r < rows; ++r) {
                        memcpy(
                            C + (rb * SME_F64_TILE + r) * N + n0,
                            scratch + r * width,
                            (size_t)width * sizeof(double)
                        );
                    }
                    free(scratch);
                }
            }
        }
    }

    if (n_full < N) {
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int m = 0; m < M; ++m) {
            for (long n = n_full; n < N; ++n) {
                double sum = 0.0;
                const double *a = A + (long)m * K;
                for (int k = 0; k < K; ++k) sum += a[k] * X[(long)k * N + n];
                C[(long)m * N + n] = sum;
            }
        }
    }

    free(packed);
    return 0;
#endif
}

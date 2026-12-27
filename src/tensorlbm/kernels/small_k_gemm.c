/*
 * small_k_gemm.c -- C[R x N] = A[R x K] @ X[K x N] for tiny K and R (<= 32) and huge N.
 *
 * The LBM collision in GEMM form is exactly this shape (row-major, "Q-major"):
 *
 *     [rho, J]  = P(4 x 19) @ f(19 x N)
 *     f_col     = M(19 x 29) @ [f; rho; J; K](29 x N)            (packed)
 *     f_col     = (1 - 1/tau) f + M[:, 19:23](19 x 4) @ [rho, J] + M[:, 23:](19 x 6) @ K
 *
 * and so is the VJP with respect to the state (A^T @ g).  A general BLAS sees a
 * rank-19 / rank-29 update with a gigantic N: it runs at 20-35 GB/s, i.e. a
 * fraction of the streaming bandwidth of one NUMA domain, because the inner
 * kernel is built for the wrong shape.  Here the whole operation is one pass
 * over the N axis: every thread owns a contiguous column range, reads the K
 * rows of X once and writes the R rows of C once.
 *
 * Two code paths, selected at compile time:
 *
 *   - SKGEMM_SVE (defined when the compiler targets SVE): scalable-vector
 *     intrinsics, two vectors of N per step, one register accumulator per row
 *     of C, non-temporal pair stores so that C is not read-for-ownership.
 *   - the portable path: an L1-blocked axpy form with ``#pragma omp simd``;
 *     it is what every non-SVE target (and the correctness tests on such a
 *     target) runs.
 *
 * Both paths accumulate over k in ascending order starting from zero, so they
 * agree to the last bit when the target contracts a*b+c into an FMA.
 *
 * Build (see small_k_gemm.py): cc -O3 -fopenmp -shared -fPIC [-march=native] small_k_gemm.c
 * Macros: SKGEMM_NT_STORE=0 disables the non-temporal stores (SVE path),
 *         SKGEMM_PREFETCH=<elements> adds a software prefetch of the X rows (SVE path),
 *         SKGEMM_NO_SVE forces the portable path,
 *         SKGEMM_SME selects the streaming-mode outer-product path (needs an assembler that
 *         knows SME; the matrix tile is 8 x 8 fp64 or 16 x 16 fp32 at a 512-bit vector length).
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
static int omp_get_num_threads(void) { return 1; }
#endif

#if defined(__ARM_FEATURE_SVE) && !defined(SKGEMM_NO_SVE)
#include <arm_sve.h>
#define SKGEMM_SVE 1
#endif

#if defined(__GNUC__)
#define SKGEMM_INLINE static inline __attribute__((always_inline))
#define SKGEMM_RESTRICT __restrict__
#else
#define SKGEMM_INLINE static inline
#define SKGEMM_RESTRICT
#endif

#ifndef SKGEMM_NT_STORE
#define SKGEMM_NT_STORE 1
#endif

#define SKGEMM_BLK 128
#define SKGEMM_MAX_R 32
#define SKGEMM_MAX_K 32

/* Column block of the blocked (axpy) form, in elements; must be a multiple of the vector length. */
#ifndef SKGEMM_BLK_F64
#define SKGEMM_BLK_F64 128
#endif
#ifndef SKGEMM_BLK_F32
#define SKGEMM_BLK_F32 256
#endif
/* 0 = one register accumulator per row (dot form), 1 = blocked axpy form,
 * 2 = row-grouped blocked axpy form (long sequential runs per row of X and of C). */
#ifndef SKGEMM_FORM
#define SKGEMM_FORM 0
#endif
#ifndef SKGEMM_RG_F64
#define SKGEMM_RG_F64 4
#endif
#ifndef SKGEMM_RG_F32
#define SKGEMM_RG_F32 4
#endif

/* ------------------------------------------------------------------ portable */

#define SKGEMM_REF_KERNEL(SFX, T)                                                                            \
    SKGEMM_INLINE void skgemm_ref_##SFX(const T *SKGEMM_RESTRICT A, const T *SKGEMM_RESTRICT X,              \
                                        T *SKGEMM_RESTRICT C, const int R, const int K, const long N,        \
                                        const long n0, const long n1) {                                      \
        for (long jb = n0; jb < n1; jb += SKGEMM_BLK) {                                                      \
            const long len = (n1 - jb < SKGEMM_BLK) ? (n1 - jb) : (long)SKGEMM_BLK;                           \
            for (int r = 0; r < R; ++r) {                                                                    \
                T *SKGEMM_RESTRICT c = C + (long)r * N + jb;                                                 \
                for (long i = 0; i < len; ++i) c[i] = (T)0;                                                  \
            }                                                                                                 \
            for (int k = 0; k < K; ++k) {                                                                    \
                const T *SKGEMM_RESTRICT x = X + (long)k * N + jb;                                           \
                for (int r = 0; r < R; ++r) {                                                                \
                    const T a = A[(long)r * K + k];                                                          \
                    T *SKGEMM_RESTRICT c = C + (long)r * N + jb;                                             \
                    _Pragma("omp simd") for (long i = 0; i < len; ++i) c[i] += a * x[i];                      \
                }                                                                                             \
            }                                                                                                 \
        }                                                                                                     \
    }

SKGEMM_REF_KERNEL(f32, float)
SKGEMM_REF_KERNEL(f64, double)

/* ----------------------------------------------------------------------- SVE */

#ifdef SKGEMM_SVE

#define SKGEMM_SVE_KERNEL(SFX, T, VT, CNT, PTRUE, DUP, MLA, LD, STORE, ST1, WHILE)                                 \
    SKGEMM_INLINE void skgemm_sve_##SFX(const T *SKGEMM_RESTRICT A, const T *SKGEMM_RESTRICT X,              \
                                        T *SKGEMM_RESTRICT C, const int R, const int K, const long N,        \
                                        const long n0, const long n1) {                                      \
        const long vl = (long)CNT();                                                                          \
        const svbool_t pg = PTRUE();                                                                         \
        long j = n0;                                                                                          \
        for (; j + 2 * vl <= n1; j += 2 * vl) {                                                               \
            SKGEMM_PF_LOOP                                                                                    \
            for (int r = 0; r < R; ++r) {                                                                    \
                const T *ar = A + (long)r * K;                                                               \
                VT acc0 = DUP((T)0), acc1 = DUP((T)0);                                                       \
                for (int k = 0; k < K; ++k) {                                                                \
                    const VT a = DUP(ar[k]);                                                                 \
                    const T *xk = X + (long)k * N + j;                                                       \
                    acc0 = MLA(pg, acc0, a, LD(pg, xk));                                                     \
                    acc1 = MLA(pg, acc1, a, LD(pg, xk + vl));                                                \
                }                                                                                             \
                STORE(pg, C + (long)r * N + j, acc0, acc1);                                                    \
            }                                                                                                 \
        }                                                                                                     \
        if (j < n1) {                                                                                         \
            const long j1 = (j + vl < n1) ? j + vl : n1;                                                      \
            const svbool_t p0 = WHILE(j, n1);                                                                 \
            const svbool_t p1 = WHILE(j1, n1);                                                                \
            for (int r = 0; r < R; ++r) {                                                                    \
                const T *ar = A + (long)r * K;                                                               \
                VT acc0 = DUP((T)0), acc1 = DUP((T)0);                                                       \
                for (int k = 0; k < K; ++k) {                                                                \
                    const VT a = DUP(ar[k]);                                                                 \
                    const T *xk = X + (long)k * N + j;                                                       \
                    acc0 = MLA(pg, acc0, a, LD(p0, xk));                                                     \
                    acc1 = MLA(pg, acc1, a, LD(p1, xk + vl));                                                \
                }                                                                                             \
                ST1(p0, C + (long)r * N + j, acc0);                                                          \
                if (j1 < n1) ST1(p1, C + (long)r * N + j1, acc1);                                            \
            }                                                                                                 \
        }                                                                                                     \
    }

#ifdef SKGEMM_PREFETCH
#define SKGEMM_PF_LOOP                                                                                        \
    for (int k = 0; k < K; ++k) __builtin_prefetch(X + (long)k * N + j + 2 * vl + (long)SKGEMM_PREFETCH, 0, 3);
#else
#define SKGEMM_PF_LOOP
#endif

#define ST1_F64(p, ptr, v) svst1_f64(p, ptr, v)
#define ST1_F32(p, ptr, v) svst1_f32(p, ptr, v)

#if SKGEMM_NT_STORE && defined(SKGEMM_NT_ASM)
/* Non-temporal pair store in assembly: available with every SVE-capable assembler, including
 * the toolchains whose <arm_sve.h> does not declare svstnp1 and those that do not accept
 * scalable vectors as inline-assembly operands.  The two vectors go through a two-vector stack
 * buffer (L1), so the statement itself only has general-purpose operands.  SKGEMM_NT_ASM is
 * defined by the loader after a compile probe of exactly this sequence. */
#ifndef SKGEMM_NT_VARIANT
#define SKGEMM_NT_VARIANT 1
#endif
#if SKGEMM_NT_VARIANT == 2 || SKGEMM_NT_VARIANT == 4
#define SKGEMM_NT_STNP_F64 "stnp z0.d, z1.d, [%[p], #0, MUL VL]"
#define SKGEMM_NT_STNP_F32 "stnp z0.s, z1.s, [%[p], #0, MUL VL]"
#else
#define SKGEMM_NT_STNP_F64 "stnp z0.d, z1.d, [%[p]]"
#define SKGEMM_NT_STNP_F32 "stnp z0.s, z1.s, [%[p]]"
#endif
#if SKGEMM_NT_VARIANT == 3 || SKGEMM_NT_VARIANT == 4
#define SKGEMM_NT_CLOBBERS "v0", "v1", "memory"
#elif SKGEMM_NT_VARIANT == 5
#define SKGEMM_NT_CLOBBERS "memory"
#else
#define SKGEMM_NT_CLOBBERS "z0", "z1", "memory"
#endif
#define SKGEMM_NT_BUF_F64 double sk_nt_buf[64] __attribute__((aligned(64)))
#define SKGEMM_NT_BUF_F32 float sk_nt_buf[128] __attribute__((aligned(64)))
#define SKGEMM_STORE_F64(pg, ptr, v0, v1)                                                                     \
    do {                                                                                                       \
        SKGEMM_NT_BUF_F64;                                                                                    \
        svst1_f64(pg, sk_nt_buf, v0);                                                                          \
        svst1_f64(pg, sk_nt_buf + vl, v1);                                                                     \
        __asm__ volatile("ldr z0, [%[b]]\n"                                                                       \
                         "ldr z1, [%[b], #1, MUL VL]\n"                                              \
                         SKGEMM_NT_STNP_F64                                                                            \
                         :                                                                                     \
                         : [b] "r"(sk_nt_buf), [p] "r"(ptr)                                                    \
                         : SKGEMM_NT_CLOBBERS);                                                                        \
    } while (0)
#define SKGEMM_STORE_F32(pg, ptr, v0, v1)                                                                     \
    do {                                                                                                       \
        SKGEMM_NT_BUF_F32;                                                                                    \
        svst1_f32(pg, sk_nt_buf, v0);                                                                          \
        svst1_f32(pg, sk_nt_buf + vl, v1);                                                                     \
        __asm__ volatile("ldr z0, [%[b]]\n"                                                                       \
                         "ldr z1, [%[b], #1, MUL VL]\n"                                              \
                         SKGEMM_NT_STNP_F32                                                                            \
                         :                                                                                     \
                         : [b] "r"(sk_nt_buf), [p] "r"(ptr)                                                    \
                         : SKGEMM_NT_CLOBBERS);                                                                        \
    } while (0)
#elif SKGEMM_NT_STORE
#define SKGEMM_STORE_F64(pg, ptr, v0, v1) svstnp1_f64(pg, ptr, v0, v1)
#define SKGEMM_STORE_F32(pg, ptr, v0, v1) svstnp1_f32(pg, ptr, v0, v1)
#else
#define SKGEMM_STORE_F64(pg, ptr, v0, v1)                                                                     \
    svst1_f64(pg, ptr, v0);                                                                                   \
    svst1_f64(pg, (ptr) + vl, v1);
#define SKGEMM_STORE_F32(pg, ptr, v0, v1)                                                                     \
    svst1_f32(pg, ptr, v0);                                                                                   \
    svst1_f32(pg, (ptr) + vl, v1);
#endif

/* The STORE / ST1 macros are pasted inside the kernel body, where ``vl`` and ``pg`` are in scope. */
#define SKGEMM_SVE_F64(SFX)                                                                                   \
    SKGEMM_SVE_KERNEL(SFX, double, svfloat64_t, svcntd, svptrue_b64, svdup_n_f64, svmla_f64_x, svld1_f64,    \
                      SKGEMM_STORE_F64, ST1_F64, svwhilelt_b64)
#define SKGEMM_SVE_F32(SFX)                                                                                   \
    SKGEMM_SVE_KERNEL(SFX, float, svfloat32_t, svcntw, svptrue_b32, svdup_n_f32, svmla_f32_x, svld1_f32,     \
                      SKGEMM_STORE_F32, ST1_F32, svwhilelt_b32)

SKGEMM_SVE_F64(f64)
SKGEMM_SVE_F32(f32)

/* Blocked axpy form: a block of columns (X: K rows, C: R rows, both L1-resident) is
 * accumulated k by k, so each row of X is read from memory as one sequential run of
 * BLK elements instead of one or two vectors at a time. */
#define SKGEMM_SVE_AXPY(SFX, T, VT, CNT, PTRUE, DUP, MLA, LD, ST1, WHILE, BLK)                               \
    SKGEMM_INLINE void skgemm_sve_axpy_##SFX(const T *SKGEMM_RESTRICT A, const T *SKGEMM_RESTRICT X,          \
                                             T *SKGEMM_RESTRICT C, const int R, const int K,                  \
                                             const long N, const long n0, const long n1) {                    \
        const long vl = (long)CNT();                                                                          \
        const svbool_t pg = PTRUE();                                                                          \
        for (long jb = n0; jb < n1; jb += (BLK)) {                                                            \
            const long len = (n1 - jb < (BLK)) ? (n1 - jb) : (long)(BLK);                                     \
            const long itail = len - len % vl; /* start of the predicated tail vector */                      \
            const int has_tail = itail < len;                                                                 \
            const svbool_t plast = WHILE(itail, len);                                                         \
            for (int r = 0; r < R; ++r) {                                                                     \
                T *c = C + (long)r * N + jb;                                                                  \
                for (long i = 0; i + vl <= len; i += vl) ST1(pg, c + i, DUP((T)0));                           \
                if (has_tail) ST1(plast, c + itail, DUP((T)0));                                               \
            }                                                                                                  \
            for (int k = 0; k < K; ++k) {                                                                     \
                const T *x = X + (long)k * N + jb;                                                            \
                for (int r = 0; r < R; ++r) {                                                                 \
                    const VT a = DUP(A[(long)r * K + k]);                                                     \
                    T *c = C + (long)r * N + jb;                                                              \
                    for (long i = 0; i + vl <= len; i += vl)                                                  \
                        ST1(pg, c + i, MLA(pg, LD(pg, c + i), a, LD(pg, x + i)));                              \
                    if (has_tail)                                                                             \
                        ST1(plast, c + itail,                                                                 \
                            MLA(plast, LD(plast, c + itail), a, LD(plast, x + itail)));                        \
                }                                                                                              \
            }                                                                                                  \
        }                                                                                                      \
    }

SKGEMM_SVE_AXPY(f64, double, svfloat64_t, svcntd, svptrue_b64, svdup_n_f64, svmla_f64_x, svld1_f64, ST1_F64,
                svwhilelt_b64, SKGEMM_BLK_F64)
SKGEMM_SVE_AXPY(f32, float, svfloat32_t, svcntw, svptrue_b32, svdup_n_f32, svmla_f32_x, svld1_f32, ST1_F32,
                svwhilelt_b32, SKGEMM_BLK_F32)

/* Row-grouped blocked axpy: a block of BLK columns is held as K rows of X (L2) while RG rows of
 * C (RG * BLK elements, L1) are accumulated k by k.  Every row of X and of C therefore leaves
 * or reaches memory as one sequential run of BLK elements, which is what the memory system
 * needs for many concurrent streams; the price is K read-modify-write passes over the L1
 * block of C. */
#define SKGEMM_SVE_GAXPY(SFX, T, VT, CNT, PTRUE, DUP, MUL, MLA, LD, ST1, WHILE, BLK, RG)                \
    SKGEMM_INLINE void skgemm_sve_gaxpy_##SFX(const T *SKGEMM_RESTRICT A, const T *SKGEMM_RESTRICT X,    \
                                              T *SKGEMM_RESTRICT C, const int R, const int K,            \
                                              const long N, const long n0, const long n1) {              \
        const long vl = (long)CNT();                                                                      \
        const svbool_t pg = PTRUE();                                                                      \
        for (long jb = n0; jb < n1; jb += (BLK)) {                                                        \
            const long len = (n1 - jb < (BLK)) ? (n1 - jb) : (long)(BLK);                                 \
            for (int r0 = 0; r0 < R; r0 += (RG)) {                                                        \
                const int rend = (R - r0 < (RG)) ? R : r0 + (RG);                                         \
                for (int k = 0; k < K; ++k) {                                                             \
                    const T *x = X + (long)k * N + jb;                                                    \
                    for (int r = r0; r < rend; ++r) {                                                     \
                        const VT a = DUP(A[(long)r * K + k]);                                             \
                        T *c = C + (long)r * N + jb;                                                      \
                        long i = 0;                                                                       \
                        if (k == 0) {                                                                     \
                            for (; i + 4 * vl <= len; i += 4 * vl) {                                      \
                                ST1(pg, c + i, MUL(pg, a, LD(pg, x + i)));                                \
                                ST1(pg, c + i + vl, MUL(pg, a, LD(pg, x + i + vl)));                      \
                                ST1(pg, c + i + 2 * vl, MUL(pg, a, LD(pg, x + i + 2 * vl)));              \
                                ST1(pg, c + i + 3 * vl, MUL(pg, a, LD(pg, x + i + 3 * vl)));              \
                            }                                                                             \
                            for (; i + vl <= len; i += vl) ST1(pg, c + i, MUL(pg, a, LD(pg, x + i)));     \
                            if (i < len) {                                                                \
                                const svbool_t pt = WHILE(i, len);                                        \
                                ST1(pt, c + i, MUL(pt, a, LD(pt, x + i)));                               \
                            }                                                                             \
                        } else {                                                                          \
                            for (; i + 4 * vl <= len; i += 4 * vl) {                                      \
                                ST1(pg, c + i, MLA(pg, LD(pg, c + i), a, LD(pg, x + i)));                 \
                                ST1(pg, c + i + vl, MLA(pg, LD(pg, c + i + vl), a, LD(pg, x + i + vl)));   \
                                ST1(pg, c + i + 2 * vl,                                                   \
                                    MLA(pg, LD(pg, c + i + 2 * vl), a, LD(pg, x + i + 2 * vl)));           \
                                ST1(pg, c + i + 3 * vl,                                                   \
                                    MLA(pg, LD(pg, c + i + 3 * vl), a, LD(pg, x + i + 3 * vl)));           \
                            }                                                                             \
                            for (; i + vl <= len; i += vl)                                                \
                                ST1(pg, c + i, MLA(pg, LD(pg, c + i), a, LD(pg, x + i)));                  \
                            if (i < len) {                                                                \
                                const svbool_t pt = WHILE(i, len);                                        \
                                ST1(pt, c + i, MLA(pt, LD(pt, c + i), a, LD(pt, x + i)));                 \
                            }                                                                             \
                        }                                                                                 \
                    }                                                                                     \
                }                                                                                         \
            }                                                                                             \
        }                                                                                                 \
    }

SKGEMM_SVE_GAXPY(f64, double, svfloat64_t, svcntd, svptrue_b64, svdup_n_f64, svmul_f64_x, svmla_f64_x,
                 svld1_f64, ST1_F64, svwhilelt_b64, SKGEMM_BLK_F64, SKGEMM_RG_F64)
SKGEMM_SVE_GAXPY(f32, float, svfloat32_t, svcntw, svptrue_b32, svdup_n_f32, svmul_f32_x, svmla_f32_x,
                 svld1_f32, ST1_F32, svwhilelt_b32, SKGEMM_BLK_F32, SKGEMM_RG_F32)

#endif /* SKGEMM_SVE */

/* ----------------------------------------------------------------------- SME */

#if defined(SKGEMM_SVE) && defined(SKGEMM_SME)

/* One band of rows x (COLS * tiles) columns per call, inside a single streaming-mode region:
 * per tile, K outer products (z0 = the column of A over the band's rows, z1 = a vector of X
 * over COLS columns) into a zeroed tile, then one store per row of the tile.  The tile is
 * addressed by immediate slice numbers, hence the unrolled store sequence. */
#define SKGEMM_SME_ROW_F64(I)                                                                                 \
    "mov w12, #" #I "\n"                                                                                      \
    "mov z0.d, p0/m, za0h.d[w12, 0]\n"                                                                        \
    "st1d {z0.d}, p0, [%[c2]]\n"                                                                              \
    "add %[c2], %[c2], %[ns]\n"
#define SKGEMM_SME_ROW_F32(I)                                                                                 \
    "mov w12, #" #I "\n"                                                                                      \
    "mov z0.s, p0/m, za0h.s[w12, 0]\n"                                                                        \
    "st1w {z0.s}, p0, [%[c2]]\n"                                                                              \
    "add %[c2], %[c2], %[ns]\n"

#define SKGEMM_SME_BAND(NAME, T, ARCH, ZERO, LD, FMOPA, ROW)                                                  \
    static void NAME(const T *at, const T *x, T *c, long K, long ns, long rs, long tiles) {                  \
        const T *at2;                                                                                         \
        const T *x2;                                                                                          \
        T *c2;                                                                                                \
        long cnt, tcnt;                                                                                             \
        __asm__ volatile(                                                                                     \
            ".arch_extension sme\n"                                                                           \
            ARCH                                                                                              \
            "smstart\n"                                                                                       \
            "ptrue p0.b\n"                                                                                    \
            "mov %[tcnt], %[tiles]\n"                                                     \
            "1:\n"                                                                                            \
            "mov %[at2], %[at]\n"                                                                             \
            "mov %[x2], %[x]\n"                                                                               \
            "mov %[c2], %[c]\n"                                                                               \
            ZERO                                                                                              \
            "mov %[cnt], %[k]\n"                                                                              \
            "2:\n"                                                                                            \
            LD                                                                                                \
            FMOPA                                                                                             \
            "add %[at2], %[at2], %[rs]\n"                                                                     \
            "add %[x2], %[x2], %[ns]\n"                                                                       \
            "subs %[cnt], %[cnt], #1\n"                                                                       \
            "b.ne 2b\n"                                                                                       \
            ROW(0) ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7)                                           \
            "add %[x], %[x], #64\n"                                                                           \
            "add %[c], %[c], #64\n"                                                                           \
            "subs %[tcnt], %[tcnt], #1\n"                                                                   \
            "b.ne 1b\n"                                                                                       \
            "smstop\n"                                                                                        \
            : [at2] "=&r"(at2), [x2] "=&r"(x2), [c2] "=&r"(c2), [cnt] "=&r"(cnt), [tcnt] "=&r"(tcnt)         \
            : [at] "r"(at), [x] "r"(x), [c] "r"(c), [k] "r"(K), [ns] "r"(ns), [rs] "r"(rs), [tiles] "r"(tiles)                    \
            : "z0", "z1", "p0", "w12", "cc", "memory");                                                              \
    }

SKGEMM_SME_BAND(skgemm_sme_band_f64, double, ".arch_extension sme-f64f64\n", "zero {za0.d}\n",
                "ld1d z0.d, p0/z, [%[at2]]\nld1d z1.d, p0/z, [%[x2]]\n",
                "fmopa za0.d, p0/m, p0/m, z0.d, z1.d\n", SKGEMM_SME_ROW_F64)

#define SKGEMM_SME_ROW_F32_16(I) SKGEMM_SME_ROW_F32(I)
#define SKGEMM_SME_BAND_F32(NAME)                                                                             \
    static void NAME(const float *at, const float *x, float *c, long K, long ns, long rs, long tiles) {       \
        const float *at2;                                                                                     \
        const float *x2;                                                                                      \
        float *c2;                                                                                            \
        long cnt, tcnt;                                                                                             \
        __asm__ volatile(                                                                                     \
            ".arch_extension sme\n"                                                                           \
            "smstart\n"                                                                                       \
            "ptrue p0.b\n"                                                                                    \
            "mov %[tcnt], %[tiles]\n"                                                     \
            "1:\n"                                                                                            \
            "mov %[at2], %[at]\n"                                                                             \
            "mov %[x2], %[x]\n"                                                                               \
            "mov %[c2], %[c]\n"                                                                               \
            "zero {za0.s}\n"                                                                                  \
            "mov %[cnt], %[k]\n"                                                                              \
            "2:\n"                                                                                            \
            "ld1w z0.s, p0/z, [%[at2]]\n"                                                                     \
            "ld1w z1.s, p0/z, [%[x2]]\n"                                                                      \
            "fmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"                                                           \
            "add %[at2], %[at2], %[rs]\n"                                                                     \
            "add %[x2], %[x2], %[ns]\n"                                                                       \
            "subs %[cnt], %[cnt], #1\n"                                                                       \
            "b.ne 2b\n"                                                                                       \
            SKGEMM_SME_ROW_F32_16(0) SKGEMM_SME_ROW_F32_16(1) SKGEMM_SME_ROW_F32_16(2) SKGEMM_SME_ROW_F32_16(3) \
            SKGEMM_SME_ROW_F32_16(4) SKGEMM_SME_ROW_F32_16(5) SKGEMM_SME_ROW_F32_16(6) SKGEMM_SME_ROW_F32_16(7) \
            SKGEMM_SME_ROW_F32_16(8) SKGEMM_SME_ROW_F32_16(9) SKGEMM_SME_ROW_F32_16(10) SKGEMM_SME_ROW_F32_16(11) \
            SKGEMM_SME_ROW_F32_16(12) SKGEMM_SME_ROW_F32_16(13) SKGEMM_SME_ROW_F32_16(14) SKGEMM_SME_ROW_F32_16(15) \
            "add %[x], %[x], #64\n"                                                                           \
            "add %[c], %[c], #64\n"                                                                           \
            "subs %[tcnt], %[tcnt], #1\n"                                                                   \
            "b.ne 1b\n"                                                                                       \
            "smstop\n"                                                                                        \
            : [at2] "=&r"(at2), [x2] "=&r"(x2), [c2] "=&r"(c2), [cnt] "=&r"(cnt), [tcnt] "=&r"(tcnt)         \
            : [at] "r"(at), [x] "r"(x), [c] "r"(c), [k] "r"(K), [ns] "r"(ns), [rs] "r"(rs), [tiles] "r"(tiles)                    \
            : "z0", "z1", "p0", "w12", "cc", "memory");                                                              \
    }

SKGEMM_SME_BAND_F32(skgemm_sme_band_f32)

#define SKGEMM_SME_DRIVER(SFX, T, COLS)                                                                       \
    static void skgemm_sme_##SFX(const T *SKGEMM_RESTRICT A, const T *SKGEMM_RESTRICT X,                      \
                                 T *SKGEMM_RESTRICT C, const int R, const int K, const long N,                \
                                 const long n0, const long n1) {                                              \
        T AT[SKGEMM_MAX_K * SKGEMM_MAX_R] __attribute__((aligned(64))) = {0};                                 \
        for (int r = 0; r < R; ++r)                                                                           \
            for (int k = 0; k < K; ++k) AT[(long)k * R + r] = A[(long)r * K + k];                             \
        const long tiles = (n1 - n0) / (COLS);                                                                \
        const long jend = n0 + tiles * (COLS);                                                                \
        if (tiles > 0) {                                                                                      \
            for (int r0 = 0; r0 < R; r0 += (COLS)) {                                                          \
                const int rows = (R - r0 < (COLS)) ? (R - r0) : (COLS);                                       \
                if (rows == (COLS)) {                                                                         \
                    skgemm_sme_band_##SFX(AT + r0, X + n0, C + (long)r0 * N + n0, K,                         \
                                          N * (long)sizeof(T), (long)R * (long)sizeof(T), tiles);              \
                } else {                                                                                      \
                    T scratch[(COLS) * (COLS)] __attribute__((aligned(64)));                                 \
                    skgemm_sme_band_##SFX(AT + r0, X + n0, scratch, K, (long)(COLS) * (long)sizeof(T),        \
                                          (long)R * (long)sizeof(T), tiles);                                  \
                    /* the scratch buffer is tile-major: [tile][row][COLS] */                                 \
                    for (int i = 0; i < rows; ++i)                                                            \
                        for (long t = 0; t < tiles; ++t)                                                      \
                            memcpy(C + (long)(r0 + i) * N + n0 + t * (COLS),                                  \
                                   scratch + t * (COLS) * (COLS) + (COLS) * i, (COLS) * sizeof(T));           \
                }                                                                                             \
            }                                                                                                 \
        }                                                                                                     \
        if (jend < n1) skgemm_sve_##SFX(A, X, C, R, K, N, jend, n1);                                          \
    }

SKGEMM_SME_DRIVER(f64, double, 8)
SKGEMM_SME_DRIVER(f32, float, 16)

#endif /* SKGEMM_SVE && SKGEMM_SME */

/* -------------------------------------------------------------- dispatchers */

#define SKGEMM_BLOCK(SFX, T)                                                                                  \
    SKGEMM_INLINE void skgemm_block_##SFX(const T *SKGEMM_RESTRICT A, const T *SKGEMM_RESTRICT X,             \
                                          T *SKGEMM_RESTRICT C, const int R, const int K, const long N,       \
                                          const long n0, const long n1) {                                     \
        SKGEMM_BLOCK_BODY_##SFX(A, X, C, R, K, N, n0, n1);                                                    \
    }

#if defined(SKGEMM_SVE) && defined(SKGEMM_SME)
#define SKGEMM_BLOCK_BODY_f64 skgemm_sme_f64
#define SKGEMM_BLOCK_BODY_f32 skgemm_sme_f32
#elif defined(SKGEMM_SVE) && SKGEMM_FORM == 2
#define SKGEMM_BLOCK_BODY_f64 skgemm_sve_gaxpy_f64
#define SKGEMM_BLOCK_BODY_f32 skgemm_sve_gaxpy_f32
#elif defined(SKGEMM_SVE) && SKGEMM_FORM == 1
#define SKGEMM_BLOCK_BODY_f64 skgemm_sve_axpy_f64
#define SKGEMM_BLOCK_BODY_f32 skgemm_sve_axpy_f32
#elif defined(SKGEMM_SVE)
#define SKGEMM_BLOCK_BODY_f64 skgemm_sve_f64
#define SKGEMM_BLOCK_BODY_f32 skgemm_sve_f32
#else
#define SKGEMM_BLOCK_BODY_f64 skgemm_ref_f64
#define SKGEMM_BLOCK_BODY_f32 skgemm_ref_f32
#endif

SKGEMM_BLOCK(f64, double)
SKGEMM_BLOCK(f32, float)

/* Compile-time specialisations of the collision shapes (R, K). */
#define SKGEMM_SPECIALISED(SFX, T, RR, KK)                                                                   \
    SKGEMM_INLINE void skgemm_##SFX##_##RR##_##KK(const T *SKGEMM_RESTRICT A, const T *SKGEMM_RESTRICT X,     \
                                                  T *SKGEMM_RESTRICT C, const long N, const long n0,          \
                                                  const long n1) {                                            \
        skgemm_block_##SFX(A, X, C, RR, KK, N, n0, n1);                                                       \
    }

#define SKGEMM_ALL_SPECIALISED(SFX, T)                                                                        \
    SKGEMM_SPECIALISED(SFX, T, 4, 19)                                                                         \
    SKGEMM_SPECIALISED(SFX, T, 19, 29)                                                                        \
    SKGEMM_SPECIALISED(SFX, T, 19, 4)                                                                         \
    SKGEMM_SPECIALISED(SFX, T, 19, 6)                                                                         \
    SKGEMM_SPECIALISED(SFX, T, 4, 29)                                                                         \
    SKGEMM_SPECIALISED(SFX, T, 29, 19)                                                                        \
    SKGEMM_SPECIALISED(SFX, T, 6, 19)

SKGEMM_ALL_SPECIALISED(f64, double)
SKGEMM_ALL_SPECIALISED(f32, float)

#define SKGEMM_RANGE(SFX, T)                                                                                  \
    if (n0 < n1) {                                                                                            \
        if (R == 4 && K == 19) skgemm_##SFX##_4_19(A, X, C, N, n0, n1);                                        \
        else if (R == 19 && K == 29) skgemm_##SFX##_19_29(A, X, C, N, n0, n1);                                 \
        else if (R == 19 && K == 4) skgemm_##SFX##_19_4(A, X, C, N, n0, n1);                                   \
        else if (R == 19 && K == 6) skgemm_##SFX##_19_6(A, X, C, N, n0, n1);                                   \
        else if (R == 4 && K == 29) skgemm_##SFX##_4_29(A, X, C, N, n0, n1);                                   \
        else if (R == 29 && K == 19) skgemm_##SFX##_29_19(A, X, C, N, n0, n1);                                 \
        else if (R == 6 && K == 19) skgemm_##SFX##_6_19(A, X, C, N, n0, n1);                                   \
        else skgemm_block_##SFX(A, X, C, R, K, N, n0, n1);                                                     \
    }

#define SKGEMM_ENTRY(SFX, T)                                                                                  \
    int skgemm_##SFX(const T *A, const T *X, T *C, int R, int K, long N, int threads) {                       \
        if (R < 1 || K < 1 || R > SKGEMM_MAX_R || K > SKGEMM_MAX_K || N < 1) return 1;                         \
        int nt = threads > 0 ? threads : omp_get_max_threads();                                                \
        if ((long)nt > N) nt = (int)N;                                                                         \
        _Pragma("omp parallel num_threads(nt)") {                                                             \
            const int tid = omp_get_thread_num();                                                             \
            const int nthreads = omp_get_num_threads();                                                       \
            const long chunk = (N + nthreads - 1) / nthreads;                                                 \
            const long n0 = (long)tid * chunk;                                                                \
            long n1 = n0 + chunk;                                                                             \
            if (n1 > N) n1 = N;                                                                               \
            SKGEMM_RANGE(SFX, T)                                                                              \
        }                                                                                                     \
        return 0;                                                                                             \
    }

SKGEMM_ENTRY(f64, double)
SKGEMM_ENTRY(f32, float)

/* Build fingerprint: bit 0 = SVE path, bit 1 = non-temporal stores, bit 2 = software prefetch,
 * bit 3 = SME outer-product path, bit 4 = blocked axpy form, bit 5 = row-grouped blocked axpy. */
int skgemm_info(void) {
    int bits = 0;
#ifdef SKGEMM_SVE
    bits |= 1;
#if SKGEMM_NT_STORE
    bits |= 2;
#endif
#ifdef SKGEMM_PREFETCH
    bits |= 4;
#endif
#ifdef SKGEMM_SME
    bits |= 8;
#endif
#if SKGEMM_FORM == 1
    bits |= 16;
#endif
#if SKGEMM_FORM == 2
    bits |= 32;
#endif
#endif
    return bits;
}

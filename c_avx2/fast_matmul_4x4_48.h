/*
 * fast_matmul_4x4_48.h — Drop-in Single-Header C11/C++20 AVX2/FMA Fast GEMM Library
 * =================================================================================
 * Auto-generated directly from zero-float verified exact rational certificates.
 *
 * Included World-Record <4x4x4 : 48> Recursive GEMM Kernels (exponent log4(48) ~= 2.7925):
 *   1. FMM_WR1_SQUARE16_168:  Square Alternative-Basis (d=16, 168 pure-integer +/- residual
 *                             ops + 108 conv ops, ZERO scaling gates inside recursion,
 *                             lambda = 25/4 = 6.25 vs arXiv:2609.12027's 173/109/6.40625).
 *   2. FMM_WR3A_HALFINT_267:  Strictly Half-Integer {-1,-1/2,0,1/2,1} High-Accuracy Kernel
 *                             (267 ops, 0 uneg, log4(gamma_{inf,2}) = 2.27155 vs 2.33496,
 *                             log4(gamma_{2,2}) = 3.21002 vs 3.25559, global min gamma_2).
 *   3. FMM_WR3B_RATIONAL_5_6: Rational Walsh-Hadamard Stability Record a=5/6
 *                             (log4(gamma_{inf,2}) = 2.21176, -0.1232 vs arXiv:2603.18699).
 *
 * Baselines included for direct apples-to-apples benchmarking:
 *   - Cache-blocked AVX2/FMA 4x8 (double) / 4x16 (float) O(n^3) microkernel
 *   - Strassen-Winograd <2x2x2 : 7> (15 additions)
 *   - Prior Sept 2026 SOTA Standard-Basis <4x4x4 : 48> (`can_204`, arXiv:2609.12027)
 *   - Prior July 2026 Stability SOTA (`accurate_2335`, arXiv:2603.18699)
 *
 * Compile with: gcc -O3 -march=native -mavx2 -mfma -fopenmp
 */
#ifndef FAST_MATMUL_4X4_48_H
#define FAST_MATMUL_4X4_48_H

#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline void *fmm_aligned_alloc(size_t bytes) {
    if (bytes == 0) bytes = 64;
    size_t sz = ((bytes + 63) / 64) * 64;
#ifdef _WIN32
    return _aligned_malloc(sz, 64);
#else
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
#endif
}

static inline void fmm_aligned_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

/* =========================================================================
 * Optimized AVX2 + FMA Register-Blocked Base-Case GEMM Microkernels
 * C[m x n] = A[m x k] * B[k x n] (row-major, contiguous square n x n)
 * ========================================================================= */
static inline void fmm_gemm_avx2_f64(const double * __restrict__ A,
                              const double * __restrict__ B,
                              double * __restrict__ C,
                              size_t n) {
    memset(C, 0, n * n * sizeof(double));
    const size_t BK = 64;
    const size_t BN = 64;
    for (size_t kk = 0; kk < n; kk += BK) {
        size_t kmax = (kk + BK < n) ? kk + BK : n;
        for (size_t jj = 0; jj < n; jj += BN) {
            size_t jmax = (jj + BN < n) ? jj + BN : n;
            size_t i = 0;
            for (; i + 4 <= n; i += 4) {
                size_t j = jj;
                for (; j + 8 <= jmax; j += 8) {
                    __m256d c00 = _mm256_loadu_pd(&C[(i+0)*n + j]);
                    __m256d c01 = _mm256_loadu_pd(&C[(i+0)*n + j + 4]);
                    __m256d c10 = _mm256_loadu_pd(&C[(i+1)*n + j]);
                    __m256d c11 = _mm256_loadu_pd(&C[(i+1)*n + j + 4]);
                    __m256d c20 = _mm256_loadu_pd(&C[(i+2)*n + j]);
                    __m256d c21 = _mm256_loadu_pd(&C[(i+2)*n + j + 4]);
                    __m256d c30 = _mm256_loadu_pd(&C[(i+3)*n + j]);
                    __m256d c31 = _mm256_loadu_pd(&C[(i+3)*n + j + 4]);
                    for (size_t k = kk; k < kmax; ++k) {
                        __m256d b0 = _mm256_loadu_pd(&B[k*n + j]);
                        __m256d b1 = _mm256_loadu_pd(&B[k*n + j + 4]);
                        __m256d a0 = _mm256_broadcast_sd(&A[(i+0)*n + k]);
                        __m256d a1 = _mm256_broadcast_sd(&A[(i+1)*n + k]);
                        __m256d a2 = _mm256_broadcast_sd(&A[(i+2)*n + k]);
                        __m256d a3 = _mm256_broadcast_sd(&A[(i+3)*n + k]);
                        c00 = _mm256_fmadd_pd(a0, b0, c00);
                        c01 = _mm256_fmadd_pd(a0, b1, c01);
                        c10 = _mm256_fmadd_pd(a1, b0, c10);
                        c11 = _mm256_fmadd_pd(a1, b1, c11);
                        c20 = _mm256_fmadd_pd(a2, b0, c20);
                        c21 = _mm256_fmadd_pd(a2, b1, c21);
                        c30 = _mm256_fmadd_pd(a3, b0, c30);
                        c31 = _mm256_fmadd_pd(a3, b1, c31);
                    }
                    _mm256_storeu_pd(&C[(i+0)*n + j], c00);
                    _mm256_storeu_pd(&C[(i+0)*n + j + 4], c01);
                    _mm256_storeu_pd(&C[(i+1)*n + j], c10);
                    _mm256_storeu_pd(&C[(i+1)*n + j + 4], c11);
                    _mm256_storeu_pd(&C[(i+2)*n + j], c20);
                    _mm256_storeu_pd(&C[(i+2)*n + j + 4], c21);
                    _mm256_storeu_pd(&C[(i+3)*n + j], c30);
                    _mm256_storeu_pd(&C[(i+3)*n + j + 4], c31);
                }
                for (; j < jmax; ++j) {
                    double s0 = C[(i+0)*n + j], s1 = C[(i+1)*n + j], s2 = C[(i+2)*n + j], s3 = C[(i+3)*n + j];
                    for (size_t k = kk; k < kmax; ++k) {
                        double bk = B[k*n + j];
                        s0 += A[(i+0)*n + k] * bk; s1 += A[(i+1)*n + k] * bk;
                        s2 += A[(i+2)*n + k] * bk; s3 += A[(i+3)*n + k] * bk;
                    }
                    C[(i+0)*n + j] = s0; C[(i+1)*n + j] = s1; C[(i+2)*n + j] = s2; C[(i+3)*n + j] = s3;
                }
            }
            for (; i < n; ++i) {
                for (size_t k = kk; k < kmax; ++k) {
                    double aik = A[i*n + k];
                    for (size_t j = jj; j < jmax; ++j) C[i*n + j] += aik * B[k*n + j];
                }
            }
        }
    }
}

static inline void fmm_gemm_avx2_f32(const float * __restrict__ A,
                              const float * __restrict__ B,
                              float * __restrict__ C,
                              size_t n) {
    memset(C, 0, n * n * sizeof(float));
    const size_t BK = 64;
    const size_t BN = 64;
    for (size_t kk = 0; kk < n; kk += BK) {
        size_t kmax = (kk + BK < n) ? kk + BK : n;
        for (size_t jj = 0; jj < n; jj += BN) {
            size_t jmax = (jj + BN < n) ? jj + BN : n;
            size_t i = 0;
            for (; i + 4 <= n; i += 4) {
                size_t j = jj;
                for (; j + 16 <= jmax; j += 16) {
                    __m256 c00 = _mm256_loadu_ps(&C[(i+0)*n + j]);
                    __m256 c01 = _mm256_loadu_ps(&C[(i+0)*n + j + 8]);
                    __m256 c10 = _mm256_loadu_ps(&C[(i+1)*n + j]);
                    __m256 c11 = _mm256_loadu_ps(&C[(i+1)*n + j + 8]);
                    __m256 c20 = _mm256_loadu_ps(&C[(i+2)*n + j]);
                    __m256 c21 = _mm256_loadu_ps(&C[(i+2)*n + j + 8]);
                    __m256 c30 = _mm256_loadu_ps(&C[(i+3)*n + j]);
                    __m256 c31 = _mm256_loadu_ps(&C[(i+3)*n + j + 8]);
                    for (size_t k = kk; k < kmax; ++k) {
                        __m256 b0 = _mm256_loadu_ps(&B[k*n + j]);
                        __m256 b1 = _mm256_loadu_ps(&B[k*n + j + 8]);
                        __m256 a0 = _mm256_broadcast_ss(&A[(i+0)*n + k]);
                        __m256 a1 = _mm256_broadcast_ss(&A[(i+1)*n + k]);
                        __m256 a2 = _mm256_broadcast_ss(&A[(i+2)*n + k]);
                        __m256 a3 = _mm256_broadcast_ss(&A[(i+3)*n + k]);
                        c00 = _mm256_fmadd_ps(a0, b0, c00);
                        c01 = _mm256_fmadd_ps(a0, b1, c01);
                        c10 = _mm256_fmadd_ps(a1, b0, c10);
                        c11 = _mm256_fmadd_ps(a1, b1, c11);
                        c20 = _mm256_fmadd_ps(a2, b0, c20);
                        c21 = _mm256_fmadd_ps(a2, b1, c21);
                        c30 = _mm256_fmadd_ps(a3, b0, c30);
                        c31 = _mm256_fmadd_ps(a3, b1, c31);
                    }
                    _mm256_storeu_ps(&C[(i+0)*n + j], c00);
                    _mm256_storeu_ps(&C[(i+0)*n + j + 8], c01);
                    _mm256_storeu_ps(&C[(i+1)*n + j], c10);
                    _mm256_storeu_ps(&C[(i+1)*n + j + 8], c11);
                    _mm256_storeu_ps(&C[(i+2)*n + j], c20);
                    _mm256_storeu_ps(&C[(i+2)*n + j + 8], c21);
                    _mm256_storeu_ps(&C[(i+3)*n + j], c30);
                    _mm256_storeu_ps(&C[(i+3)*n + j + 8], c31);
                }
                for (; j < jmax; ++j) {
                    float s0 = C[(i+0)*n + j], s1 = C[(i+1)*n + j], s2 = C[(i+2)*n + j], s3 = C[(i+3)*n + j];
                    for (size_t k = kk; k < kmax; ++k) {
                        float bk = B[k*n + j];
                        s0 += A[(i+0)*n + k] * bk; s1 += A[(i+1)*n + k] * bk;
                        s2 += A[(i+2)*n + k] * bk; s3 += A[(i+3)*n + k] * bk;
                    }
                    C[(i+0)*n + j] = s0; C[(i+1)*n + j] = s1; C[(i+2)*n + j] = s2; C[(i+3)*n + j] = s3;
                }
            }
            for (; i < n; ++i) {
                for (size_t k = kk; k < kmax; ++k) {
                    float aik = A[i*n + k];
                    for (size_t j = jj; j < jmax; ++j) C[i*n + j] += aik * B[k*n + j];
                }
            }
        }
    }
}

/* Split / merge 4x4 block quadrants (row-major n x n <-> 16 contiguous q x q blocks, q = n/4) */
#define FMM_DEFINE_SPLIT_MERGE(SUF, T) \
static inline void fmm_split4_##SUF(const T * __restrict__ M, T * __restrict__ out16, size_t n) { \
    size_t q = n >> 2; \
    size_t q2 = q * q; \
    for (size_t bi = 0; bi < 4; ++bi) { \
        for (size_t bj = 0; bj < 4; ++bj) { \
            T *dst = out16 + (bi * 4 + bj) * q2; \
            const T *src = M + (bi * q) * n + (bj * q); \
            for (size_t r = 0; r < q; ++r) memcpy(dst + r * q, src + r * n, q * sizeof(T)); \
        } \
    } \
} \
static inline void fmm_merge4_##SUF(const T * __restrict__ in16, T * __restrict__ M, size_t n) { \
    size_t q = n >> 2; \
    size_t q2 = q * q; \
    for (size_t bi = 0; bi < 4; ++bi) { \
        for (size_t bj = 0; bj < 4; ++bj) { \
            const T *src = in16 + (bi * 4 + bj) * q2; \
            T *dst = M + (bi * q) * n + (bj * q); \
            for (size_t r = 0; r < q; ++r) memcpy(dst + r * n, src + r * q, q * sizeof(T)); \
        } \
    } \
}

FMM_DEFINE_SPLIT_MERGE(f64, double)
FMM_DEFINE_SPLIT_MERGE(f32, float)

static inline void slp_can204_L_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[73];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[16] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[19] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[22] = d; }
        { double * __restrict__ d = (out_b[28] + base); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { double * __restrict__ d = (out_b[42] + base); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { double * __restrict__ d = (out_b[36] + base); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { double * __restrict__ d = (out_b[45] + base); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { double * __restrict__ d = (out_b[22] + base); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[31] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[29]; const double * __restrict__ y = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { double * __restrict__ d = (out_b[27] + base); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[33] = d; }
        { double * __restrict__ d = (out_b[21] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[37] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { double * __restrict__ d = (out_b[43] + base); const double * __restrict__ x = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[39] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[40] = d; }
        { double * __restrict__ d = (out_b[37] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[35]; const double * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[41]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[45] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[41]; const double * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { double * __restrict__ d = (out_b[39] + base); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[45];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { double * __restrict__ d = (out_b[33] + base); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { double * __restrict__ d = (out_b[24] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { double * __restrict__ d = (out_b[20] + base); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[54] = d; }
        { double * __restrict__ d = (out_b[34] + base); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { double * __restrict__ d = (out_b[32] + base); const double * __restrict__ x = nd[40]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { double * __restrict__ d = (out_b[16] + base); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (out_b[18] + base); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        { double * __restrict__ d = (out_b[31] + base); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[60] = d; }
        { double * __restrict__ d = (out_b[44] + base); const double * __restrict__ x = nd[40]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[61] = d; }
        { double * __restrict__ d = (out_b[47] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[62] = d; }
        { double * __restrict__ d = (out_b[26] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { double * __restrict__ d = (out_b[46] + base); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[64] = d; }
        { double * __restrict__ d = (out_b[17] + base); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[40]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[67] = d; }
        { double * __restrict__ d = (out_b[19] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[68] = d; }
        { double * __restrict__ d = (out_b[38] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[69] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[46]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { double * __restrict__ d = (out_b[29] + base); const double * __restrict__ x = nd[46]; const double * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        memcpy(out_b[7] + base, nd[11], tlen * sizeof(double));
        memcpy(out_b[9] + base, nd[13], tlen * sizeof(double));
        memcpy(out_b[12] + base, nd[14], tlen * sizeof(double));
        memcpy(out_b[15] + base, nd[15], tlen * sizeof(double));
        memcpy(out_b[23] + base, nd[6], tlen * sizeof(double));
        memcpy(out_b[25] + base, nd[1], tlen * sizeof(double));
        memcpy(out_b[30] + base, nd[7], tlen * sizeof(double));
        memcpy(out_b[35] + base, nd[8], tlen * sizeof(double));
        memcpy(out_b[40] + base, nd[12], tlen * sizeof(double));
        memcpy(out_b[41] + base, nd[3], tlen * sizeof(double));
    }
}
static inline void slp_can204_R_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[73];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[17] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (out_b[26] + base); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { double * __restrict__ d = (out_b[29] + base); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { double * __restrict__ d = (out_b[22] + base); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { double * __restrict__ d = (out_b[36] + base); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { double * __restrict__ d = (out_b[42] + base); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (out_b[20] + base); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[31] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { double * __restrict__ d = (out_b[16] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { double * __restrict__ d = (out_b[18] + base); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[34] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[32]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { double * __restrict__ d = (out_b[43] + base); const double * __restrict__ x = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[39] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[41] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[35]; const double * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[28]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { double * __restrict__ d = (out_b[37] + base); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { double * __restrict__ d = (out_b[34] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { double * __restrict__ d = (out_b[24] + base); const double * __restrict__ x = nd[14]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { double * __restrict__ d = (out_b[33] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { double * __restrict__ d = (out_b[45] + base); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[49]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[49]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (out_b[39] + base); const double * __restrict__ x = nd[32]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { double * __restrict__ d = (out_b[41] + base); const double * __restrict__ x = nd[40]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { double * __restrict__ d = (out_b[27] + base); const double * __restrict__ x = nd[34]; const double * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (out_b[21] + base); const double * __restrict__ x = nd[49]; const double * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[58] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { double * __restrict__ d = (out_b[31] + base); const double * __restrict__ x = nd[34]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { double * __restrict__ d = (out_b[30] + base); const double * __restrict__ x = nd[55]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { double * __restrict__ d = (out_b[47] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { double * __restrict__ d = (out_b[25] + base); const double * __restrict__ x = nd[57]; const double * __restrict__ y = nd[43];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { double * __restrict__ d = (out_b[35] + base); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[65] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[58]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { double * __restrict__ d = (out_b[19] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { double * __restrict__ d = (out_b[38] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[46]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { double * __restrict__ d = (out_b[28] + base); const double * __restrict__ x = nd[67]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { double * __restrict__ d = (out_b[23] + base); const double * __restrict__ x = nd[67]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        memcpy(out_b[5] + base, nd[13], tlen * sizeof(double));
        memcpy(out_b[9] + base, nd[7], tlen * sizeof(double));
        memcpy(out_b[12] + base, nd[11], tlen * sizeof(double));
        memcpy(out_b[13] + base, nd[8], tlen * sizeof(double));
        memcpy(out_b[15] + base, nd[15], tlen * sizeof(double));
        memcpy(out_b[17] + base, nd[1], tlen * sizeof(double));
        memcpy(out_b[32] + base, nd[14], tlen * sizeof(double));
        memcpy(out_b[40] + base, nd[3], tlen * sizeof(double));
        memcpy(out_b[44] + base, nd[12], tlen * sizeof(double));
        memcpy(out_b[46] + base, nd[6], tlen * sizeof(double));
    }
}
static inline void slp_can204_P_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[138];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        nd[16] = in_b[16] + base;
        nd[17] = in_b[17] + base;
        nd[18] = in_b[18] + base;
        nd[19] = in_b[19] + base;
        nd[20] = in_b[20] + base;
        nd[21] = in_b[21] + base;
        nd[22] = in_b[22] + base;
        nd[23] = in_b[23] + base;
        nd[24] = in_b[24] + base;
        nd[25] = in_b[25] + base;
        nd[26] = in_b[26] + base;
        nd[27] = in_b[27] + base;
        nd[28] = in_b[28] + base;
        nd[29] = in_b[29] + base;
        nd[30] = in_b[30] + base;
        nd[31] = in_b[31] + base;
        nd[32] = in_b[32] + base;
        nd[33] = in_b[33] + base;
        nd[34] = in_b[34] + base;
        nd[35] = in_b[35] + base;
        nd[36] = in_b[36] + base;
        nd[37] = in_b[37] + base;
        nd[38] = in_b[38] + base;
        nd[39] = in_b[39] + base;
        nd[40] = in_b[40] + base;
        nd[41] = in_b[41] + base;
        nd[42] = in_b[42] + base;
        nd[43] = in_b[43] + base;
        nd[44] = in_b[44] + base;
        nd[45] = in_b[45] + base;
        nd[46] = in_b[46] + base;
        nd[47] = in_b[47] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[50] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[51]; const double * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[56] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[23]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[56]; const double * __restrict__ y = nd[59];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[60] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[34]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[64] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[66] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const double * __restrict__ x = nd[46]; const double * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const double * __restrict__ x = nd[29]; const double * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[69] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const double * __restrict__ x = nd[65]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const double * __restrict__ x = nd[71]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const double * __restrict__ x = nd[59]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const double * __restrict__ x = nd[73]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[75] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[75]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[76] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const double * __restrict__ x = nd[24]; const double * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[78] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const double * __restrict__ x = nd[68]; const double * __restrict__ y = nd[72];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[79] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const double * __restrict__ x = nd[72]; const double * __restrict__ y = nd[70];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const double * __restrict__ x = nd[80]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[83] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const double * __restrict__ x = nd[28]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[85] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const double * __restrict__ x = nd[85]; const double * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[86] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const double * __restrict__ x = nd[87]; const double * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[88] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)40 * tlen); const double * __restrict__ x = nd[14]; const double * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)41 * tlen); const double * __restrict__ x = nd[89]; const double * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[90] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)42 * tlen); const double * __restrict__ x = nd[90]; const double * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[91] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)43 * tlen); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[91];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[92] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)44 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[91];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[93] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)45 * tlen); const double * __restrict__ x = nd[93]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[94] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)46 * tlen); const double * __restrict__ x = nd[81]; const double * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[95] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)47 * tlen); const double * __restrict__ x = nd[95]; const double * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[96] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)48 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[97] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)49 * tlen); const double * __restrict__ x = nd[97]; const double * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[98] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)50 * tlen); const double * __restrict__ x = nd[86]; const double * __restrict__ y = nd[94];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[99] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)51 * tlen); const double * __restrict__ x = nd[92]; const double * __restrict__ y = nd[88];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[100] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[92]; const double * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[101] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[86]; const double * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[102] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)52 * tlen); const double * __restrict__ x = nd[82]; const double * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[103] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[83]; const double * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[104] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[88]; const double * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[105] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)53 * tlen); const double * __restrict__ x = nd[69]; const double * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[106] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)54 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[107] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)55 * tlen); const double * __restrict__ x = nd[107]; const double * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[108] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[108]; const double * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[109] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[98]; const double * __restrict__ y = nd[82];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[110] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)56 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[111] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)57 * tlen); const double * __restrict__ x = nd[111]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[112] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)58 * tlen); const double * __restrict__ x = nd[112]; const double * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[113] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[113]; const double * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[114] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)59 * tlen); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[115] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)60 * tlen); const double * __restrict__ x = nd[115]; const double * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[116] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)61 * tlen); const double * __restrict__ x = nd[116]; const double * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[117] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)62 * tlen); const double * __restrict__ x = nd[117]; const double * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[118] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[118]; const double * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[119] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[94]; const double * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[120] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)63 * tlen); const double * __restrict__ x = nd[32]; const double * __restrict__ y = nd[68];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[121] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)64 * tlen); const double * __restrict__ x = nd[121]; const double * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[122] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[122]; const double * __restrict__ y = nd[99];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[123] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)65 * tlen); const double * __restrict__ x = nd[70]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[124] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)66 * tlen); const double * __restrict__ x = nd[124]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[125] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[125]; const double * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[126] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)67 * tlen); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[127] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)68 * tlen); const double * __restrict__ x = nd[127]; const double * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[128] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[128]; const double * __restrict__ y = nd[103];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[129] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)69 * tlen); const double * __restrict__ x = nd[38]; const double * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[130] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)70 * tlen); const double * __restrict__ x = nd[130]; const double * __restrict__ y = nd[103];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[131] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[131]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[132] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)71 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[99];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[133] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)72 * tlen); const double * __restrict__ x = nd[133]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[134] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[134]; const double * __restrict__ y = nd[106];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[135] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)73 * tlen); const double * __restrict__ x = nd[74]; const double * __restrict__ y = nd[106];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[136] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[136]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[137] = d; }
    }
}
static inline void slp_wr1_Lalt_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[60];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { double * __restrict__ d = (out_b[24] + base); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { double * __restrict__ d = (out_b[16] + base); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { double * __restrict__ d = (out_b[31] + base); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[22] = d; }
        { double * __restrict__ d = (out_b[19] + base); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { double * __restrict__ d = (out_b[25] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { double * __restrict__ d = (out_b[35] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[26] = d; }
        { double * __restrict__ d = (out_b[42] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (out_b[46] + base); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { double * __restrict__ d = (out_b[17] + base); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[32] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { double * __restrict__ d = (out_b[38] + base); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[34] = d; }
        { double * __restrict__ d = (out_b[26] + base); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { double * __restrict__ d = (out_b[34] + base); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { double * __restrict__ d = (out_b[37] + base); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
        { double * __restrict__ d = (out_b[36] + base); const double * __restrict__ x = nd[33]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[42] = d; }
        { double * __restrict__ d = (out_b[45] + base); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[45] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[47] = d; }
        { double * __restrict__ d = (out_b[41] + base); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[50] = d; }
        { double * __restrict__ d = (out_b[32] + base); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { double * __restrict__ d = (out_b[44] + base); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[54] = d; }
        { double * __restrict__ d = (out_b[29] + base); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[53]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { double * __restrict__ d = (out_b[40] + base); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        memcpy(out_b[1] + base, nd[0], tlen * sizeof(double));
        memcpy(out_b[5] + base, nd[1], tlen * sizeof(double));
        memcpy(out_b[7] + base, nd[2], tlen * sizeof(double));
        memcpy(out_b[8] + base, nd[3], tlen * sizeof(double));
        memcpy(out_b[18] + base, nd[4], tlen * sizeof(double));
        memcpy(out_b[20] + base, nd[5], tlen * sizeof(double));
        memcpy(out_b[21] + base, nd[6], tlen * sizeof(double));
        memcpy(out_b[22] + base, nd[7], tlen * sizeof(double));
        memcpy(out_b[23] + base, nd[8], tlen * sizeof(double));
        memcpy(out_b[27] + base, nd[9], tlen * sizeof(double));
        memcpy(out_b[28] + base, nd[10], tlen * sizeof(double));
        memcpy(out_b[30] + base, nd[11], tlen * sizeof(double));
        memcpy(out_b[33] + base, nd[12], tlen * sizeof(double));
        memcpy(out_b[39] + base, nd[13], tlen * sizeof(double));
        memcpy(out_b[43] + base, nd[14], tlen * sizeof(double));
        memcpy(out_b[47] + base, nd[15], tlen * sizeof(double));
    }
}
static inline void slp_wr1_Ralt_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[60];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { double * __restrict__ d = (out_b[37] + base); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { double * __restrict__ d = (out_b[33] + base); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { double * __restrict__ d = (out_b[27] + base); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { double * __restrict__ d = (out_b[31] + base); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[22] = d; }
        { double * __restrict__ d = (out_b[19] + base); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { double * __restrict__ d = (out_b[46] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { double * __restrict__ d = (out_b[17] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[26] = d; }
        { double * __restrict__ d = (out_b[36] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (out_b[25] + base); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { double * __restrict__ d = (out_b[26] + base); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { double * __restrict__ d = (out_b[35] + base); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[32] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[33] = d; }
        { double * __restrict__ d = (out_b[38] + base); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { double * __restrict__ d = (out_b[20] + base); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { double * __restrict__ d = (out_b[39] + base); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
        { double * __restrict__ d = (out_b[42] + base); const double * __restrict__ x = nd[41]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (out_b[22] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[45] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[47] = d; }
        { double * __restrict__ d = (out_b[32] + base); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[50] = d; }
        { double * __restrict__ d = (out_b[41] + base); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { double * __restrict__ d = (out_b[30] + base); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[54] = d; }
        { double * __restrict__ d = (out_b[28] + base); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[53]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { double * __restrict__ d = (out_b[40] + base); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (out_b[23] + base); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        memcpy(out_b[2] + base, nd[7], tlen * sizeof(double));
        memcpy(out_b[3] + base, nd[3], tlen * sizeof(double));
        memcpy(out_b[4] + base, nd[5], tlen * sizeof(double));
        memcpy(out_b[5] + base, nd[2], tlen * sizeof(double));
        memcpy(out_b[7] + base, nd[1], tlen * sizeof(double));
        memcpy(out_b[13] + base, nd[8], tlen * sizeof(double));
        memcpy(out_b[16] + base, nd[9], tlen * sizeof(double));
        memcpy(out_b[18] + base, nd[6], tlen * sizeof(double));
        memcpy(out_b[21] + base, nd[4], tlen * sizeof(double));
        memcpy(out_b[24] + base, nd[12], tlen * sizeof(double));
        memcpy(out_b[29] + base, nd[10], tlen * sizeof(double));
        memcpy(out_b[34] + base, nd[13], tlen * sizeof(double));
        memcpy(out_b[43] + base, nd[14], tlen * sizeof(double));
        memcpy(out_b[44] + base, nd[11], tlen * sizeof(double));
        memcpy(out_b[45] + base, nd[0], tlen * sizeof(double));
        memcpy(out_b[47] + base, nd[15], tlen * sizeof(double));
    }
}
static inline void slp_wr1_Palt_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[128];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        nd[16] = in_b[16] + base;
        nd[17] = in_b[17] + base;
        nd[18] = in_b[18] + base;
        nd[19] = in_b[19] + base;
        nd[20] = in_b[20] + base;
        nd[21] = in_b[21] + base;
        nd[22] = in_b[22] + base;
        nd[23] = in_b[23] + base;
        nd[24] = in_b[24] + base;
        nd[25] = in_b[25] + base;
        nd[26] = in_b[26] + base;
        nd[27] = in_b[27] + base;
        nd[28] = in_b[28] + base;
        nd[29] = in_b[29] + base;
        nd[30] = in_b[30] + base;
        nd[31] = in_b[31] + base;
        nd[32] = in_b[32] + base;
        nd[33] = in_b[33] + base;
        nd[34] = in_b[34] + base;
        nd[35] = in_b[35] + base;
        nd[36] = in_b[36] + base;
        nd[37] = in_b[37] + base;
        nd[38] = in_b[38] + base;
        nd[39] = in_b[39] + base;
        nd[40] = in_b[40] + base;
        nd[41] = in_b[41] + base;
        nd[42] = in_b[42] + base;
        nd[43] = in_b[43] + base;
        nd[44] = in_b[44] + base;
        nd[45] = in_b[45] + base;
        nd[46] = in_b[46] + base;
        nd[47] = in_b[47] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[48] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[46]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[49]; const double * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[57] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[28]; const double * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[58] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[59]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[24]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[64] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[35]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[35]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const double * __restrict__ x = nd[29]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const double * __restrict__ x = nd[62]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const double * __restrict__ x = nd[32]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[71] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const double * __restrict__ x = nd[64]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const double * __restrict__ x = nd[65]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const double * __restrict__ x = nd[74]; const double * __restrict__ y = nd[72];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[75] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[76] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[68];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const double * __restrict__ x = nd[70]; const double * __restrict__ y = nd[68];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[78] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[79] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const double * __restrict__ x = nd[75]; const double * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[38]; const double * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const double * __restrict__ x = nd[38]; const double * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const double * __restrict__ x = nd[55]; const double * __restrict__ y = nd[76];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[83] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const double * __restrict__ x = nd[83]; const double * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[85] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const double * __restrict__ x = nd[82]; const double * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[86] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const double * __restrict__ x = nd[80]; const double * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[87] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[71]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[88] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const double * __restrict__ x = nd[86]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const double * __restrict__ x = nd[86]; const double * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[90] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[58]; const double * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[91] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)40 * tlen); const double * __restrict__ x = nd[90]; const double * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)41 * tlen); const double * __restrict__ x = nd[67]; const double * __restrict__ y = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)42 * tlen); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)43 * tlen); const double * __restrict__ x = nd[93]; const double * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[95] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)44 * tlen); const double * __restrict__ x = nd[89]; const double * __restrict__ y = nd[59];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[96] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)45 * tlen); const double * __restrict__ x = nd[93]; const double * __restrict__ y = nd[89];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[97] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)46 * tlen); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[97];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[98] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)47 * tlen); const double * __restrict__ x = nd[97]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[99] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)48 * tlen); const double * __restrict__ x = nd[61]; const double * __restrict__ y = nd[87];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[100] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)49 * tlen); const double * __restrict__ x = nd[85]; const double * __restrict__ y = nd[87];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[101] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)50 * tlen); const double * __restrict__ x = nd[96]; const double * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[102] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)51 * tlen); const double * __restrict__ x = nd[96]; const double * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[103] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)52 * tlen); const double * __restrict__ x = nd[33]; const double * __restrict__ y = nd[101];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[104] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)53 * tlen); const double * __restrict__ x = nd[103]; const double * __restrict__ y = nd[101];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[105] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)54 * tlen); const double * __restrict__ x = nd[77]; const double * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[106] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)55 * tlen); const double * __restrict__ x = nd[102]; const double * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[107] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)56 * tlen); const double * __restrict__ x = nd[95]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[108] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)57 * tlen); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[109] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[107]; const double * __restrict__ y = nd[108];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[110] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)58 * tlen); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[107];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[111] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[106]; const double * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[112] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[98]; const double * __restrict__ y = nd[106];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[113] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)59 * tlen); const double * __restrict__ x = nd[111]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[114] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[40]; const double * __restrict__ y = nd[111];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[115] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[104]; const double * __restrict__ y = nd[99];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[116] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[104]; const double * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[117] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[56]; const double * __restrict__ y = nd[109];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[118] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)60 * tlen); const double * __restrict__ x = nd[80]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[119] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)61 * tlen); const double * __restrict__ x = nd[100]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[120] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[121] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)62 * tlen); const double * __restrict__ x = nd[105]; const double * __restrict__ y = nd[119];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[122] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)63 * tlen); const double * __restrict__ x = nd[76]; const double * __restrict__ y = nd[119];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[123] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[114]; const double * __restrict__ y = nd[123];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[124] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[123]; const double * __restrict__ y = nd[120];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[125] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[94]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[126] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[122]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[127] = d; }
    }
}
static inline void slp_wr1_Lcob_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[57];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[14]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[16] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[19] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[22] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[24] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[26] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[28]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[23]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[37] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[38]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[41] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[41]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[42] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[48] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const double * __restrict__ x = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (2.0);
          nd[50] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const double * __restrict__ x = nd[51]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const double * __restrict__ x = nd[53]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[55]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        memcpy(out_b[2] + base, nd[11], tlen * sizeof(double));
        memcpy(out_b[8] + base, nd[6], tlen * sizeof(double));
        memcpy(out_b[11] + base, nd[7], tlen * sizeof(double));
    }
}
static inline void slp_wr1_Rcob_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[57];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[19] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[22] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[24] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[28]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[23]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[36] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[38]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[40] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[41] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const double * __restrict__ x = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (2.0);
          nd[50] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const double * __restrict__ x = nd[51]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const double * __restrict__ x = nd[53]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[55]; const double * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[56] = d; }
        memcpy(out_b[2] + base, nd[13], tlen * sizeof(double));
        memcpy(out_b[8] + base, nd[8], tlen * sizeof(double));
        memcpy(out_b[11] + base, nd[12], tlen * sizeof(double));
    }
}
static inline void slp_wr1_Pcob_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[42];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[17] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[14]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[34] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[29]; const double * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
    }
}
static inline void slp_wr3a_L_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[95];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[16] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[19] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[24] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[22]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[28] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[33] = d; }
        { double * __restrict__ d = (out_b[31] + base); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[32]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { double * __restrict__ d = (out_b[22] + base); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[36] = d; }
        { double * __restrict__ d = (out_b[36] + base); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[37] = d; }
        { double * __restrict__ d = (out_b[18] + base); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[41] = d; }
        { double * __restrict__ d = (out_b[39] + base); const double * __restrict__ x = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[42] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const double * __restrict__ x = nd[33]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[46] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { double * __restrict__ d = (out_b[38] + base); const double * __restrict__ x = nd[45];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[48] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { double * __restrict__ d = (out_b[23] + base); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { double * __restrict__ d = (out_b[28] + base); const double * __restrict__ x = nd[35]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { double * __restrict__ d = (out_b[35] + base); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { double * __restrict__ d = (out_b[16] + base); const double * __restrict__ x = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[56] = d; }
        { double * __restrict__ d = (out_b[45] + base); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (out_b[19] + base); const double * __restrict__ x = nd[18]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { double * __restrict__ d = (out_b[21] + base); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { double * __restrict__ d = (out_b[33] + base); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { double * __restrict__ d = (out_b[47] + base); const double * __restrict__ x = nd[57]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { double * __restrict__ d = (out_b[25] + base); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[61]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[66] = d; }
        { double * __restrict__ d = (out_b[41] + base); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { double * __restrict__ d = (out_b[37] + base); const double * __restrict__ x = nd[69]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[70]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[70]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const double * __restrict__ x = nd[70]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { double * __restrict__ d = (out_b[34] + base); const double * __restrict__ x = nd[60]; const double * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[74] = d; }
        { double * __restrict__ d = (out_b[40] + base); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[75] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[76] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { double * __restrict__ d = (out_b[26] + base); const double * __restrict__ x = nd[74]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[78] = d; }
        { double * __restrict__ d = (out_b[27] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[76];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[79] = d; }
        { double * __restrict__ d = (out_b[42] + base); const double * __restrict__ x = nd[79]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { double * __restrict__ d = (out_b[17] + base); const double * __restrict__ x = nd[75]; const double * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[81] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[23]; const double * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[80];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[83] = d; }
        { double * __restrict__ d = (out_b[43] + base); const double * __restrict__ x = nd[67]; const double * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { double * __restrict__ d = (out_b[44] + base); const double * __restrict__ x = nd[80]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[85] = d; }
        { double * __restrict__ d = (out_b[24] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[85];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[86] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[85]; const double * __restrict__ y = nd[43];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { double * __restrict__ d = (out_b[29] + base); const double * __restrict__ x = nd[84]; const double * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[88] = d; }
        { double * __restrict__ d = (out_b[30] + base); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { double * __restrict__ d = (out_b[46] + base); const double * __restrict__ x = nd[82]; const double * __restrict__ y = nd[43];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[90] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[82];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[91] = d; }
        { double * __restrict__ d = (out_b[32] + base); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { double * __restrict__ d = (out_b[20] + base); const double * __restrict__ x = nd[10]; const double * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
    }
}
static inline void slp_wr3a_R_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[96];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { double * __restrict__ d = (out_b[37] + base); const double * __restrict__ x = nd[14]; const double * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { double * __restrict__ d = (out_b[34] + base); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[19] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[24] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[24]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[8]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[17]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { double * __restrict__ d = (out_b[38] + base); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { double * __restrict__ d = (out_b[17] + base); const double * __restrict__ x = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[32] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[33] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[37] = d; }
        { double * __restrict__ d = (out_b[41] + base); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[0]; const double * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[26]; const double * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[41] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const double * __restrict__ x = nd[38]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const double * __restrict__ x = nd[4]; const double * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const double * __restrict__ x = nd[38]; const double * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { double * __restrict__ d = (out_b[22] + base); const double * __restrict__ x = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[45] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[47] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[48] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[49] = d; }
        { double * __restrict__ d = (out_b[19] + base); const double * __restrict__ x = nd[31]; const double * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { double * __restrict__ d = (out_b[30] + base); const double * __restrict__ x = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { double * __restrict__ d = (out_b[40] + base); const double * __restrict__ x = nd[49]; const double * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (out_b[18] + base); const double * __restrict__ x = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[55] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[56] = d; }
        { double * __restrict__ d = (out_b[29] + base); const double * __restrict__ x = nd[25]; const double * __restrict__ y = nd[45];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (out_b[16] + base); const double * __restrict__ x = nd[19]; const double * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[58] = d; }
        { double * __restrict__ d = (out_b[20] + base); const double * __restrict__ x = nd[28]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        { double * __restrict__ d = (out_b[31] + base); const double * __restrict__ x = nd[23]; const double * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { double * __restrict__ d = (out_b[33] + base); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[61] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[35]; const double * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { double * __restrict__ d = (out_b[43] + base); const double * __restrict__ x = nd[57]; const double * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const double * __restrict__ x = nd[63]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[29]; const double * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[65] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const double * __restrict__ x = nd[64]; const double * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const double * __restrict__ x = nd[63]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { double * __restrict__ d = (out_b[39] + base); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { double * __restrict__ d = (out_b[25] + base); const double * __restrict__ x = nd[30]; const double * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { double * __restrict__ d = (out_b[36] + base); const double * __restrict__ x = nd[55]; const double * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[70] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const double * __restrict__ x = nd[70]; const double * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { double * __restrict__ d = (out_b[42] + base); const double * __restrict__ x = nd[71]; const double * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const double * __restrict__ x = nd[67]; const double * __restrict__ y = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const double * __restrict__ x = nd[73]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { double * __restrict__ d = (out_b[27] + base); const double * __restrict__ x = nd[37]; const double * __restrict__ y = nd[72];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[75] = d; }
        { double * __restrict__ d = (out_b[32] + base); const double * __restrict__ x = nd[56]; const double * __restrict__ y = nd[59];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[76] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const double * __restrict__ x = nd[33]; const double * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[76];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[78] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const double * __restrict__ x = nd[78]; const double * __restrict__ y = nd[71];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[79] = d; }
        { double * __restrict__ d = (out_b[45] + base); const double * __restrict__ x = nd[68]; const double * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[80] = d; }
        { double * __restrict__ d = (out_b[28] + base); const double * __restrict__ x = nd[9]; const double * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { double * __restrict__ d = (out_b[21] + base); const double * __restrict__ x = nd[80]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[77]; const double * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[83] = d; }
        { double * __restrict__ d = (out_b[24] + base); const double * __restrict__ x = nd[77]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const double * __restrict__ x = nd[42]; const double * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[85] = d; }
        { double * __restrict__ d = (out_b[35] + base); const double * __restrict__ x = nd[85];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[86] = d; }
        { double * __restrict__ d = (out_b[44] + base); const double * __restrict__ x = nd[86]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[85]; const double * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[88] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const double * __restrict__ x = nd[71]; const double * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const double * __restrict__ x = nd[34]; const double * __restrict__ y = nd[89];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[90] = d; }
        { double * __restrict__ d = (out_b[46] + base); const double * __restrict__ x = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[91] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[65]; const double * __restrict__ y = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { double * __restrict__ d = (out_b[47] + base); const double * __restrict__ x = nd[91]; const double * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const double * __restrict__ x = nd[66]; const double * __restrict__ y = nd[89];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[94]; const double * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[95] = d; }
        memcpy(out_b[4] + base, nd[14], tlen * sizeof(double));
        memcpy(out_b[6] + base, nd[7], tlen * sizeof(double));
        memcpy(out_b[8] + base, nd[15], tlen * sizeof(double));
        memcpy(out_b[11] + base, nd[6], tlen * sizeof(double));
        memcpy(out_b[12] + base, nd[0], tlen * sizeof(double));
        memcpy(out_b[13] + base, nd[1], tlen * sizeof(double));
        memcpy(out_b[23] + base, nd[9], tlen * sizeof(double));
        memcpy(out_b[26] + base, nd[8], tlen * sizeof(double));
    }
}
static inline void slp_wr3a_P_f64(
    double * const * __restrict__ in_b,
    double * const * __restrict__ out_b,
    double * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const double * __restrict__ nd[156];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        nd[16] = in_b[16] + base;
        nd[17] = in_b[17] + base;
        nd[18] = in_b[18] + base;
        nd[19] = in_b[19] + base;
        nd[20] = in_b[20] + base;
        nd[21] = in_b[21] + base;
        nd[22] = in_b[22] + base;
        nd[23] = in_b[23] + base;
        nd[24] = in_b[24] + base;
        nd[25] = in_b[25] + base;
        nd[26] = in_b[26] + base;
        nd[27] = in_b[27] + base;
        nd[28] = in_b[28] + base;
        nd[29] = in_b[29] + base;
        nd[30] = in_b[30] + base;
        nd[31] = in_b[31] + base;
        nd[32] = in_b[32] + base;
        nd[33] = in_b[33] + base;
        nd[34] = in_b[34] + base;
        nd[35] = in_b[35] + base;
        nd[36] = in_b[36] + base;
        nd[37] = in_b[37] + base;
        nd[38] = in_b[38] + base;
        nd[39] = in_b[39] + base;
        nd[40] = in_b[40] + base;
        nd[41] = in_b[41] + base;
        nd[42] = in_b[42] + base;
        nd[43] = in_b[43] + base;
        nd[44] = in_b[44] + base;
        nd[45] = in_b[45] + base;
        nd[46] = in_b[46] + base;
        nd[47] = in_b[47] + base;
        { double * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const double * __restrict__ x = nd[6]; const double * __restrict__ y = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const double * __restrict__ x = nd[49]; const double * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const double * __restrict__ x = nd[34]; const double * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const double * __restrict__ x = nd[51]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const double * __restrict__ x = nd[50]; const double * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const double * __restrict__ x = nd[52]; const double * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const double * __restrict__ x = nd[32]; const double * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const double * __restrict__ x = nd[20]; const double * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const double * __restrict__ x = nd[45]; const double * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const double * __restrict__ x = nd[57]; const double * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const double * __restrict__ x = nd[36]; const double * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const double * __restrict__ x = nd[59]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[60] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const double * __restrict__ x = nd[60]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const double * __restrict__ x = nd[1]; const double * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const double * __restrict__ x = nd[48]; const double * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[63] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const double * __restrict__ x = nd[13]; const double * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const double * __restrict__ x = nd[64]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[65] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const double * __restrict__ x = nd[62]; const double * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[66] = d; }
        { double * __restrict__ d = (out_b[9] + base); const double * __restrict__ x = nd[66]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[67] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const double * __restrict__ x = nd[56]; const double * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[68] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const double * __restrict__ x = nd[68]; const double * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[70] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const double * __restrict__ x = nd[70]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const double * __restrict__ x = nd[71]; const double * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const double * __restrict__ x = nd[27]; const double * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[73] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const double * __restrict__ x = nd[74]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[75] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const double * __restrict__ x = nd[44]; const double * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[76] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const double * __restrict__ x = nd[76]; const double * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[77] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const double * __restrict__ x = nd[21]; const double * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[78] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const double * __restrict__ x = nd[77]; const double * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[79] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const double * __restrict__ x = nd[5]; const double * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const double * __restrict__ x = nd[54]; const double * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const double * __restrict__ x = nd[82]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[83] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const double * __restrict__ x = nd[2]; const double * __restrict__ y = nd[80];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const double * __restrict__ x = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[85] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[86] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const double * __restrict__ x = nd[86]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const double * __restrict__ x = nd[87]; const double * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[88] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)40 * tlen); const double * __restrict__ x = nd[15]; const double * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[89] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)41 * tlen); const double * __restrict__ x = nd[89]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[90] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)42 * tlen); const double * __restrict__ x = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[91] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)43 * tlen); const double * __restrict__ x = nd[3]; const double * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)44 * tlen); const double * __restrict__ x = nd[39]; const double * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)45 * tlen); const double * __restrict__ x = nd[93]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)46 * tlen); const double * __restrict__ x = nd[62]; const double * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[95] = d; }
        { double * __restrict__ d = (out_b[8] + base); const double * __restrict__ x = nd[95]; const double * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[96] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)47 * tlen); const double * __restrict__ x = nd[56]; const double * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[97] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)48 * tlen); const double * __restrict__ x = nd[56]; const double * __restrict__ y = nd[85];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[98] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)49 * tlen); const double * __restrict__ x = nd[79]; const double * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[99] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)50 * tlen); const double * __restrict__ x = nd[73]; const double * __restrict__ y = nd[91];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[100] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)51 * tlen); const double * __restrict__ x = nd[99]; const double * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[101] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)52 * tlen); const double * __restrict__ x = nd[101];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[102] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)53 * tlen); const double * __restrict__ x = nd[72]; const double * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[103] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)54 * tlen); const double * __restrict__ x = nd[80]; const double * __restrict__ y = nd[94];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[104] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)55 * tlen); const double * __restrict__ x = nd[104]; const double * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[105] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)56 * tlen); const double * __restrict__ x = nd[43]; const double * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[106] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)57 * tlen); const double * __restrict__ x = nd[106]; const double * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[107] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)58 * tlen); const double * __restrict__ x = nd[107]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[108] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)59 * tlen); const double * __restrict__ x = nd[79]; const double * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[109] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)60 * tlen); const double * __restrict__ x = nd[109]; const double * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[110] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)61 * tlen); const double * __restrict__ x = nd[110];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5);
          nd[111] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)62 * tlen); const double * __restrict__ x = nd[111]; const double * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[112] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)63 * tlen); const double * __restrict__ x = nd[108]; const double * __restrict__ y = nd[112];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[113] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)64 * tlen); const double * __restrict__ x = nd[61]; const double * __restrict__ y = nd[102];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[114] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)65 * tlen); const double * __restrict__ x = nd[100]; const double * __restrict__ y = nd[94];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[115] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)66 * tlen); const double * __restrict__ x = nd[47]; const double * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[116] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)67 * tlen); const double * __restrict__ x = nd[116]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[117] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)68 * tlen); const double * __restrict__ x = nd[117]; const double * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[118] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)69 * tlen); const double * __restrict__ x = nd[12]; const double * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[119] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)70 * tlen); const double * __restrict__ x = nd[119]; const double * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[120] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)71 * tlen); const double * __restrict__ x = nd[120]; const double * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[121] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)72 * tlen); const double * __restrict__ x = nd[60]; const double * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[122] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)73 * tlen); const double * __restrict__ x = nd[23]; const double * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[123] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)74 * tlen); const double * __restrict__ x = nd[16]; const double * __restrict__ y = nd[123];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[124] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)75 * tlen); const double * __restrict__ x = nd[124]; const double * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[125] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)76 * tlen); const double * __restrict__ x = nd[65]; const double * __restrict__ y = nd[97];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[126] = d; }
        { double * __restrict__ d = (out_b[11] + base); const double * __restrict__ x = nd[126]; const double * __restrict__ y = nd[122];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[127] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)77 * tlen); const double * __restrict__ x = nd[108]; const double * __restrict__ y = nd[114];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[128] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)78 * tlen); const double * __restrict__ x = nd[72]; const double * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[129] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)79 * tlen); const double * __restrict__ x = nd[129]; const double * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[130] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)80 * tlen); const double * __restrict__ x = nd[99]; const double * __restrict__ y = nd[114];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[131] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)81 * tlen); const double * __restrict__ x = nd[118]; const double * __restrict__ y = nd[131];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[132] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)82 * tlen); const double * __restrict__ x = nd[11]; const double * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[133] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)83 * tlen); const double * __restrict__ x = nd[133]; const double * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[134] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)84 * tlen); const double * __restrict__ x = nd[134]; const double * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[135] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)85 * tlen); const double * __restrict__ x = nd[7]; const double * __restrict__ y = nd[112];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[136] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)86 * tlen); const double * __restrict__ x = nd[136]; const double * __restrict__ y = nd[118];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[137] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)87 * tlen); const double * __restrict__ x = nd[97]; const double * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[138] = d; }
        { double * __restrict__ d = (out_b[10] + base); const double * __restrict__ x = nd[122]; const double * __restrict__ y = nd[138];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[139] = d; }
        { double * __restrict__ d = (out_b[0] + base); const double * __restrict__ x = nd[130]; const double * __restrict__ y = nd[137];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[140] = d; }
        { double * __restrict__ d = (out_b[1] + base); const double * __restrict__ x = nd[103]; const double * __restrict__ y = nd[132];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[141] = d; }
        { double * __restrict__ d = (out_b[2] + base); const double * __restrict__ x = nd[113]; const double * __restrict__ y = nd[115];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[142] = d; }
        { double * __restrict__ d = (out_b[3] + base); const double * __restrict__ x = nd[128]; const double * __restrict__ y = nd[105];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[143] = d; }
        { double * __restrict__ d = (out_b[4] + base); const double * __restrict__ x = nd[121]; const double * __restrict__ y = nd[130];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[144] = d; }
        { double * __restrict__ d = (out_b[5] + base); const double * __restrict__ x = nd[132]; const double * __restrict__ y = nd[125];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[145] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)88 * tlen); const double * __restrict__ x = nd[135]; const double * __restrict__ y = nd[115];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[146] = d; }
        { double * __restrict__ d = (out_b[6] + base); const double * __restrict__ x = nd[146]; const double * __restrict__ y = nd[139];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[147] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)89 * tlen); const double * __restrict__ x = nd[88]; const double * __restrict__ y = nd[127];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[148] = d; }
        { double * __restrict__ d = (out_b[7] + base); const double * __restrict__ x = nd[148]; const double * __restrict__ y = nd[128];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[149] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)90 * tlen); const double * __restrict__ x = nd[137]; const double * __restrict__ y = nd[121];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[150] = d; }
        { double * __restrict__ d = (out_b[12] + base); const double * __restrict__ x = nd[150]; const double * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[151] = d; }
        { double * __restrict__ d = (tmp_tile + (size_t)91 * tlen); const double * __restrict__ x = nd[67]; const double * __restrict__ y = nd[103];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[152] = d; }
        { double * __restrict__ d = (out_b[13] + base); const double * __restrict__ x = nd[125]; const double * __restrict__ y = nd[152];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[153] = d; }
        { double * __restrict__ d = (out_b[14] + base); const double * __restrict__ x = nd[113]; const double * __restrict__ y = nd[135];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[154] = d; }
        { double * __restrict__ d = (out_b[15] + base); const double * __restrict__ x = nd[105]; const double * __restrict__ y = nd[88];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[155] = d; }
    }
}
static inline void mat_acc2335_L_f64(double * const * __restrict__ in_b, double * const * __restrict__ out_b, size_t Blen) {
    { double * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[1][k] + (2.0/1.0) * in_b[3][k] + (-2.0/1.0) * in_b[5][k] + (-2.0/1.0) * in_b[7][k];
      } }
    { double * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[0][k] + (-2.0/1.0) * in_b[2][k] + (-2.0/1.0) * in_b[4][k] + (-2.0/1.0) * in_b[6][k];
      } }
    { double * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] - in_b[5][k] + in_b[12][k] + in_b[13][k];
      } }
    { double * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[8][k] + (-2.0/1.0) * in_b[10][k] + (-2.0/1.0) * in_b[12][k] + (2.0/1.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] - in_b[2][k] + in_b[8][k] + in_b[10][k];
      } }
    { double * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[4][k] + in_b[5][k] + in_b[12][k] + in_b[13][k];
      } }
    { double * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k] - in_b[7][k] + in_b[14][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[2][k] + in_b[3][k] - in_b[10][k] + in_b[11][k];
      } }
    { double * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[4][k] + in_b[6][k] + in_b[12][k] + in_b[14][k];
      } }
    { double * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[0][k] - in_b[2][k] + in_b[8][k] - in_b[10][k];
      } }
    { double * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[8][k] + (-2.0/1.0) * in_b[9][k] + (2.0/1.0) * in_b[12][k] + (-2.0/1.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[2][k] + in_b[3][k] + in_b[10][k] + in_b[11][k];
      } }
    { double * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[1][k] + in_b[8][k] - in_b[9][k];
      } }
    { double * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] + in_b[5][k] - in_b[12][k] + in_b[13][k];
      } }
    { double * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[0][k] + (2.0/1.0) * in_b[2][k] + (-2.0/1.0) * in_b[4][k] + (-2.0/1.0) * in_b[6][k];
      } }
    { double * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[2][k] + in_b[8][k] - in_b[10][k];
      } }
    { double * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[0][k] + (2.0/1.0) * in_b[2][k] + (-2.0/1.0) * in_b[4][k] + (2.0/1.0) * in_b[6][k];
      } }
    { double * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[2][k] + (2.0/1.0) * in_b[3][k] + (2.0/1.0) * in_b[6][k] + (-2.0/1.0) * in_b[7][k];
      } }
    { double * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[9][k] + (-2.0/1.0) * in_b[11][k] + (-2.0/1.0) * in_b[13][k] + (2.0/1.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[0][k] + (2.0/1.0) * in_b[1][k] + (2.0/1.0) * in_b[4][k] + (2.0/1.0) * in_b[5][k];
      } }
    { double * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[9][k] + (-2.0/1.0) * in_b[11][k] + (2.0/1.0) * in_b[13][k] + (-2.0/1.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[2][k] + (2.0/1.0) * in_b[3][k] + (2.0/1.0) * in_b[6][k] + (2.0/1.0) * in_b[7][k];
      } }
    { double * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[8][k] + (2.0/1.0) * in_b[9][k] + (-2.0/1.0) * in_b[12][k] + (-2.0/1.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] - in_b[7][k] - in_b[13][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[2][k] + in_b[3][k] + in_b[10][k] - in_b[11][k];
      } }
    { double * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[7][k] + in_b[13][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] - in_b[3][k] + in_b[9][k] - in_b[11][k];
      } }
    { double * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[2][k] + (2.0/1.0) * in_b[3][k] + (-2.0/1.0) * in_b[6][k] + (-2.0/1.0) * in_b[7][k];
      } }
    { double * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[7][k] - in_b[13][k] - in_b[15][k];
      } }
    { double * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[9][k] + (2.0/1.0) * in_b[11][k] + (2.0/1.0) * in_b[13][k] + (2.0/1.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[10][k] + (2.0/1.0) * in_b[11][k] + (-2.0/1.0) * in_b[14][k] + (2.0/1.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[8][k] + (-2.0/1.0) * in_b[9][k] + (-2.0/1.0) * in_b[12][k] + (2.0/1.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[0][k] - in_b[3][k] - in_b[4][k] + in_b[7][k] - in_b[8][k] + (2.0/1.0) * in_b[9][k] - in_b[11][k] - in_b[12][k] + (2.0/1.0) * in_b[13][k] - in_b[15][k];
      } }
    { double * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[0][k] + (2.0/1.0) * in_b[2][k] + (-2.0/1.0) * in_b[4][k] + (-2.0/1.0) * in_b[5][k];
      } }
    { double * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[2][k] + in_b[3][k] - in_b[9][k] + in_b[11][k];
      } }
    { double * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[3][k] - in_b[4][k] + (-2.0/1.0) * in_b[5][k] - in_b[7][k] - in_b[8][k] + in_b[11][k] + in_b[12][k] + (2.0/1.0) * in_b[13][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[3][k] - in_b[4][k] + in_b[7][k] + in_b[8][k] + (-2.0/1.0) * in_b[9][k] + in_b[11][k] - in_b[12][k] + (2.0/1.0) * in_b[13][k] - in_b[15][k];
      } }
    { double * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] - in_b[2][k] + in_b[8][k] - in_b[9][k];
      } }
    { double * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k] - in_b[7][k] - in_b[13][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[8][k] + (-2.0/1.0) * in_b[10][k] + (-2.0/1.0) * in_b[12][k] + (-2.0/1.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[2][k] + (2.0/1.0) * in_b[3][k] + (-2.0/1.0) * in_b[5][k] + (-2.0/1.0) * in_b[7][k];
      } }
    { double * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] - in_b[6][k] - in_b[12][k] + in_b[13][k];
      } }
    { double * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (-2.0/1.0) * in_b[2][k] - in_b[3][k] + in_b[4][k] + (2.0/1.0) * in_b[6][k] + in_b[7][k] + in_b[8][k] - in_b[11][k] + in_b[12][k] - in_b[15][k];
      } }
    { double * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[10][k] + (2.0/1.0) * in_b[11][k] + (2.0/1.0) * in_b[13][k] + (2.0/1.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (2.0/1.0) * in_b[2][k] - in_b[3][k] - in_b[4][k] + in_b[7][k] + in_b[8][k] + (-2.0/1.0) * in_b[10][k] + in_b[11][k] - in_b[12][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (-2.0/1.0) * in_b[2][k] - in_b[3][k] - in_b[4][k] + (-2.0/1.0) * in_b[6][k] - in_b[7][k] + in_b[8][k] - in_b[11][k] - in_b[12][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (2.0/1.0) * in_b[2][k] - in_b[3][k] - in_b[4][k] + in_b[7][k] - in_b[8][k] + (2.0/1.0) * in_b[10][k] - in_b[11][k] + in_b[12][k] - in_b[15][k];
      } }
    { double * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[3][k] - in_b[4][k] + (-2.0/1.0) * in_b[5][k] - in_b[7][k] + in_b[8][k] - in_b[11][k] - in_b[12][k] + (-2.0/1.0) * in_b[13][k] - in_b[15][k];
      } }
}
static inline void mat_acc2335_R_f64(double * const * __restrict__ in_b, double * const * __restrict__ out_b, size_t Blen) {
    { double * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[7][k];
      } }
    { double * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[1][k] + (-1.0/2.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[7][k] + (1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] - in_b[2][k];
      } }
    { double * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k] + in_b[10][k];
      } }
    { double * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[0][k] + (1.0/2.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (-1.0/2.0) * in_b[8][k] + (1.0/2.0) * in_b[11][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[0][k] + (-1.0/2.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[7][k] + (1.0/2.0) * in_b[8][k] + (1.0/2.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[9][k] + in_b[10][k];
      } }
    { double * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[1][k] + (-1.0/2.0) * in_b[2][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (-1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[10][k] + (1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k] + in_b[11][k];
      } }
    { double * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] + in_b[2][k];
      } }
    { double * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[0][k] - in_b[2][k];
      } }
    { double * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[1][k] + (-1.0/2.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[6][k] + (-1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] + in_b[7][k];
      } }
    { double * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[0][k] + (1.0/2.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[7][k] + (-1.0/2.0) * in_b[8][k] + (-1.0/2.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] + in_b[3][k];
      } }
    { double * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[0][k] + (1.0/2.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (1.0/2.0) * in_b[8][k] + (-1.0/2.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[1][k] + (1.0/2.0) * in_b[3][k] + (1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[1][k] + (1.0/2.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (-1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[11][k] + (1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[12][k] + in_b[14][k];
      } }
    { double * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] - in_b[7][k];
      } }
    { double * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[0][k] + (1.0/2.0) * in_b[2][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (1.0/2.0) * in_b[8][k] + (-1.0/2.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[13][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[0][k] + (1.0/2.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (1.0/2.0) * in_b[8][k] + (1.0/2.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[1][k] + (-1.0/2.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (-1.0/2.0) * in_b[9][k] + (1.0/2.0) * in_b[10][k] + (1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[12][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[12][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[6][k];
      } }
    { double * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[1][k] + (1.0/2.0) * in_b[3][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[7][k] + (-1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[1][k] + (-1.0/2.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[0][k] + (-1.0/2.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[6][k] + (1.0/2.0) * in_b[8][k] + (-1.0/2.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k] - in_b[10][k];
      } }
    { double * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[0][k] + (-1.0/2.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (-1.0/2.0) * in_b[8][k] + (-1.0/2.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[0][k] - in_b[2][k] + (1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[8][k] + (-1.0/2.0) * in_b[12][k];
      } }
    { double * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (3.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (-3.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[2][k] + in_b[5][k] + (1.0/2.0) * in_b[6][k] + (1.0/2.0) * in_b[10][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (3.0/4.0) * in_b[1][k] + (-3.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[2][k] + (1.0/2.0) * in_b[6][k] + (-1.0/2.0) * in_b[10][k] + in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[0][k] + (1.0/2.0) * in_b[4][k] - in_b[7][k] + (1.0/2.0) * in_b[8][k] + (1.0/2.0) * in_b[12][k];
      } }
    { double * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/2.0) * in_b[1][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[9][k] - in_b[10][k] + (-1.0/2.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (-3.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-3.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[4][k] + (3.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (3.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[3][k] + (-1.0/2.0) * in_b[7][k] - in_b[8][k] + (-1.0/2.0) * in_b[11][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] + (1.0/2.0) * in_b[3][k] + (1.0/2.0) * in_b[7][k] + (-1.0/2.0) * in_b[11][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (-3.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (3.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (-1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k] + (-3.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (3.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/2.0) * in_b[1][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[9][k] + (-1.0/2.0) * in_b[13][k] + in_b[15][k];
      } }
    { double * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (3.0/4.0) * in_b[1][k] + (3.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (-3.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (-3.0/4.0) * in_b[15][k];
      } }
}
static inline void mat_acc2335_P_f64(double * const * __restrict__ in_b, double * const * __restrict__ out_b, size_t Blen) {
    { double * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] - in_b[12][k] + (1.0/4.0) * in_b[15][k] + (-1.0/4.0) * in_b[19][k] + (-1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[28][k] + (-1.0/4.0) * in_b[31][k] + (1.0/4.0) * in_b[32][k] + (-1.0/4.0) * in_b[33][k] + (1.0/4.0) * in_b[36][k] - in_b[37][k] + (-1.0/4.0) * in_b[40][k] + (1.0/4.0) * in_b[46][k] + (-1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[19][k] + (-1.0/4.0) * in_b[21][k] + (1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[27][k] + (-1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[33][k] + (-1.0/4.0) * in_b[35][k] + (-1.0/4.0) * in_b[40][k] + (-1.0/4.0) * in_b[42][k] + (1.0/4.0) * in_b[44][k] + (-1.0/4.0) * in_b[45][k];
      } }
    { double * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[18][k] + (-1.0/4.0) * in_b[19][k] + (-1.0/4.0) * in_b[20][k] + (1.0/4.0) * in_b[24][k] + (-1.0/4.0) * in_b[25][k] + in_b[26][k] + (1.0/4.0) * in_b[28][k] + (-1.0/4.0) * in_b[32][k] + (-1.0/4.0) * in_b[33][k] + in_b[34][k] + (1.0/4.0) * in_b[35][k] + (1.0/4.0) * in_b[36][k] + (1.0/4.0) * in_b[40][k] + (1.0/4.0) * in_b[44][k];
      } }
    { double * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k] + (-1.0/4.0) * in_b[19][k] + (1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[28][k] + (-1.0/4.0) * in_b[33][k] + (-1.0/4.0) * in_b[40][k] + (1.0/4.0) * in_b[42][k] + (-1.0/4.0) * in_b[45][k] + (-1.0/4.0) * in_b[46][k] + (-1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] - in_b[13][k] + (-1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[16][k] + (1.0/4.0) * in_b[17][k] + (-1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[28][k] + (-1.0/4.0) * in_b[31][k] + (-1.0/4.0) * in_b[32][k] + (-1.0/4.0) * in_b[33][k] + (-1.0/4.0) * in_b[35][k] + (1.0/4.0) * in_b[36][k] + (1.0/4.0) * in_b[40][k] + in_b[41][k] + (-1.0/4.0) * in_b[44][k];
      } }
    { double * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[16][k] + (-1.0/4.0) * in_b[17][k] + (-1.0/4.0) * in_b[21][k] + (1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (1.0/4.0) * in_b[27][k] + (-1.0/4.0) * in_b[28][k] + (-1.0/4.0) * in_b[33][k] + (-1.0/4.0) * in_b[40][k] + (1.0/4.0) * in_b[42][k] + (-1.0/4.0) * in_b[45][k] + (-1.0/4.0) * in_b[46][k] + (-1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[16][k] + (-1.0/4.0) * in_b[17][k] + (1.0/4.0) * in_b[18][k] + (1.0/4.0) * in_b[20][k] + in_b[23][k] + (1.0/4.0) * in_b[24][k] + (-1.0/4.0) * in_b[25][k] + (1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[32][k] + (-1.0/4.0) * in_b[33][k] + (1.0/4.0) * in_b[36][k] + in_b[38][k] + (-1.0/4.0) * in_b[40][k] + (-1.0/4.0) * in_b[46][k] + (1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k] + (-1.0/4.0) * in_b[16][k] + (-1.0/4.0) * in_b[17][k] + (1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[33][k] + (-1.0/4.0) * in_b[35][k] + (-1.0/4.0) * in_b[40][k] + (-1.0/4.0) * in_b[42][k] + (1.0/4.0) * in_b[44][k] + (-1.0/4.0) * in_b[45][k];
      } }
    { double * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[22][k] + (1.0/4.0) * in_b[24][k] + (-1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[29][k] + (-1.0/4.0) * in_b[31][k] + (1.0/4.0) * in_b[32][k] + (1.0/4.0) * in_b[36][k] + (1.0/4.0) * in_b[39][k] + (1.0/4.0) * in_b[43][k] + (1.0/4.0) * in_b[46][k] + (1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] - in_b[11][k] + (-1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[21][k] + (-1.0/4.0) * in_b[22][k] + (-1.0/4.0) * in_b[24][k] + (-1.0/4.0) * in_b[25][k] + (1.0/4.0) * in_b[27][k] + (-1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[29][k] - in_b[34][k] + (-1.0/4.0) * in_b[35][k] + (-1.0/4.0) * in_b[39][k] + (1.0/4.0) * in_b[42][k] + (1.0/4.0) * in_b[43][k] + (-1.0/4.0) * in_b[44][k] + (1.0/4.0) * in_b[45][k];
      } }
    { double * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[15][k] + (-1.0/4.0) * in_b[18][k] + (1.0/4.0) * in_b[20][k] + (1.0/4.0) * in_b[22][k] + (-1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (1.0/4.0) * in_b[28][k] + (-1.0/4.0) * in_b[29][k] + (1.0/4.0) * in_b[32][k] + (1.0/4.0) * in_b[35][k] + (-1.0/4.0) * in_b[36][k] + (1.0/4.0) * in_b[39][k] + (-1.0/4.0) * in_b[43][k] + (-1.0/4.0) * in_b[44][k];
      } }
    { double * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[22][k] + (-1.0/4.0) * in_b[24][k] + (-1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[29][k] + in_b[37][k] + (1.0/4.0) * in_b[39][k] + (1.0/4.0) * in_b[42][k] + (1.0/4.0) * in_b[43][k] + (-1.0/4.0) * in_b[45][k] + (-1.0/4.0) * in_b[46][k] + (1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[15][k] + (-1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (1.0/4.0) * in_b[28][k] + (-1.0/4.0) * in_b[30][k] + (1.0/4.0) * in_b[31][k] + (1.0/4.0) * in_b[32][k] + (1.0/4.0) * in_b[35][k] + (-1.0/4.0) * in_b[36][k] + (1.0/4.0) * in_b[39][k] + (-1.0/4.0) * in_b[43][k] + (-1.0/4.0) * in_b[44][k];
      } }
    { double * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[5][k] - in_b[6][k] + (-1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[15][k] + (-1.0/4.0) * in_b[21][k] + (1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (1.0/4.0) * in_b[27][k] + (1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[30][k] - in_b[38][k] + (1.0/4.0) * in_b[39][k] + (1.0/4.0) * in_b[42][k] + (1.0/4.0) * in_b[43][k] + (-1.0/4.0) * in_b[45][k] + (1.0/4.0) * in_b[46][k] + (-1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[18][k] + (1.0/4.0) * in_b[20][k] + (1.0/4.0) * in_b[24][k] + (-1.0/4.0) * in_b[25][k] + (-1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[30][k] + (1.0/4.0) * in_b[32][k] + (1.0/4.0) * in_b[36][k] + (1.0/4.0) * in_b[39][k] + (1.0/4.0) * in_b[43][k] + (1.0/4.0) * in_b[46][k] + (1.0/4.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[7][k] + in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k] + (1.0/4.0) * in_b[24][k] + (1.0/4.0) * in_b[25][k] + (1.0/4.0) * in_b[28][k] + (1.0/4.0) * in_b[30][k] + (1.0/4.0) * in_b[35][k] + (-1.0/4.0) * in_b[39][k] - in_b[41][k] + (1.0/4.0) * in_b[42][k] + (1.0/4.0) * in_b[43][k] + (1.0/4.0) * in_b[44][k] + (1.0/4.0) * in_b[45][k];
      } }
}
static inline void mat_wr3b_a56_L_f64(double * const * __restrict__ in_b, double * const * __restrict__ out_b, size_t Blen) {
    { double * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (-5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (-5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (-5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (-5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (-5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (-5.0/12.0) * in_b[3][k] + (1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[2][k] + (1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[9][k] + (-5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[6][k] + (-5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[10][k] + (1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[4][k] + (1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[8][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[12][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[1][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (1.0/2.0) * in_b[7][k] + (5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[13][k] + (1.0/2.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0/12.0) * in_b[0][k] + (5.0/12.0) * in_b[3][k] + (-1.0/2.0) * in_b[5][k] + (-1.0/2.0) * in_b[6][k] + (5.0/12.0) * in_b[9][k] + (5.0/12.0) * in_b[10][k] + (-1.0/2.0) * in_b[13][k] + (-1.0/2.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0/12.0) * in_b[1][k] + (-5.0/12.0) * in_b[2][k] + (-1.0/2.0) * in_b[4][k] + (-1.0/2.0) * in_b[7][k] + (-5.0/12.0) * in_b[8][k] + (-5.0/12.0) * in_b[11][k] + (-1.0/2.0) * in_b[12][k] + (-1.0/2.0) * in_b[15][k];
      } }
}
static inline void mat_wr3b_a56_R_f64(double * const * __restrict__ in_b, double * const * __restrict__ out_b, size_t Blen) {
    { double * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[12][k];
      } }
    { double * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[14][k];
      } }
    { double * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[7][k];
      } }
    { double * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (-1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[15][k];
      } }
    { double * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k];
      } }
    { double * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k];
      } }
    { double * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k];
      } }
    { double * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[1][k];
      } }
    { double * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (-1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k];
      } }
    { double * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[12][k];
      } }
    { double * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k];
      } }
    { double * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (-1.0/4.0) * in_b[7][k];
      } }
    { double * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[9][k];
      } }
    { double * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k];
      } }
    { double * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k];
      } }
    { double * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[6][k] + (-1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k];
      } }
    { double * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k];
      } }
    { double * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k] + in_b[8][k];
      } }
    { double * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[10][k] + (-1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[1][k] + (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[8][k] + (1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k];
      } }
    { double * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[14][k];
      } }
    { double * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[7][k] + in_b[9][k];
      } }
    { double * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (1.0/4.0) * in_b[3][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[14][k] + (-1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[9][k] + (-1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k];
      } }
    { double * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] - in_b[15][k];
      } }
    { double * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[4][k] + (1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[11][k] + (1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[1][k] + (-1.0/4.0) * in_b[3][k] + (1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[6][k] + (1.0/4.0) * in_b[8][k] + (-1.0/4.0) * in_b[10][k] + (1.0/4.0) * in_b[13][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[4][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[6][k] + (-1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[13][k] + (-1.0/4.0) * in_b[14][k] + (1.0/4.0) * in_b[15][k];
      } }
    { double * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (1.0/4.0) * in_b[7][k] + (-1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (-1.0/4.0) * in_b[14][k];
      } }
    { double * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0/4.0) * in_b[0][k] + (1.0/4.0) * in_b[2][k] + (-1.0/4.0) * in_b[5][k] + (-1.0/4.0) * in_b[7][k] + (1.0/4.0) * in_b[9][k] + (1.0/4.0) * in_b[11][k] + (-1.0/4.0) * in_b[12][k] + (1.0/4.0) * in_b[14][k];
      } }
}
static inline void mat_wr3b_a56_P_f64(double * const * __restrict__ in_b, double * const * __restrict__ out_b, size_t Blen) {
    { double * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (12.0/5.0) * in_b[0][k] + (6.0/5.0) * in_b[7][k] + (6.0/5.0) * in_b[9][k] + (-6.0/5.0) * in_b[15][k] + (-12.0/5.0) * in_b[16][k] + (12.0/5.0) * in_b[17][k] + (12.0/5.0) * in_b[19][k] + (6.0/5.0) * in_b[24][k] + (-12.0/5.0) * in_b[33][k] + (12.0/5.0) * in_b[40][k] + (-12.0/5.0) * in_b[44][k] + (-12.0/5.0) * in_b[46][k];
      } }
    { double * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-12.0/5.0) * in_b[0][k] + (-6.0/5.0) * in_b[2][k] + (6.0/5.0) * in_b[5][k] + (-12.0/5.0) * in_b[16][k] + (-12.0/5.0) * in_b[17][k] + (12.0/5.0) * in_b[19][k] + (6.0/5.0) * in_b[25][k] + (6.0/5.0) * in_b[28][k] + (-12.0/5.0) * in_b[33][k] + (-12.0/5.0) * in_b[35][k] + (-12.0/5.0) * in_b[40][k] + (-12.0/5.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (12.0/5.0) * in_b[3][k] + (6.0/5.0) * in_b[7][k] + (6.0/5.0) * in_b[9][k] + (6.0/5.0) * in_b[15][k] + (12.0/5.0) * in_b[22][k] + (-6.0/5.0) * in_b[24][k] + (12.0/5.0) * in_b[29][k] + (12.0/5.0) * in_b[30][k] + (12.0/5.0) * in_b[39][k] + (12.0/5.0) * in_b[43][k] + (12.0/5.0) * in_b[44][k] + (-12.0/5.0) * in_b[46][k];
      } }
    { double * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (6.0/5.0) * in_b[2][k] + (-12.0/5.0) * in_b[3][k] + (6.0/5.0) * in_b[5][k] + (-12.0/5.0) * in_b[22][k] + (6.0/5.0) * in_b[25][k] + (-6.0/5.0) * in_b[28][k] + (12.0/5.0) * in_b[29][k] + (12.0/5.0) * in_b[30][k] + (12.0/5.0) * in_b[35][k] + (-12.0/5.0) * in_b[39][k] + (12.0/5.0) * in_b[43][k] + (-12.0/5.0) * in_b[47][k];
      } }
    { double * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[0][k] - in_b[9][k] + in_b[11][k] + in_b[12][k] + in_b[15][k] + (2.0/1.0) * in_b[16][k] + (2.0/1.0) * in_b[21][k] + (2.0/1.0) * in_b[27][k] - in_b[32][k] + (2.0/1.0) * in_b[33][k] + in_b[34][k] + in_b[35][k] + in_b[36][k] - in_b[42][k] + in_b[44][k] - in_b[45][k] + in_b[46][k] + in_b[47][k];
      } }
    { double * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[0][k] - in_b[6][k] + in_b[13][k] + (2.0/1.0) * in_b[16][k] + (2.0/1.0) * in_b[21][k] + in_b[25][k] + (-2.0/1.0) * in_b[27][k] + in_b[28][k] + in_b[32][k] - in_b[35][k] + in_b[36][k] - in_b[38][k] + (-2.0/1.0) * in_b[40][k] + in_b[42][k] + in_b[44][k] - in_b[45][k] + in_b[46][k] - in_b[47][k];
      } }
    { double * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0/1.0) * in_b[3][k] - in_b[9][k] + (-2.0/1.0) * in_b[10][k] + in_b[11][k] - in_b[12][k] - in_b[15][k] + (2.0/1.0) * in_b[29][k] + (-2.0/1.0) * in_b[31][k] + in_b[32][k] + in_b[35][k] - in_b[36][k] - in_b[37][k] + (-2.0/1.0) * in_b[39][k] - in_b[42][k] - in_b[44][k] - in_b[45][k] + in_b[46][k] - in_b[47][k];
      } }
    { double * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[3][k] + in_b[6][k] + (-2.0/1.0) * in_b[10][k] + in_b[13][k] + in_b[25][k] - in_b[28][k] + (2.0/1.0) * in_b[29][k] + (2.0/1.0) * in_b[31][k] + in_b[32][k] + in_b[35][k] + in_b[36][k] + in_b[41][k] - in_b[42][k] + (2.0/1.0) * in_b[43][k] + in_b[44][k] + in_b[45][k] - in_b[46][k] - in_b[47][k];
      } }
    { double * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-12.0/5.0) * in_b[1][k] + (-6.0/5.0) * in_b[4][k] + (6.0/5.0) * in_b[11][k] + (-6.0/5.0) * in_b[12][k] + (12.0/5.0) * in_b[14][k] + (12.0/5.0) * in_b[21][k] + (-6.0/5.0) * in_b[26][k] + (12.0/5.0) * in_b[27][k] + (6.0/5.0) * in_b[34][k] + (-6.0/5.0) * in_b[37][k] + (-12.0/5.0) * in_b[42][k] + (-12.0/5.0) * in_b[45][k];
      } }
    { double * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-12.0/5.0) * in_b[1][k] + (-6.0/5.0) * in_b[6][k] + (6.0/5.0) * in_b[8][k] + (-6.0/5.0) * in_b[13][k] + (-12.0/5.0) * in_b[14][k] + (12.0/5.0) * in_b[21][k] + (-6.0/5.0) * in_b[23][k] + (-12.0/5.0) * in_b[27][k] + (-6.0/5.0) * in_b[38][k] + (-6.0/5.0) * in_b[41][k] + (12.0/5.0) * in_b[42][k] + (-12.0/5.0) * in_b[45][k];
      } }
    { double * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (6.0/5.0) * in_b[4][k] + (12.0/5.0) * in_b[10][k] + (6.0/5.0) * in_b[11][k] + (6.0/5.0) * in_b[12][k] + (-12.0/5.0) * in_b[18][k] + (-12.0/5.0) * in_b[20][k] + (-6.0/5.0) * in_b[26][k] + (12.0/5.0) * in_b[31][k] + (-12.0/5.0) * in_b[32][k] + (6.0/5.0) * in_b[34][k] + (12.0/5.0) * in_b[36][k] + (6.0/5.0) * in_b[37][k];
      } }
    { double * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (6.0/5.0) * in_b[6][k] + (6.0/5.0) * in_b[8][k] + (12.0/5.0) * in_b[10][k] + (-6.0/5.0) * in_b[13][k] + (12.0/5.0) * in_b[18][k] + (-12.0/5.0) * in_b[20][k] + (6.0/5.0) * in_b[23][k] + (-12.0/5.0) * in_b[31][k] + (-12.0/5.0) * in_b[32][k] + (-12.0/5.0) * in_b[36][k] + (6.0/5.0) * in_b[38][k] + (-6.0/5.0) * in_b[41][k];
      } }
    { double * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[1][k] + in_b[4][k] + in_b[7][k] + (-2.0/1.0) * in_b[14][k] + (2.0/1.0) * in_b[17][k] + (-2.0/1.0) * in_b[19][k] + in_b[24][k] - in_b[26][k] - in_b[32][k] + in_b[35][k] + in_b[36][k] + in_b[37][k] + (2.0/1.0) * in_b[40][k] + in_b[42][k] - in_b[44][k] + in_b[45][k] - in_b[46][k] + in_b[47][k];
      } }
    { double * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0/1.0) * in_b[1][k] + in_b[2][k] - in_b[5][k] - in_b[8][k] + (2.0/1.0) * in_b[14][k] + (-2.0/1.0) * in_b[17][k] + (-2.0/1.0) * in_b[19][k] - in_b[23][k] + in_b[32][k] + (2.0/1.0) * in_b[33][k] + in_b[35][k] + in_b[36][k] + in_b[41][k] - in_b[42][k] + in_b[44][k] + in_b[45][k] + in_b[46][k] + in_b[47][k];
      } }
    { double * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] + in_b[7][k] + (-2.0/1.0) * in_b[18][k] + (-2.0/1.0) * in_b[20][k] + (-2.0/1.0) * in_b[22][k] - in_b[24][k] - in_b[26][k] + (2.0/1.0) * in_b[30][k] - in_b[32][k] + in_b[34][k] + in_b[35][k] + in_b[36][k] - in_b[42][k] + (2.0/1.0) * in_b[43][k] + in_b[44][k] - in_b[45][k] - in_b[46][k] - in_b[47][k];
      } }
    { double * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[2][k] - in_b[5][k] - in_b[8][k] + (2.0/1.0) * in_b[18][k] + (-2.0/1.0) * in_b[20][k] + (2.0/1.0) * in_b[22][k] + in_b[23][k] + (2.0/1.0) * in_b[30][k] - in_b[32][k] - in_b[35][k] - in_b[36][k] + in_b[38][k] + (2.0/1.0) * in_b[39][k] - in_b[42][k] + in_b[44][k] + in_b[45][k] - in_b[46][k] + in_b[47][k];
      } }
}
static inline void slp_can204_L_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[73];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[16] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[19] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[22] = d; }
        { float * __restrict__ d = (out_b[28] + base); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { float * __restrict__ d = (out_b[42] + base); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { float * __restrict__ d = (out_b[36] + base); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { float * __restrict__ d = (out_b[45] + base); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { float * __restrict__ d = (out_b[22] + base); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[31] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[29]; const float * __restrict__ y = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { float * __restrict__ d = (out_b[27] + base); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[33] = d; }
        { float * __restrict__ d = (out_b[21] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[37] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { float * __restrict__ d = (out_b[43] + base); const float * __restrict__ x = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[39] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[40] = d; }
        { float * __restrict__ d = (out_b[37] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[35]; const float * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[41]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[45] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[41]; const float * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { float * __restrict__ d = (out_b[39] + base); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[45];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { float * __restrict__ d = (out_b[33] + base); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { float * __restrict__ d = (out_b[24] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { float * __restrict__ d = (out_b[20] + base); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[54] = d; }
        { float * __restrict__ d = (out_b[34] + base); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { float * __restrict__ d = (out_b[32] + base); const float * __restrict__ x = nd[40]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { float * __restrict__ d = (out_b[16] + base); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (out_b[18] + base); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        { float * __restrict__ d = (out_b[31] + base); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[60] = d; }
        { float * __restrict__ d = (out_b[44] + base); const float * __restrict__ x = nd[40]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[61] = d; }
        { float * __restrict__ d = (out_b[47] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[62] = d; }
        { float * __restrict__ d = (out_b[26] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { float * __restrict__ d = (out_b[46] + base); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[64] = d; }
        { float * __restrict__ d = (out_b[17] + base); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[40]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[67] = d; }
        { float * __restrict__ d = (out_b[19] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[68] = d; }
        { float * __restrict__ d = (out_b[38] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[69] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[46]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { float * __restrict__ d = (out_b[29] + base); const float * __restrict__ x = nd[46]; const float * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        memcpy(out_b[7] + base, nd[11], tlen * sizeof(float));
        memcpy(out_b[9] + base, nd[13], tlen * sizeof(float));
        memcpy(out_b[12] + base, nd[14], tlen * sizeof(float));
        memcpy(out_b[15] + base, nd[15], tlen * sizeof(float));
        memcpy(out_b[23] + base, nd[6], tlen * sizeof(float));
        memcpy(out_b[25] + base, nd[1], tlen * sizeof(float));
        memcpy(out_b[30] + base, nd[7], tlen * sizeof(float));
        memcpy(out_b[35] + base, nd[8], tlen * sizeof(float));
        memcpy(out_b[40] + base, nd[12], tlen * sizeof(float));
        memcpy(out_b[41] + base, nd[3], tlen * sizeof(float));
    }
}
static inline void slp_can204_R_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[73];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[17] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (out_b[26] + base); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { float * __restrict__ d = (out_b[29] + base); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { float * __restrict__ d = (out_b[22] + base); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { float * __restrict__ d = (out_b[36] + base); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { float * __restrict__ d = (out_b[42] + base); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (out_b[20] + base); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[31] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { float * __restrict__ d = (out_b[16] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { float * __restrict__ d = (out_b[18] + base); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[34] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[32]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { float * __restrict__ d = (out_b[43] + base); const float * __restrict__ x = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[39] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[41] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[35]; const float * __restrict__ y = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[28]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { float * __restrict__ d = (out_b[37] + base); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { float * __restrict__ d = (out_b[34] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { float * __restrict__ d = (out_b[24] + base); const float * __restrict__ x = nd[14]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { float * __restrict__ d = (out_b[33] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { float * __restrict__ d = (out_b[45] + base); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[49]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[49]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (out_b[39] + base); const float * __restrict__ x = nd[32]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { float * __restrict__ d = (out_b[41] + base); const float * __restrict__ x = nd[40]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { float * __restrict__ d = (out_b[27] + base); const float * __restrict__ x = nd[34]; const float * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (out_b[21] + base); const float * __restrict__ x = nd[49]; const float * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[58] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { float * __restrict__ d = (out_b[31] + base); const float * __restrict__ x = nd[34]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { float * __restrict__ d = (out_b[30] + base); const float * __restrict__ x = nd[55]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { float * __restrict__ d = (out_b[47] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { float * __restrict__ d = (out_b[25] + base); const float * __restrict__ x = nd[57]; const float * __restrict__ y = nd[43];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { float * __restrict__ d = (out_b[35] + base); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[65] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[58]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { float * __restrict__ d = (out_b[19] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { float * __restrict__ d = (out_b[38] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[46]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { float * __restrict__ d = (out_b[28] + base); const float * __restrict__ x = nd[67]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { float * __restrict__ d = (out_b[23] + base); const float * __restrict__ x = nd[67]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        memcpy(out_b[5] + base, nd[13], tlen * sizeof(float));
        memcpy(out_b[9] + base, nd[7], tlen * sizeof(float));
        memcpy(out_b[12] + base, nd[11], tlen * sizeof(float));
        memcpy(out_b[13] + base, nd[8], tlen * sizeof(float));
        memcpy(out_b[15] + base, nd[15], tlen * sizeof(float));
        memcpy(out_b[17] + base, nd[1], tlen * sizeof(float));
        memcpy(out_b[32] + base, nd[14], tlen * sizeof(float));
        memcpy(out_b[40] + base, nd[3], tlen * sizeof(float));
        memcpy(out_b[44] + base, nd[12], tlen * sizeof(float));
        memcpy(out_b[46] + base, nd[6], tlen * sizeof(float));
    }
}
static inline void slp_can204_P_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[138];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        nd[16] = in_b[16] + base;
        nd[17] = in_b[17] + base;
        nd[18] = in_b[18] + base;
        nd[19] = in_b[19] + base;
        nd[20] = in_b[20] + base;
        nd[21] = in_b[21] + base;
        nd[22] = in_b[22] + base;
        nd[23] = in_b[23] + base;
        nd[24] = in_b[24] + base;
        nd[25] = in_b[25] + base;
        nd[26] = in_b[26] + base;
        nd[27] = in_b[27] + base;
        nd[28] = in_b[28] + base;
        nd[29] = in_b[29] + base;
        nd[30] = in_b[30] + base;
        nd[31] = in_b[31] + base;
        nd[32] = in_b[32] + base;
        nd[33] = in_b[33] + base;
        nd[34] = in_b[34] + base;
        nd[35] = in_b[35] + base;
        nd[36] = in_b[36] + base;
        nd[37] = in_b[37] + base;
        nd[38] = in_b[38] + base;
        nd[39] = in_b[39] + base;
        nd[40] = in_b[40] + base;
        nd[41] = in_b[41] + base;
        nd[42] = in_b[42] + base;
        nd[43] = in_b[43] + base;
        nd[44] = in_b[44] + base;
        nd[45] = in_b[45] + base;
        nd[46] = in_b[46] + base;
        nd[47] = in_b[47] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[50] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[51]; const float * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[56] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[23]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[56]; const float * __restrict__ y = nd[59];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[60] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[34]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[64] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[66] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const float * __restrict__ x = nd[46]; const float * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const float * __restrict__ x = nd[29]; const float * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[69] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const float * __restrict__ x = nd[65]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const float * __restrict__ x = nd[71]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const float * __restrict__ x = nd[59]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const float * __restrict__ x = nd[73]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[75] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[75]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[76] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const float * __restrict__ x = nd[24]; const float * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[78] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const float * __restrict__ x = nd[68]; const float * __restrict__ y = nd[72];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[79] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const float * __restrict__ x = nd[72]; const float * __restrict__ y = nd[70];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const float * __restrict__ x = nd[80]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[83] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const float * __restrict__ x = nd[28]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[85] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const float * __restrict__ x = nd[85]; const float * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[86] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const float * __restrict__ x = nd[87]; const float * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[88] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)40 * tlen); const float * __restrict__ x = nd[14]; const float * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)41 * tlen); const float * __restrict__ x = nd[89]; const float * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[90] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)42 * tlen); const float * __restrict__ x = nd[90]; const float * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[91] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)43 * tlen); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[91];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[92] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)44 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[91];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[93] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)45 * tlen); const float * __restrict__ x = nd[93]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[94] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)46 * tlen); const float * __restrict__ x = nd[81]; const float * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[95] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)47 * tlen); const float * __restrict__ x = nd[95]; const float * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[96] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)48 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[97] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)49 * tlen); const float * __restrict__ x = nd[97]; const float * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[98] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)50 * tlen); const float * __restrict__ x = nd[86]; const float * __restrict__ y = nd[94];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[99] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)51 * tlen); const float * __restrict__ x = nd[92]; const float * __restrict__ y = nd[88];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[100] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[92]; const float * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[101] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[86]; const float * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[102] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)52 * tlen); const float * __restrict__ x = nd[82]; const float * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[103] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[83]; const float * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[104] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[88]; const float * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[105] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)53 * tlen); const float * __restrict__ x = nd[69]; const float * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[106] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)54 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[107] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)55 * tlen); const float * __restrict__ x = nd[107]; const float * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[108] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[108]; const float * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[109] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[98]; const float * __restrict__ y = nd[82];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[110] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)56 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[111] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)57 * tlen); const float * __restrict__ x = nd[111]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[112] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)58 * tlen); const float * __restrict__ x = nd[112]; const float * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[113] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[113]; const float * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[114] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)59 * tlen); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[115] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)60 * tlen); const float * __restrict__ x = nd[115]; const float * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[116] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)61 * tlen); const float * __restrict__ x = nd[116]; const float * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[117] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)62 * tlen); const float * __restrict__ x = nd[117]; const float * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[118] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[118]; const float * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[119] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[94]; const float * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[120] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)63 * tlen); const float * __restrict__ x = nd[32]; const float * __restrict__ y = nd[68];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[121] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)64 * tlen); const float * __restrict__ x = nd[121]; const float * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[122] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[122]; const float * __restrict__ y = nd[99];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[123] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)65 * tlen); const float * __restrict__ x = nd[70]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[124] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)66 * tlen); const float * __restrict__ x = nd[124]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[125] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[125]; const float * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[126] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)67 * tlen); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[127] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)68 * tlen); const float * __restrict__ x = nd[127]; const float * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[128] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[128]; const float * __restrict__ y = nd[103];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[129] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)69 * tlen); const float * __restrict__ x = nd[38]; const float * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[130] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)70 * tlen); const float * __restrict__ x = nd[130]; const float * __restrict__ y = nd[103];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[131] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[131]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[132] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)71 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[99];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[133] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)72 * tlen); const float * __restrict__ x = nd[133]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[134] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[134]; const float * __restrict__ y = nd[106];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[135] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)73 * tlen); const float * __restrict__ x = nd[74]; const float * __restrict__ y = nd[106];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[136] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[136]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[137] = d; }
    }
}
static inline void slp_wr1_Lalt_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[60];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { float * __restrict__ d = (out_b[24] + base); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { float * __restrict__ d = (out_b[16] + base); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { float * __restrict__ d = (out_b[31] + base); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[22] = d; }
        { float * __restrict__ d = (out_b[19] + base); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { float * __restrict__ d = (out_b[25] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { float * __restrict__ d = (out_b[35] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[26] = d; }
        { float * __restrict__ d = (out_b[42] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (out_b[46] + base); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { float * __restrict__ d = (out_b[17] + base); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[32] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { float * __restrict__ d = (out_b[38] + base); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[34] = d; }
        { float * __restrict__ d = (out_b[26] + base); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { float * __restrict__ d = (out_b[34] + base); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { float * __restrict__ d = (out_b[37] + base); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
        { float * __restrict__ d = (out_b[36] + base); const float * __restrict__ x = nd[33]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[42] = d; }
        { float * __restrict__ d = (out_b[45] + base); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[45] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[47] = d; }
        { float * __restrict__ d = (out_b[41] + base); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[50] = d; }
        { float * __restrict__ d = (out_b[32] + base); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { float * __restrict__ d = (out_b[44] + base); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[54] = d; }
        { float * __restrict__ d = (out_b[29] + base); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[53]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { float * __restrict__ d = (out_b[40] + base); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        memcpy(out_b[1] + base, nd[0], tlen * sizeof(float));
        memcpy(out_b[5] + base, nd[1], tlen * sizeof(float));
        memcpy(out_b[7] + base, nd[2], tlen * sizeof(float));
        memcpy(out_b[8] + base, nd[3], tlen * sizeof(float));
        memcpy(out_b[18] + base, nd[4], tlen * sizeof(float));
        memcpy(out_b[20] + base, nd[5], tlen * sizeof(float));
        memcpy(out_b[21] + base, nd[6], tlen * sizeof(float));
        memcpy(out_b[22] + base, nd[7], tlen * sizeof(float));
        memcpy(out_b[23] + base, nd[8], tlen * sizeof(float));
        memcpy(out_b[27] + base, nd[9], tlen * sizeof(float));
        memcpy(out_b[28] + base, nd[10], tlen * sizeof(float));
        memcpy(out_b[30] + base, nd[11], tlen * sizeof(float));
        memcpy(out_b[33] + base, nd[12], tlen * sizeof(float));
        memcpy(out_b[39] + base, nd[13], tlen * sizeof(float));
        memcpy(out_b[43] + base, nd[14], tlen * sizeof(float));
        memcpy(out_b[47] + base, nd[15], tlen * sizeof(float));
    }
}
static inline void slp_wr1_Ralt_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[60];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { float * __restrict__ d = (out_b[37] + base); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { float * __restrict__ d = (out_b[33] + base); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { float * __restrict__ d = (out_b[27] + base); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { float * __restrict__ d = (out_b[31] + base); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[22] = d; }
        { float * __restrict__ d = (out_b[19] + base); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { float * __restrict__ d = (out_b[46] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { float * __restrict__ d = (out_b[17] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[26] = d; }
        { float * __restrict__ d = (out_b[36] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (out_b[25] + base); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { float * __restrict__ d = (out_b[26] + base); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { float * __restrict__ d = (out_b[35] + base); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[32] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[33] = d; }
        { float * __restrict__ d = (out_b[38] + base); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { float * __restrict__ d = (out_b[20] + base); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { float * __restrict__ d = (out_b[39] + base); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
        { float * __restrict__ d = (out_b[42] + base); const float * __restrict__ x = nd[41]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (out_b[22] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[45] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[47] = d; }
        { float * __restrict__ d = (out_b[32] + base); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[49] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[50] = d; }
        { float * __restrict__ d = (out_b[41] + base); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { float * __restrict__ d = (out_b[30] + base); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[54] = d; }
        { float * __restrict__ d = (out_b[28] + base); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[53]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { float * __restrict__ d = (out_b[40] + base); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (out_b[23] + base); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        memcpy(out_b[2] + base, nd[7], tlen * sizeof(float));
        memcpy(out_b[3] + base, nd[3], tlen * sizeof(float));
        memcpy(out_b[4] + base, nd[5], tlen * sizeof(float));
        memcpy(out_b[5] + base, nd[2], tlen * sizeof(float));
        memcpy(out_b[7] + base, nd[1], tlen * sizeof(float));
        memcpy(out_b[13] + base, nd[8], tlen * sizeof(float));
        memcpy(out_b[16] + base, nd[9], tlen * sizeof(float));
        memcpy(out_b[18] + base, nd[6], tlen * sizeof(float));
        memcpy(out_b[21] + base, nd[4], tlen * sizeof(float));
        memcpy(out_b[24] + base, nd[12], tlen * sizeof(float));
        memcpy(out_b[29] + base, nd[10], tlen * sizeof(float));
        memcpy(out_b[34] + base, nd[13], tlen * sizeof(float));
        memcpy(out_b[43] + base, nd[14], tlen * sizeof(float));
        memcpy(out_b[44] + base, nd[11], tlen * sizeof(float));
        memcpy(out_b[45] + base, nd[0], tlen * sizeof(float));
        memcpy(out_b[47] + base, nd[15], tlen * sizeof(float));
    }
}
static inline void slp_wr1_Palt_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[128];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        nd[16] = in_b[16] + base;
        nd[17] = in_b[17] + base;
        nd[18] = in_b[18] + base;
        nd[19] = in_b[19] + base;
        nd[20] = in_b[20] + base;
        nd[21] = in_b[21] + base;
        nd[22] = in_b[22] + base;
        nd[23] = in_b[23] + base;
        nd[24] = in_b[24] + base;
        nd[25] = in_b[25] + base;
        nd[26] = in_b[26] + base;
        nd[27] = in_b[27] + base;
        nd[28] = in_b[28] + base;
        nd[29] = in_b[29] + base;
        nd[30] = in_b[30] + base;
        nd[31] = in_b[31] + base;
        nd[32] = in_b[32] + base;
        nd[33] = in_b[33] + base;
        nd[34] = in_b[34] + base;
        nd[35] = in_b[35] + base;
        nd[36] = in_b[36] + base;
        nd[37] = in_b[37] + base;
        nd[38] = in_b[38] + base;
        nd[39] = in_b[39] + base;
        nd[40] = in_b[40] + base;
        nd[41] = in_b[41] + base;
        nd[42] = in_b[42] + base;
        nd[43] = in_b[43] + base;
        nd[44] = in_b[44] + base;
        nd[45] = in_b[45] + base;
        nd[46] = in_b[46] + base;
        nd[47] = in_b[47] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[48] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[46]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[49]; const float * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[57] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[28]; const float * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[58] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[59]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[24]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[64] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[35]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[35]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const float * __restrict__ x = nd[29]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const float * __restrict__ x = nd[62]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const float * __restrict__ x = nd[32]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[71] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const float * __restrict__ x = nd[64]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const float * __restrict__ x = nd[65]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const float * __restrict__ x = nd[74]; const float * __restrict__ y = nd[72];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[75] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[76] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[68];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const float * __restrict__ x = nd[70]; const float * __restrict__ y = nd[68];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[78] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[79] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const float * __restrict__ x = nd[75]; const float * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[38]; const float * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const float * __restrict__ x = nd[38]; const float * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const float * __restrict__ x = nd[55]; const float * __restrict__ y = nd[76];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[83] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const float * __restrict__ x = nd[83]; const float * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[85] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const float * __restrict__ x = nd[82]; const float * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[86] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const float * __restrict__ x = nd[80]; const float * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[87] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[71]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[88] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const float * __restrict__ x = nd[86]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const float * __restrict__ x = nd[86]; const float * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[90] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[58]; const float * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[91] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)40 * tlen); const float * __restrict__ x = nd[90]; const float * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)41 * tlen); const float * __restrict__ x = nd[67]; const float * __restrict__ y = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)42 * tlen); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)43 * tlen); const float * __restrict__ x = nd[93]; const float * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[95] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)44 * tlen); const float * __restrict__ x = nd[89]; const float * __restrict__ y = nd[59];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[96] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)45 * tlen); const float * __restrict__ x = nd[93]; const float * __restrict__ y = nd[89];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[97] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)46 * tlen); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[97];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[98] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)47 * tlen); const float * __restrict__ x = nd[97]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[99] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)48 * tlen); const float * __restrict__ x = nd[61]; const float * __restrict__ y = nd[87];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[100] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)49 * tlen); const float * __restrict__ x = nd[85]; const float * __restrict__ y = nd[87];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[101] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)50 * tlen); const float * __restrict__ x = nd[96]; const float * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[102] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)51 * tlen); const float * __restrict__ x = nd[96]; const float * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[103] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)52 * tlen); const float * __restrict__ x = nd[33]; const float * __restrict__ y = nd[101];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[104] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)53 * tlen); const float * __restrict__ x = nd[103]; const float * __restrict__ y = nd[101];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[105] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)54 * tlen); const float * __restrict__ x = nd[77]; const float * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[106] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)55 * tlen); const float * __restrict__ x = nd[102]; const float * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[107] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)56 * tlen); const float * __restrict__ x = nd[95]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[108] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)57 * tlen); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[109] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[107]; const float * __restrict__ y = nd[108];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[110] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)58 * tlen); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[107];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[111] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[106]; const float * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[112] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[98]; const float * __restrict__ y = nd[106];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[113] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)59 * tlen); const float * __restrict__ x = nd[111]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[114] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[40]; const float * __restrict__ y = nd[111];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[115] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[104]; const float * __restrict__ y = nd[99];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[116] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[104]; const float * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[117] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[56]; const float * __restrict__ y = nd[109];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[118] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)60 * tlen); const float * __restrict__ x = nd[80]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[119] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)61 * tlen); const float * __restrict__ x = nd[100]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[120] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[121] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)62 * tlen); const float * __restrict__ x = nd[105]; const float * __restrict__ y = nd[119];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[122] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)63 * tlen); const float * __restrict__ x = nd[76]; const float * __restrict__ y = nd[119];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[123] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[114]; const float * __restrict__ y = nd[123];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[124] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[123]; const float * __restrict__ y = nd[120];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[125] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[94]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[126] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[122]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[127] = d; }
    }
}
static inline void slp_wr1_Lcob_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[57];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[14]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[16] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[19] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[22] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[24] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[26] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[27] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[28]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[23]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[37] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[38]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[41] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[41]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[42] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[48] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const float * __restrict__ x = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (2.0f);
          nd[50] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const float * __restrict__ x = nd[51]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const float * __restrict__ x = nd[53]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[55]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        memcpy(out_b[2] + base, nd[11], tlen * sizeof(float));
        memcpy(out_b[8] + base, nd[6], tlen * sizeof(float));
        memcpy(out_b[11] + base, nd[7], tlen * sizeof(float));
    }
}
static inline void slp_wr1_Rcob_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[57];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[19] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[22] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[24] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[28]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[23]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[36] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[38]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[40] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[41] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const float * __restrict__ x = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (2.0f);
          nd[50] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const float * __restrict__ x = nd[51]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const float * __restrict__ x = nd[53]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[55] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[55]; const float * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[56] = d; }
        memcpy(out_b[2] + base, nd[13], tlen * sizeof(float));
        memcpy(out_b[8] + base, nd[8], tlen * sizeof(float));
        memcpy(out_b[11] + base, nd[12], tlen * sizeof(float));
    }
}
static inline void slp_wr1_Pcob_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[42];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[17] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[14]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[19] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[24] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[25] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[33] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[34] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[37] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[29]; const float * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[5];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[41] = d; }
    }
}
static inline void slp_wr3a_L_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[95];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[16] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[19] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[2];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[20] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[23] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[24] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[22]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[28] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[29] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[30] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[32] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[33] = d; }
        { float * __restrict__ d = (out_b[31] + base); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[32]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[35] = d; }
        { float * __restrict__ d = (out_b[22] + base); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[36] = d; }
        { float * __restrict__ d = (out_b[36] + base); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[37] = d; }
        { float * __restrict__ d = (out_b[18] + base); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[38] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[41] = d; }
        { float * __restrict__ d = (out_b[39] + base); const float * __restrict__ x = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[42] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const float * __restrict__ x = nd[33]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[45] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[46] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[47] = d; }
        { float * __restrict__ d = (out_b[38] + base); const float * __restrict__ x = nd[45];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[48] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { float * __restrict__ d = (out_b[23] + base); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { float * __restrict__ d = (out_b[28] + base); const float * __restrict__ x = nd[35]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[52] = d; }
        { float * __restrict__ d = (out_b[35] + base); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { float * __restrict__ d = (out_b[16] + base); const float * __restrict__ x = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[56] = d; }
        { float * __restrict__ d = (out_b[45] + base); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (out_b[19] + base); const float * __restrict__ x = nd[18]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { float * __restrict__ d = (out_b[21] + base); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { float * __restrict__ d = (out_b[33] + base); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { float * __restrict__ d = (out_b[47] + base); const float * __restrict__ x = nd[57]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { float * __restrict__ d = (out_b[25] + base); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[57];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[61]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[65] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[66] = d; }
        { float * __restrict__ d = (out_b[41] + base); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[67];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { float * __restrict__ d = (out_b[37] + base); const float * __restrict__ x = nd[69]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[70] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[70]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[70]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const float * __restrict__ x = nd[70]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { float * __restrict__ d = (out_b[34] + base); const float * __restrict__ x = nd[60]; const float * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[74] = d; }
        { float * __restrict__ d = (out_b[40] + base); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[75] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[76] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { float * __restrict__ d = (out_b[26] + base); const float * __restrict__ x = nd[74]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[78] = d; }
        { float * __restrict__ d = (out_b[27] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[76];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[79] = d; }
        { float * __restrict__ d = (out_b[42] + base); const float * __restrict__ x = nd[79]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { float * __restrict__ d = (out_b[17] + base); const float * __restrict__ x = nd[75]; const float * __restrict__ y = nd[44];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[81] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[23]; const float * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[80];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[83] = d; }
        { float * __restrict__ d = (out_b[43] + base); const float * __restrict__ x = nd[67]; const float * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { float * __restrict__ d = (out_b[44] + base); const float * __restrict__ x = nd[80]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[85] = d; }
        { float * __restrict__ d = (out_b[24] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[85];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[86] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[85]; const float * __restrict__ y = nd[43];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { float * __restrict__ d = (out_b[29] + base); const float * __restrict__ x = nd[84]; const float * __restrict__ y = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[88] = d; }
        { float * __restrict__ d = (out_b[30] + base); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { float * __restrict__ d = (out_b[46] + base); const float * __restrict__ x = nd[82]; const float * __restrict__ y = nd[43];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[90] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[82];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[91] = d; }
        { float * __restrict__ d = (out_b[32] + base); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { float * __restrict__ d = (out_b[20] + base); const float * __restrict__ x = nd[10]; const float * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
    }
}
static inline void slp_wr3a_R_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[96];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        { float * __restrict__ d = (out_b[37] + base); const float * __restrict__ x = nd[14]; const float * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[16] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[17] = d; }
        { float * __restrict__ d = (out_b[34] + base); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[18] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[19] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[20] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[21] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[22] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[3];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[23] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[24] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[25] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[15];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[26] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[24]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[27] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[8]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[28] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[17]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[29] = d; }
        { float * __restrict__ d = (out_b[38] + base); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[30] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[12];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[31] = d; }
        { float * __restrict__ d = (out_b[17] + base); const float * __restrict__ x = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[32] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[33] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[34] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[35] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[36] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[27];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[37] = d; }
        { float * __restrict__ d = (out_b[41] + base); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[1];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[38] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[36];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[39] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[0]; const float * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[40] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[26]; const float * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[41] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const float * __restrict__ x = nd[38]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[42] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const float * __restrict__ x = nd[4]; const float * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[43] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const float * __restrict__ x = nd[38]; const float * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[44] = d; }
        { float * __restrict__ d = (out_b[22] + base); const float * __restrict__ x = nd[39];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[45] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[46] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[47] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[48] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[49] = d; }
        { float * __restrict__ d = (out_b[19] + base); const float * __restrict__ x = nd[31]; const float * __restrict__ y = nd[49];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { float * __restrict__ d = (out_b[30] + base); const float * __restrict__ x = nd[47];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[53] = d; }
        { float * __restrict__ d = (out_b[40] + base); const float * __restrict__ x = nd[49]; const float * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (out_b[18] + base); const float * __restrict__ x = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[55] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[56] = d; }
        { float * __restrict__ d = (out_b[29] + base); const float * __restrict__ x = nd[25]; const float * __restrict__ y = nd[45];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (out_b[16] + base); const float * __restrict__ x = nd[19]; const float * __restrict__ y = nd[32];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[58] = d; }
        { float * __restrict__ d = (out_b[20] + base); const float * __restrict__ x = nd[28]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[59] = d; }
        { float * __restrict__ d = (out_b[31] + base); const float * __restrict__ x = nd[23]; const float * __restrict__ y = nd[56];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[60] = d; }
        { float * __restrict__ d = (out_b[33] + base); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[61] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[35]; const float * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { float * __restrict__ d = (out_b[43] + base); const float * __restrict__ x = nd[57]; const float * __restrict__ y = nd[51];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[63] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const float * __restrict__ x = nd[63]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[29]; const float * __restrict__ y = nd[64];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[65] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const float * __restrict__ x = nd[64]; const float * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[66] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const float * __restrict__ x = nd[63]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[67] = d; }
        { float * __restrict__ d = (out_b[39] + base); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[62];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[68] = d; }
        { float * __restrict__ d = (out_b[25] + base); const float * __restrict__ x = nd[30]; const float * __restrict__ y = nd[66];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { float * __restrict__ d = (out_b[36] + base); const float * __restrict__ x = nd[55]; const float * __restrict__ y = nd[60];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[70] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const float * __restrict__ x = nd[70]; const float * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { float * __restrict__ d = (out_b[42] + base); const float * __restrict__ x = nd[71]; const float * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const float * __restrict__ x = nd[67]; const float * __restrict__ y = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[73] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const float * __restrict__ x = nd[73]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { float * __restrict__ d = (out_b[27] + base); const float * __restrict__ x = nd[37]; const float * __restrict__ y = nd[72];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[75] = d; }
        { float * __restrict__ d = (out_b[32] + base); const float * __restrict__ x = nd[56]; const float * __restrict__ y = nd[59];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[76] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const float * __restrict__ x = nd[33]; const float * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[77] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[76];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[78] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const float * __restrict__ x = nd[78]; const float * __restrict__ y = nd[71];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[79] = d; }
        { float * __restrict__ d = (out_b[45] + base); const float * __restrict__ x = nd[68]; const float * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[80] = d; }
        { float * __restrict__ d = (out_b[28] + base); const float * __restrict__ x = nd[9]; const float * __restrict__ y = nd[74];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { float * __restrict__ d = (out_b[21] + base); const float * __restrict__ x = nd[80]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[77]; const float * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[83] = d; }
        { float * __restrict__ d = (out_b[24] + base); const float * __restrict__ x = nd[77]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const float * __restrict__ x = nd[42]; const float * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[85] = d; }
        { float * __restrict__ d = (out_b[35] + base); const float * __restrict__ x = nd[85];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[86] = d; }
        { float * __restrict__ d = (out_b[44] + base); const float * __restrict__ x = nd[86]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[85]; const float * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[88] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const float * __restrict__ x = nd[71]; const float * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[89] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const float * __restrict__ x = nd[34]; const float * __restrict__ y = nd[89];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[90] = d; }
        { float * __restrict__ d = (out_b[46] + base); const float * __restrict__ x = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[91] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[65]; const float * __restrict__ y = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { float * __restrict__ d = (out_b[47] + base); const float * __restrict__ x = nd[91]; const float * __restrict__ y = nd[34];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const float * __restrict__ x = nd[66]; const float * __restrict__ y = nd[89];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[94]; const float * __restrict__ y = nd[16];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[95] = d; }
        memcpy(out_b[4] + base, nd[14], tlen * sizeof(float));
        memcpy(out_b[6] + base, nd[7], tlen * sizeof(float));
        memcpy(out_b[8] + base, nd[15], tlen * sizeof(float));
        memcpy(out_b[11] + base, nd[6], tlen * sizeof(float));
        memcpy(out_b[12] + base, nd[0], tlen * sizeof(float));
        memcpy(out_b[13] + base, nd[1], tlen * sizeof(float));
        memcpy(out_b[23] + base, nd[9], tlen * sizeof(float));
        memcpy(out_b[26] + base, nd[8], tlen * sizeof(float));
    }
}
static inline void slp_wr3a_P_f32(
    float * const * __restrict__ in_b,
    float * const * __restrict__ out_b,
    float * __restrict__ tmp_tile,
    size_t Blen)
{
    const size_t TILE = 2048;
    for (size_t base = 0; base < Blen; base += TILE) {
        size_t tlen = (base + TILE <= Blen) ? TILE : (Blen - base);
        const float * __restrict__ nd[156];
        nd[0] = in_b[0] + base;
        nd[1] = in_b[1] + base;
        nd[2] = in_b[2] + base;
        nd[3] = in_b[3] + base;
        nd[4] = in_b[4] + base;
        nd[5] = in_b[5] + base;
        nd[6] = in_b[6] + base;
        nd[7] = in_b[7] + base;
        nd[8] = in_b[8] + base;
        nd[9] = in_b[9] + base;
        nd[10] = in_b[10] + base;
        nd[11] = in_b[11] + base;
        nd[12] = in_b[12] + base;
        nd[13] = in_b[13] + base;
        nd[14] = in_b[14] + base;
        nd[15] = in_b[15] + base;
        nd[16] = in_b[16] + base;
        nd[17] = in_b[17] + base;
        nd[18] = in_b[18] + base;
        nd[19] = in_b[19] + base;
        nd[20] = in_b[20] + base;
        nd[21] = in_b[21] + base;
        nd[22] = in_b[22] + base;
        nd[23] = in_b[23] + base;
        nd[24] = in_b[24] + base;
        nd[25] = in_b[25] + base;
        nd[26] = in_b[26] + base;
        nd[27] = in_b[27] + base;
        nd[28] = in_b[28] + base;
        nd[29] = in_b[29] + base;
        nd[30] = in_b[30] + base;
        nd[31] = in_b[31] + base;
        nd[32] = in_b[32] + base;
        nd[33] = in_b[33] + base;
        nd[34] = in_b[34] + base;
        nd[35] = in_b[35] + base;
        nd[36] = in_b[36] + base;
        nd[37] = in_b[37] + base;
        nd[38] = in_b[38] + base;
        nd[39] = in_b[39] + base;
        nd[40] = in_b[40] + base;
        nd[41] = in_b[41] + base;
        nd[42] = in_b[42] + base;
        nd[43] = in_b[43] + base;
        nd[44] = in_b[44] + base;
        nd[45] = in_b[45] + base;
        nd[46] = in_b[46] + base;
        nd[47] = in_b[47] + base;
        { float * __restrict__ d = (tmp_tile + (size_t)0 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[42];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[48] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)1 * tlen); const float * __restrict__ x = nd[6]; const float * __restrict__ y = nd[38];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[49] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)2 * tlen); const float * __restrict__ x = nd[49]; const float * __restrict__ y = nd[23];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[50] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)3 * tlen); const float * __restrict__ x = nd[34]; const float * __restrict__ y = nd[11];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[51] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)4 * tlen); const float * __restrict__ x = nd[51]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[52] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)5 * tlen); const float * __restrict__ x = nd[50]; const float * __restrict__ y = nd[48];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[53] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)6 * tlen); const float * __restrict__ x = nd[52]; const float * __restrict__ y = nd[53];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[54] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)7 * tlen); const float * __restrict__ x = nd[32]; const float * __restrict__ y = nd[54];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[55] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)8 * tlen); const float * __restrict__ x = nd[20]; const float * __restrict__ y = nd[55];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[56] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)9 * tlen); const float * __restrict__ x = nd[45]; const float * __restrict__ y = nd[50];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[57] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)10 * tlen); const float * __restrict__ x = nd[57]; const float * __restrict__ y = nd[21];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[58] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)11 * tlen); const float * __restrict__ x = nd[36]; const float * __restrict__ y = nd[52];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[59] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)12 * tlen); const float * __restrict__ x = nd[59]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[60] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)13 * tlen); const float * __restrict__ x = nd[60]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[61] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)14 * tlen); const float * __restrict__ x = nd[1]; const float * __restrict__ y = nd[58];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[62] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)15 * tlen); const float * __restrict__ x = nd[48]; const float * __restrict__ y = nd[41];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[63] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)16 * tlen); const float * __restrict__ x = nd[13]; const float * __restrict__ y = nd[63];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[64] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)17 * tlen); const float * __restrict__ x = nd[64]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[65] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)18 * tlen); const float * __restrict__ x = nd[62]; const float * __restrict__ y = nd[65];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[66] = d; }
        { float * __restrict__ d = (out_b[9] + base); const float * __restrict__ x = nd[66]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[67] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)19 * tlen); const float * __restrict__ x = nd[56]; const float * __restrict__ y = nd[35];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[68] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)20 * tlen); const float * __restrict__ x = nd[68]; const float * __restrict__ y = nd[61];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[69] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)21 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[70] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)22 * tlen); const float * __restrict__ x = nd[70]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[71] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)23 * tlen); const float * __restrict__ x = nd[71]; const float * __restrict__ y = nd[33];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[72] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)24 * tlen); const float * __restrict__ x = nd[27]; const float * __restrict__ y = nd[20];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[73] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)25 * tlen); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[69];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[74] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)26 * tlen); const float * __restrict__ x = nd[74]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[75] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)27 * tlen); const float * __restrict__ x = nd[44]; const float * __restrict__ y = nd[73];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[76] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)28 * tlen); const float * __restrict__ x = nd[76]; const float * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[77] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)29 * tlen); const float * __restrict__ x = nd[21]; const float * __restrict__ y = nd[18];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[78] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)30 * tlen); const float * __restrict__ x = nd[77]; const float * __restrict__ y = nd[78];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[79] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)31 * tlen); const float * __restrict__ x = nd[5]; const float * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[80] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)32 * tlen); const float * __restrict__ x = nd[54]; const float * __restrict__ y = nd[37];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[81] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)33 * tlen); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[81];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[82] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)34 * tlen); const float * __restrict__ x = nd[82]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[83] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)35 * tlen); const float * __restrict__ x = nd[2]; const float * __restrict__ y = nd[80];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[84] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)36 * tlen); const float * __restrict__ x = nd[84];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[85] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)37 * tlen); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[8];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[86] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)38 * tlen); const float * __restrict__ x = nd[86]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[87] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)39 * tlen); const float * __restrict__ x = nd[87]; const float * __restrict__ y = nd[6];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[88] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)40 * tlen); const float * __restrict__ x = nd[15]; const float * __restrict__ y = nd[79];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[89] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)41 * tlen); const float * __restrict__ x = nd[89]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[90] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)42 * tlen); const float * __restrict__ x = nd[90];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[91] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)43 * tlen); const float * __restrict__ x = nd[3]; const float * __restrict__ y = nd[46];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[92] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)44 * tlen); const float * __restrict__ x = nd[39]; const float * __restrict__ y = nd[92];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[93] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)45 * tlen); const float * __restrict__ x = nd[93]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[94] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)46 * tlen); const float * __restrict__ x = nd[62]; const float * __restrict__ y = nd[14];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[95] = d; }
        { float * __restrict__ d = (out_b[8] + base); const float * __restrict__ x = nd[95]; const float * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[96] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)47 * tlen); const float * __restrict__ x = nd[56]; const float * __restrict__ y = nd[10];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[97] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)48 * tlen); const float * __restrict__ x = nd[56]; const float * __restrict__ y = nd[85];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[98] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)49 * tlen); const float * __restrict__ x = nd[79]; const float * __restrict__ y = nd[25];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[99] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)50 * tlen); const float * __restrict__ x = nd[73]; const float * __restrict__ y = nd[91];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[100] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)51 * tlen); const float * __restrict__ x = nd[99]; const float * __restrict__ y = nd[28];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[101] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)52 * tlen); const float * __restrict__ x = nd[101];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[102] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)53 * tlen); const float * __restrict__ x = nd[72]; const float * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[103] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)54 * tlen); const float * __restrict__ x = nd[80]; const float * __restrict__ y = nd[94];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[104] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)55 * tlen); const float * __restrict__ x = nd[104]; const float * __restrict__ y = nd[98];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[105] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)56 * tlen); const float * __restrict__ x = nd[43]; const float * __restrict__ y = nd[75];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[106] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)57 * tlen); const float * __restrict__ x = nd[106]; const float * __restrict__ y = nd[30];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[107] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)58 * tlen); const float * __restrict__ x = nd[107]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[108] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)59 * tlen); const float * __restrict__ x = nd[79]; const float * __restrict__ y = nd[7];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[109] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)60 * tlen); const float * __restrict__ x = nd[109]; const float * __restrict__ y = nd[24];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[110] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)61 * tlen); const float * __restrict__ x = nd[110];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] * (0.5f);
          nd[111] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)62 * tlen); const float * __restrict__ x = nd[111]; const float * __restrict__ y = nd[77];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[112] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)63 * tlen); const float * __restrict__ x = nd[108]; const float * __restrict__ y = nd[112];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[113] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)64 * tlen); const float * __restrict__ x = nd[61]; const float * __restrict__ y = nd[102];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[114] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)65 * tlen); const float * __restrict__ x = nd[100]; const float * __restrict__ y = nd[94];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[115] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)66 * tlen); const float * __restrict__ x = nd[47]; const float * __restrict__ y = nd[40];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[116] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)67 * tlen); const float * __restrict__ x = nd[116]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[117] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)68 * tlen); const float * __restrict__ x = nd[117]; const float * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[118] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)69 * tlen); const float * __restrict__ x = nd[12]; const float * __restrict__ y = nd[19];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[119] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)70 * tlen); const float * __restrict__ x = nd[119]; const float * __restrict__ y = nd[26];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[120] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)71 * tlen); const float * __restrict__ x = nd[120]; const float * __restrict__ y = nd[0];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[121] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)72 * tlen); const float * __restrict__ x = nd[60]; const float * __restrict__ y = nd[31];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[122] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)73 * tlen); const float * __restrict__ x = nd[23]; const float * __restrict__ y = nd[13];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[123] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)74 * tlen); const float * __restrict__ x = nd[16]; const float * __restrict__ y = nd[123];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[124] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)75 * tlen); const float * __restrict__ x = nd[124]; const float * __restrict__ y = nd[17];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[125] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)76 * tlen); const float * __restrict__ x = nd[65]; const float * __restrict__ y = nd[97];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[126] = d; }
        { float * __restrict__ d = (out_b[11] + base); const float * __restrict__ x = nd[126]; const float * __restrict__ y = nd[122];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[127] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)77 * tlen); const float * __restrict__ x = nd[108]; const float * __restrict__ y = nd[114];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[128] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)78 * tlen); const float * __restrict__ x = nd[72]; const float * __restrict__ y = nd[9];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[129] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)79 * tlen); const float * __restrict__ x = nd[129]; const float * __restrict__ y = nd[100];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[130] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)80 * tlen); const float * __restrict__ x = nd[99]; const float * __restrict__ y = nd[114];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[131] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)81 * tlen); const float * __restrict__ x = nd[118]; const float * __restrict__ y = nd[131];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[132] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)82 * tlen); const float * __restrict__ x = nd[11]; const float * __restrict__ y = nd[4];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[133] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)83 * tlen); const float * __restrict__ x = nd[133]; const float * __restrict__ y = nd[22];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[134] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)84 * tlen); const float * __restrict__ x = nd[134]; const float * __restrict__ y = nd[29];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[135] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)85 * tlen); const float * __restrict__ x = nd[7]; const float * __restrict__ y = nd[112];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[136] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)86 * tlen); const float * __restrict__ x = nd[136]; const float * __restrict__ y = nd[118];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[137] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)87 * tlen); const float * __restrict__ x = nd[97]; const float * __restrict__ y = nd[83];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[138] = d; }
        { float * __restrict__ d = (out_b[10] + base); const float * __restrict__ x = nd[122]; const float * __restrict__ y = nd[138];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[139] = d; }
        { float * __restrict__ d = (out_b[0] + base); const float * __restrict__ x = nd[130]; const float * __restrict__ y = nd[137];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[140] = d; }
        { float * __restrict__ d = (out_b[1] + base); const float * __restrict__ x = nd[103]; const float * __restrict__ y = nd[132];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[141] = d; }
        { float * __restrict__ d = (out_b[2] + base); const float * __restrict__ x = nd[113]; const float * __restrict__ y = nd[115];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[142] = d; }
        { float * __restrict__ d = (out_b[3] + base); const float * __restrict__ x = nd[128]; const float * __restrict__ y = nd[105];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[143] = d; }
        { float * __restrict__ d = (out_b[4] + base); const float * __restrict__ x = nd[121]; const float * __restrict__ y = nd[130];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[144] = d; }
        { float * __restrict__ d = (out_b[5] + base); const float * __restrict__ x = nd[132]; const float * __restrict__ y = nd[125];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[145] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)88 * tlen); const float * __restrict__ x = nd[135]; const float * __restrict__ y = nd[115];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[146] = d; }
        { float * __restrict__ d = (out_b[6] + base); const float * __restrict__ x = nd[146]; const float * __restrict__ y = nd[139];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[147] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)89 * tlen); const float * __restrict__ x = nd[88]; const float * __restrict__ y = nd[127];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[148] = d; }
        { float * __restrict__ d = (out_b[7] + base); const float * __restrict__ x = nd[148]; const float * __restrict__ y = nd[128];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[149] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)90 * tlen); const float * __restrict__ x = nd[137]; const float * __restrict__ y = nd[121];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[150] = d; }
        { float * __restrict__ d = (out_b[12] + base); const float * __restrict__ x = nd[150]; const float * __restrict__ y = nd[96];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[151] = d; }
        { float * __restrict__ d = (tmp_tile + (size_t)91 * tlen); const float * __restrict__ x = nd[67]; const float * __restrict__ y = nd[103];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] + y[k];
          nd[152] = d; }
        { float * __restrict__ d = (out_b[13] + base); const float * __restrict__ x = nd[125]; const float * __restrict__ y = nd[152];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[153] = d; }
        { float * __restrict__ d = (out_b[14] + base); const float * __restrict__ x = nd[113]; const float * __restrict__ y = nd[135];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[154] = d; }
        { float * __restrict__ d = (out_b[15] + base); const float * __restrict__ x = nd[105]; const float * __restrict__ y = nd[88];
          for (size_t k = 0; k < tlen; ++k) d[k] = x[k] - y[k];
          nd[155] = d; }
    }
}
static inline void mat_acc2335_L_f32(float * const * __restrict__ in_b, float * const * __restrict__ out_b, size_t Blen) {
    { float * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[1][k] + (2.0f/1.0f) * in_b[3][k] + (-2.0f/1.0f) * in_b[5][k] + (-2.0f/1.0f) * in_b[7][k];
      } }
    { float * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[0][k] + (-2.0f/1.0f) * in_b[2][k] + (-2.0f/1.0f) * in_b[4][k] + (-2.0f/1.0f) * in_b[6][k];
      } }
    { float * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] - in_b[5][k] + in_b[12][k] + in_b[13][k];
      } }
    { float * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[8][k] + (-2.0f/1.0f) * in_b[10][k] + (-2.0f/1.0f) * in_b[12][k] + (2.0f/1.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] - in_b[2][k] + in_b[8][k] + in_b[10][k];
      } }
    { float * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[4][k] + in_b[5][k] + in_b[12][k] + in_b[13][k];
      } }
    { float * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k] - in_b[7][k] + in_b[14][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[2][k] + in_b[3][k] - in_b[10][k] + in_b[11][k];
      } }
    { float * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[4][k] + in_b[6][k] + in_b[12][k] + in_b[14][k];
      } }
    { float * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[0][k] - in_b[2][k] + in_b[8][k] - in_b[10][k];
      } }
    { float * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[8][k] + (-2.0f/1.0f) * in_b[9][k] + (2.0f/1.0f) * in_b[12][k] + (-2.0f/1.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[2][k] + in_b[3][k] + in_b[10][k] + in_b[11][k];
      } }
    { float * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[1][k] + in_b[8][k] - in_b[9][k];
      } }
    { float * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] + in_b[5][k] - in_b[12][k] + in_b[13][k];
      } }
    { float * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[0][k] + (2.0f/1.0f) * in_b[2][k] + (-2.0f/1.0f) * in_b[4][k] + (-2.0f/1.0f) * in_b[6][k];
      } }
    { float * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[2][k] + in_b[8][k] - in_b[10][k];
      } }
    { float * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[0][k] + (2.0f/1.0f) * in_b[2][k] + (-2.0f/1.0f) * in_b[4][k] + (2.0f/1.0f) * in_b[6][k];
      } }
    { float * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[2][k] + (2.0f/1.0f) * in_b[3][k] + (2.0f/1.0f) * in_b[6][k] + (-2.0f/1.0f) * in_b[7][k];
      } }
    { float * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[9][k] + (-2.0f/1.0f) * in_b[11][k] + (-2.0f/1.0f) * in_b[13][k] + (2.0f/1.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[0][k] + (2.0f/1.0f) * in_b[1][k] + (2.0f/1.0f) * in_b[4][k] + (2.0f/1.0f) * in_b[5][k];
      } }
    { float * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[9][k] + (-2.0f/1.0f) * in_b[11][k] + (2.0f/1.0f) * in_b[13][k] + (-2.0f/1.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[2][k] + (2.0f/1.0f) * in_b[3][k] + (2.0f/1.0f) * in_b[6][k] + (2.0f/1.0f) * in_b[7][k];
      } }
    { float * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[8][k] + (2.0f/1.0f) * in_b[9][k] + (-2.0f/1.0f) * in_b[12][k] + (-2.0f/1.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] - in_b[7][k] - in_b[13][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[2][k] + in_b[3][k] + in_b[10][k] - in_b[11][k];
      } }
    { float * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[7][k] + in_b[13][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] - in_b[3][k] + in_b[9][k] - in_b[11][k];
      } }
    { float * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[2][k] + (2.0f/1.0f) * in_b[3][k] + (-2.0f/1.0f) * in_b[6][k] + (-2.0f/1.0f) * in_b[7][k];
      } }
    { float * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[7][k] - in_b[13][k] - in_b[15][k];
      } }
    { float * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[9][k] + (2.0f/1.0f) * in_b[11][k] + (2.0f/1.0f) * in_b[13][k] + (2.0f/1.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[10][k] + (2.0f/1.0f) * in_b[11][k] + (-2.0f/1.0f) * in_b[14][k] + (2.0f/1.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[8][k] + (-2.0f/1.0f) * in_b[9][k] + (-2.0f/1.0f) * in_b[12][k] + (2.0f/1.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[0][k] - in_b[3][k] - in_b[4][k] + in_b[7][k] - in_b[8][k] + (2.0f/1.0f) * in_b[9][k] - in_b[11][k] - in_b[12][k] + (2.0f/1.0f) * in_b[13][k] - in_b[15][k];
      } }
    { float * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[0][k] + (2.0f/1.0f) * in_b[2][k] + (-2.0f/1.0f) * in_b[4][k] + (-2.0f/1.0f) * in_b[5][k];
      } }
    { float * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[2][k] + in_b[3][k] - in_b[9][k] + in_b[11][k];
      } }
    { float * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[3][k] - in_b[4][k] + (-2.0f/1.0f) * in_b[5][k] - in_b[7][k] - in_b[8][k] + in_b[11][k] + in_b[12][k] + (2.0f/1.0f) * in_b[13][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[3][k] - in_b[4][k] + in_b[7][k] + in_b[8][k] + (-2.0f/1.0f) * in_b[9][k] + in_b[11][k] - in_b[12][k] + (2.0f/1.0f) * in_b[13][k] - in_b[15][k];
      } }
    { float * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] - in_b[2][k] + in_b[8][k] - in_b[9][k];
      } }
    { float * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k] - in_b[7][k] - in_b[13][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[8][k] + (-2.0f/1.0f) * in_b[10][k] + (-2.0f/1.0f) * in_b[12][k] + (-2.0f/1.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[2][k] + (2.0f/1.0f) * in_b[3][k] + (-2.0f/1.0f) * in_b[5][k] + (-2.0f/1.0f) * in_b[7][k];
      } }
    { float * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] - in_b[6][k] - in_b[12][k] + in_b[13][k];
      } }
    { float * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (-2.0f/1.0f) * in_b[2][k] - in_b[3][k] + in_b[4][k] + (2.0f/1.0f) * in_b[6][k] + in_b[7][k] + in_b[8][k] - in_b[11][k] + in_b[12][k] - in_b[15][k];
      } }
    { float * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[10][k] + (2.0f/1.0f) * in_b[11][k] + (2.0f/1.0f) * in_b[13][k] + (2.0f/1.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (2.0f/1.0f) * in_b[2][k] - in_b[3][k] - in_b[4][k] + in_b[7][k] + in_b[8][k] + (-2.0f/1.0f) * in_b[10][k] + in_b[11][k] - in_b[12][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (-2.0f/1.0f) * in_b[2][k] - in_b[3][k] - in_b[4][k] + (-2.0f/1.0f) * in_b[6][k] - in_b[7][k] + in_b[8][k] - in_b[11][k] - in_b[12][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + (2.0f/1.0f) * in_b[2][k] - in_b[3][k] - in_b[4][k] + in_b[7][k] - in_b[8][k] + (2.0f/1.0f) * in_b[10][k] - in_b[11][k] + in_b[12][k] - in_b[15][k];
      } }
    { float * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[3][k] - in_b[4][k] + (-2.0f/1.0f) * in_b[5][k] - in_b[7][k] + in_b[8][k] - in_b[11][k] - in_b[12][k] + (-2.0f/1.0f) * in_b[13][k] - in_b[15][k];
      } }
}
static inline void mat_acc2335_R_f32(float * const * __restrict__ in_b, float * const * __restrict__ out_b, size_t Blen) {
    { float * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[7][k];
      } }
    { float * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[1][k] + (-1.0f/2.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[7][k] + (1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] - in_b[2][k];
      } }
    { float * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k] + in_b[10][k];
      } }
    { float * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[0][k] + (1.0f/2.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (-1.0f/2.0f) * in_b[8][k] + (1.0f/2.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[0][k] + (-1.0f/2.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[7][k] + (1.0f/2.0f) * in_b[8][k] + (1.0f/2.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[9][k] + in_b[10][k];
      } }
    { float * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[1][k] + (-1.0f/2.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (-1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k] + in_b[11][k];
      } }
    { float * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] + in_b[2][k];
      } }
    { float * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[0][k] - in_b[2][k];
      } }
    { float * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[1][k] + (-1.0f/2.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[6][k] + (-1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] + in_b[7][k];
      } }
    { float * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[0][k] + (1.0f/2.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[7][k] + (-1.0f/2.0f) * in_b[8][k] + (-1.0f/2.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] + in_b[3][k];
      } }
    { float * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[0][k] + (1.0f/2.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (1.0f/2.0f) * in_b[8][k] + (-1.0f/2.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[1][k] + (1.0f/2.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[1][k] + (1.0f/2.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (-1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[12][k] + in_b[14][k];
      } }
    { float * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] - in_b[7][k];
      } }
    { float * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[0][k] + (1.0f/2.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (1.0f/2.0f) * in_b[8][k] + (-1.0f/2.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[13][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[0][k] + (1.0f/2.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (1.0f/2.0f) * in_b[8][k] + (1.0f/2.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[1][k] + (-1.0f/2.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (-1.0f/2.0f) * in_b[9][k] + (1.0f/2.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[12][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[12][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[5][k] + in_b[6][k];
      } }
    { float * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[1][k] + (1.0f/2.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[7][k] + (-1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[1][k] + (-1.0f/2.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[0][k] + (-1.0f/2.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[6][k] + (1.0f/2.0f) * in_b[8][k] + (-1.0f/2.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k] - in_b[10][k];
      } }
    { float * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[0][k] + (-1.0f/2.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (-1.0f/2.0f) * in_b[8][k] + (-1.0f/2.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[0][k] - in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[8][k] + (-1.0f/2.0f) * in_b[12][k];
      } }
    { float * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (3.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (-3.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[2][k] + in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (1.0f/2.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (3.0f/4.0f) * in_b[1][k] + (-3.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[6][k] + (-1.0f/2.0f) * in_b[10][k] + in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[0][k] + (1.0f/2.0f) * in_b[4][k] - in_b[7][k] + (1.0f/2.0f) * in_b[8][k] + (1.0f/2.0f) * in_b[12][k];
      } }
    { float * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/2.0f) * in_b[1][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[9][k] - in_b[10][k] + (-1.0f/2.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (-3.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-3.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[4][k] + (3.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (3.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[7][k] - in_b[8][k] + (-1.0f/2.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] + (1.0f/2.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[7][k] + (-1.0f/2.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (-3.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (3.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (-1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k] + (-3.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (3.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/2.0f) * in_b[1][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[9][k] + (-1.0f/2.0f) * in_b[13][k] + in_b[15][k];
      } }
    { float * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (3.0f/4.0f) * in_b[1][k] + (3.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (-3.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (-3.0f/4.0f) * in_b[15][k];
      } }
}
static inline void mat_acc2335_P_f32(float * const * __restrict__ in_b, float * const * __restrict__ out_b, size_t Blen) {
    { float * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] - in_b[12][k] + (1.0f/4.0f) * in_b[15][k] + (-1.0f/4.0f) * in_b[19][k] + (-1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[28][k] + (-1.0f/4.0f) * in_b[31][k] + (1.0f/4.0f) * in_b[32][k] + (-1.0f/4.0f) * in_b[33][k] + (1.0f/4.0f) * in_b[36][k] - in_b[37][k] + (-1.0f/4.0f) * in_b[40][k] + (1.0f/4.0f) * in_b[46][k] + (-1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[19][k] + (-1.0f/4.0f) * in_b[21][k] + (1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[27][k] + (-1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[33][k] + (-1.0f/4.0f) * in_b[35][k] + (-1.0f/4.0f) * in_b[40][k] + (-1.0f/4.0f) * in_b[42][k] + (1.0f/4.0f) * in_b[44][k] + (-1.0f/4.0f) * in_b[45][k];
      } }
    { float * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[18][k] + (-1.0f/4.0f) * in_b[19][k] + (-1.0f/4.0f) * in_b[20][k] + (1.0f/4.0f) * in_b[24][k] + (-1.0f/4.0f) * in_b[25][k] + in_b[26][k] + (1.0f/4.0f) * in_b[28][k] + (-1.0f/4.0f) * in_b[32][k] + (-1.0f/4.0f) * in_b[33][k] + in_b[34][k] + (1.0f/4.0f) * in_b[35][k] + (1.0f/4.0f) * in_b[36][k] + (1.0f/4.0f) * in_b[40][k] + (1.0f/4.0f) * in_b[44][k];
      } }
    { float * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k] + (-1.0f/4.0f) * in_b[19][k] + (1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[28][k] + (-1.0f/4.0f) * in_b[33][k] + (-1.0f/4.0f) * in_b[40][k] + (1.0f/4.0f) * in_b[42][k] + (-1.0f/4.0f) * in_b[45][k] + (-1.0f/4.0f) * in_b[46][k] + (-1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] - in_b[13][k] + (-1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[16][k] + (1.0f/4.0f) * in_b[17][k] + (-1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[28][k] + (-1.0f/4.0f) * in_b[31][k] + (-1.0f/4.0f) * in_b[32][k] + (-1.0f/4.0f) * in_b[33][k] + (-1.0f/4.0f) * in_b[35][k] + (1.0f/4.0f) * in_b[36][k] + (1.0f/4.0f) * in_b[40][k] + in_b[41][k] + (-1.0f/4.0f) * in_b[44][k];
      } }
    { float * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[16][k] + (-1.0f/4.0f) * in_b[17][k] + (-1.0f/4.0f) * in_b[21][k] + (1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (1.0f/4.0f) * in_b[27][k] + (-1.0f/4.0f) * in_b[28][k] + (-1.0f/4.0f) * in_b[33][k] + (-1.0f/4.0f) * in_b[40][k] + (1.0f/4.0f) * in_b[42][k] + (-1.0f/4.0f) * in_b[45][k] + (-1.0f/4.0f) * in_b[46][k] + (-1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[16][k] + (-1.0f/4.0f) * in_b[17][k] + (1.0f/4.0f) * in_b[18][k] + (1.0f/4.0f) * in_b[20][k] + in_b[23][k] + (1.0f/4.0f) * in_b[24][k] + (-1.0f/4.0f) * in_b[25][k] + (1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[32][k] + (-1.0f/4.0f) * in_b[33][k] + (1.0f/4.0f) * in_b[36][k] + in_b[38][k] + (-1.0f/4.0f) * in_b[40][k] + (-1.0f/4.0f) * in_b[46][k] + (1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k] + (-1.0f/4.0f) * in_b[16][k] + (-1.0f/4.0f) * in_b[17][k] + (1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[33][k] + (-1.0f/4.0f) * in_b[35][k] + (-1.0f/4.0f) * in_b[40][k] + (-1.0f/4.0f) * in_b[42][k] + (1.0f/4.0f) * in_b[44][k] + (-1.0f/4.0f) * in_b[45][k];
      } }
    { float * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[22][k] + (1.0f/4.0f) * in_b[24][k] + (-1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[29][k] + (-1.0f/4.0f) * in_b[31][k] + (1.0f/4.0f) * in_b[32][k] + (1.0f/4.0f) * in_b[36][k] + (1.0f/4.0f) * in_b[39][k] + (1.0f/4.0f) * in_b[43][k] + (1.0f/4.0f) * in_b[46][k] + (1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] - in_b[11][k] + (-1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[21][k] + (-1.0f/4.0f) * in_b[22][k] + (-1.0f/4.0f) * in_b[24][k] + (-1.0f/4.0f) * in_b[25][k] + (1.0f/4.0f) * in_b[27][k] + (-1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[29][k] - in_b[34][k] + (-1.0f/4.0f) * in_b[35][k] + (-1.0f/4.0f) * in_b[39][k] + (1.0f/4.0f) * in_b[42][k] + (1.0f/4.0f) * in_b[43][k] + (-1.0f/4.0f) * in_b[44][k] + (1.0f/4.0f) * in_b[45][k];
      } }
    { float * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[15][k] + (-1.0f/4.0f) * in_b[18][k] + (1.0f/4.0f) * in_b[20][k] + (1.0f/4.0f) * in_b[22][k] + (-1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (1.0f/4.0f) * in_b[28][k] + (-1.0f/4.0f) * in_b[29][k] + (1.0f/4.0f) * in_b[32][k] + (1.0f/4.0f) * in_b[35][k] + (-1.0f/4.0f) * in_b[36][k] + (1.0f/4.0f) * in_b[39][k] + (-1.0f/4.0f) * in_b[43][k] + (-1.0f/4.0f) * in_b[44][k];
      } }
    { float * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[22][k] + (-1.0f/4.0f) * in_b[24][k] + (-1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[29][k] + in_b[37][k] + (1.0f/4.0f) * in_b[39][k] + (1.0f/4.0f) * in_b[42][k] + (1.0f/4.0f) * in_b[43][k] + (-1.0f/4.0f) * in_b[45][k] + (-1.0f/4.0f) * in_b[46][k] + (1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[15][k] + (-1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (1.0f/4.0f) * in_b[28][k] + (-1.0f/4.0f) * in_b[30][k] + (1.0f/4.0f) * in_b[31][k] + (1.0f/4.0f) * in_b[32][k] + (1.0f/4.0f) * in_b[35][k] + (-1.0f/4.0f) * in_b[36][k] + (1.0f/4.0f) * in_b[39][k] + (-1.0f/4.0f) * in_b[43][k] + (-1.0f/4.0f) * in_b[44][k];
      } }
    { float * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[5][k] - in_b[6][k] + (-1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[15][k] + (-1.0f/4.0f) * in_b[21][k] + (1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (1.0f/4.0f) * in_b[27][k] + (1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[30][k] - in_b[38][k] + (1.0f/4.0f) * in_b[39][k] + (1.0f/4.0f) * in_b[42][k] + (1.0f/4.0f) * in_b[43][k] + (-1.0f/4.0f) * in_b[45][k] + (1.0f/4.0f) * in_b[46][k] + (-1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[18][k] + (1.0f/4.0f) * in_b[20][k] + (1.0f/4.0f) * in_b[24][k] + (-1.0f/4.0f) * in_b[25][k] + (-1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[30][k] + (1.0f/4.0f) * in_b[32][k] + (1.0f/4.0f) * in_b[36][k] + (1.0f/4.0f) * in_b[39][k] + (1.0f/4.0f) * in_b[43][k] + (1.0f/4.0f) * in_b[46][k] + (1.0f/4.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[7][k] + in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k] + (1.0f/4.0f) * in_b[24][k] + (1.0f/4.0f) * in_b[25][k] + (1.0f/4.0f) * in_b[28][k] + (1.0f/4.0f) * in_b[30][k] + (1.0f/4.0f) * in_b[35][k] + (-1.0f/4.0f) * in_b[39][k] - in_b[41][k] + (1.0f/4.0f) * in_b[42][k] + (1.0f/4.0f) * in_b[43][k] + (1.0f/4.0f) * in_b[44][k] + (1.0f/4.0f) * in_b[45][k];
      } }
}
static inline void mat_wr3b_a56_L_f32(float * const * __restrict__ in_b, float * const * __restrict__ out_b, size_t Blen) {
    { float * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (-5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (-5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (-5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (-5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (-5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (-5.0f/12.0f) * in_b[3][k] + (1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[2][k] + (1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[9][k] + (-5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[6][k] + (-5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[10][k] + (1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[4][k] + (1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[8][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[12][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[1][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (1.0f/2.0f) * in_b[7][k] + (5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[13][k] + (1.0f/2.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-5.0f/12.0f) * in_b[0][k] + (5.0f/12.0f) * in_b[3][k] + (-1.0f/2.0f) * in_b[5][k] + (-1.0f/2.0f) * in_b[6][k] + (5.0f/12.0f) * in_b[9][k] + (5.0f/12.0f) * in_b[10][k] + (-1.0f/2.0f) * in_b[13][k] + (-1.0f/2.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (5.0f/12.0f) * in_b[1][k] + (-5.0f/12.0f) * in_b[2][k] + (-1.0f/2.0f) * in_b[4][k] + (-1.0f/2.0f) * in_b[7][k] + (-5.0f/12.0f) * in_b[8][k] + (-5.0f/12.0f) * in_b[11][k] + (-1.0f/2.0f) * in_b[12][k] + (-1.0f/2.0f) * in_b[15][k];
      } }
}
static inline void mat_wr3b_a56_R_f32(float * const * __restrict__ in_b, float * const * __restrict__ out_b, size_t Blen) {
    { float * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[12][k];
      } }
    { float * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[14][k];
      } }
    { float * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[7][k];
      } }
    { float * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (-1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[15][k];
      } }
    { float * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k];
      } }
    { float * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k];
      } }
    { float * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k];
      } }
    { float * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[1][k];
      } }
    { float * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (-1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[16];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[17];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[18];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k];
      } }
    { float * __restrict__ d = out_b[19];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[12][k];
      } }
    { float * __restrict__ d = out_b[20];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k];
      } }
    { float * __restrict__ d = out_b[21];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (-1.0f/4.0f) * in_b[7][k];
      } }
    { float * __restrict__ d = out_b[22];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[23];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[9][k];
      } }
    { float * __restrict__ d = out_b[24];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[25];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[26];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[8][k];
      } }
    { float * __restrict__ d = out_b[27];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k];
      } }
    { float * __restrict__ d = out_b[28];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[29];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[6][k] + (-1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[30];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[31];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k];
      } }
    { float * __restrict__ d = out_b[32];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k];
      } }
    { float * __restrict__ d = out_b[33];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[34];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[6][k] + in_b[8][k];
      } }
    { float * __restrict__ d = out_b[35];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[10][k] + (-1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[36];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[1][k] + (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[8][k] + (1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k];
      } }
    { float * __restrict__ d = out_b[37];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[0][k] + in_b[14][k];
      } }
    { float * __restrict__ d = out_b[38];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[7][k] + in_b[9][k];
      } }
    { float * __restrict__ d = out_b[39];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (1.0f/4.0f) * in_b[3][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[14][k] + (-1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[40];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[9][k] + (-1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k];
      } }
    { float * __restrict__ d = out_b[41];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = in_b[1][k] - in_b[15][k];
      } }
    { float * __restrict__ d = out_b[42];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[4][k] + (1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[43];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[11][k] + (1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[44];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[1][k] + (-1.0f/4.0f) * in_b[3][k] + (1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[6][k] + (1.0f/4.0f) * in_b[8][k] + (-1.0f/4.0f) * in_b[10][k] + (1.0f/4.0f) * in_b[13][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[45];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[4][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[6][k] + (-1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[13][k] + (-1.0f/4.0f) * in_b[14][k] + (1.0f/4.0f) * in_b[15][k];
      } }
    { float * __restrict__ d = out_b[46];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (1.0f/4.0f) * in_b[7][k] + (-1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (-1.0f/4.0f) * in_b[14][k];
      } }
    { float * __restrict__ d = out_b[47];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-1.0f/4.0f) * in_b[0][k] + (1.0f/4.0f) * in_b[2][k] + (-1.0f/4.0f) * in_b[5][k] + (-1.0f/4.0f) * in_b[7][k] + (1.0f/4.0f) * in_b[9][k] + (1.0f/4.0f) * in_b[11][k] + (-1.0f/4.0f) * in_b[12][k] + (1.0f/4.0f) * in_b[14][k];
      } }
}
static inline void mat_wr3b_a56_P_f32(float * const * __restrict__ in_b, float * const * __restrict__ out_b, size_t Blen) {
    { float * __restrict__ d = out_b[0];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (12.0f/5.0f) * in_b[0][k] + (6.0f/5.0f) * in_b[7][k] + (6.0f/5.0f) * in_b[9][k] + (-6.0f/5.0f) * in_b[15][k] + (-12.0f/5.0f) * in_b[16][k] + (12.0f/5.0f) * in_b[17][k] + (12.0f/5.0f) * in_b[19][k] + (6.0f/5.0f) * in_b[24][k] + (-12.0f/5.0f) * in_b[33][k] + (12.0f/5.0f) * in_b[40][k] + (-12.0f/5.0f) * in_b[44][k] + (-12.0f/5.0f) * in_b[46][k];
      } }
    { float * __restrict__ d = out_b[1];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-12.0f/5.0f) * in_b[0][k] + (-6.0f/5.0f) * in_b[2][k] + (6.0f/5.0f) * in_b[5][k] + (-12.0f/5.0f) * in_b[16][k] + (-12.0f/5.0f) * in_b[17][k] + (12.0f/5.0f) * in_b[19][k] + (6.0f/5.0f) * in_b[25][k] + (6.0f/5.0f) * in_b[28][k] + (-12.0f/5.0f) * in_b[33][k] + (-12.0f/5.0f) * in_b[35][k] + (-12.0f/5.0f) * in_b[40][k] + (-12.0f/5.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[2];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (12.0f/5.0f) * in_b[3][k] + (6.0f/5.0f) * in_b[7][k] + (6.0f/5.0f) * in_b[9][k] + (6.0f/5.0f) * in_b[15][k] + (12.0f/5.0f) * in_b[22][k] + (-6.0f/5.0f) * in_b[24][k] + (12.0f/5.0f) * in_b[29][k] + (12.0f/5.0f) * in_b[30][k] + (12.0f/5.0f) * in_b[39][k] + (12.0f/5.0f) * in_b[43][k] + (12.0f/5.0f) * in_b[44][k] + (-12.0f/5.0f) * in_b[46][k];
      } }
    { float * __restrict__ d = out_b[3];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (6.0f/5.0f) * in_b[2][k] + (-12.0f/5.0f) * in_b[3][k] + (6.0f/5.0f) * in_b[5][k] + (-12.0f/5.0f) * in_b[22][k] + (6.0f/5.0f) * in_b[25][k] + (-6.0f/5.0f) * in_b[28][k] + (12.0f/5.0f) * in_b[29][k] + (12.0f/5.0f) * in_b[30][k] + (12.0f/5.0f) * in_b[35][k] + (-12.0f/5.0f) * in_b[39][k] + (12.0f/5.0f) * in_b[43][k] + (-12.0f/5.0f) * in_b[47][k];
      } }
    { float * __restrict__ d = out_b[4];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[0][k] - in_b[9][k] + in_b[11][k] + in_b[12][k] + in_b[15][k] + (2.0f/1.0f) * in_b[16][k] + (2.0f/1.0f) * in_b[21][k] + (2.0f/1.0f) * in_b[27][k] - in_b[32][k] + (2.0f/1.0f) * in_b[33][k] + in_b[34][k] + in_b[35][k] + in_b[36][k] - in_b[42][k] + in_b[44][k] - in_b[45][k] + in_b[46][k] + in_b[47][k];
      } }
    { float * __restrict__ d = out_b[5];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[0][k] - in_b[6][k] + in_b[13][k] + (2.0f/1.0f) * in_b[16][k] + (2.0f/1.0f) * in_b[21][k] + in_b[25][k] + (-2.0f/1.0f) * in_b[27][k] + in_b[28][k] + in_b[32][k] - in_b[35][k] + in_b[36][k] - in_b[38][k] + (-2.0f/1.0f) * in_b[40][k] + in_b[42][k] + in_b[44][k] - in_b[45][k] + in_b[46][k] - in_b[47][k];
      } }
    { float * __restrict__ d = out_b[6];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-2.0f/1.0f) * in_b[3][k] - in_b[9][k] + (-2.0f/1.0f) * in_b[10][k] + in_b[11][k] - in_b[12][k] - in_b[15][k] + (2.0f/1.0f) * in_b[29][k] + (-2.0f/1.0f) * in_b[31][k] + in_b[32][k] + in_b[35][k] - in_b[36][k] - in_b[37][k] + (-2.0f/1.0f) * in_b[39][k] - in_b[42][k] - in_b[44][k] - in_b[45][k] + in_b[46][k] - in_b[47][k];
      } }
    { float * __restrict__ d = out_b[7];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[3][k] + in_b[6][k] + (-2.0f/1.0f) * in_b[10][k] + in_b[13][k] + in_b[25][k] - in_b[28][k] + (2.0f/1.0f) * in_b[29][k] + (2.0f/1.0f) * in_b[31][k] + in_b[32][k] + in_b[35][k] + in_b[36][k] + in_b[41][k] - in_b[42][k] + (2.0f/1.0f) * in_b[43][k] + in_b[44][k] + in_b[45][k] - in_b[46][k] - in_b[47][k];
      } }
    { float * __restrict__ d = out_b[8];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-12.0f/5.0f) * in_b[1][k] + (-6.0f/5.0f) * in_b[4][k] + (6.0f/5.0f) * in_b[11][k] + (-6.0f/5.0f) * in_b[12][k] + (12.0f/5.0f) * in_b[14][k] + (12.0f/5.0f) * in_b[21][k] + (-6.0f/5.0f) * in_b[26][k] + (12.0f/5.0f) * in_b[27][k] + (6.0f/5.0f) * in_b[34][k] + (-6.0f/5.0f) * in_b[37][k] + (-12.0f/5.0f) * in_b[42][k] + (-12.0f/5.0f) * in_b[45][k];
      } }
    { float * __restrict__ d = out_b[9];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (-12.0f/5.0f) * in_b[1][k] + (-6.0f/5.0f) * in_b[6][k] + (6.0f/5.0f) * in_b[8][k] + (-6.0f/5.0f) * in_b[13][k] + (-12.0f/5.0f) * in_b[14][k] + (12.0f/5.0f) * in_b[21][k] + (-6.0f/5.0f) * in_b[23][k] + (-12.0f/5.0f) * in_b[27][k] + (-6.0f/5.0f) * in_b[38][k] + (-6.0f/5.0f) * in_b[41][k] + (12.0f/5.0f) * in_b[42][k] + (-12.0f/5.0f) * in_b[45][k];
      } }
    { float * __restrict__ d = out_b[10];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (6.0f/5.0f) * in_b[4][k] + (12.0f/5.0f) * in_b[10][k] + (6.0f/5.0f) * in_b[11][k] + (6.0f/5.0f) * in_b[12][k] + (-12.0f/5.0f) * in_b[18][k] + (-12.0f/5.0f) * in_b[20][k] + (-6.0f/5.0f) * in_b[26][k] + (12.0f/5.0f) * in_b[31][k] + (-12.0f/5.0f) * in_b[32][k] + (6.0f/5.0f) * in_b[34][k] + (12.0f/5.0f) * in_b[36][k] + (6.0f/5.0f) * in_b[37][k];
      } }
    { float * __restrict__ d = out_b[11];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (6.0f/5.0f) * in_b[6][k] + (6.0f/5.0f) * in_b[8][k] + (12.0f/5.0f) * in_b[10][k] + (-6.0f/5.0f) * in_b[13][k] + (12.0f/5.0f) * in_b[18][k] + (-12.0f/5.0f) * in_b[20][k] + (6.0f/5.0f) * in_b[23][k] + (-12.0f/5.0f) * in_b[31][k] + (-12.0f/5.0f) * in_b[32][k] + (-12.0f/5.0f) * in_b[36][k] + (6.0f/5.0f) * in_b[38][k] + (-6.0f/5.0f) * in_b[41][k];
      } }
    { float * __restrict__ d = out_b[12];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[1][k] + in_b[4][k] + in_b[7][k] + (-2.0f/1.0f) * in_b[14][k] + (2.0f/1.0f) * in_b[17][k] + (-2.0f/1.0f) * in_b[19][k] + in_b[24][k] - in_b[26][k] - in_b[32][k] + in_b[35][k] + in_b[36][k] + in_b[37][k] + (2.0f/1.0f) * in_b[40][k] + in_b[42][k] - in_b[44][k] + in_b[45][k] - in_b[46][k] + in_b[47][k];
      } }
    { float * __restrict__ d = out_b[13];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = (2.0f/1.0f) * in_b[1][k] + in_b[2][k] - in_b[5][k] - in_b[8][k] + (2.0f/1.0f) * in_b[14][k] + (-2.0f/1.0f) * in_b[17][k] + (-2.0f/1.0f) * in_b[19][k] - in_b[23][k] + in_b[32][k] + (2.0f/1.0f) * in_b[33][k] + in_b[35][k] + in_b[36][k] + in_b[41][k] - in_b[42][k] + in_b[44][k] + in_b[45][k] + in_b[46][k] + in_b[47][k];
      } }
    { float * __restrict__ d = out_b[14];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[4][k] + in_b[7][k] + (-2.0f/1.0f) * in_b[18][k] + (-2.0f/1.0f) * in_b[20][k] + (-2.0f/1.0f) * in_b[22][k] - in_b[24][k] - in_b[26][k] + (2.0f/1.0f) * in_b[30][k] - in_b[32][k] + in_b[34][k] + in_b[35][k] + in_b[36][k] - in_b[42][k] + (2.0f/1.0f) * in_b[43][k] + in_b[44][k] - in_b[45][k] - in_b[46][k] - in_b[47][k];
      } }
    { float * __restrict__ d = out_b[15];
      for (size_t k = 0; k < Blen; ++k) {
        d[k] = - in_b[2][k] - in_b[5][k] - in_b[8][k] + (2.0f/1.0f) * in_b[18][k] + (-2.0f/1.0f) * in_b[20][k] + (2.0f/1.0f) * in_b[22][k] + in_b[23][k] + (2.0f/1.0f) * in_b[30][k] - in_b[32][k] - in_b[35][k] - in_b[36][k] + in_b[38][k] + (2.0f/1.0f) * in_b[39][k] - in_b[42][k] + in_b[44][k] + in_b[45][k] - in_b[46][k] + in_b[47][k];
      } }
}

#define FMM_POOL_CAN204_L 19
#define FMM_POOL_CAN204_R 19
#define FMM_POOL_CAN204_P 74
#define FMM_POOL_WR1_LA   12
#define FMM_POOL_WR1_RA   12
#define FMM_POOL_WR1_PA   64
#define FMM_POOL_WR1_LC   28
#define FMM_POOL_WR1_RC   28
#define FMM_POOL_WR1_PC   10
#define FMM_POOL_WR3A_L   31
#define FMM_POOL_WR3A_R   40
#define FMM_POOL_WR3A_P   92

#define FMM_DEFINE_RECURSIVE_DRIVERS(SUF, T) \
/* ---- 1. Standard-basis 4x4:48 can_204 (arXiv:2609.12027) ---- */ \
static inline void fmm_can204_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_##SUF(A, B, C, n); return; } \
    size_t q = n >> 2, q2 = q * q; \
    size_t max_p = FMM_POOL_CAN204_P; if (FMM_POOL_CAN204_L > max_p) max_p = FMM_POOL_CAN204_L; \
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *tmp    = (T*)fmm_aligned_alloc(max_p * 2048 * sizeof(T)); \
    fmm_split4_##SUF(A, bufA16, n); \
    fmm_split4_##SUF(B, bufB16, n); \
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; } \
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; } \
    slp_can204_L_##SUF(pA16, pLA, tmp, q2); \
    slp_can204_R_##SUF(pB16, pRB, tmp, q2); \
    for (int i = 0; i < 48; ++i) fmm_can204_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \
    slp_can204_P_##SUF(pP, pC16, tmp, q2); \
    fmm_merge4_##SUF(bufC16, C, n); \
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16); \
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP); fmm_aligned_free(tmp); \
} \
\
/* ---- 2. OUR WR #1: Square d=16 Alternative-Basis (168 pure-integer res + 108 conv) ---- */ \
/* Recursive multi-level basis transform phi_k = (M_cob)^{\otimes k} on block-split layout! */ \
static inline void fmm_wr1_cob_L_##SUF(T *X, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) return; \
    size_t q = n >> 2, q2 = q * q; \
    T *in16  = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *out16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *tmp   = (T*)fmm_aligned_alloc(FMM_POOL_WR1_LC * 2048 * sizeof(T)); \
    fmm_split4_##SUF(X, in16, n); \
    /* Recurse on each 16 subblock first (tensor product Kronecker commute!) */ \
    for (int i = 0; i < 16; ++i) fmm_wr1_cob_L_##SUF(in16 + i*q2, q, cutoff); \
    T *pin[16], *pout[16]; \
    for (int i = 0; i < 16; ++i) { pin[i] = in16 + i*q2; pout[i] = out16 + i*q2; } \
    slp_wr1_Lcob_##SUF(pin, pout, tmp, q2); \
    fmm_merge4_##SUF(out16, X, n); \
    fmm_aligned_free(in16); fmm_aligned_free(out16); fmm_aligned_free(tmp); \
} \
static inline void fmm_wr1_cob_R_##SUF(T *X, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) return; \
    size_t q = n >> 2, q2 = q * q; \
    T *in16  = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *out16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *tmp   = (T*)fmm_aligned_alloc(FMM_POOL_WR1_RC * 2048 * sizeof(T)); \
    fmm_split4_##SUF(X, in16, n); \
    for (int i = 0; i < 16; ++i) fmm_wr1_cob_R_##SUF(in16 + i*q2, q, cutoff); \
    T *pin[16], *pout[16]; \
    for (int i = 0; i < 16; ++i) { pin[i] = in16 + i*q2; pout[i] = out16 + i*q2; } \
    slp_wr1_Rcob_##SUF(pin, pout, tmp, q2); \
    fmm_merge4_##SUF(out16, X, n); \
    fmm_aligned_free(in16); fmm_aligned_free(out16); fmm_aligned_free(tmp); \
} \
static inline void fmm_wr1_cob_P_##SUF(T *X, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) return; \
    size_t q = n >> 2, q2 = q * q; \
    T *in16  = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *out16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *tmp   = (T*)fmm_aligned_alloc(FMM_POOL_WR1_PC * 2048 * sizeof(T)); \
    fmm_split4_##SUF(X, in16, n); \
    T *pin[16], *pout[16]; \
    for (int i = 0; i < 16; ++i) { pin[i] = in16 + i*q2; pout[i] = out16 + i*q2; } \
    slp_wr1_Pcob_##SUF(pin, pout, tmp, q2); \
    for (int i = 0; i < 16; ++i) fmm_wr1_cob_P_##SUF(out16 + i*q2, q, cutoff); \
    fmm_merge4_##SUF(out16, X, n); \
    fmm_aligned_free(in16); fmm_aligned_free(out16); fmm_aligned_free(tmp); \
} \
static inline void fmm_wr1_res_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_##SUF(A, B, C, n); return; } \
    size_t q = n >> 2, q2 = q * q; \
    size_t max_p = FMM_POOL_WR1_PA; if (FMM_POOL_WR1_LA > max_p) max_p = FMM_POOL_WR1_LA; \
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *tmp    = (T*)fmm_aligned_alloc(max_p * 2048 * sizeof(T)); \
    fmm_split4_##SUF(A, bufA16, n); \
    fmm_split4_##SUF(B, bufB16, n); \
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; } \
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; } \
    slp_wr1_Lalt_##SUF(pA16, pLA, tmp, q2); \
    slp_wr1_Ralt_##SUF(pB16, pRB, tmp, q2); \
    for (int i = 0; i < 48; ++i) fmm_wr1_res_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \
    slp_wr1_Palt_##SUF(pP, pC16, tmp, q2); \
    fmm_merge4_##SUF(bufC16, C, n); \
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16); \
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP); fmm_aligned_free(tmp); \
} \
static inline void fmm_wr1_square16_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_##SUF(A, B, C, n); return; } \
    T *At = (T*)fmm_aligned_alloc(n * n * sizeof(T)); \
    T *Bt = (T*)fmm_aligned_alloc(n * n * sizeof(T)); \
    memcpy(At, A, n * n * sizeof(T)); \
    memcpy(Bt, B, n * n * sizeof(T)); \
    fmm_wr1_cob_L_##SUF(At, n, cutoff); \
    fmm_wr1_cob_R_##SUF(Bt, n, cutoff); \
    fmm_wr1_res_##SUF(At, Bt, C, n, cutoff); \
    fmm_wr1_cob_P_##SUF(C, n, cutoff); \
    fmm_aligned_free(At); fmm_aligned_free(Bt); \
} \
\
/* ---- 3. OUR WR #3A: Half-Integer Stability Record (a=1, 267 ops) ---- */ \
static inline void fmm_wr3a_halfint_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_##SUF(A, B, C, n); return; } \
    size_t q = n >> 2, q2 = q * q; \
    size_t max_p = FMM_POOL_WR3A_P; if (FMM_POOL_WR3A_L > max_p) max_p = FMM_POOL_WR3A_L; if (FMM_POOL_WR3A_R > max_p) max_p = FMM_POOL_WR3A_R; \
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *tmp    = (T*)fmm_aligned_alloc(max_p * 2048 * sizeof(T)); \
    fmm_split4_##SUF(A, bufA16, n); \
    fmm_split4_##SUF(B, bufB16, n); \
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; } \
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; } \
    slp_wr3a_L_##SUF(pA16, pLA, tmp, q2); \
    slp_wr3a_R_##SUF(pB16, pRB, tmp, q2); \
    for (int i = 0; i < 48; ++i) fmm_wr3a_halfint_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \
    slp_wr3a_P_##SUF(pP, pC16, tmp, q2); \
    fmm_merge4_##SUF(bufC16, C, n); \
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16); \
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP); fmm_aligned_free(tmp); \
} \
\
/* ---- 4. Prior Stability SOTA (arXiv:2603.18699 accurate_2335) & WR #3B (a=5/6) ---- */ \
static inline void fmm_acc2335_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_##SUF(A, B, C, n); return; } \
    size_t q = n >> 2, q2 = q * q; \
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    fmm_split4_##SUF(A, bufA16, n); \
    fmm_split4_##SUF(B, bufB16, n); \
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; } \
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; } \
    mat_acc2335_L_##SUF(pA16, pLA, q2); \
    mat_acc2335_R_##SUF(pB16, pRB, q2); \
    for (int i = 0; i < 48; ++i) fmm_acc2335_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \
    mat_acc2335_P_##SUF(pP, pC16, q2); \
    fmm_merge4_##SUF(bufC16, C, n); \
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16); \
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP); \
} \
static inline void fmm_wr3b_a56_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_##SUF(A, B, C, n); return; } \
    size_t q = n >> 2, q2 = q * q; \
    T *bufA16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufB16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufC16 = (T*)fmm_aligned_alloc(16 * q2 * sizeof(T)); \
    T *bufLA  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufRB  = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    T *bufP   = (T*)fmm_aligned_alloc(48 * q2 * sizeof(T)); \
    fmm_split4_##SUF(A, bufA16, n); \
    fmm_split4_##SUF(B, bufB16, n); \
    T *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48]; \
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; } \
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; } \
    mat_wr3b_a56_L_##SUF(pA16, pLA, q2); \
    mat_wr3b_a56_R_##SUF(pB16, pRB, q2); \
    for (int i = 0; i < 48; ++i) fmm_wr3b_a56_##SUF(pLA[i], pRB[i], pP[i], q, cutoff); \
    mat_wr3b_a56_P_##SUF(pP, pC16, q2); \
    fmm_merge4_##SUF(bufC16, C, n); \
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16); \
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP); \
} \
\
/* ---- 5. Strassen-Winograd <2x2x2 : 7> (15 additions) ---- */ \
static inline void fmm_strassen_winograd_##SUF(const T *A, const T *B, T *C, size_t n, size_t cutoff) { \
    if (n <= cutoff || (n & 1) != 0) { fmm_gemm_avx2_##SUF(A, B, C, n); return; } \
    size_t h = n >> 1, h2 = h * h; \
    T *W = (T*)fmm_aligned_alloc(20 * h2 * sizeof(T)); \
    T *A11=W+0*h2, *A12=W+1*h2, *A21=W+2*h2, *A22=W+3*h2; \
    T *B11=W+4*h2, *B12=W+5*h2, *B21=W+6*h2, *B22=W+7*h2; \
    T *S1=W+8*h2, *S2=W+9*h2, *S3=W+10*h2, *S4=W+11*h2; \
    T *T1=W+12*h2, *T2=W+13*h2, *T3=W+14*h2, *T4=W+15*h2; \
    T *M1=W+16*h2, *M2=W+17*h2, *M3=W+18*h2, *M4=W+19*h2; \
    for (size_t r = 0; r < h; ++r) { \
        memcpy(A11+r*h, A+r*n, h*sizeof(T)); memcpy(A12+r*h, A+r*n+h, h*sizeof(T)); \
        memcpy(A21+r*h, A+(r+h)*n, h*sizeof(T)); memcpy(A22+r*h, A+(r+h)*n+h, h*sizeof(T)); \
        memcpy(B11+r*h, B+r*n, h*sizeof(T)); memcpy(B12+r*h, B+r*n+h, h*sizeof(T)); \
        memcpy(B21+r*h, B+(r+h)*n, h*sizeof(T)); memcpy(B22+r*h, B+(r+h)*n+h, h*sizeof(T)); \
    } \
    for (size_t k = 0; k < h2; ++k) { \
        S1[k] = A21[k] + A22[k]; S2[k] = S1[k] - A11[k]; S3[k] = A11[k] - A21[k]; S4[k] = A12[k] - S2[k]; \
        T1[k] = B12[k] - B11[k]; T2[k] = B22[k] - T1[k]; T3[k] = B22[k] - B12[k]; T4[k] = T2[k] - B21[k]; \
    } \
    T *M5 = (T*)fmm_aligned_alloc(3 * h2 * sizeof(T)); T *M6 = M5 + h2, *M7 = M5 + 2*h2; \
    fmm_strassen_winograd_##SUF(A11, B11, M1, h, cutoff); \
    fmm_strassen_winograd_##SUF(A12, B21, M2, h, cutoff); \
    fmm_strassen_winograd_##SUF(S4,  B22, M3, h, cutoff); \
    fmm_strassen_winograd_##SUF(A22, T4,  M4, h, cutoff); \
    fmm_strassen_winograd_##SUF(S1,  T1,  M5, h, cutoff); \
    fmm_strassen_winograd_##SUF(S2,  T2,  M6, h, cutoff); \
    fmm_strassen_winograd_##SUF(S3,  T3,  M7, h, cutoff); \
    for (size_t r = 0; r < h; ++r) { \
        for (size_t c = 0; c < h; ++c) { \
            size_t k = r*h + c; \
            T u1 = M1[k] + M2[k]; \
            T u2 = M1[k] + M6[k]; \
            T u3 = u2 + M7[k]; \
            T u4 = u2 + M5[k]; \
            C[r*n + c]         = u1; \
            C[r*n + c + h]     = u4 + M3[k]; \
            C[(r+h)*n + c]     = u3 - M4[k]; \
            C[(r+h)*n + c + h] = u3 + M5[k]; \
        } \
    } \
    fmm_aligned_free(M5); fmm_aligned_free(W); \
}

FMM_DEFINE_RECURSIVE_DRIVERS(f64, double)
FMM_DEFINE_RECURSIVE_DRIVERS(f32, float)

/* ---- Parallel OpenMP Top-Level Wrapper (parallelizes the 48 independent recursive products!) ---- */
#ifdef _OPENMP
static inline void fmm_wr1_square16_omp_f32(const float *A, const float *B, float *C, size_t n, size_t cutoff) {
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_f32(A, B, C, n); return; }
    size_t q = n >> 2, q2 = q * q;
    float *At = (float*)fmm_aligned_alloc(n * n * sizeof(float));
    float *Bt = (float*)fmm_aligned_alloc(n * n * sizeof(float));
    memcpy(At, A, n * n * sizeof(float));
    memcpy(Bt, B, n * n * sizeof(float));
    #pragma omp parallel sections
    {
        #pragma omp section
        fmm_wr1_cob_L_f32(At, n, cutoff);
        #pragma omp section
        fmm_wr1_cob_R_f32(Bt, n, cutoff);
    }
    size_t max_p = FMM_POOL_WR1_PA; if (FMM_POOL_WR1_LA > max_p) max_p = FMM_POOL_WR1_LA;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(At, bufA16, n);
    fmm_split4_f32(Bt, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }
    #pragma omp parallel sections
    {
        #pragma omp section
        slp_wr1_Lalt_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_wr1_Ralt_f32(pB16, pRB, tmp2, q2);
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_wr1_res_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_wr1_Palt_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, C, n);
    fmm_wr1_cob_P_f32(C, n, cutoff);
    fmm_aligned_free(At); fmm_aligned_free(Bt);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}

/* Parallel OpenMP inner-only WR1 wrapper (for amortized/pre-encoded A, B in alternative basis!) */
static inline void fmm_wr1_res_omp_f32(const float *At, const float *Bt, float *Ct, size_t n, size_t cutoff) {
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_f32(At, Bt, Ct, n); return; }
    size_t q = n >> 2, q2 = q * q;
    size_t max_p = FMM_POOL_WR1_PA; if (FMM_POOL_WR1_LA > max_p) max_p = FMM_POOL_WR1_LA;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(At, bufA16, n);
    fmm_split4_f32(Bt, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }
    #pragma omp parallel sections
    {
        #pragma omp section
        slp_wr1_Lalt_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_wr1_Ralt_f32(pB16, pRB, tmp2, q2);
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_wr1_res_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_wr1_Palt_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, Ct, n);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}

/* Parallel OpenMP can_204 and WR3A wrappers for apples-to-apples multi-threaded comparison */
static inline void fmm_can204_omp_f32(const float *A, const float *B, float *C, size_t n, size_t cutoff) {
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_f32(A, B, C, n); return; }
    size_t q = n >> 2, q2 = q * q;
    size_t max_p = FMM_POOL_CAN204_P; if (FMM_POOL_CAN204_L > max_p) max_p = FMM_POOL_CAN204_L;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(A, bufA16, n); fmm_split4_f32(B, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }
    #pragma omp parallel sections
    {
        #pragma omp section
        slp_can204_L_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_can204_R_f32(pB16, pRB, tmp2, q2);
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_can204_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_can204_P_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, C, n);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}

static inline void fmm_wr3a_halfint_omp_f32(const float *A, const float *B, float *C, size_t n, size_t cutoff) {
    if (n <= cutoff || (n & 3) != 0) { fmm_gemm_avx2_f32(A, B, C, n); return; }
    size_t q = n >> 2, q2 = q * q;
    size_t max_p = FMM_POOL_WR3A_P; if (FMM_POOL_WR3A_L > max_p) max_p = FMM_POOL_WR3A_L; if (FMM_POOL_WR3A_R > max_p) max_p = FMM_POOL_WR3A_R;
    float *bufA16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufB16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufC16 = (float*)fmm_aligned_alloc(16 * q2 * sizeof(float));
    float *bufLA  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufRB  = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *bufP   = (float*)fmm_aligned_alloc(48 * q2 * sizeof(float));
    float *tmp1   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    float *tmp2   = (float*)fmm_aligned_alloc(max_p * 2048 * sizeof(float));
    fmm_split4_f32(A, bufA16, n); fmm_split4_f32(B, bufB16, n);
    float *pA16[16], *pB16[16], *pC16[16], *pLA[48], *pRB[48], *pP[48];
    for (int i = 0; i < 16; ++i) { pA16[i] = bufA16 + i*q2; pB16[i] = bufB16 + i*q2; pC16[i] = bufC16 + i*q2; }
    for (int i = 0; i < 48; ++i) { pLA[i] = bufLA + i*q2; pRB[i] = bufRB + i*q2; pP[i] = bufP + i*q2; }
    #pragma omp parallel sections
    {
        #pragma omp section
        slp_wr3a_L_f32(pA16, pLA, tmp1, q2);
        #pragma omp section
        slp_wr3a_R_f32(pB16, pRB, tmp2, q2);
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < 48; ++i) fmm_wr3a_halfint_f32(pLA[i], pRB[i], pP[i], q, cutoff);
    slp_wr3a_P_f32(pP, pC16, tmp1, q2);
    fmm_merge4_f32(bufC16, C, n);
    fmm_aligned_free(bufA16); fmm_aligned_free(bufB16); fmm_aligned_free(bufC16);
    fmm_aligned_free(bufLA); fmm_aligned_free(bufRB); fmm_aligned_free(bufP);
    fmm_aligned_free(tmp1); fmm_aligned_free(tmp2);
}

static inline void fmm_gemm_avx2_omp_f32(const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C, size_t n) {
    memset(C, 0, n * n * sizeof(float));
    const size_t BK = 64, BN = 64;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 4) {
        for (size_t kk = 0; kk < n; kk += BK) {
            size_t kmax = (kk + BK < n) ? kk + BK : n;
            for (size_t jj = 0; jj < n; jj += BN) {
                size_t jmax = (jj + BN < n) ? jj + BN : n;
                for (size_t j = jj; j + 16 <= jmax; j += 16) {
                    __m256 c00 = _mm256_loadu_ps(&C[(i+0)*n + j]);     __m256 c01 = _mm256_loadu_ps(&C[(i+0)*n + j + 8]);
                    __m256 c10 = _mm256_loadu_ps(&C[(i+1)*n + j]);     __m256 c11 = _mm256_loadu_ps(&C[(i+1)*n + j + 8]);
                    __m256 c20 = _mm256_loadu_ps(&C[(i+2)*n + j]);     __m256 c21 = _mm256_loadu_ps(&C[(i+2)*n + j + 8]);
                    __m256 c30 = _mm256_loadu_ps(&C[(i+3)*n + j]);     __m256 c31 = _mm256_loadu_ps(&C[(i+3)*n + j + 8]);
                    for (size_t k = kk; k < kmax; ++k) {
                        __m256 b0 = _mm256_loadu_ps(&B[k*n + j]);     __m256 b1 = _mm256_loadu_ps(&B[k*n + j + 8]);
                        __m256 a0 = _mm256_broadcast_ss(&A[(i+0)*n + k]); __m256 a1 = _mm256_broadcast_ss(&A[(i+1)*n + k]);
                        __m256 a2 = _mm256_broadcast_ss(&A[(i+2)*n + k]); __m256 a3 = _mm256_broadcast_ss(&A[(i+3)*n + k]);
                        c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
                        c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
                        c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
                        c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
                    }
                    _mm256_storeu_ps(&C[(i+0)*n + j], c00);     _mm256_storeu_ps(&C[(i+0)*n + j + 8], c01);
                    _mm256_storeu_ps(&C[(i+1)*n + j], c10);     _mm256_storeu_ps(&C[(i+1)*n + j + 8], c11);
                    _mm256_storeu_ps(&C[(i+2)*n + j], c20);     _mm256_storeu_ps(&C[(i+2)*n + j + 8], c21);
                    _mm256_storeu_ps(&C[(i+3)*n + j], c30);     _mm256_storeu_ps(&C[(i+3)*n + j + 8], c31);
                }
            }
        }
    }
}
#endif

#ifdef __cplusplus
}
#endif
#endif /* FAST_MATMUL_4X4_48_H */

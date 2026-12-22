/*
 * bench_fast_matmul.c — Exact Integer Validation, IEEE-754 Accuracy Audit,
 * and Real AVX2/FMA Wall-Clock Throughput Benchmark for <4x4x4 : 48> Kernels.
 *
 * Compile:
 *   gcc -O3 -march=native -mavx2 -mfma -fopenmp bench_fast_matmul.c -lm -o bench_fast_matmul.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "fast_matmul_4x4_48.h"

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (rng_state = x);
}
static double rand_uniform_f64(void) {
    return ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}
static int rand_int_small(void) {
    return (int)(xorshift64() % 5ULL) - 2; /* {-2,-1,0,1,2} */
}

static void ref_gemm_f64(const double *A, const double *B, double *C, size_t n) {
    fmm_gemm_avx2_f64(A, B, C, n);
}

static void err_stats_f32(const float *C, const double *Cref, const double *A, const double *B,
                          size_t n, double *rel_max, double *rel_frob) {
    double na = 0.0, nb = 0.0, emax = 0.0, ef2 = 0.0;
    for (size_t i = 0; i < n * n; ++i) {
        na += A[i] * A[i];
        nb += B[i] * B[i];
        double e = fabs((double)C[i] - Cref[i]);
        if (e > emax) emax = e;
        ef2 += e * e;
    }
    double denom = sqrt(na) * sqrt(nb);
    *rel_max = emax / denom;
    *rel_frob = sqrt(ef2) / denom;
}

static void err_stats_f64(const double *C, const double *Cref, const double *A, const double *B,
                          size_t n, double *rel_max, double *rel_frob) {
    double na = 0.0, nb = 0.0, emax = 0.0, ef2 = 0.0;
    for (size_t i = 0; i < n * n; ++i) {
        na += A[i] * A[i];
        nb += B[i] * B[i];
        double e = fabs(C[i] - Cref[i]);
        if (e > emax) emax = e;
        ef2 += e * e;
    }
    double denom = sqrt(na) * sqrt(nb);
    *rel_max = emax / denom;
    *rel_frob = sqrt(ef2) / denom;
}

typedef void (*fn_f64)(const double*, const double*, double*, size_t, size_t);
typedef void (*fn_f32)(const float*, const float*, float*, size_t, size_t);

int main(void) {
    printf("===========================================================================\n");
    printf("FAST MATMUL <4x4x4 : 48> DROP-IN AVX2/FMA VALIDATION & BENCHMARK SUITE\n");
    printf("OpenMP max threads = %d\n", omp_get_max_threads());
    printf("===========================================================================\n\n");

    /* -----------------------------------------------------------------------
     * PART 1: EXACT INTEGER BIT-FOR-BIT VERIFICATION (cutoff = 1, depths 1..3)
     * ----------------------------------------------------------------------- */
    printf("--- PART 1: EXACT INTEGER RECURSIVE VERIFICATION (cutoff=1, n=4, 16, 64) ---\n");
    const size_t exact_ns[3] = {4, 16, 64};
    for (int ni = 0; ni < 3; ++ni) {
        size_t n = exact_ns[ni];
        double *A = (double*)fmm_aligned_alloc(n*n*sizeof(double));
        double *B = (double*)fmm_aligned_alloc(n*n*sizeof(double));
        double *Cref = (double*)fmm_aligned_alloc(n*n*sizeof(double));
        double *C = (double*)fmm_aligned_alloc(n*n*sizeof(double));
        rng_state = 0x123456789abcdef0ULL + (uint64_t)n;
        for (size_t i = 0; i < n*n; ++i) { A[i] = (double)rand_int_small(); B[i] = (double)rand_int_small(); }
        ref_gemm_f64(A, B, Cref, n);

        const char *names[6] = {"Strassen-Winograd", "can_204 (2609.12027)", "WR1_square16 (168+108)",
                                "WR3A_halfint (267)", "acc2335 (2603.18699)", "WR3B_a56 (rational)"};
        fn_f64 fns[6] = {fmm_strassen_winograd_f64, fmm_can204_f64, fmm_wr1_square16_f64,
                         fmm_wr3a_halfint_f64, fmm_acc2335_f64, fmm_wr3b_a56_f64};
        for (int k = 0; k < 6; ++k) {
            fns[k](A, B, C, n, 1);
            double emax = 0.0;
            for (size_t i = 0; i < n*n; ++i) {
                double e = fabs(C[i] - Cref[i]);
                if (e > emax) emax = e;
            }
            /* Note: WR3B_a56 has factor 1/5 so f64 rounding ~1e-13; all dyadic schemes are EXACT 0.0! */
            int ok = (k == 5) ? (emax < 1e-10) : (emax == 0.0);
            printf("  n=%2zu | %-24s | max_abs_err = %.3e | %s\n", n, names[k], emax, ok ? "PASS" : "FAIL");
            if (!ok) return 2;
        }
        fmm_aligned_free(A); fmm_aligned_free(B); fmm_aligned_free(Cref); fmm_aligned_free(C);
    }

    /* -----------------------------------------------------------------------
     * PART 2: EMPIRICAL IEEE-754 FLOAT32 ACCURACY BENCHMARK (Pure Recursion k=1..4)
     * ----------------------------------------------------------------------- */
    printf("\n--- PART 2: IEEE-754 FLOAT32 ACCURACY vs DEPTH (cutoff=1, uniform [-1,1]) ---\n");
    printf("  (Comparing relative max-entry error and Frobenius error vs exact float64)\n");
    const size_t acc_ns[4] = {4, 16, 64, 256};
    const int acc_trials[4] = {200, 100, 20, 2};
    const char *anames[6] = {"Schoolbook_AVX2", "can_204 (2609.12027)", "WR1_square16 (168+108)",
                             "acc2335 (2603.18699)", "WR3A_halfint (a=1,267)", "WR3B_a56 (a=5/6)"};
    double acc_max_rec[4][6], acc_frob_rec[4][6];

    for (int ni = 0; ni < 4; ++ni) {
        size_t n = acc_ns[ni];
        int tr = acc_trials[ni];
        double *Ad = (double*)fmm_aligned_alloc(n*n*sizeof(double));
        double *Bd = (double*)fmm_aligned_alloc(n*n*sizeof(double));
        double *Cref = (double*)fmm_aligned_alloc(n*n*sizeof(double));
        float *Af = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Bf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Cf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        double sum_max[6] = {0}, sum_frob[6] = {0};

        rng_state = 0xfeedfacecafebeefULL + (uint64_t)n;
        for (int t = 0; t < tr; ++t) {
            for (size_t i = 0; i < n*n; ++i) {
                Af[i] = (float)rand_uniform_f64();
                Bf[i] = (float)rand_uniform_f64();
                Ad[i] = (double)Af[i];
                Bd[i] = (double)Bf[i];
            }
            ref_gemm_f64(Ad, Bd, Cref, n);
            for (int k = 0; k < 6; ++k) {
                if (k == 0) fmm_gemm_avx2_f32(Af, Bf, Cf, n);
                else if (k == 1) fmm_can204_f32(Af, Bf, Cf, n, 1);
                else if (k == 2) fmm_wr1_square16_f32(Af, Bf, Cf, n, 1);
                else if (k == 3) fmm_acc2335_f32(Af, Bf, Cf, n, 1);
                else if (k == 4) fmm_wr3a_halfint_f32(Af, Bf, Cf, n, 1);
                else fmm_wr3b_a56_f32(Af, Bf, Cf, n, 1);
                double rm, rf;
                err_stats_f32(Cf, Cref, Ad, Bd, n, &rm, &rf);
                sum_max[k] += rm;
                sum_frob[k] += rf;
            }
        }
        printf("  n=%3zu (depth k=%d, %d trials):\n", n, ni+1, tr);
        for (int k = 0; k < 6; ++k) {
            acc_max_rec[ni][k] = sum_max[k] / tr;
            acc_frob_rec[ni][k] = sum_frob[k] / tr;
            printf("    %-24s | rel_max = %.4e | rel_frob = %.4e\n",
                   anames[k], acc_max_rec[ni][k], acc_frob_rec[ni][k]);
        }
        fmm_aligned_free(Ad); fmm_aligned_free(Bd); fmm_aligned_free(Cref);
        fmm_aligned_free(Af); fmm_aligned_free(Bf); fmm_aligned_free(Cf);
    }

    /* -----------------------------------------------------------------------
     * PART 3: SINGLE-THREADED AVX2/FMA WALL-CLOCK GFLOPS (Calibrated Cache Cutoffs!)
     * ----------------------------------------------------------------------- */
    printf("\n--- PART 3: SINGLE-THREADED AVX2/FMA WALL-CLOCK THROUGHPUT (L1/L2-Tiled SLPs, Calibrated Cutoffs) ---\n");
    const size_t bench_ns[3] = {1024, 2048, 4096};
    const size_t bench_cuts4[3] = {256, 512, 512}; /* 1 level at 1024/2048 (leaf=256/512 in L2/L3), 2 levels at 4096 (leaf=256) */
    const size_t bench_cuts2[3] = {256, 512, 512};
    const int bench_reps[3] = {3, 2, 1};
    double st_gflops_f32[3][6], st_gflops_f64[3][6];
    double st_sec_f32[3][6], st_sec_f64[3][6];
    const char *bnames[6] = {"Schoolbook_AVX2", "Strassen-Winograd", "can_204 (2609.12027)",
                             "WR1_square16 (168+108)", "WR1_inner168 (pre-enc)", "WR3A_halfint (267)"};

    for (int ni = 0; ni < 3; ++ni) {
        size_t n = bench_ns[ni];
        size_t cut_4 = (n == 4096) ? 256 : bench_cuts4[ni];
        size_t cut_2 = bench_cuts2[ni];
        int reps = bench_reps[ni];
        double flops = 2.0 * (double)n * (double)n * (double)n;

        /* float32 */
        float *Af = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Bf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Atf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Btf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Cf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Cref_f = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        rng_state = 0xabcdef1234567890ULL + n;
        for (size_t i = 0; i < n*n; ++i) { Af[i] = (float)rand_uniform_f64(); Bf[i] = (float)rand_uniform_f64(); }
        memcpy(Atf, Af, n*n*sizeof(float)); memcpy(Btf, Bf, n*n*sizeof(float));
        fmm_wr1_cob_L_f32(Atf, n, cut_4); fmm_wr1_cob_R_f32(Btf, n, cut_4);

        fmm_gemm_avx2_f32(Af, Bf, Cref_f, n);
        printf("  [float32] n=%zu (4x4 cutoff=%zu, Strassen cutoff=%zu, best of %d):\n", n, cut_4, cut_2, reps);
        for (int k = 0; k < 6; ++k) {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                double t0 = wall_sec();
                if (k == 0) fmm_gemm_avx2_f32(Af, Bf, Cf, n);
                else if (k == 1) fmm_strassen_winograd_f32(Af, Bf, Cf, n, cut_2);
                else if (k == 2) fmm_can204_f32(Af, Bf, Cf, n, cut_4);
                else if (k == 3) fmm_wr1_square16_f32(Af, Bf, Cf, n, cut_4);
                else if (k == 4) fmm_wr1_res_f32(Atf, Btf, Cf, n, cut_4);
                else fmm_wr3a_halfint_f32(Af, Bf, Cf, n, cut_4);
                double dt = wall_sec() - t0;
                if (dt < best) best = dt;
            }
            if (k == 4) fmm_wr1_cob_P_f32(Cf, n, cut_4); /* decode just for accuracy verification */
            double emax = 0.0;
            for (size_t i = 0; i < n*n; ++i) { double e = fabs((double)Cf[i] - (double)Cref_f[i]); if (e > emax) emax = e; }
            double eff_gf = flops / best / 1e9;
            st_sec_f32[ni][k] = best;
            st_gflops_f32[ni][k] = eff_gf;
            printf("    %-24s | %8.2f ms | %6.2f eff-GFLOPS | speedup=%.3fx | max_diff=%.2e\n",
                   bnames[k], best*1e3, eff_gf, st_sec_f32[ni][0] / best, emax);
        }
        fmm_aligned_free(Af); fmm_aligned_free(Bf); fmm_aligned_free(Atf); fmm_aligned_free(Btf);
        fmm_aligned_free(Cf); fmm_aligned_free(Cref_f);

        /* float64 (skip n=4096 single-threaded to save time; run n=1024 and n=2048!) */
        if (n <= 2048) {
            double *Ad = (double*)fmm_aligned_alloc(n*n*sizeof(double));
            double *Bd = (double*)fmm_aligned_alloc(n*n*sizeof(double));
            double *Atd = (double*)fmm_aligned_alloc(n*n*sizeof(double));
            double *Btd = (double*)fmm_aligned_alloc(n*n*sizeof(double));
            double *Cd = (double*)fmm_aligned_alloc(n*n*sizeof(double));
            double *Cref_d = (double*)fmm_aligned_alloc(n*n*sizeof(double));
            rng_state = 0xabcdef1234567890ULL + n + 77;
            for (size_t i = 0; i < n*n; ++i) { Ad[i] = rand_uniform_f64(); Bd[i] = rand_uniform_f64(); }
            memcpy(Atd, Ad, n*n*sizeof(double)); memcpy(Btd, Bd, n*n*sizeof(double));
            fmm_wr1_cob_L_f64(Atd, n, cut_4); fmm_wr1_cob_R_f64(Btd, n, cut_4);

            fmm_gemm_avx2_f64(Ad, Bd, Cref_d, n);
            printf("  [float64] n=%zu (4x4 cutoff=%zu, Strassen cutoff=%zu, best of %d):\n", n, cut_4, cut_2, reps);
            for (int k = 0; k < 6; ++k) {
                double best = 1e9;
                for (int r = 0; r < reps; ++r) {
                    double t0 = wall_sec();
                    if (k == 0) fmm_gemm_avx2_f64(Ad, Bd, Cd, n);
                    else if (k == 1) fmm_strassen_winograd_f64(Ad, Bd, Cd, n, cut_2);
                    else if (k == 2) fmm_can204_f64(Ad, Bd, Cd, n, cut_4);
                    else if (k == 3) fmm_wr1_square16_f64(Ad, Bd, Cd, n, cut_4);
                    else if (k == 4) fmm_wr1_res_f64(Atd, Btd, Cd, n, cut_4);
                    else fmm_wr3a_halfint_f64(Ad, Bd, Cd, n, cut_4);
                    double dt = wall_sec() - t0;
                    if (dt < best) best = dt;
                }
                if (k == 4) fmm_wr1_cob_P_f64(Cd, n, cut_4);
                double rm, rf;
                err_stats_f64(Cd, Cref_d, Ad, Bd, n, &rm, &rf);
                double eff_gf = flops / best / 1e9;
                st_sec_f64[ni][k] = best;
                st_gflops_f64[ni][k] = eff_gf;
                printf("    %-24s | %8.2f ms | %6.2f eff-GFLOPS | speedup=%.3fx | rel_max=%.2e | rel_frob=%.2e\n",
                       bnames[k], best*1e3, eff_gf, st_sec_f64[ni][0] / best, rm, rf);
            }
            fmm_aligned_free(Ad); fmm_aligned_free(Bd); fmm_aligned_free(Atd); fmm_aligned_free(Btd);
            fmm_aligned_free(Cd); fmm_aligned_free(Cref_d);
        } else {
            for (int k = 0; k < 6; ++k) { st_sec_f64[ni][k] = 0.0; st_gflops_f64[ni][k] = 0.0; }
        }
    }

    /* -----------------------------------------------------------------------
     * PART 4: MULTI-THREADED OPENMP AVX2/FMA THROUGHPUT (float32, n=1024, 2048, 4096)
     * ----------------------------------------------------------------------- */
    printf("\n--- PART 4: MULTI-THREADED OPENMP AVX2/FMA (float32, n=1024, 2048, 4096) ---\n");
    const size_t omp_ns[3] = {1024, 2048, 4096};
    const size_t omp_cuts[3] = {256, 512, 256};
    const char *onames[5] = {"Schoolbook_OMP", "can_204_OMP", "WR1_168_OMP(cold)", "WR1_168_OMP(pre-enc)", "WR3A_267_OMP"};
    double omp_sec[3][5], omp_gf[3][5];
    for (int ni = 0; ni < 3; ++ni) {
        size_t n = omp_ns[ni];
        size_t cut_4 = omp_cuts[ni];
        double flops = 2.0 * (double)n * (double)n * (double)n;
        float *Af = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Bf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Atf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *Btf = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *C0 = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        float *C1 = (float*)fmm_aligned_alloc(n*n*sizeof(float));
        rng_state = 0x9999888877776666ULL + n;
        for (size_t i = 0; i < n*n; ++i) { Af[i] = (float)rand_uniform_f64(); Bf[i] = (float)rand_uniform_f64(); }
        memcpy(Atf, Af, n*n*sizeof(float)); memcpy(Btf, Bf, n*n*sizeof(float));
        fmm_wr1_cob_L_f32(Atf, n, cut_4); fmm_wr1_cob_R_f32(Btf, n, cut_4);

        fmm_gemm_avx2_omp_f32(Af, Bf, C0, n);
        int reps = (n <= 2048) ? 3 : 2;
        printf("  n=%4zu (cut=%3zu, best of %d):\n", n, cut_4, reps);
        for (int k = 0; k < 5; ++k) {
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                double t0 = wall_sec();
                if (k == 0) fmm_gemm_avx2_omp_f32(Af, Bf, C1, n);
                else if (k == 1) fmm_can204_omp_f32(Af, Bf, C1, n, cut_4);
                else if (k == 2) fmm_wr1_square16_omp_f32(Af, Bf, C1, n, cut_4);
                else if (k == 3) fmm_wr1_res_omp_f32(Atf, Btf, C1, n, cut_4);
                else fmm_wr3a_halfint_omp_f32(Af, Bf, C1, n, cut_4);
                double dt = wall_sec() - t0;
                if (dt < best) best = dt;
            }
            if (k == 3) fmm_wr1_cob_P_f32(C1, n, cut_4);
            double emax = 0.0;
            for (size_t i = 0; i < n*n; ++i) { double e = fabs((double)C1[i] - (double)C0[i]); if (e > emax) emax = e; }
            omp_sec[ni][k] = best;
            omp_gf[ni][k] = flops / best / 1e9;
            printf("    %-22s | %8.2f ms | %6.2f eff-GF | speedup=%.3fx | max_diff=%.2e\n",
                   onames[k], best*1e3, omp_gf[ni][k], omp_sec[ni][0] / best, emax);
        }
        fmm_aligned_free(Af); fmm_aligned_free(Bf); fmm_aligned_free(Atf); fmm_aligned_free(Btf);
        fmm_aligned_free(C0); fmm_aligned_free(C1);
    }

    /* Emit JSON summary for paper tables & figures */
    FILE *jf = fopen("benchmark_results.json", "w");
    if (jf) {
        fprintf(jf, "{\n  \"threads\": %d,\n", omp_get_max_threads());
        fprintf(jf, "  \"accuracy_f32_pure_recursion\": {\n");
        for (int ni = 0; ni < 4; ++ni) {
            fprintf(jf, "    \"n%zu\": {", acc_ns[ni]);
            for (int k = 0; k < 6; ++k) {
                fprintf(jf, "\"%s\": {\"rel_max\": %.6e, \"rel_frob\": %.6e}%s",
                        anames[k], acc_max_rec[ni][k], acc_frob_rec[ni][k], k < 5 ? ", " : "");
            }
            fprintf(jf, "}%s\n", ni < 3 ? "," : "");
        }
        fprintf(jf, "  },\n  \"single_thread_f32\": {\n");
        for (int ni = 0; ni < 3; ++ni) {
            fprintf(jf, "    \"n%zu\": {", bench_ns[ni]);
            for (int k = 0; k < 6; ++k) {
                fprintf(jf, "\"%s\": {\"ms\": %.4f, \"eff_gflops\": %.3f, \"speedup\": %.4f}%s",
                        bnames[k], st_sec_f32[ni][k]*1e3, st_gflops_f32[ni][k], st_sec_f32[ni][0]/st_sec_f32[ni][k], k < 5 ? ", " : "");
            }
            fprintf(jf, "}%s\n", ni < 2 ? "," : "");
        }
        fprintf(jf, "  },\n  \"single_thread_f64\": {\n");
        for (int ni = 0; ni < 2; ++ni) {
            fprintf(jf, "    \"n%zu\": {", bench_ns[ni]);
            for (int k = 0; k < 6; ++k) {
                fprintf(jf, "\"%s\": {\"ms\": %.4f, \"eff_gflops\": %.3f, \"speedup\": %.4f}%s",
                        bnames[k], st_sec_f64[ni][k]*1e3, st_gflops_f64[ni][k], st_sec_f64[ni][0]/st_sec_f64[ni][k], k < 5 ? ", " : "");
            }
            fprintf(jf, "}%s\n", ni < 1 ? "," : "");
        }
        fprintf(jf, "  },\n  \"openmp_f32\": {\n");
        for (int ni = 0; ni < 3; ++ni) {
            fprintf(jf, "    \"n%zu\": {", omp_ns[ni]);
            for (int k = 0; k < 5; ++k) {
                fprintf(jf, "\"%s\": {\"ms\": %.3f, \"eff_gf\": %.2f, \"speedup\": %.4f}%s",
                        onames[k], omp_sec[ni][k]*1e3, omp_gf[ni][k], omp_sec[ni][0]/omp_sec[ni][k], k < 4 ? ", " : "");
            }
            fprintf(jf, "}%s\n", ni < 2 ? "," : "");
        }
        fprintf(jf, "  }\n}\n");
        fclose(jf);
        printf("\nSaved benchmark_results.json!\n");
    }
    return 0;
}

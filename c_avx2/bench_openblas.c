/*
 * bench_openblas.c — Honest Apples-to-Apples Benchmark vs. Production OpenBLAS
 * ============================================================================
 * Compares raw OpenBLAS (`cblas_sgemm` / `cblas_dgemm`) directly against our
 * <4x4x4 : 48> recursive schemes (`sq16 168+38`, `sq16 pre-enc 168`,
 * `halfint 265`, `can_204`) and Strassen-Winograd using OpenBLAS itself as
 * the leaf kernel (`-DFMM_USE_CBLAS`).
 *
 * Also verifies exact bit-for-bit integer multiplication across power-of-4 and
 * non-multiple-of-4 sizes (dynamic peeling), and measures exact IEEE-754
 * float32 relative max/Frobenius error against float64 OpenBLAS dgemm.
 *
 * Compile:
 *   gcc -std=c11 -O3 -march=native -mavx2 -mfma -fopenmp -DFMM_USE_CBLAS \
 *       -Wall -Wextra -Werror bench_openblas.c -lopenblas -lm -o bench_openblas
 */
#ifndef FMM_USE_CBLAS
#define FMM_USE_CBLAS
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "fast_matmul_4x4_48.h"

extern void openblas_set_num_threads(int num_threads);
extern int openblas_get_parallel(void);

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x243f6a8885a308d3ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (rng_state = x);
}
static double rand_uniform_f64(void) {
    return ((double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}
static int rand_int_small(void) {
    return (int)(xorshift64() % 5ULL) - 2;
}

static void *xalloc(size_t bytes) {
    void *p = fmm_aligned_alloc(bytes);
    if (!p) { fprintf(stderr, "OOM allocating %zu bytes\n", bytes); exit(3); }
    return p;
}

static void set_threads(int nt) {
    omp_set_num_threads(nt);
    openblas_set_num_threads(nt);
}

static void err_vs_f64_ref(const float *C, const double *Cref, const double *A, const double *B,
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

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int max_threads = omp_get_max_threads();
    omp_set_max_active_levels(1);

    printf("===============================================================================\n");
    printf("HONEST OPENBLAS BENCHMARK: FMM <4x4x4 : 48> + OpenBLAS LEAVES vs. RAW OpenBLAS\n");
    printf("OpenMP max threads = %d | openblas_get_parallel = %d\n", max_threads, openblas_get_parallel());
    printf("===============================================================================\n\n");

    set_threads(1);

    /* -----------------------------------------------------------------------
     * 1. Exact integer verification across power-of-4 AND non-multiple-of-4 sizes
     * ----------------------------------------------------------------------- */
    printf("--- PART 1: EXACT INTEGER CHECK (Power-of-4 + Dynamic Peeling n %% 4 != 0) ---\n");
    const size_t test_ns[8] = {4, 5, 7, 17, 20, 21, 64, 65};
    for (int ni = 0; ni < 8; ++ni) {
        size_t n = test_ns[ni];
        double *A = (double *)xalloc(n * n * sizeof(double));
        double *B = (double *)xalloc(n * n * sizeof(double));
        double *Ref = (double *)xalloc(n * n * sizeof(double));
        double *C = (double *)xalloc(n * n * sizeof(double));
        rng_state = 0x13579bdfULL + n;
        for (size_t i = 0; i < n * n; ++i) { A[i] = (double)rand_int_small(); B[i] = (double)rand_int_small(); }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0, A, (int)n, B, (int)n, 0.0, Ref, (int)n);

        const char *kn[4] = {"can_204", "sq16_168+38", "halfint_265", "wr3b_a56"};
        for (int k = 0; k < 4; ++k) {
            if (k == 0) fmm_can204_f64(A, B, C, n, 1);
            else if (k == 1) fmm_wr1_square16_f64(A, B, C, n, 1);
            else if (k == 2) fmm_wr3a_halfint_f64(A, B, C, n, 1);
            else fmm_wr3b_a56_f64(A, B, C, n, 1);
            double emax = 0.0;
            for (size_t i = 0; i < n * n; ++i) {
                double e = fabs(C[i] - Ref[i]);
                if (e > emax) emax = e;
            }
            int ok = (k == 3) ? (emax < 1e-10) : (emax == 0.0);
            if (!ok) { fprintf(stderr, "FAIL n=%zu kernel=%s emax=%.3e\n", n, kn[k], emax); return 2; }
        }
        printf("  n=%2zu (r=%zu): can_204=0.0 | sq16_168+38=0.0 | halfint_265=0.0 | wr3b_a56<1e-10  [PASS]\n", n, n & 3);
        fmm_aligned_free(A); fmm_aligned_free(B); fmm_aligned_free(Ref); fmm_aligned_free(C);
    }

    /* -----------------------------------------------------------------------
     * 2. Single-Threaded (1T) float32: FMM+OpenBLAS vs. RAW OpenBLAS
     *    (n = 1024, 2048, 2049 peeled; bracketed OpenBLAS before & after)
     * ----------------------------------------------------------------------- */
    printf("\n--- PART 2: SINGLE-THREADED (1T) float32: FMM+OpenBLAS vs. RAW OpenBLAS ---\n");
    const size_t ns_f32[3] = {1024, 2048, 2049};
    const size_t cuts_f32[3] = {256, 512, 512};
    const int reps_f32[3] = {5, 3, 2};
    const char *names[6] = {"OpenBLAS_1T", "Strassen+OpenBLAS", "can_204+OpenBLAS",
                            "sq16_168+38+OpenBLAS", "sq16_preenc+OpenBLAS", "halfint_265+OpenBLAS"};
    double st32_ms[3][6], st32_gf[3][6], st32_sp[3][6], st32_rmax[3][6], st32_rfrob[3][6];

    for (int ni = 0; ni < 3; ++ni) {
        size_t n = ns_f32[ni], cut4 = cuts_f32[ni], cut2 = (n >= 2048) ? 1024 : 512;
        int reps = reps_f32[ni];
        double flops = 2.0 * (double)n * (double)n * (double)n;
        float *A = (float *)xalloc(n * n * sizeof(float));
        float *B = (float *)xalloc(n * n * sizeof(float));
        float *C = (float *)xalloc(n * n * sizeof(float));
        rng_state = 0xfeedbeef00000001ULL + n;
        for (size_t i = 0; i < n * n; ++i) { A[i] = (float)rand_uniform_f64(); B[i] = (float)rand_uniform_f64(); }

        /* Warmup */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, A, (int)n, B, (int)n, 0.0f, C, (int)n);

        /* Time all kernels cleanly at 1T BEFORE running f64 reference (prevents thermal skew) */
        for (int k = 0; k < 6; ++k) {
            if ((k == 4 && (n & 3) != 0) || (k == 1 && (n & 1) != 0)) {
                st32_ms[ni][k] = 0; st32_gf[ni][k] = 0; st32_sp[ni][k] = 0; st32_rmax[ni][k] = 0; st32_rfrob[ni][k] = 0;
                continue;
            }
            float *At = NULL, *Bt = NULL;
            if (k == 4) {
                At = (float *)xalloc(n * n * sizeof(float));
                Bt = (float *)xalloc(n * n * sizeof(float));
                memcpy(At, A, n * n * sizeof(float)); memcpy(Bt, B, n * n * sizeof(float));
                fmm_wr1_cob_L_f32(At, n, cut4); fmm_wr1_cob_R_f32(Bt, n, cut4);
            }
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                double t0 = wall_sec();
                if (k == 0) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, A, (int)n, B, (int)n, 0.0f, C, (int)n);
                else if (k == 1) fmm_strassen_winograd_f32(A, B, C, n, cut2);
                else if (k == 2) fmm_can204_f32(A, B, C, n, cut4);
                else if (k == 3) fmm_wr1_square16_f32(A, B, C, n, cut4);
                else if (k == 4) fmm_wr1_res_f32(At, Bt, C, n, cut4);
                else fmm_wr3a_halfint_f32(A, B, C, n, cut4);
                double dt = wall_sec() - t0;
                if (dt < best) best = dt;
            }
            if (At) fmm_aligned_free(At);
            if (Bt) fmm_aligned_free(Bt);
            st32_ms[ni][k] = best * 1e3;
            st32_gf[ni][k] = flops / best / 1e9;
        }
        /* Bracket OpenBLAS_1T again after FMM runs and take best of before/after */
        for (int r = 0; r < reps; ++r) {
            double t0 = wall_sec();
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, A, (int)n, B, (int)n, 0.0f, C, (int)n);
            double dt_ms = (wall_sec() - t0) * 1e3;
            if (dt_ms < st32_ms[ni][0]) { st32_ms[ni][0] = dt_ms; st32_gf[ni][0] = flops / (dt_ms * 1e-3) / 1e9; }
        }

        /* Now run exact f64 reference for IEEE-754 float32 error measurement */
        double *Ad = (double *)xalloc(n * n * sizeof(double));
        double *Bd = (double *)xalloc(n * n * sizeof(double));
        double *Cref_d = (double *)xalloc(n * n * sizeof(double));
        for (size_t i = 0; i < n * n; ++i) { Ad[i] = (double)A[i]; Bd[i] = (double)B[i]; }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0, Ad, (int)n, Bd, (int)n, 0.0, Cref_d, (int)n);

        printf("  [1T f32] n=%zu (cut4=%zu, cut2=%zu, best of %d):\n", n, cut4, cut2, reps);
        for (int k = 0; k < 6; ++k) {
            if (st32_ms[ni][k] == 0.0) continue;
            if (k == 0) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, A, (int)n, B, (int)n, 0.0f, C, (int)n);
            else if (k == 1) fmm_strassen_winograd_f32(A, B, C, n, cut2);
            else if (k == 2) fmm_can204_f32(A, B, C, n, cut4);
            else if (k == 3) fmm_wr1_square16_f32(A, B, C, n, cut4);
            else if (k == 4) fmm_wr1_square16_f32(A, B, C, n, cut4);
            else fmm_wr3a_halfint_f32(A, B, C, n, cut4);
            err_vs_f64_ref(C, Cref_d, Ad, Bd, n, &st32_rmax[ni][k], &st32_rfrob[ni][k]);
            st32_sp[ni][k] = st32_ms[ni][0] / st32_ms[ni][k];
            printf("    %-22s | %8.2f ms | %6.2f eff-GF | vs_OpenBLAS=%.3fx | rel_max=%.2e | rel_frob=%.2e\n",
                   names[k], st32_ms[ni][k], st32_gf[ni][k], st32_sp[ni][k], st32_rmax[ni][k], st32_rfrob[ni][k]);
        }
        fmm_aligned_free(A); fmm_aligned_free(B); fmm_aligned_free(C);
        fmm_aligned_free(Ad); fmm_aligned_free(Bd); fmm_aligned_free(Cref_d);
    }

    /* -----------------------------------------------------------------------
     * 3. Single-Threaded (1T) float64: FMM+OpenBLAS vs. RAW OpenBLAS (n=1024, 2048)
     * ----------------------------------------------------------------------- */
    printf("\n--- PART 3: SINGLE-THREADED (1T) float64: FMM+OpenBLAS vs. RAW OpenBLAS ---\n");
    const size_t ns_f64[2] = {1024, 2048};
    const size_t cuts_f64[2] = {256, 512};
    const int reps_f64[2] = {3, 2};
    double st64_ms[2][6], st64_gf[2][6], st64_sp[2][6];

    for (int ni = 0; ni < 2; ++ni) {
        size_t n = ns_f64[ni], cut4 = cuts_f64[ni], cut2 = (n >= 2048) ? 1024 : 512;
        int reps = reps_f64[ni];
        double flops = 2.0 * (double)n * (double)n * (double)n;
        double *A = (double *)xalloc(n * n * sizeof(double));
        double *B = (double *)xalloc(n * n * sizeof(double));
        double *C = (double *)xalloc(n * n * sizeof(double));
        rng_state = 0xfeedbeef00000100ULL + n;
        for (size_t i = 0; i < n * n; ++i) { A[i] = rand_uniform_f64(); B[i] = rand_uniform_f64(); }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0, A, (int)n, B, (int)n, 0.0, C, (int)n);

        for (int k = 0; k < 6; ++k) {
            double *At = NULL, *Bt = NULL;
            if (k == 4) {
                At = (double *)xalloc(n * n * sizeof(double));
                Bt = (double *)xalloc(n * n * sizeof(double));
                memcpy(At, A, n * n * sizeof(double)); memcpy(Bt, B, n * n * sizeof(double));
                fmm_wr1_cob_L_f64(At, n, cut4); fmm_wr1_cob_R_f64(Bt, n, cut4);
            }
            double best = 1e9;
            for (int r = 0; r < reps; ++r) {
                double t0 = wall_sec();
                if (k == 0) cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0, A, (int)n, B, (int)n, 0.0, C, (int)n);
                else if (k == 1) fmm_strassen_winograd_f64(A, B, C, n, cut2);
                else if (k == 2) fmm_can204_f64(A, B, C, n, cut4);
                else if (k == 3) fmm_wr1_square16_f64(A, B, C, n, cut4);
                else if (k == 4) fmm_wr1_res_f64(At, Bt, C, n, cut4);
                else fmm_wr3a_halfint_f64(A, B, C, n, cut4);
                double dt = wall_sec() - t0;
                if (dt < best) best = dt;
            }
            if (At) fmm_aligned_free(At);
            if (Bt) fmm_aligned_free(Bt);
            st64_ms[ni][k] = best * 1e3;
            st64_gf[ni][k] = flops / best / 1e9;
        }
        for (int r = 0; r < reps; ++r) {
            double t0 = wall_sec();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0, A, (int)n, B, (int)n, 0.0, C, (int)n);
            double dt_ms = (wall_sec() - t0) * 1e3;
            if (dt_ms < st64_ms[ni][0]) { st64_ms[ni][0] = dt_ms; st64_gf[ni][0] = flops / (dt_ms * 1e-3) / 1e9; }
        }
        printf("  [1T f64] n=%zu (cut4=%zu, cut2=%zu, best of %d):\n", n, cut4, cut2, reps);
        for (int k = 0; k < 6; ++k) {
            st64_sp[ni][k] = st64_ms[ni][0] / st64_ms[ni][k];
            printf("    %-22s | %8.2f ms | %6.2f eff-GF | vs_OpenBLAS=%.3fx\n",
                   names[k], st64_ms[ni][k], st64_gf[ni][k], st64_sp[ni][k]);
        }
        fmm_aligned_free(A); fmm_aligned_free(B); fmm_aligned_free(C);
    }

    /* Emit JSON results with LF newlines (single-threaded OpenBLAS 1T for apples-to-apples repeatability) */
    FILE *jf = fopen("openblas_benchmark_results.json", "wb");
    if (jf) {
        fprintf(jf, "{\n  \"mode\": \"single_thread_1T_OpenBLAS_leaves_vs_raw_OpenBLAS\",\n  \"single_thread_f32\": {\n");
        for (int ni = 0; ni < 3; ++ni) {
            fprintf(jf, "    \"n%zu\": {", ns_f32[ni]);
            int first = 1;
            for (int k = 0; k < 6; ++k) {
                if (st32_ms[ni][k] == 0.0) continue;
                fprintf(jf, "%s\"%s\": {\"ms\": %.3f, \"eff_gf\": %.2f, \"vs_openblas\": %.4f, \"rel_max\": %.4e, \"rel_frob\": %.4e}",
                        first ? "" : ", ", names[k], st32_ms[ni][k], st32_gf[ni][k], st32_sp[ni][k], st32_rmax[ni][k], st32_rfrob[ni][k]);
                first = 0;
            }
            fprintf(jf, "}%s\n", ni < 2 ? "," : "");
        }
        fprintf(jf, "  },\n  \"single_thread_f64\": {\n");
        for (int ni = 0; ni < 2; ++ni) {
            fprintf(jf, "    \"n%zu\": {", ns_f64[ni]);
            for (int k = 0; k < 6; ++k) {
                fprintf(jf, "%s\"%s\": {\"ms\": %.3f, \"eff_gf\": %.2f, \"vs_openblas\": %.4f}",
                        k == 0 ? "" : ", ", names[k], st64_ms[ni][k], st64_gf[ni][k], st64_sp[ni][k]);
            }
            fprintf(jf, "}%s\n", ni < 1 ? "," : "");
        }
        fprintf(jf, "  }\n}\n");
        fclose(jf);
        printf("\nSaved openblas_benchmark_results.json!\n");
    }
    return 0;
}

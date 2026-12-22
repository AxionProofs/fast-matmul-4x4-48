#ifndef SIDEMIN_LIB_H
#define SIDEMIN_LIB_H

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>

#define SM_DIM 9
#define SM_MAX_TARGETS 32
#define SM_MAX_POOL 64
#define SM_MAX_HELPERS 8
#define SM_COORD_LIMIT 63

typedef struct {
    int8_t c[SM_DIM];
} Vec9;

typedef struct {
    int left;        /* pool index */
    int8_t lsign;    /* +1 or -1 */
    int right;       /* pool index */
    int8_t rsign;    /* +1 or -1 */
    Vec9 v;          /* canonical result */
    uint64_t key;
} GateStep;

typedef struct {
    int n_targets;           /* distinct non-basis targets */
    int best_helpers;        /* optimal h*, or -1 if not found within max_h */
    int total_gates;         /* n_targets + best_helpers */
    int n_steps;             /* total_gates */
    GateStep steps[SM_MAX_POOL];
    uint64_t nodes_visited;
} SideMinResult;

static inline uint64_t vec9_pack_canon(const int8_t v[SM_DIM], int8_t *out_sign, int8_t out_c[SM_DIM]) {
    int first_nz = -1;
    for (int i = 0; i < SM_DIM; i++) {
        if (v[i] != 0) {
            first_nz = i;
            break;
        }
    }
    if (first_nz < 0) {
        if (out_sign) *out_sign = 0;
        if (out_c) memset(out_c, 0, SM_DIM);
        return 0ULL;
    }
    int8_t sgn = (v[first_nz] < 0) ? -1 : 1;
    if (out_sign) *out_sign = sgn;
    uint64_t key = 0;
    for (int i = 0; i < SM_DIM; i++) {
        int val = (int)v[i] * (int)sgn;
        if (val < -SM_COORD_LIMIT || val > SM_COORD_LIMIT) return UINT64_MAX;
        if (out_c) out_c[i] = (int8_t)val;
        key |= ((uint64_t)(val + 64) & 0x7FULL) << (7 * i);
    }
    return key;
}

static inline uint64_t vec9_pack_already_canon(const int8_t v[SM_DIM]) {
    uint64_t key = 0;
    for (int i = 0; i < SM_DIM; i++) {
        key |= ((uint64_t)((int)v[i] + 64) & 0x7FULL) << (7 * i);
    }
    return key;
}

/* Combine a and b: res = a + b (if sub==0) or a - b (if sub==1).
   Returns canonical key (0 if zero, UINT64_MAX if overflow).
   Also outputs canonical vector and signs lsign, rsign such that canon_vec = lsign*a + rsign*b. */
static inline uint64_t vec9_comb(const int8_t a[SM_DIM], const int8_t b[SM_DIM], int sub,
                                 int8_t out_c[SM_DIM], int8_t *lsign, int8_t *rsign) {
    int tmp[SM_DIM];
    int first_nz = -1;
    if (!sub) {
        for (int i = 0; i < SM_DIM; i++) {
            int val = (int)a[i] + (int)b[i];
            tmp[i] = val;
            if (first_nz < 0 && val != 0) first_nz = i;
        }
    } else {
        for (int i = 0; i < SM_DIM; i++) {
            int val = (int)a[i] - (int)b[i];
            tmp[i] = val;
            if (first_nz < 0 && val != 0) first_nz = i;
        }
    }
    if (first_nz < 0) return 0ULL;
    int sgn = (tmp[first_nz] < 0) ? -1 : 1;
    uint64_t key = 0;
    for (int i = 0; i < SM_DIM; i++) {
        int val = tmp[i] * sgn;
        if (val < -SM_COORD_LIMIT || val > SM_COORD_LIMIT) return UINT64_MAX;
        out_c[i] = (int8_t)val;
        key |= ((uint64_t)(val + 64) & 0x7FULL) << (7 * i);
    }
    *lsign = (int8_t)sgn;
    *rsign = (int8_t)(sub ? -sgn : sgn);
    return key;
}

/* Fast hash mixing */
static inline uint64_t sm_hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/* Small open-addressed hash table for target lookup (size 64) */
#define TMAP_SIZE 64
#define TMAP_MASK (TMAP_SIZE - 1)
typedef struct {
    uint64_t keys[TMAP_SIZE];
    int8_t vals[TMAP_SIZE];
} TargetMap;

static inline void tmap_init(TargetMap *tm) {
    memset(tm->keys, 0, sizeof(tm->keys));
    memset(tm->vals, -1, sizeof(tm->vals));
}

static inline void tmap_put(TargetMap *tm, uint64_t key, int8_t val) {
    uint32_t idx = (uint32_t)sm_hash64(key) & TMAP_MASK;
    while (tm->keys[idx] != 0 && tm->keys[idx] != key) {
        idx = (idx + 1) & TMAP_MASK;
    }
    tm->keys[idx] = key;
    tm->vals[idx] = val;
}

static inline int tmap_get(const TargetMap *tm, uint64_t key) {
    uint32_t idx = (uint32_t)sm_hash64(key) & TMAP_MASK;
    while (tm->keys[idx] != 0) {
        if (tm->keys[idx] == key) return (int)tm->vals[idx];
        idx = (idx + 1) & TMAP_MASK;
    }
    return -1;
}

/* Small hash set of size 4096 for S1 / S2 / pool dedup */
#define HSET_SIZE 4096
#define HSET_MASK (HSET_SIZE - 1)
typedef struct {
    uint64_t keys[HSET_SIZE];
} HashSet2K;

static inline void hset_clear(HashSet2K *hs) {
    memset(hs->keys, 0, sizeof(hs->keys));
}

static inline bool hset_insert(HashSet2K *hs, uint64_t key) {
    uint32_t idx = (uint32_t)sm_hash64(key) & HSET_MASK;
    while (hs->keys[idx] != 0) {
        if (hs->keys[idx] == key) return false;
        idx = (idx + 1) & HSET_MASK;
    }
    hs->keys[idx] = key;
    return true;
}

static inline bool hset_has(const HashSet2K *hs, uint64_t key) {
    uint32_t idx = (uint32_t)sm_hash64(key) & HSET_MASK;
    while (hs->keys[idx] != 0) {
        if (hs->keys[idx] == key) return true;
        idx = (idx + 1) & HSET_MASK;
    }
    return false;
}

/* Small hash set of size 128 for pool membership */
#define PSET_SIZE 128
#define PSET_MASK (PSET_SIZE - 1)
typedef struct {
    uint64_t keys[PSET_SIZE];
} PoolSet;

static inline void pset_clear(PoolSet *ps) {
    memset(ps->keys, 0, sizeof(ps->keys));
}

static inline bool pset_insert(PoolSet *ps, uint64_t key) {
    uint32_t idx = (uint32_t)sm_hash64(key) & PSET_MASK;
    while (ps->keys[idx] != 0) {
        if (ps->keys[idx] == key) return false;
        idx = (idx + 1) & PSET_MASK;
    }
    ps->keys[idx] = key;
    return true;
}

static inline bool pset_has(const PoolSet *ps, uint64_t key) {
    uint32_t idx = (uint32_t)sm_hash64(key) & PSET_MASK;
    while (ps->keys[idx] != 0) {
        if (ps->keys[idx] == key) return true;
        idx = (idx + 1) & PSET_MASK;
    }
    return false;
}

typedef struct {
    int n_targets;
    Vec9 targets[SM_MAX_TARGETS];
    uint64_t target_keys[SM_MAX_TARGETS];
    TargetMap tmap;
    uint64_t nodes_visited;
    uint64_t node_limit;
    bool aborted;
    /* Solution storage */
    bool found;
    int sol_n_steps;
    GateStep sol_steps[SM_MAX_POOL];
} SideMinCtx;

typedef struct {
    int pool_len;
    Vec9 pool[SM_MAX_POOL];
    uint64_t pool_keys[SM_MAX_POOL];
    PoolSet pset;
    uint32_t cov_mask; /* bit i = 1 if target i is covered */
    int n_steps;
    GateStep steps[SM_MAX_POOL];
} SearchState;

/* Incrementally close state starting from newly added pool entries starting at `start_idx`. */
static inline void sm_close(const SideMinCtx *ctx, SearchState *st, int start_idx) {
    int q_head = start_idx;
    uint32_t all_mask = (ctx->n_targets == 32) ? 0xFFFFFFFFU : ((1U << ctx->n_targets) - 1U);
    while (q_head < st->pool_len && st->cov_mask != all_mask) {
        int i = q_head++;
        const int8_t *vi = st->pool[i].c;
        /* Pair vi with all pool[j] for j <= i (Wait: if multiple items pushed before q_head,
           pairing j < st->pool_len? To avoid missing pairs (i, j) where i < j both in queue,
           pair j from 0 to i inclusive! When j is popped later, it pairs with 0..j including i!) */
        for (int j = 0; j <= i; j++) {
            const int8_t *vj = st->pool[j].c;
            int8_t out_c[SM_DIM], ls, rs;
            /* Add: vi + vj */
            uint64_t k1 = vec9_comb(vi, vj, 0, out_c, &ls, &rs);
            if (k1 != 0ULL && k1 != UINT64_MAX) {
                int tid = tmap_get(&ctx->tmap, k1);
                if (tid >= 0 && !(st->cov_mask & (1U << tid))) {
                    st->cov_mask |= (1U << tid);
                    int idx = st->pool_len++;
                    memcpy(st->pool[idx].c, out_c, SM_DIM);
                    st->pool_keys[idx] = k1;
                    pset_insert(&st->pset, k1);
                    GateStep *gs = &st->steps[st->n_steps++];
                    gs->left = i; gs->lsign = ls;
                    gs->right = j; gs->rsign = rs;
                    memcpy(gs->v.c, out_c, SM_DIM);
                    gs->key = k1;
                    if (st->cov_mask == all_mask) return;
                }
            }
            /* Sub: vi - vj (skip if i == j since vi - vi == 0) */
            if (j < i) {
                uint64_t k2 = vec9_comb(vi, vj, 1, out_c, &ls, &rs);
                if (k2 != 0ULL && k2 != UINT64_MAX) {
                    int tid = tmap_get(&ctx->tmap, k2);
                    if (tid >= 0 && !(st->cov_mask & (1U << tid))) {
                        st->cov_mask |= (1U << tid);
                        int idx = st->pool_len++;
                        memcpy(st->pool[idx].c, out_c, SM_DIM);
                        st->pool_keys[idx] = k2;
                        pset_insert(&st->pset, k2);
                        GateStep *gs = &st->steps[st->n_steps++];
                        gs->left = i; gs->lsign = ls;
                        gs->right = j; gs->rsign = rs;
                        memcpy(gs->v.c, out_c, SM_DIM);
                        gs->key = k2;
                        if (st->cov_mask == all_mask) return;
                    }
                }
            }
        }
    }
}

typedef struct {
    int left, right;
    int8_t lsign, rsign;
    Vec9 v;
    uint64_t key;
    uint8_t enables_target;
} CandHelper;

/* Recursive DFS with exact forbidden-set pruning.
   `forb_keys[0..n_forb-1]` are helpers from ancestor S1 sets already branched on before this branch. */
static bool sm_dfs(SideMinCtx *ctx, const SearchState *st, int rem_h,
                   const uint64_t *forb_keys, int n_forb) {
    uint32_t all_mask = (ctx->n_targets == 32) ? 0xFFFFFFFFU : ((1U << ctx->n_targets) - 1U);
    if (st->cov_mask == all_mask) {
        ctx->found = true;
        ctx->sol_n_steps = st->n_steps;
        memcpy(ctx->sol_steps, st->steps, (size_t)st->n_steps * sizeof(GateStep));
        return true;
    }
    if (rem_h <= 0) return false;
    ctx->nodes_visited++;
    if (ctx->node_limit > 0 && ctx->nodes_visited >= ctx->node_limit) {
        ctx->aborted = true;
        return false;
    }

    /* Build S2 = { canon(t ± z) : t uncovered, z in pool } */
    HashSet2K s2;
    hset_clear(&s2);
    int uncov_list[SM_MAX_TARGETS];
    int n_uncov = 0;
    for (int t = 0; t < ctx->n_targets; t++) {
        if (!(st->cov_mask & (1U << t))) uncov_list[n_uncov++] = t;
    }
    for (int ui = 0; ui < n_uncov; ui++) {
        const int8_t *vt = ctx->targets[uncov_list[ui]].c;
        for (int j = 0; j < st->pool_len; j++) {
            const int8_t *vz = st->pool[j].c;
            int8_t oc[SM_DIM], ls, rs;
            uint64_t k1 = vec9_comb(vt, vz, 0, oc, &ls, &rs);
            if (k1 != 0ULL && k1 != UINT64_MAX) hset_insert(&s2, k1);
            uint64_t k2 = vec9_comb(vt, vz, 1, oc, &ls, &rs);
            if (k2 != 0ULL && k2 != UINT64_MAX) hset_insert(&s2, k2);
        }
    }

    /* Put forbidden keys into a small hash set for O(1) lookup if n_forb > 0 */
    HashSet2K forb_set;
    if (n_forb > 0) {
        hset_clear(&forb_set);
        for (int f = 0; f < n_forb; f++) hset_insert(&forb_set, forb_keys[f]);
    }

    /* Generate unique candidate helpers from pool ± pool */
    CandHelper cands[2048];
    int n_cands = 0;
    HashSet2K seen;
    hset_clear(&seen);

    int plen = st->pool_len;
    for (int i = 0; i < plen; i++) {
        const int8_t *vi = st->pool[i].c;
        for (int j = 0; j <= i; j++) {
            const int8_t *vj = st->pool[j].c;
            int8_t oc[SM_DIM], ls, rs;
            for (int sub = 0; sub <= (j < i ? 1 : 0); sub++) {
                uint64_t k = vec9_comb(vi, vj, sub, oc, &ls, &rs);
                if (k == 0ULL || k == UINT64_MAX) continue;
                if (pset_has(&st->pset, k)) continue;
                uint8_t en = hset_has(&s2, k) ? 1 : 0;
                if (rem_h == 1 && !en) continue;
                if (n_forb > 0 && hset_has(&forb_set, k)) continue;
                if (!hset_insert(&seen, k)) continue;
                if (n_cands < 2048) {
                    CandHelper *ch = &cands[n_cands++];
                    ch->left = i; ch->right = j;
                    ch->lsign = ls; ch->rsign = rs;
                    memcpy(ch->v.c, oc, SM_DIM);
                    ch->key = k;
                    ch->enables_target = en;
                }
            }
        }
    }

    if (n_cands == 0) return false;

    /* Partition candidates: enabling candidates first! (Huge speedup on SAT instances) */
    if (rem_h > 1) {
        int write_pos = 0;
        for (int idx = 0; idx < n_cands; idx++) {
            if (cands[idx].enables_target) {
                if (idx != write_pos) {
                    CandHelper tmp = cands[write_pos];
                    cands[write_pos] = cands[idx];
                    cands[idx] = tmp;
                }
                write_pos++;
            }
        }
    }

    /* Prepare child forbidden list: copy parent forb_keys and append each tried candidate */
    uint64_t child_forb[4096];
    int base_forb = n_forb;
    if (base_forb > 0) memcpy(child_forb, forb_keys, (size_t)base_forb * sizeof(uint64_t));

    for (int idx = 0; idx < n_cands; idx++) {
        const CandHelper *ch = &cands[idx];
        SearchState nxt = *st;
        int pidx = nxt.pool_len++;
        memcpy(nxt.pool[pidx].c, ch->v.c, SM_DIM);
        nxt.pool_keys[pidx] = ch->key;
        pset_insert(&nxt.pset, ch->key);
        GateStep *gs = &nxt.steps[nxt.n_steps++];
        gs->left = ch->left; gs->lsign = ch->lsign;
        gs->right = ch->right; gs->rsign = ch->rsign;
        memcpy(gs->v.c, ch->v.c, SM_DIM);
        gs->key = ch->key;

        sm_close(ctx, &nxt, pidx);
        if (nxt.cov_mask == all_mask) {
            ctx->found = true;
            ctx->sol_n_steps = nxt.n_steps;
            memcpy(ctx->sol_steps, nxt.steps, (size_t)nxt.n_steps * sizeof(GateStep));
            return true;
        }
        if (rem_h > 1) {
            int cur_forb = base_forb + idx;
            if (cur_forb < 4096) {
                if (sm_dfs(ctx, &nxt, rem_h - 1, child_forb, cur_forb)) return true;
                if (ctx->aborted) return false;
                child_forb[cur_forb] = ch->key;
            } else {
                if (sm_dfs(ctx, &nxt, rem_h - 1, child_forb, 4095)) return true;
                if (ctx->aborted) return false;
            }
        }
    }
    return false;
}

/* Main entry point: given n_rows rows of dimension 9 (int8_t), find exact min binary +- additions
   up to max_h helpers. If node_limit > 0, abort if DFS nodes exceed node_limit. */
static inline SideMinResult sidemin_solve(const int8_t rows[][SM_DIM], int n_rows,
                                          int max_h, uint64_t node_limit) {
    SideMinResult res;
    memset(&res, 0, sizeof(res));
    res.best_helpers = -1;
    res.total_gates = -1;

    SideMinCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    tmap_init(&ctx.tmap);
    ctx.node_limit = node_limit;

    SearchState init;
    memset(&init, 0, sizeof(init));
    pset_clear(&init.pset);

    /* Initialize pool with 9 standard basis vectors */
    for (int i = 0; i < SM_DIM; i++) {
        memset(init.pool[i].c, 0, SM_DIM);
        init.pool[i].c[i] = 1;
        uint64_t k = vec9_pack_already_canon(init.pool[i].c);
        init.pool_keys[i] = k;
        pset_insert(&init.pset, k);
    }
    init.pool_len = SM_DIM;

    /* Extract distinct canonical non-basis targets */
    for (int r = 0; r < n_rows; r++) {
        int8_t oc[SM_DIM], sgn;
        uint64_t k = vec9_pack_canon(rows[r], &sgn, oc);
        if (k == 0ULL || k == UINT64_MAX) {
            if (k == UINT64_MAX) return res; /* overflow */
            continue;
        }
        if (pset_has(&init.pset, k)) continue;
        if (tmap_get(&ctx.tmap, k) >= 0) continue;
        if (ctx.n_targets >= SM_MAX_TARGETS) return res;
        int tid = ctx.n_targets++;
        memcpy(ctx.targets[tid].c, oc, SM_DIM);
        ctx.target_keys[tid] = k;
        tmap_put(&ctx.tmap, k, (int8_t)tid);
    }
    res.n_targets = ctx.n_targets;

    /* Initial closure from basis vectors e_0..e_8 */
    sm_close(&ctx, &init, 0);

    uint32_t all_mask = (ctx.n_targets == 32) ? 0xFFFFFFFFU : ((1U << ctx.n_targets) - 1U);
    if (init.cov_mask == all_mask) {
        res.best_helpers = 0;
        res.total_gates = init.n_steps;
        res.n_steps = init.n_steps;
        memcpy(res.steps, init.steps, (size_t)init.n_steps * sizeof(GateStep));
        res.nodes_visited = 0;
        return res;
    }

    for (int h = 1; h <= max_h; h++) {
        ctx.found = false;
        ctx.aborted = false;
        if (sm_dfs(&ctx, &init, h, NULL, 0)) {
            res.best_helpers = h;
            res.total_gates = ctx.sol_n_steps;
            res.n_steps = ctx.sol_n_steps;
            memcpy(res.steps, ctx.sol_steps, (size_t)ctx.sol_n_steps * sizeof(GateStep));
            res.nodes_visited = ctx.nodes_visited;
            return res;
        }
        if (ctx.aborted) break;
    }
    res.nodes_visited = ctx.nodes_visited;
    return res;
}

/* Ultra-fast 0-helper closure check: returns number of uncovered targets after 0-helper closure.
   Also returns n_targets via pointer if non-NULL. */
static inline int sidemin_closure0_uncov(const int8_t rows[][SM_DIM], int n_rows, int *out_ntargets) {
    SideMinCtx ctx;
    tmap_init(&ctx.tmap);
    ctx.n_targets = 0;

    SearchState init;
    init.pool_len = SM_DIM;
    init.cov_mask = 0;
    init.n_steps = 0;
    pset_clear(&init.pset);

    for (int i = 0; i < SM_DIM; i++) {
        memset(init.pool[i].c, 0, SM_DIM);
        init.pool[i].c[i] = 1;
        uint64_t k = vec9_pack_already_canon(init.pool[i].c);
        init.pool_keys[i] = k;
        pset_insert(&init.pset, k);
    }

    for (int r = 0; r < n_rows; r++) {
        int8_t oc[SM_DIM], sgn;
        uint64_t k = vec9_pack_canon(rows[r], &sgn, oc);
        if (k == 0ULL) continue;
        if (k == UINT64_MAX) { if (out_ntargets) *out_ntargets = 99; return 99; }
        if (pset_has(&init.pset, k)) continue;
        if (tmap_get(&ctx.tmap, k) >= 0) continue;
        if (ctx.n_targets >= SM_MAX_TARGETS) { if (out_ntargets) *out_ntargets = 99; return 99; }
        int tid = ctx.n_targets++;
        memcpy(ctx.targets[tid].c, oc, SM_DIM);
        ctx.target_keys[tid] = k;
        tmap_put(&ctx.tmap, k, (int8_t)tid);
    }
    if (out_ntargets) *out_ntargets = ctx.n_targets;
    sm_close(&ctx, &init, 0);
    int covered = __builtin_popcount(init.cov_mask);
    return ctx.n_targets - covered;
}

#endif /* SIDEMIN_LIB_H */

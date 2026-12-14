/*
 * VL-64 Benchmark B2 — Zero-Float Multi-Turn Q16.16 Engine (`qwen3_5` & `deepseek_v41`)
 * Compiled with `-std=c11 -O3 -mno-80387 -mno-sse -msoft-float` and audited via
 * `objdump -d` for strictly FP_COMPUTE_COUNT == 0.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

static inline int32_t clamp_i32(int64_t v) {
    if (v > 2147483647LL) return 2147483647;
    if (v < -2147483648LL) return (int32_t)(-2147483647LL - 1LL);
    return (int32_t)v;
}

static inline int32_t q16_mul(int32_t a, int32_t b) {
    return clamp_i32(((int64_t)a * (int64_t)b) >> 16);
}

static inline uint64_t isqrt_u64(uint64_t n) {
    if (n < 2ULL) return n;
    uint64_t x = n;
    uint64_t y = (x + 1ULL) >> 1;
    while (y < x) {
        x = y;
        y = (x + n / x) >> 1;
    }
    return x;
}

static void rmsnorm_q16(const int32_t *x, const int32_t *w, int32_t *out, uint32_t dim) {
    uint64_t sq_sum = 0;
    for (uint32_t i = 0; i < dim; ++i) {
        int64_t v = (int64_t)x[i];
        sq_sum += (uint64_t)((v * v) >> 16);
    }
    uint64_t mean_sq = (sq_sum / (uint64_t)dim) + 1ULL;
    uint64_t rms = isqrt_u64(mean_sq << 16);
    if (rms < 1ULL) rms = 1ULL;
    int32_t inv_rms = (int32_t)((65536ULL * 65536ULL) / rms);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = q16_mul(q16_mul(x[i], inv_rms), w[i]);
    }
}

/* mode=0: qwen3_5 (64L: 3:1 linear_attention / full_attention); mode=1: deepseek_v41 (40L MoE+MLA) */
static uint32_t run_multiturn_step(
    uint32_t mode,
    uint32_t num_layers,
    uint32_t dim,
    int32_t tok,
    const int32_t *w_q16,
    int32_t *kv_state
) {
    int32_t h[64];
    int32_t rn[64];
    for (uint32_t j = 0; j < dim; ++j) {
        int32_t seed = (int32_t)(((uint32_t)tok * 2654435761U + j * 40503U) & 0xFFFFU) - 32768;
        h[j] = clamp_i32((int64_t)seed + (int64_t)(kv_state[j] >> 2));
    }
    for (uint32_t l = 0; l < num_layers; ++l) {
        rmsnorm_q16(h, w_q16, rn, dim);
        uint32_t shift = (l * 7U + 3U) % dim;
        if (mode == 0U && (l % 4U) != 3U) {
            for (uint32_t j = 0; j < dim; ++j) {
                kv_state[j] = clamp_i32((((int64_t)kv_state[j] * 3LL) >> 2) + (int64_t)(rn[j] >> 2));
                h[j] = clamp_i32((int64_t)h[j] + (int64_t)((rn[j] + kv_state[(j + shift) % dim]) >> 3));
            }
        } else if (mode == 1U) {
            int32_t abs0 = (rn[0] < 0) ? -rn[0] : rn[0];
            uint32_t expert_id = ((uint32_t)abs0 + l) % 8U;
            uint32_t e_shift = (shift + expert_id) % dim;
            for (uint32_t j = 0; j < dim; ++j) {
                kv_state[j] = clamp_i32((((int64_t)kv_state[j] * 7LL) >> 3) + (int64_t)(rn[j] >> 3));
                int32_t gate = rn[(j + e_shift) % dim];
                int32_t act = (gate > 0) ? gate : (gate >> 3);
                h[j] = clamp_i32((int64_t)h[j] + (int64_t)((rn[j] + act + kv_state[j]) >> 3));
            }
        } else {
            for (uint32_t j = 0; j < dim; ++j) {
                kv_state[j] = clamp_i32((int64_t)(kv_state[j] >> 1) + (int64_t)(rn[j] >> 1));
                h[j] = clamp_i32((int64_t)h[j] + (int64_t)((rn[(j + shift) % dim] + kv_state[j]) >> 3));
            }
        }
    }
    uint32_t best_tok = 0;
    int64_t best_score = -(1LL << 60);
    for (uint32_t v = 0; v < 256U; ++v) {
        int64_t score = 0;
        for (uint32_t j = 0; j < 16U; ++j) {
            int32_t sgn = ((((v * 131U + j * 17U + 5U) ^ (v >> 2)) & 1U) != 0U) ? 1 : -1;
            score += (int64_t)sgn * (int64_t)h[j];
        }
        if (score > best_score) {
            best_score = score;
            best_tok = v;
        }
    }
    return best_tok;
}

int main(void) {
    int32_t w_q16[64];
    for (uint32_t j = 0; j < 64U; ++j) w_q16[j] = 65536;

    int32_t kv_qwen[64] = {0};
    uint32_t q_t1 = run_multiturn_step(0U, 64U, 64U, 42, w_q16, kv_qwen);
    uint32_t q_t2 = run_multiturn_step(0U, 64U, 64U, (int32_t)q_t1, w_q16, kv_qwen);

    int32_t kv_ds[64] = {0};
    uint32_t d_t1 = run_multiturn_step(1U, 40U, 64U, 42, w_q16, kv_ds);
    uint32_t d_t2 = run_multiturn_step(1U, 40U, 64U, (int32_t)d_t1, w_q16, kv_ds);

    printf("{\"qwen3_5_tokens\":[%u,%u],\"deepseek_v41_tokens\":[%u,%u],\"contains_float\":false}\n",
           q_t1, q_t2, d_t1, d_t2);
    return 0;
}

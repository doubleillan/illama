#pragma once
#include "ggml.h"
#include <math.h>
#include <assert.h>
#if defined(GGML_AVX2)
#include <immintrin.h>
#endif

static inline float illama_fp8_value(uint8_t q) {
    const int e = (q >> 3) & 15, m = q & 7;
    const float v = e == 0 ? ldexpf((float) m, -9) : ldexpf((float) (8 + m), e - 10);
    return (q & 128) ? -v : v;
}

static void illama_fp8_to_float(const void * src, float * dst, int64_t n) {
    const uint8_t * x = (const uint8_t *) src;
    for (int64_t i = 0; i < n; ++i) dst[i] = illama_fp8_value(x[i]);
}

static void illama_fp8_dot_f32(int n, float * s, size_t bs, const void * vx, size_t bx,
                                const void * vy, size_t by, int nrc) {
    assert(nrc == 1);
    const uint8_t * x = (const uint8_t *) vx;
    const float * y = (const float *) vy;
    float sum = 0;
    int i = 0;
#if defined(GGML_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256i q = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (x+i)));
        const __m256i a = _mm256_and_si256(q, _mm256_set1_epi32(127));
        const __m256i bits = _mm256_add_epi32(_mm256_slli_epi32(a, 20), _mm256_set1_epi32(120 << 23));
        const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(a, _mm256_set1_epi32(7))), _mm256_set1_ps(1.0f/512));
        const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(a, _mm256_set1_epi32(120)), _mm256_setzero_si256()));
        __m256 value = _mm256_blendv_ps(_mm256_castsi256_ps(bits), sub, mask);
        value = _mm256_xor_ps(value, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(128)), 24)));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(value, _mm256_loadu_ps(y+i)));
    }
    float parts[8]; _mm256_storeu_ps(parts, acc);
    for (int j = 0; j < 8; ++j) sum += parts[j];
#endif
    for (; i < n; ++i) sum += illama_fp8_value(x[i]) * y[i];
    *s = sum;
    (void) bs; (void) bx; (void) by;
}

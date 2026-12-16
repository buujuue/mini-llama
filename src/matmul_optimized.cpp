#include "matmul_optimized.h"

#include <cstddef>

#include "thread_pool.h"

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_FMA)
#include <arm_neon.h>
#define MINI_LLAMA_USE_NEON 1

static float DotSimdNeon(const float* a, const float* b, size_t n) {
    float32x4_t sum = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        sum = vfmaq_f32(sum, va, vb);
    }
    float32x2_t r = vadd_f32(vget_low_f32(sum), vget_high_f32(sum));
    r = vpadd_f32(r, r);
    float result = vget_lane_f32(r, 0);
    for (; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
}
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MINI_LLAMA_USE_AVX2 1

__attribute__((target("avx2,fma")))
static float DotSimdAvx2(const float* a, const float* b, size_t n) {
    __m256 sum = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        sum = _mm256_fmadd_ps(va, vb, sum);
    }

    // 合并高低 128 位，再将 4 个部分和归约成一个标量。
    __m128 sum_lo = _mm256_castps256_ps128(sum);
    __m128 sum_hi = _mm256_extractf128_ps(sum, 1);
    sum_lo = _mm_add_ps(sum_lo, sum_hi);
    sum_lo = _mm_hadd_ps(sum_lo, sum_lo);
    sum_lo = _mm_hadd_ps(sum_lo, sum_lo);
    float result = _mm_cvtss_f32(sum_lo);
    for (; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
}
#endif

static float DotSimd(const float* a, const float* b, size_t n) {
#if defined(MINI_LLAMA_USE_AVX2)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return DotSimdAvx2(a, b, n);
    }
#elif defined(MINI_LLAMA_USE_NEON)
    return DotSimdNeon(a, b, n);
#endif
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

Tensor MatmulThreaded(const Tensor& a, const Tensor& b) {
    const size_t m = a.GetShape()[0];
    const size_t inner_dim = a.GetShape()[1];
    const size_t n = b.GetShape()[1];
    Tensor c({m, n}, 0.0f);
    const float* a_data = a.data.data();
    const float* b_data = b.data.data();
    float* c_data = c.data.data();

    ParallelFor(m, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const float* a_row = a_data + i * inner_dim;
            float* c_row = c_data + i * n;
            for (size_t j = 0; j < n; ++j) {
                float sum = 0.0f;
                for (size_t k = 0; k < inner_dim; ++k) {
                    sum += a_row[k] * b_data[k * n + j];
                }
                c_row[j] = sum;
            }
        }
    });
    return c;
}

Tensor LinearSimd(const Tensor& x, const Tensor& weight) {
    const size_t out_features = weight.GetShape()[0];
    const size_t in_features = weight.GetShape()[1];
    auto shape = x.GetShape();
    shape.back() = out_features;
    Tensor result(shape);
    for (size_t j = 0; j < out_features; ++j) {
        const float* row = weight.data.data() + j * in_features;
        result.data[j] = DotSimd(x.data.data(), row, in_features);
    }
    return result;
}

Tensor LinearThreaded(const Tensor& x, const Tensor& weight) {
    const size_t out_features = weight.GetShape()[0];
    const size_t in_features = weight.GetShape()[1];
    auto shape = x.GetShape();
    shape.back() = out_features;
    Tensor result(shape);
    const float* input = x.data.data();
    const float* weights = weight.data.data();
    float* output = result.data.data();

    ParallelFor(out_features, [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; ++j) {
            const float* row = weights + j * in_features;
            output[j] = DotSimd(input, row, in_features);
        }
    });
    return result;
}

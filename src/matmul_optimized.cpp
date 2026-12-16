#include "matmul_optimized.h"

#include <cstddef>

#include "thread_pool.h"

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
            float sum = 0.0f;
            for (size_t k = 0; k < in_features; ++k) {
                sum += input[k] * row[k];
            }
            output[j] = sum;
        }
    });
    return result;
}

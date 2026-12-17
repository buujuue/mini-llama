#pragma once

#include "tensor.h"

// 由 Matmul 校验输入形状后调用。
Tensor MatmulThreaded(const Tensor& a, const Tensor& b);

// 由 Linear 校验输入形状后调用，单线程逐行计算 SIMD 点积。
Tensor LinearSimd(const Tensor& x, const Tensor& weight);

// 由 Linear 校验输入形状后调用，按输出特征划分任务。
Tensor LinearThreaded(const Tensor& x, const Tensor& weight);

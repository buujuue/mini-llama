#pragma once

#include <cstddef>
#include "quantized_tensor.h"
#include "tensor.h"
#include "tool.h"  


Tensor Matmul(const Tensor& a, const Tensor& b);

Tensor Linear(const Tensor& x, const Tensor& weight);

// F32 沿用普通 Linear 的输入限制，量化权重还支持多行批量输入。
Tensor Linear(const Tensor& x, const QuantizedTensor& weight);

Tensor RmsNorm(const Tensor& x, const Tensor& weight, float eps);

Tensor Softmax(const Tensor& x);

Tensor SwiGlu(const Tensor& gate, const Tensor& up);

void Rope(Tensor& q, Tensor& k, size_t pos, float theta, RopeType rope_type);

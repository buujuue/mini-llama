#pragma once

#include <cstddef>
#include <vector>

#include "quantized_tensor.h"
#include "tensor.h"

// 沿最后一维量化为 Q8_0，每行不足一个完整块的尾部补零。
// 缩放因子舍入溢出时存为 FP16 正无穷，块内量化值为零。
// 输入含非有限值或数据长度与 shape 不符时抛出 std::invalid_argument。
std::vector<BlockQ80> QuantizeToQ80(const Tensor& src);

// 沿最后一维反量化为 F32，shape 各轴必须为正，块数必须与 shape 匹配。
// 空 shape 表示一个标量，需要一个块。
Tensor DequantizeFromQ80(const std::vector<BlockQ80>& blocks,
                        const std::vector<std::size_t>& shape);

// 逐块读取 [out_features, in_features] 的 Q8_0 权重，与 F32 输入计算点积。
// 输入形状为 [in_features] 或 [batch, in_features]，输出保留输入的维数。
Tensor LinearQ80(const Tensor& x, const std::vector<BlockQ80>& weight,
                 const std::vector<std::size_t>& weight_shape);

// 沿最后一维量化为 Q4_0，每 32 个值打包为一个块，尾部按零点补到整块。
// 缩放因子舍入溢出时存为 FP16 无穷，块内量化值均为零点。
// 输入含非有限值或数据长度与 shape 不符时抛出 std::invalid_argument。
std::vector<BlockQ40> QuantizeToQ40(const Tensor& src);

// 沿最后一维反量化为 F32，shape 各轴必须为正，块数必须与 shape 匹配。
// 空 shape 表示一个标量，需要一个块。
Tensor DequantizeFromQ40(const std::vector<BlockQ40>& blocks,
                         const std::vector<std::size_t>& shape);

// 逐块读取 [out_features, in_features] 的 Q4_0 权重，与 F32 输入计算点积。
// 输入形状为 [in_features] 或 [batch, in_features]，输出保留输入的维数。
Tensor LinearQ40(const Tensor& x, const std::vector<BlockQ40>& weight,
                 const std::vector<std::size_t>& weight_shape);

// Q4_1 按块解码 w = d * q + m，输入输出形状同 LinearQ40。
Tensor LinearQ41(const Tensor& x, const std::vector<BlockQ41>& weight,
                 const std::vector<std::size_t>& weight_shape);

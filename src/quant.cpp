// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "tool.h"

namespace {

constexpr float kMaxQ80Value = 127.0f;
constexpr float kMaxQ40Value = 7.0f;  // q=15 -> 15-8=7
constexpr int kQ40ZeroPoint = 8;

std::size_t Q80BlocksPerRow(std::size_t row_size) {
    return (row_size - 1) / Q80_BLOCK_SIZE + 1;
}

std::size_t Q4BlocksPerRow(std::size_t row_size) {
    return (row_size - 1) / Q40_BLOCK_SIZE + 1;
}

// index 为一个块内的元素下标 [0, Q40_BLOCK_SIZE)；低四位在前 16 个值，高四位在后 16 个值。
int Q4Value(const uint8_t* qs, std::size_t index) {
    constexpr std::size_t half = Q40_BLOCK_SIZE / 2;
    const bool low = index < half;
    const std::uint8_t packed = qs[low ? index : index - half];
    const unsigned nibble = low ? (packed & 0x0fu) : (packed >> 4);
    return static_cast<int>(nibble);
}

std::uint16_t FloatToFp16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::int32_t exponent = static_cast<std::int32_t>((bits >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent <= 0) {
        if (exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mantissa |= 0x800000u;
        std::uint32_t shifted = mantissa >> (1 - exponent);
        if ((shifted & 0x1000u) != 0) {
            shifted += 0x2000u;
        }
        return static_cast<std::uint16_t>(sign | (shifted >> 13));
    }

    if (exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if ((mantissa & 0x1000u) != 0) {
        mantissa += 0x2000u;
        if ((mantissa & 0x800000u) != 0) {
            mantissa = 0;
            ++exponent;
            if (exponent >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00u);
            }
        }
    }

    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(exponent) << 10) | (mantissa >> 13));
}

}  // namespace

std::vector<BlockQ80> QuantizeToQ80(const Tensor& src) {
    const auto& shape = src.GetShape();
    if (shape.empty() && src.data.empty()) {
        return {};
    }

    const std::size_t total = Tensor::CheckNumel(shape);
    if (src.size() != total) {
        throw std::invalid_argument("QuantizeToQ80: tensor data size does not match shape");
    }
    const std::size_t row_size = shape.empty() ? total : shape.back();
    const std::size_t row_blocks = Q80BlocksPerRow(row_size);

    std::vector<BlockQ80> blocks;
    blocks.reserve(total / row_size * row_blocks);

    for (std::size_t row_offset = 0; row_offset < total; row_offset += row_size) {
        for (std::size_t row_block = 0; row_block < row_blocks; ++row_block) {
            const std::size_t block_offset = row_block * Q80_BLOCK_SIZE;
            const std::size_t block_len = std::min<std::size_t>(
                Q80_BLOCK_SIZE, row_size - block_offset);
            const float* values = src.data.data() + row_offset + block_offset;

            float max_abs = 0.0f;
            for (std::size_t i = 0; i < block_len; ++i) {
                if (!std::isfinite(values[i])) {
                    throw std::invalid_argument("QuantizeToQ80: expected finite tensor values");
                }
                max_abs = std::max(max_abs, std::abs(values[i]));
            }

            BlockQ80 block{};
            if (max_abs > 0.0f) {
                block.d = FloatToFp16(max_abs / kMaxQ80Value);
                const float scale = fp16::ToFloat(block.d);
                const float inverse_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
                for (std::size_t i = 0; i < block_len; ++i) {
                    const float rounded = std::round(values[i] * inverse_scale);
                    block.qs[i] = static_cast<std::int8_t>(
                        std::clamp(rounded, -kMaxQ80Value, kMaxQ80Value));
                }
            }

            blocks.push_back(block);
        }
    }

    return blocks;
}

Tensor DequantizeFromQ80(const std::vector<BlockQ80>& blocks,
                        const std::vector<std::size_t>& shape) {
    const std::size_t total = Tensor::CheckNumel(shape);
    const std::size_t row_size = shape.empty() ? total : shape.back();
    const std::size_t row_blocks = Q80BlocksPerRow(row_size);
    const std::size_t expected_blocks = total / row_size * row_blocks;

    if (blocks.size() != expected_blocks) {
        throw std::runtime_error("DequantizeFromQ80: block count mismatch: expected " +
                                 std::to_string(expected_blocks) + ", got " +
                                 std::to_string(blocks.size()));
    }

    Tensor dst(shape);
    std::size_t block_idx = 0;

    for (std::size_t row_offset = 0; row_offset < total; row_offset += row_size) {
        for (std::size_t row_block = 0; row_block < row_blocks; ++row_block) {
            const std::size_t block_offset = row_block * Q80_BLOCK_SIZE;
            const std::size_t block_len = std::min<std::size_t>(
                Q80_BLOCK_SIZE, row_size - block_offset);
            const BlockQ80& block = blocks[block_idx++];
            const float scale = fp16::ToFloat(block.d);
            for (std::size_t i = 0; i < block_len; ++i) {
                dst.data[row_offset + block_offset + i] =
                    scale * static_cast<float>(block.qs[i]);
            }
        }
    }
    return dst;
}

Tensor LinearQ80(const Tensor& x, const std::vector<BlockQ80>& weight,
                 const std::vector<std::size_t>& weight_shape) {
    if (weight_shape.size() != 2) {
        throw std::runtime_error("LinearQ80: expected 2D weight shape");
    }

    const auto& x_shape = x.GetShape();
    if (x_shape.size() != 1 && x_shape.size() != 2) {
        throw std::runtime_error(
            "LinearQ80: expected x shape [in_features] or [batch, in_features]");
    }
    const std::size_t in_features = weight_shape[1];
    if (x_shape.back() != in_features) {
        throw std::runtime_error("LinearQ80: expected " + std::to_string(in_features) +
                                 " input features, got " + std::to_string(x_shape.back()));
    }
    if (x.size() != Tensor::CheckNumel(x_shape)) {
        throw std::runtime_error("LinearQ80: input data size does not match shape");
    }

    Tensor::CheckNumel(weight_shape);
    const std::size_t out_features = weight_shape[0];
    const std::size_t row_blocks = Q80BlocksPerRow(in_features);
    const std::size_t expected_blocks = out_features * row_blocks;
    if (weight.size() != expected_blocks) {
        throw std::runtime_error("LinearQ80: block count mismatch: expected " +
                                 std::to_string(expected_blocks) + ", got " +
                                 std::to_string(weight.size()));
    }

    const bool is_1d = x_shape.size() == 1;
    const std::size_t rows = is_1d ? 1 : x_shape[0];
    Tensor result(is_1d ? std::vector<std::size_t>{out_features}
                        : std::vector<std::size_t>{rows, out_features});
    for (std::size_t row = 0; row < rows; ++row) {
        const float* x_row = x.data.data() + row * in_features;
        float* output_row = result.data.data() + row * out_features;
        for (std::size_t out = 0; out < out_features; ++out) {
            const BlockQ80* weight_row = weight.data() + out * row_blocks;
            float sum = 0.0f;
            for (std::size_t row_block = 0; row_block < row_blocks; ++row_block) {
                const BlockQ80& block = weight_row[row_block];
                const float scale = fp16::ToFloat(block.d);
                const std::size_t block_offset = row_block * Q80_BLOCK_SIZE;
                const std::size_t block_len = std::min<std::size_t>(
                    Q80_BLOCK_SIZE, in_features - block_offset);
                for (std::size_t i = 0; i < block_len; ++i) {
                    const float w = scale * static_cast<float>(block.qs[i]);
                    sum += x_row[block_offset + i] * w;
                }
            }
            output_row[out] = sum;
        }
    }
    return result;
}

std::vector<BlockQ40> QuantizeToQ40(const Tensor& src) {
    const auto& shape = src.GetShape();
    if (shape.empty() && src.data.empty()) {
        return {};
    }

    const std::size_t total = Tensor::CheckNumel(shape);
    if (src.size() != total) {
        throw std::invalid_argument("QuantizeToQ40: tensor data size does not match shape");
    }
    const std::size_t row_size = shape.empty() ? total : shape.back();
    const std::size_t row_blocks = Q4BlocksPerRow(row_size);

    std::vector<BlockQ40> blocks;
    blocks.reserve(total / row_size * row_blocks);

    for (std::size_t row_offset = 0; row_offset < total; row_offset += row_size) {
        for (std::size_t row_block = 0; row_block < row_blocks; ++row_block) {
            const std::size_t block_offset = row_block * Q40_BLOCK_SIZE;
            const std::size_t block_len = std::min<std::size_t>(
                Q40_BLOCK_SIZE, row_size - block_offset);
            const float* values = src.data.data() + row_offset + block_offset;

            float max_abs = 0.0f;
            for (std::size_t i = 0; i < block_len; ++i) {
                if (!std::isfinite(values[i])) {
                    throw std::invalid_argument("QuantizeToQ40: expected finite tensor values");
                }
                max_abs = std::max(max_abs, std::abs(values[i]));
            }

            BlockQ40 block{};
            if (max_abs > 0.0f) {
                block.d = FloatToFp16(max_abs / kMaxQ40Value);
                const float scale = fp16::ToFloat(block.d);
                const float inverse_scale = scale == 0.0f ? 0.0f : 1.0f / scale;
                constexpr std::size_t half = Q40_BLOCK_SIZE / 2;
                for (std::size_t j = 0; j < half; ++j) {
                    // 不足一个块的尾部按 0 量化，对应零点 8。
                    const float x0 = j < block_len ? values[j] * inverse_scale : 0.0f;
                    const float x1 =
                        j + half < block_len ? values[j + half] * inverse_scale : 0.0f;
                    const auto q0 = static_cast<std::uint8_t>(
                        std::clamp(std::round(x0 + kQ40ZeroPoint), 0.0f, 15.0f));
                    const auto q1 = static_cast<std::uint8_t>(
                        std::clamp(std::round(x1 + kQ40ZeroPoint), 0.0f, 15.0f));
                    block.qs[j] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                }
            }

            blocks.push_back(block);
        }
    }

    return blocks;
}

Tensor DequantizeFromQ40(const std::vector<BlockQ40>& blocks,
                         const std::vector<std::size_t>& shape) {
    const std::size_t total = Tensor::CheckNumel(shape);
    const std::size_t row_size = shape.empty() ? total : shape.back();
    const std::size_t row_blocks = Q4BlocksPerRow(row_size);
    const std::size_t expected_blocks = total / row_size * row_blocks;

    if (blocks.size() != expected_blocks) {
        throw std::runtime_error("DequantizeFromQ40: block count mismatch: expected " +
                                 std::to_string(expected_blocks) + ", got " +
                                 std::to_string(blocks.size()));
    }

    Tensor dst(shape);
    std::size_t block_idx = 0;

    for (std::size_t row_offset = 0; row_offset < total; row_offset += row_size) {
        for (std::size_t row_block = 0; row_block < row_blocks; ++row_block) {
            const std::size_t block_offset = row_block * Q40_BLOCK_SIZE;
            const BlockQ40& block = blocks[block_idx++];
            const float scale = fp16::ToFloat(block.d);
            for (std::size_t i = 0; i < Q40_BLOCK_SIZE; ++i) {
                const std::size_t value_index = block_offset + i;
                if (value_index >= row_size) {
                    break;
                }
                dst.data[row_offset + value_index] =
                    scale * static_cast<float>(Q4Value(block.qs, i) - kQ40ZeroPoint);
            }
        }
    }
    return dst;
}

template <typename Block>
static Tensor LinearQ4(const Tensor& x, const std::vector<Block>& weight,
                       const std::vector<std::size_t>& weight_shape, const std::string& name) {
    static_assert(Q40_BLOCK_SIZE == Q41_BLOCK_SIZE);
    if (weight_shape.size() != 2) {
        throw std::runtime_error(name + "expected 2D weight shape");
    }

    const auto& x_shape = x.GetShape();
    if (x_shape.size() != 1 && x_shape.size() != 2) {
        throw std::runtime_error(
            name + "expected x shape [in_features] or [batch, in_features]");
    }
    const std::size_t in_features = weight_shape[1];
    if (x_shape.back() != in_features) {
        throw std::runtime_error(name + "expected " + std::to_string(in_features) +
                                 " input features, got " + std::to_string(x_shape.back()));
    }
    if (x.size() != Tensor::CheckNumel(x_shape)) {
        throw std::runtime_error(name + "input data size does not match shape");
    }

    Tensor::CheckNumel(weight_shape);
    const std::size_t out_features = weight_shape[0];
    const std::size_t row_blocks = Q4BlocksPerRow(in_features);
    const std::size_t expected_blocks = out_features * row_blocks;
    if (weight.size() != expected_blocks) {
        throw std::runtime_error(name + "block count mismatch: expected " +
                                 std::to_string(expected_blocks) + ", got " +
                                 std::to_string(weight.size()));
    }

    const bool is_1d = x_shape.size() == 1;
    const std::size_t rows = is_1d ? 1 : x_shape[0];
    Tensor result(is_1d ? std::vector<std::size_t>{out_features}
                        : std::vector<std::size_t>{rows, out_features});
    for (std::size_t row = 0; row < rows; ++row) {
        const float* x_row = x.data.data() + row * in_features;
        float* output_row = result.data.data() + row * out_features;
        for (std::size_t out = 0; out < out_features; ++out) {
            const Block* weight_row = weight.data() + out * row_blocks;
            float sum = 0.0f;
            for (std::size_t row_block = 0; row_block < row_blocks; ++row_block) {
                const Block& block = weight_row[row_block];
                const float scale = fp16::ToFloat(block.d);
                float minimum = 0.0f;
                if constexpr (std::is_same_v<Block, BlockQ41>) {
                    minimum = fp16::ToFloat(block.m);
                }
                const std::size_t block_offset = row_block * Q40_BLOCK_SIZE;
                const std::size_t block_len = std::min<std::size_t>(
                    Q40_BLOCK_SIZE, in_features - block_offset);
                for (std::size_t i = 0; i < block_len; ++i) {
                    constexpr int zero_point = std::is_same_v<Block, BlockQ41> ? 0 : kQ40ZeroPoint;
                    const float w = scale * (Q4Value(block.qs, i) - zero_point) + minimum;
                    sum += x_row[block_offset + i] * w;
                }
            }
            output_row[out] = sum;
        }
    }
    return result;
}

Tensor LinearQ40(const Tensor& x, const std::vector<BlockQ40>& weight,
                 const std::vector<std::size_t>& weight_shape) {
    return LinearQ4(x, weight, weight_shape, "LinearQ40: ");
}

Tensor LinearQ41(const Tensor& x, const std::vector<BlockQ41>& weight,
                 const std::vector<std::size_t>& weight_shape) {
    return LinearQ4(x, weight, weight_shape, "LinearQ41: ");
}

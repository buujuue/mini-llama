// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ops.h"
#include "quant.h"
#include "quantized_tensor.h"
#include "tool.h"

// 与 test_forward.cpp 一致，直接包含实现来测试内部形状映射、解码与校验。
#include "../src/gguf_loader.cpp"

namespace {

Model MakeGqaModel() {
    Model model;
    model.config.vocab_size = 8;
    model.config.dim = 4;
    model.config.hidden_dim = 6;
    model.config.layers_num = 2;
    model.config.heads_num = 2;
    model.config.kv_heads_num = 1;
    model.config.head_dim = 2;
    model.token_embedding = Tensor({8, 4});
    model.final_norm = Tensor({4});
    model.lm_head = Tensor({8, 4});
    model.layers.resize(2);
    for (auto& layer : model.layers) {
        layer.attention_norm = Tensor({4});
        layer.wq = Tensor({4, 4});
        layer.wk = Tensor({2, 4});
        layer.wv = Tensor({2, 4});
        layer.wo = Tensor({4, 4});
        layer.ffn_norm = Tensor({4});
        layer.w_gate = Tensor({6, 4});
        layer.w_up = Tensor({6, 4});
        layer.w_down = Tensor({4, 6});
    }
    return model;
}

void ExpectShapeFailure(const Model& model, const std::string& name) {
    try {
        ValidateLoadedShapes(model);
        FAIL() << "invalid model shape was accepted: " << name;
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find(name), std::string::npos) << error.what();
    }
}

struct LayerShapeCase {
    Tensor LayerWeights::* member;
    const char* name;
    std::vector<size_t> wrong_shape;
};

const std::vector<LayerShapeCase> kRequiredLayerWeights = {
    {&LayerWeights::attention_norm, "attention_norm", {1, 4}},
    {&LayerWeights::wq, "wq", {2, 8}},
    {&LayerWeights::wk, "wk", {4, 2}},
    {&LayerWeights::wv, "wv", {4, 2}},
    {&LayerWeights::wo, "wo", {2, 8}},
    {&LayerWeights::ffn_norm, "ffn_norm", {1, 4}},
    {&LayerWeights::w_gate, "w_gate", {4, 6}},
    {&LayerWeights::w_up, "w_up", {4, 6}},
    {&LayerWeights::w_down, "w_down", {6, 4}},
};

TEST(GgufShapeTest, AcceptsGqaWeightsWithoutBiases) {
    EXPECT_NO_THROW(ValidateLoadedShapes(MakeGqaModel()));
}

TEST(GgufShapeTest, AcceptsOptionalAttentionBiases) {
    Model model = MakeGqaModel();
    for (auto& layer : model.layers) {
        layer.bq = Tensor({4});
        layer.bk = Tensor({2});
        layer.bv = Tensor({2});
    }
    EXPECT_NO_THROW(ValidateLoadedShapes(model));
}

TEST(GgufShapeTest, RejectsGlobalWeightShapes) {
    for (Tensor Model::* member : {&Model::token_embedding, &Model::final_norm,
                                   &Model::lm_head}) {
        Model model = MakeGqaModel();
        model.*member = Tensor({1});
        const char* name = member == &Model::token_embedding ? "GGUF token_embedding" :
                           member == &Model::final_norm ? "GGUF final_norm" : "GGUF lm_head";
        SCOPED_TRACE(name);
        ExpectShapeFailure(model, name);
    }
}

TEST(GgufShapeTest, RejectsLayerCountMismatch) {
    for (size_t count : {1u, 3u}) {
        SCOPED_TRACE(count);
        Model model = MakeGqaModel();
        model.layers.resize(count);
        ExpectShapeFailure(model, "GGUF layer count mismatch: expected 2, got " +
                                  std::to_string(count));
    }
}

TEST(GgufShapeTest, RejectsWrongLayerShapesWithSameElementCount) {
    for (const auto& weight : kRequiredLayerWeights) {
        Model model = MakeGqaModel();
        model.layers[1].*(weight.member) = Tensor(weight.wrong_shape);
        const std::string name = std::string("GGUF layers.1.") + weight.name;
        SCOPED_TRACE(name);
        ExpectShapeFailure(model, name);
    }
}

TEST(GgufShapeTest, RejectsMissingRequiredLayerWeights) {
    for (const auto& weight : kRequiredLayerWeights) {
        Model model = MakeGqaModel();
        model.layers[0].*(weight.member) = Tensor();
        const std::string name = std::string("GGUF layers.0.") + weight.name;
        SCOPED_TRACE(name);
        ExpectShapeFailure(model, name);
    }
}

TEST(GgufShapeTest, RejectsWrongOptionalBiasShapes) {
    const std::vector<std::pair<Tensor LayerWeights::*, std::string>> biases = {
        {&LayerWeights::bq, "bq"}, {&LayerWeights::bk, "bk"}, {&LayerWeights::bv, "bv"},
    };
    for (const auto& bias : biases) {
        Model model = MakeGqaModel();
        model.layers[1].*(bias.first) = Tensor({3});
        SCOPED_TRACE(bias.second);
        ExpectShapeFailure(model, "GGUF layers.1." + bias.second);
    }
}

TEST(GgufShapeTest, MapsGgufDimensionsToTensorShape) {
    EXPECT_EQ(MapShape({32}), (std::vector<size_t>{32}));
    EXPECT_EQ(MapShape({32, 64}), (std::vector<size_t>{64, 32}));
    EXPECT_EQ(MapShape({2, 3, 4}), (std::vector<size_t>{2, 3, 4}));
    EXPECT_EQ(MapShape(std::vector<uint64_t>(8, 1)), (std::vector<size_t>(8, 1)));
}

TEST(GgufShapeTest, RejectsInvalidGgufDimensions) {
    EXPECT_THROW(MapShape({}), std::runtime_error);
    EXPECT_THROW(MapShape({0, 32}), std::runtime_error);
    EXPECT_THROW(MapShape(std::vector<uint64_t>(9, 1)), std::runtime_error);
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
        EXPECT_THROW(MapShape({std::numeric_limits<uint64_t>::max()}), std::runtime_error);
    }
}

TEST(GgufDecodeTest, ReadsF32ValuesWithoutReordering) {
    const Tensor tensor = LoadQuantizedTensor(
        {0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0}, {1, 2}, GgmlTypeF32);
    EXPECT_EQ(tensor.GetShape(), (std::vector<size_t>{1, 2}));
    EXPECT_EQ(tensor.data, (std::vector<float>{1.0f, -2.5f}));
}

TEST(GgufDecodeTest, ReadsF16NormalSubnormalAndSpecialValues) {
    const Tensor tensor = LoadQuantizedTensor(
        {0, 0, 0, 0x80, 0, 0x3c, 0, 0xc1, 1, 0, 0xff, 3,
         0, 4, 0xff, 0x7b, 0, 0x7c, 0, 0xfc, 0, 0x7e}, {11}, GgmlTypeF16);
    ASSERT_EQ(tensor.size(), 11u);
    EXPECT_FLOAT_EQ(tensor.data[0], 0.0f);
    EXPECT_FALSE(std::signbit(tensor.data[0]));
    EXPECT_FLOAT_EQ(tensor.data[1], 0.0f);
    EXPECT_TRUE(std::signbit(tensor.data[1]));
    EXPECT_FLOAT_EQ(tensor.data[2], 1.0f);
    EXPECT_FLOAT_EQ(tensor.data[3], -2.5f);
    EXPECT_FLOAT_EQ(tensor.data[4], std::ldexp(1.0f, -24));
    EXPECT_FLOAT_EQ(tensor.data[5], std::ldexp(1023.0f, -24));
    EXPECT_FLOAT_EQ(tensor.data[6], std::ldexp(1.0f, -14));
    EXPECT_FLOAT_EQ(tensor.data[7], 65504.0f);
    EXPECT_EQ(tensor.data[8], std::numeric_limits<float>::infinity());
    EXPECT_EQ(tensor.data[9], -std::numeric_limits<float>::infinity());
    EXPECT_TRUE(std::isnan(tensor.data[10]));
}

TEST(GgufDecodeTest, DecodesQ80SignedValuesAndMultipleBlocks) {
    std::vector<uint8_t> raw(68, 0);
    raw[1] = 0x38;   // 第一块的 scale 为 0.5。
    raw[35] = 0xc0;  // 第二块的 scale 为 -2。
    const std::vector<int> values{-128, -127, -2, -1, 0, 1, 2, 127};
    for (size_t i = 0; i < 32; ++i) {
        raw[2 + i] = static_cast<uint8_t>(values[i % values.size()]);
        raw[36 + i] = raw[2 + i];
    }
    const Tensor tensor = LoadQuantizedTensor(raw, {2, 32}, GgmlTypeQ80);
    ASSERT_EQ(tensor.size(), 64u);
    for (size_t i = 0; i < 32; ++i) {
        EXPECT_FLOAT_EQ(tensor.data[i], values[i % values.size()] * 0.5f);
        EXPECT_FLOAT_EQ(tensor.data[32 + i], values[i % values.size()] * -2.0f);
    }
}

TEST(Q80QuantizeTest, PadsEveryRowIndependently) {
    constexpr size_t row_size = Q80_BLOCK_SIZE + 1;
    Tensor src({2, row_size});
    src.data[0] = 127.0f;
    src.data[1] = -63.5f;
    src.data[Q80_BLOCK_SIZE] = -254.0f;
    src.data[row_size] = 508.0f;
    src.data[row_size + Q80_BLOCK_SIZE] = 1016.0f;

    const auto blocks = QuantizeToQ80(src);
    ASSERT_EQ(blocks.size(), 4u);
    EXPECT_EQ(blocks[0].d, 0x3c00u);
    EXPECT_EQ(blocks[1].d, 0x4000u);
    EXPECT_EQ(blocks[2].d, 0x4400u);
    EXPECT_EQ(blocks[3].d, 0x4800u);
    EXPECT_EQ(blocks[0].qs[0], 127);
    EXPECT_EQ(blocks[0].qs[1], -64);
    EXPECT_EQ(blocks[1].qs[0], -127);
    EXPECT_EQ(blocks[2].qs[0], 127);
    EXPECT_EQ(blocks[3].qs[0], 127);
    for (size_t i = 1; i < Q80_BLOCK_SIZE; ++i) {
        EXPECT_EQ(blocks[1].qs[i], 0);
        EXPECT_EQ(blocks[3].qs[i], 0);
    }
}

TEST(Q80QuantizeTest, RoundsUsingTheStoredFp16Scale) {
    Tensor src({3});
    src.data = {127.0f * (1.0f + 1.0f / 2048.0f), 32.52f, -32.52f};

    const auto blocks = QuantizeToQ80(src);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_EQ(blocks[0].d, 0x3c01u);
    EXPECT_EQ(blocks[0].qs[0], 127);
    EXPECT_EQ(blocks[0].qs[1], 32);
    EXPECT_EQ(blocks[0].qs[2], -32);
}

TEST(Q80QuantizeTest, HandlesEmptyZeroAndExtremeScales) {
    EXPECT_TRUE(QuantizeToQ80(Tensor{}).empty());

    Tensor src({6, 1});
    src.data = {0.0f, 1.0e-8f, std::ldexp(127.0f, -24),
                127.0f * 65519.0f, 127.0f * 65520.0f,
                -std::numeric_limits<float>::max()};
    const auto blocks = QuantizeToQ80(src);
    ASSERT_EQ(blocks.size(), 6u);
    EXPECT_EQ(blocks[0].d, 0u);
    EXPECT_EQ(blocks[1].d, 0u);
    EXPECT_EQ(blocks[2].d, 1u);
    EXPECT_EQ(blocks[3].d, 0x7bffu);
    EXPECT_EQ(blocks[4].d, 0x7c00u);
    EXPECT_EQ(blocks[5].d, 0x7c00u);
    EXPECT_EQ(blocks[0].qs[0], 0);
    EXPECT_EQ(blocks[1].qs[0], 0);
    EXPECT_EQ(blocks[2].qs[0], 127);
    EXPECT_EQ(blocks[3].qs[0], 127);
    EXPECT_EQ(blocks[4].qs[0], 0);
    EXPECT_EQ(blocks[5].qs[0], 0);
}

TEST(Q80QuantizeTest, RejectsNonFiniteValuesAndWrongDataSize) {
    Tensor src({2}, 127.0f);
    src.data[1] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(QuantizeToQ80(src), std::invalid_argument);
    src.data[1] = std::numeric_limits<float>::infinity();
    EXPECT_THROW(QuantizeToQ80(src), std::invalid_argument);
    src.data.pop_back();
    EXPECT_THROW(QuantizeToQ80(src), std::invalid_argument);
    src.data.clear();
    EXPECT_THROW(QuantizeToQ80(src), std::invalid_argument);
    src.data.resize(4);
    EXPECT_THROW(QuantizeToQ80(src), std::invalid_argument);
}

TEST(Q80DequantizeTest, RestoresShapeAndSkipsRowPadding) {
    constexpr size_t row_size = Q80_BLOCK_SIZE + 1;
    std::vector<BlockQ80> blocks(4);
    blocks[0].d = 0x3800u;
    blocks[0].qs[Q80_BLOCK_SIZE - 1] = -128;
    blocks[1].d = 0x4000u;
    blocks[1].qs[0] = 3;
    blocks[1].qs[1] = 127;
    blocks[2].d = 0xc000u;
    blocks[2].qs[0] = -4;
    blocks[3].d = 0x0001u;
    blocks[3].qs[0] = -4;

    const std::vector<size_t> shape{2, 1, row_size};
    const Tensor dst = DequantizeFromQ80(blocks, shape);
    EXPECT_EQ(dst.GetShape(), shape);
    std::vector<float> expected(2 * row_size);
    expected[Q80_BLOCK_SIZE - 1] = -64.0f;
    expected[Q80_BLOCK_SIZE] = 6.0f;
    expected[row_size] = 8.0f;
    expected[row_size + Q80_BLOCK_SIZE] = std::ldexp(-4.0f, -24);
    EXPECT_EQ(dst.data, expected);
}

TEST(Q80DequantizeTest, ValidatesShapeAndBlockCount) {
    const Tensor scalar(std::vector<size_t>{}, -63.5f);
    const auto blocks = QuantizeToQ80(scalar);
    const Tensor restored = DequantizeFromQ80(blocks, scalar.GetShape());
    EXPECT_TRUE(restored.GetShape().empty());
    EXPECT_EQ(restored.data, scalar.data);

    EXPECT_THROW(DequantizeFromQ80({}, {}), std::runtime_error);
    EXPECT_THROW(DequantizeFromQ80(blocks, {0, 1}), std::runtime_error);
    EXPECT_THROW(DequantizeFromQ80(blocks, {2, std::numeric_limits<size_t>::max()}),
                 std::runtime_error);
    EXPECT_THROW(DequantizeFromQ80(blocks, {2, 1}), std::runtime_error);
}

TEST(QuantizedLinearTest, MatchesDequantizedWeightsAtVectorAndBlockBoundaries) {
    for (size_t width : {7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64}) {
        SCOPED_TRACE(width);
        Tensor x({2, width});
        for (size_t i = 0; i < x.size(); ++i) {
            x.data[i] = static_cast<float>(i % 11) - 5.0f;
        }

        const std::vector<size_t> shape{3, width};
        const size_t count = shape[0] * ((width + 31) / 32);
        std::vector<BlockQ80> q8(count);
        std::vector<BlockQ40> q4(count);
        for (size_t b = 0; b < count; ++b) {
            // 交替使用 0.5 和 -2，尾块的无效位置也写入数据。
            q8[b].d = q4[b].d = b % 2 == 0 ? 0x3800u : 0xc000u;
            for (size_t i = 0; i < Q80_BLOCK_SIZE; ++i) {
                q8[b].qs[i] = static_cast<int8_t>(static_cast<int>((37 * i + b) % 256) - 128);
            }
            for (size_t i = 0; i < Q40_BLOCK_SIZE / 2; ++i) {
                q4[b].qs[i] = static_cast<uint8_t>(i | (((5 * i + b) % 16) << 4));
            }
        }

        const auto check = [&](const Tensor& actual, const Tensor& dense) {
            ASSERT_EQ(actual.GetShape(), (std::vector<size_t>{2, 3}));
            for (size_t row = 0; row < 2; ++row) {
                const float* input = x.data.data() + row * width;
                for (size_t out = 0; out < shape[0]; ++out) {
                    const float* weight = dense.data.data() + out * width;
                    const float expected = std::inner_product(input, input + width, weight, 0.0f);
                    EXPECT_EQ(actual.data[row * shape[0] + out], expected);
                }
            }
        };
        check(LinearQ80(x, q8, shape), DequantizeFromQ80(q8, shape));
        check(LinearQ40(x, q4, shape), DequantizeFromQ40(q4, shape));
    }
}

TEST(Q80LinearTest, ComputesSingleAndBatchedDotProducts) {
    constexpr size_t in_features = Q80_BLOCK_SIZE + 1;
    Tensor weight({2, in_features});
    weight.data[1] = 127.0f;
    weight.data[Q80_BLOCK_SIZE] = -254.0f;
    weight.data[in_features] = -508.0f;
    weight.data[in_features + Q80_BLOCK_SIZE] = 127.0f;
    auto blocks = QuantizeToQ80(weight);
    ASSERT_EQ(blocks.size(), 4u);
    blocks[1].qs[1] = 7;
    blocks[3].qs[1] = -7;

    Tensor batch({2, in_features});
    batch.data[0] = 2.0f;
    batch.data[1] = 3.0f;
    batch.data[Q80_BLOCK_SIZE] = 4.0f;
    batch.data[in_features] = 5.0f;
    batch.data[in_features + 1] = -2.0f;
    batch.data[in_features + Q80_BLOCK_SIZE] = 1.0f;
    Tensor single({in_features});
    single.data.assign(batch.data.begin(), batch.data.begin() + in_features);

    const Tensor single_result = LinearQ80(single, blocks, weight.GetShape());
    EXPECT_EQ(single_result.GetShape(), (std::vector<size_t>{2}));
    EXPECT_EQ(single_result.data, (std::vector<float>{-635.0f, -508.0f}));
    const Tensor batch_result = LinearQ80(batch, blocks, weight.GetShape());
    EXPECT_EQ(batch_result.GetShape(), (std::vector<size_t>{2, 2}));
    EXPECT_EQ(batch_result.data, (std::vector<float>{-635.0f, -508.0f, -508.0f, -2413.0f}));
}

TEST(Q80LinearTest, RejectsInvalidShapesAndStorage) {
    Tensor x({2});
    const std::vector<BlockQ80> blocks(1);
    EXPECT_THROW(LinearQ80(x, blocks, {2}), std::runtime_error);
    EXPECT_THROW(LinearQ80(Tensor({1, 1, 2}), blocks, {1, 2}), std::runtime_error);
    EXPECT_THROW(LinearQ80(x, blocks, {1, 3}), std::runtime_error);
    EXPECT_THROW(LinearQ80(x, blocks, {0, 2}), std::runtime_error);
    EXPECT_THROW(LinearQ80(x, blocks, {std::numeric_limits<size_t>::max(), 2}),
                 std::runtime_error);
    EXPECT_THROW(LinearQ80(x, {}, {1, 2}), std::runtime_error);
    x.data.pop_back();
    EXPECT_THROW(LinearQ80(x, blocks, {1, 2}), std::runtime_error);
}

TEST(Q40QuantizeTest, PacksNibblesAndScalesPerRow) {
    constexpr size_t row_size = Q40_BLOCK_SIZE + 1;
    Tensor src({2, row_size});
    src.data[0] = 3.5f;                       // d=0.5, q=15
    src.data[Q40_BLOCK_SIZE / 2] = -3.5f;     // 高半字节 q=1
    src.data[Q40_BLOCK_SIZE] = 14.0f;         // 行尾块 d=2, q=15
    src.data[row_size] = -28.0f;              // d=4, q=1
    src.data[row_size + Q40_BLOCK_SIZE / 2] = 0.0f;  // 高半字节为零点 8
    src.data[row_size + Q40_BLOCK_SIZE] = 56.0f;

    const auto blocks = QuantizeToQ40(src);
    ASSERT_EQ(blocks.size(), 4u);
    EXPECT_EQ(blocks[0].d, 0x3800u);
    EXPECT_EQ(blocks[0].qs[0], 0x1fu);
    EXPECT_EQ(blocks[1].d, 0x4000u);
    EXPECT_EQ(blocks[1].qs[0], 0x8fu);
    EXPECT_EQ(blocks[2].d, 0x4400u);
    EXPECT_EQ(blocks[2].qs[0], 0x81u);
    EXPECT_EQ(blocks[3].d, 0x4800u);
    EXPECT_EQ(blocks[3].qs[0], 0x8fu);
    for (size_t j = 1; j < Q40_BLOCK_SIZE / 2; ++j) {
        EXPECT_EQ(blocks[0].qs[j], 0x88u);
        EXPECT_EQ(blocks[1].qs[j], 0x88u);
        EXPECT_EQ(blocks[2].qs[j], 0x88u);
        EXPECT_EQ(blocks[3].qs[j], 0x88u);
    }
}

TEST(Q40QuantizeTest, RoundsUsingTheStoredFp16Scale) {
    Tensor src({Q40_BLOCK_SIZE});
    src.data[0] = 7.0042f;                       // 真值 d=1.0006，舍入到 FP16 1+1/1024
    src.data[Q40_BLOCK_SIZE / 2] = 0.50048828125f;      // 按存储 d 得到 q=9
    src.data[Q40_BLOCK_SIZE / 2 + 1] = -0.6005859375f;  // 按存储 d 得到 q=7

    const auto blocks = QuantizeToQ40(src);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_EQ(blocks[0].d, 0x3c01u);
    EXPECT_EQ(blocks[0].qs[0], 0x9fu);  // 低半字节 q=15，高半字节 q=9
    EXPECT_EQ(blocks[0].qs[1], 0x78u);  // q=8 | q=7<<4
}

TEST(Q40QuantizeTest, HandlesEmptyZeroAndExtremeScales) {
    EXPECT_TRUE(QuantizeToQ40(Tensor{}).empty());

    Tensor src({6, 1});
    src.data = {0.0f, 1.0e-8f, std::ldexp(7.0f, -24),
                7.0f * 65519.0f, 7.0f * 65520.0f,
                -std::numeric_limits<float>::max()};
    const auto blocks = QuantizeToQ40(src);
    ASSERT_EQ(blocks.size(), 6u);
    EXPECT_EQ(blocks[0].d, 0u);
    EXPECT_EQ(blocks[1].d, 0u);
    EXPECT_EQ(blocks[2].d, 1u);
    EXPECT_EQ(blocks[3].d, 0x7bffu);
    EXPECT_EQ(blocks[4].d, 0x7c00u);
    EXPECT_EQ(blocks[5].d, 0x7c00u);  // max_abs 取绝对值，d 恒为非负
    EXPECT_EQ(blocks[0].qs[0], 0u);    // 全零块直接清零
    EXPECT_EQ(blocks[1].qs[0], 0x88u); // 缩放下溢，量化到零点
    EXPECT_EQ(blocks[2].qs[0], 0x8fu);
    EXPECT_EQ(blocks[3].qs[0], 0x8fu);
    EXPECT_EQ(blocks[4].qs[0], 0x88u); // 缩放溢出为无穷，量化到零点
    EXPECT_EQ(blocks[5].qs[0], 0x88u);
}

TEST(Q40QuantizeTest, RejectsNonFiniteValuesAndWrongDataSize) {
    Tensor src({2}, 7.0f);
    src.data[1] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(QuantizeToQ40(src), std::invalid_argument);
    src.data[1] = std::numeric_limits<float>::infinity();
    EXPECT_THROW(QuantizeToQ40(src), std::invalid_argument);
    src.data.pop_back();
    EXPECT_THROW(QuantizeToQ40(src), std::invalid_argument);
    src.data.clear();
    EXPECT_THROW(QuantizeToQ40(src), std::invalid_argument);
    src.data.resize(4);
    EXPECT_THROW(QuantizeToQ40(src), std::invalid_argument);
}

TEST(Q40QuantizeTest, BlocksAreDecodedLikeGgufQ40) {
    Tensor src({2, Q40_BLOCK_SIZE});
    for (size_t i = 0; i < src.size(); ++i) {
        src.data[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
    }
    const auto blocks = QuantizeToQ40(src);
    ASSERT_EQ(blocks.size(), 2u);

    std::vector<uint8_t> raw;
    for (const auto& block : blocks) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&block);
        raw.insert(raw.end(), bytes, bytes + sizeof(block));
    }
    const Tensor decoded = LoadQuantizedTensor(raw, src.GetShape(), GgmlTypeQ40);
    ASSERT_EQ(decoded.data.size(), src.data.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const BlockQ40& block = blocks[i / Q40_BLOCK_SIZE];
        const size_t j = i % Q40_BLOCK_SIZE;
        const int q = j < Q40_BLOCK_SIZE / 2
                          ? static_cast<int>(block.qs[j] & 0x0fu) - 8
                          : static_cast<int>(block.qs[j - Q40_BLOCK_SIZE / 2] >> 4) - 8;
        EXPECT_FLOAT_EQ(decoded.data[i], fp16::ToFloat(block.d) * static_cast<float>(q));
    }
}

TEST(Q40DequantizeTest, RestoresShapeAndSkipsRowPadding) {
    constexpr size_t row_size = Q40_BLOCK_SIZE + 1;
    std::vector<BlockQ40> blocks(4);
    for (auto& block : blocks) {
        block = BlockQ40{};
        for (size_t j = 0; j < Q40_BLOCK_SIZE / 2; ++j) {
            block.qs[j] = 0x88u;  // 零点：低/高半字节均为 8。
        }
    }
    blocks[0].d = 0x3800u;  // 0.5
    blocks[0].qs[Q40_BLOCK_SIZE / 2 - 1] = 0x1fu;  // 索引 15 为 7，索引 31 为 -7。
    blocks[1].d = 0x4000u;  // 2
    blocks[1].qs[0] = 0x8bu;  // 索引 32 为 3，高半字节是行尾填充。
    blocks[2].d = 0xc000u;  // -2
    blocks[2].qs[0] = 0x47u;  // 索引 33 为 -1，索引 49 为 -4。
    blocks[3].d = 0x0001u;  // 2^-24
    blocks[3].qs[0] = 0x47u;  // 索引 65 为 -1，高半字节是行尾填充。

    const std::vector<size_t> shape{2, 1, row_size};
    const Tensor dst = DequantizeFromQ40(blocks, shape);
    EXPECT_EQ(dst.GetShape(), shape);
    std::vector<float> expected(2 * row_size, 0.0f);
    expected[15] = 3.5f;
    expected[31] = -3.5f;
    expected[32] = 6.0f;
    expected[33] = 2.0f;
    expected[49] = 8.0f;
    expected[row_size + Q40_BLOCK_SIZE] = std::ldexp(-1.0f, -24);
    EXPECT_EQ(dst.data, expected);
}

TEST(Q40DequantizeTest, ValidatesShapeAndBlockCount) {
    const Tensor scalar(std::vector<size_t>{}, -3.5f);
    const auto blocks = QuantizeToQ40(scalar);
    const Tensor restored = DequantizeFromQ40(blocks, scalar.GetShape());
    EXPECT_TRUE(restored.GetShape().empty());
    EXPECT_EQ(restored.data, scalar.data);

    EXPECT_THROW(DequantizeFromQ40({}, {}), std::runtime_error);
    EXPECT_THROW(DequantizeFromQ40(blocks, {0, 1}), std::runtime_error);
    EXPECT_THROW(DequantizeFromQ40(blocks, {2, std::numeric_limits<size_t>::max()}),
                 std::runtime_error);
    EXPECT_THROW(DequantizeFromQ40(blocks, {2, 1}), std::runtime_error);
}

TEST(Q40DequantizeTest, RoundTripsThroughQuantize) {
    Tensor src({2, Q40_BLOCK_SIZE + 1});
    for (size_t i = 0; i < src.size(); ++i) {
        src.data[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
    }

    const Tensor dst = DequantizeFromQ40(QuantizeToQ40(src), src.GetShape());
    EXPECT_EQ(dst.GetShape(), src.GetShape());
    for (size_t i = 0; i < src.size(); ++i) {
        EXPECT_LT(std::abs(src.data[i] - dst.data[i]), 0.3f);
    }
}

TEST(Q40LinearTest, ComputesSingleAndBatchedDotProducts) {
    constexpr size_t in_features = Q40_BLOCK_SIZE + 1;
    std::vector<BlockQ40> blocks(4);
    for (auto& block : blocks) {
        block.d = 0x3c00u;  // 1.0
        for (size_t j = 0; j < Q40_BLOCK_SIZE / 2; ++j) {
            block.qs[j] = 0x88u;
        }
    }
    blocks[0].qs[0] = 0x97u;   // 输出 0：索引 0 为 -1，索引 16 为 1。
    blocks[1].qs[0] = 0x8au;   // 输出 0：索引 32 为 2。
    blocks[2].qs[0] = 0x86u;   // 输出 1：索引 0 为 -2。
    blocks[2].qs[2] = 0x8fu;  // 输出 1：索引 2 为 7。

    Tensor batch({2, in_features});
    batch.data[0] = 2.0f;
    batch.data[2] = 3.0f;
    batch.data[16] = 4.0f;
    batch.data[Q40_BLOCK_SIZE] = 5.0f;
    batch.data[in_features] = 1.0f;
    batch.data[in_features + Q40_BLOCK_SIZE] = -2.0f;
    Tensor single({in_features});
    single.data.assign(batch.data.begin(), batch.data.begin() + in_features);

    const Tensor single_result = LinearQ40(single, blocks, {2, in_features});
    EXPECT_EQ(single_result.GetShape(), (std::vector<size_t>{2}));
    EXPECT_EQ(single_result.data, (std::vector<float>{12.0f, 17.0f}));
    const Tensor batch_result = LinearQ40(batch, blocks, {2, in_features});
    EXPECT_EQ(batch_result.GetShape(), (std::vector<size_t>{2, 2}));
    EXPECT_EQ(batch_result.data, (std::vector<float>{12.0f, 17.0f, -5.0f, -2.0f}));
}

TEST(Q40LinearTest, MatchesF32LinearForExactlyRepresentableWeights) {
    Tensor weight({3, Q40_BLOCK_SIZE});
    for (size_t i = 0; i < weight.size(); ++i) {
        weight.data[i] = static_cast<float>(i % 15) - 7.0f;  // 每行 d=1，量化无损。
    }
    Tensor x({Q40_BLOCK_SIZE});
    for (size_t i = 0; i < x.size(); ++i) {
        x.data[i] = static_cast<float>(i % 7) - 3.0f;
    }

    const Tensor expected = Linear(x, weight);
    const Tensor actual = LinearQ40(x, QuantizeToQ40(weight), weight.GetShape());
    EXPECT_EQ(actual.GetShape(), expected.GetShape());
    EXPECT_EQ(actual.data, expected.data);
}

TEST(Q40LinearTest, RejectsInvalidShapesAndStorage) {
    Tensor x({2});
    const std::vector<BlockQ40> blocks(1);
    EXPECT_THROW(LinearQ40(x, blocks, {2}), std::runtime_error);
    EXPECT_THROW(LinearQ40(Tensor({1, 1, 2}), blocks, {1, 2}), std::runtime_error);
    EXPECT_THROW(LinearQ40(x, blocks, {1, 3}), std::runtime_error);
    EXPECT_THROW(LinearQ40(x, blocks, {0, 2}), std::runtime_error);
    EXPECT_THROW(LinearQ40(x, blocks, {std::numeric_limits<size_t>::max(), 2}),
                 std::runtime_error);
    EXPECT_THROW(LinearQ40(x, {}, {1, 2}), std::runtime_error);
    x.data.pop_back();
    EXPECT_THROW(LinearQ40(x, blocks, {1, 2}), std::runtime_error);
}

TEST(GgufDecodeTest, Q40BlockLayoutMatchesGguf) {
    EXPECT_EQ(Q40_BLOCK_SIZE, 32);
    EXPECT_EQ(sizeof(BlockQ40), 18u);
    EXPECT_EQ(offsetof(BlockQ40, qs), 2u);
}

TEST(GgufDecodeTest, DecodesQ40NibbleOrderAndSignedScales) {
    std::vector<uint8_t> raw(36, 0);
    raw[1] = 0x38;
    raw[19] = 0xc0;
    for (size_t i = 0; i < 16; ++i) {
        raw[2 + i] = static_cast<uint8_t>(i | ((15 - i) << 4));
        raw[20 + i] = raw[2 + i];
    }
    const Tensor tensor = LoadQuantizedTensor(raw, {2, 32}, GgmlTypeQ40);
    ASSERT_EQ(tensor.size(), 64u);
    for (size_t i = 0; i < 16; ++i) {
        const int low = static_cast<int>(i) - 8;
        const int high = 7 - static_cast<int>(i);
        EXPECT_FLOAT_EQ(tensor.data[i], low * 0.5f);
        EXPECT_FLOAT_EQ(tensor.data[16 + i], high * 0.5f);
        EXPECT_FLOAT_EQ(tensor.data[32 + i], low * -2.0f);
        EXPECT_FLOAT_EQ(tensor.data[48 + i], high * -2.0f);
    }
}

TEST(GgufDecodeTest, DecodesQ41ScaleMinimumAndNibbleOrder) {
    std::vector<uint8_t> raw(40, 0);
    raw[1] = 0x38;
    raw[3] = 0xc0;   // 第一块为 0.5 * q - 2。
    raw[21] = 0xbc;
    raw[23] = 0x3d;  // 第二块为 -q + 1.25。
    for (size_t i = 0; i < 16; ++i) {
        raw[4 + i] = static_cast<uint8_t>(i | ((15 - i) << 4));
        raw[24 + i] = raw[4 + i];
    }
    const Tensor tensor = LoadQuantizedTensor(raw, {2, 32}, GgmlTypeQ41);
    ASSERT_EQ(tensor.size(), 64u);
    for (size_t i = 0; i < 16; ++i) {
        EXPECT_FLOAT_EQ(tensor.data[i], static_cast<float>(i) * 0.5f - 2.0f);
        EXPECT_FLOAT_EQ(tensor.data[16 + i], static_cast<float>(15 - i) * 0.5f - 2.0f);
        EXPECT_FLOAT_EQ(tensor.data[32 + i], -static_cast<float>(i) + 1.25f);
        EXPECT_FLOAT_EQ(tensor.data[48 + i], -static_cast<float>(15 - i) + 1.25f);
    }
}

TEST(GgufDecodeTest, RejectsMissingTruncatedAndTrailingBytes) {
    for (const auto& storage : std::vector<std::pair<uint32_t, size_t>>{
             {GgmlTypeF32, 128}, {GgmlTypeF16, 64}, {GgmlTypeQ80, 34},
             {GgmlTypeQ40, 18}, {GgmlTypeQ41, 20}}) {
        SCOPED_TRACE(storage.first);
        for (size_t size : {size_t{0}, storage.second - 1, storage.second + 1}) {
            SCOPED_TRACE(size);
            EXPECT_THROW(LoadQuantizedTensor(std::vector<uint8_t>(size), {32}, storage.first),
                         std::runtime_error);
        }
    }
}

TEST(GgufDecodeTest, RejectsInvalidShapesOverflowAndUnsupportedTypes) {
    const size_t max = std::numeric_limits<size_t>::max();
    for (const auto& shape : std::vector<std::vector<size_t>>{
             {}, {0}, {32, 0}, std::vector<size_t>(9, 1), {max, 2}, {max / 4 + 1}}) {
        SCOPED_TRACE(testing::PrintToString(shape));
        EXPECT_THROW(LoadQuantizedTensor({}, shape, GgmlTypeF32), std::runtime_error);
    }
    EXPECT_THROW(LoadQuantizedTensor({}, {max / 32 * 32}, GgmlTypeQ80), std::runtime_error);
    EXPECT_THROW(LoadQuantizedTensor({}, {32}, 999), std::runtime_error);
    for (uint32_t type : {GgmlTypeQ80, GgmlTypeQ40, GgmlTypeQ41}) {
        SCOPED_TRACE(type);
        EXPECT_THROW(LoadQuantizedTensor({}, {31}, type), std::runtime_error);
        EXPECT_THROW(LoadQuantizedTensor({}, {2, 16}, type), std::runtime_error);
    }
}

}  // namespace

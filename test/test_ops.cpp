#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "matmul_optimized.h"
#include "ops.h"
#include "thread_pool.h"

namespace {

// 算子测试以公开接口为主，单独验证 LinearSimd；预期数值使用手算、已知数学结果或串行计算。
// 与课程参考实现一致：非法形状/空输入抛 runtime_error，RoPE 负位置抛 out_of_range。
// 仅测试已实现的 Matmul、Linear、RmsNorm、Softmax、SwiGlu 和 Rope。

Tensor TensorWithValues(const std::vector<size_t>& shape,
                        std::initializer_list<float> values) {
    Tensor tensor(shape);
    if (tensor.size() != values.size()) {
        throw std::invalid_argument("测试数据的元素数与形状不一致");
    }
    std::copy(values.begin(), values.end(), tensor.data.data());
    return tensor;
}

void ExpectTensorNear(const Tensor& actual, const std::vector<size_t>& shape,
                      std::initializer_list<float> expected,
                      float tolerance = 1e-5f) {
    ASSERT_EQ(actual.GetShape(), shape);
    ASSERT_EQ(actual.size(), expected.size());

    size_t index = 0;
    for (const float value : expected) {
        SCOPED_TRACE(index);
        EXPECT_TRUE(std::isfinite(actual.data[index]));
        EXPECT_NEAR(actual.data[index], value, tolerance);
        ++index;
    }
}

void ExpectMatmulError(const Tensor& a, const Tensor& b,
                       std::initializer_list<const char*> expected_context) {
    try {
        (void)Matmul(a, b);
    } catch (const std::runtime_error& exception) {
        const std::string message = exception.what();
        SCOPED_TRACE(message);
        EXPECT_EQ(message.find("Ops::Matmul"), 0u);
        for (const char* context : expected_context) {
            EXPECT_NE(message.find(context), std::string::npos)
                << "缺少报错上下文: " << context;
        }
        return;
    }
    FAIL() << "Matmul 应拒绝非法输入并抛出 std::runtime_error";
}

// Matmul：M、K、N 各不相同，预期值独立手算，并检查错误中的输入上下文。
TEST(OpsMatmulTest, MultipliesRectangularMatrices) {
    const Tensor a = TensorWithValues({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b = TensorWithValues({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});

    ExpectTensorNear(Matmul(a, b), {2, 4}, {38, 44, 50, 56, 83, 98, 113, 128});
}

TEST(OpsMatmulTest, ComputesEveryRowAcrossUnevenChunks) {
    // 每个线程至少分到 16 行，额外一行覆盖余数分配。
    const size_t rows = 16 * ThreadPool::Instance()->GetThreadCount() + 1;
    Tensor a({rows, 2});
    for (size_t i = 0; i < rows; ++i) {
        a.data[2 * i] = static_cast<float>(i);
        a.data[2 * i + 1] = -2.0f;
    }
    const Tensor b = TensorWithValues({2, 3}, {1, -1, 2, 3, 4, -5});
    const Tensor c = Matmul(a, b);
    ASSERT_EQ(c.GetShape(), (std::vector<size_t>{rows, 3}));
    for (size_t i = 0; i < rows; ++i) {
        SCOPED_TRACE(i);
        const float x = static_cast<float>(i);
        EXPECT_FLOAT_EQ(c.data[3 * i], x - 6);
        EXPECT_FLOAT_EQ(c.data[3 * i + 1], -x - 8);
        EXPECT_FLOAT_EQ(c.data[3 * i + 2], 2 * x + 10);
    }
}

TEST(OpsMatmulTest, MatchesSerialDotProductsForFractionalInputs) {
    const size_t rows = 16 * ThreadPool::Instance()->GetThreadCount();
    Tensor a({rows, 8});
    Tensor b({8, 4});
    for (size_t i = 0; i < a.size(); ++i) {
        a.data[i] = static_cast<float>(i % 32) * 0.1f - 0.5f;
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b.data[i] = static_cast<float>(i) * 0.05f - 0.3f;
    }

    const Tensor c = Matmul(a, b);
    ASSERT_EQ(c.GetShape(), (std::vector<size_t>{rows, 4}));
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            float expected = 0.0f;
            for (size_t k = 0; k < 8; ++k) {
                expected += a.At2D(i, k) * b.At2D(k, j);
            }
            EXPECT_NEAR(c.At2D(i, j), expected, 1e-6f) << "i=" << i << ", j=" << j;
        }
    }
}

TEST(OpsMatmulTest, IdentityPreservesInputValuesAndShape) {
    const Tensor a = TensorWithValues({2, 3}, {-1, 2, 3, 4, -5, 6});
    const Tensor identity = TensorWithValues({3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1});

    ExpectTensorNear(Matmul(a, identity), {2, 3}, {-1, 2, 3, 4, -5, 6});
}

TEST(OpsMatmulTest, MultipliesColumnVectorWithSignedValues) {
    const Tensor a = TensorWithValues({2, 3}, {1, -2, 3, -4, 5, -6});
    const Tensor b = TensorWithValues({3, 1}, {2, -1, 0.5f});

    ExpectTensorNear(Matmul(a, b), {2, 1}, {5.5f, -16});
}

TEST(OpsMatmulTest, RowTimesColumnProducesOneByOneMatrix) {
    const Tensor a = TensorWithValues({1, 3}, {1, -2, 0.5f});
    const Tensor b = TensorWithValues({3, 1}, {2, 3, -4});

    ExpectTensorNear(Matmul(a, b), {1, 1}, {-6});
}

TEST(OpsMatmulTest, SingleInnerDimensionProducesOuterProduct) {
    const Tensor a = TensorWithValues({2, 1}, {-2, 3});
    const Tensor b = TensorWithValues({1, 3}, {4, -0.5f, 2});

    ExpectTensorNear(Matmul(a, b), {2, 3}, {-8, 1, -4, 12, -1.5f, 6});
}

TEST(OpsMatmulTest, SingleElementResultKeepsMatrixRank) {
    const Tensor a = TensorWithValues({1, 1}, {-2});
    const Tensor b = TensorWithValues({1, 1}, {3});

    ExpectTensorNear(Matmul(a, b), {1, 1}, {-6});
}

TEST(OpsMatmulTest, EitherZeroOperandProducesZeroOutput) {
    const Tensor a = TensorWithValues({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b = TensorWithValues({3, 2}, {1, -2, 3, 4, -5, 6});

    ExpectTensorNear(Matmul(Tensor({2, 3}, 0.0f), b), {2, 2}, {0, 0, 0, 0});
    ExpectTensorNear(Matmul(a, Tensor({3, 2}, 0.0f)), {2, 2}, {0, 0, 0, 0});
}

TEST(OpsMatmulTest, LeavesInputsUnchangedAndReturnsIndependentStorage) {
    const Tensor a = TensorWithValues({2, 2}, {1, 2, 3, 4});
    const Tensor b = TensorWithValues({2, 2}, {5, 6, 7, 8});

    Tensor result = Matmul(a, b);
    ExpectTensorNear(result, {2, 2}, {19, 22, 43, 50});
    EXPECT_NE(result.data.data(), a.data.data());
    EXPECT_NE(result.data.data(), b.data.data());
    result.At2D(0, 0) = -100.0f;

    ExpectTensorNear(a, {2, 2}, {1, 2, 3, 4});
    ExpectTensorNear(b, {2, 2}, {5, 6, 7, 8});
}

TEST(OpsMatmulTest, RejectsNonMatrixLeftOperand) {
    const Tensor a({3});
    const Tensor b({3, 2});

    ExpectMatmulError(a, b, {"预期维数: 2", "a 维数: 1", "a shape: [3]",
                             "b 维数: 2", "b shape: [3, 2]"});
}

TEST(OpsMatmulTest, RejectsNonMatrixRightOperand) {
    const Tensor a({2, 3});
    const Tensor b({3});

    ExpectMatmulError(a, b, {"预期维数: 2", "a 维数: 2", "a shape: [2, 3]",
                             "b 维数: 1", "b shape: [3]"});
}

TEST(OpsMatmulTest, RejectsBothNonMatrixOperands) {
    const Tensor a({3});
    const Tensor b({1, 3, 1});

    ExpectMatmulError(a, b, {"预期维数: 2", "a 维数: 1", "a shape: [3]",
                             "b 维数: 3", "b shape: [1, 3, 1]"});
}

TEST(OpsMatmulTest, RejectsEmptyOperandsBeforeReadingDimensions) {
    const Tensor empty;

    ExpectMatmulError(empty, Tensor({3, 2}),
                      {"预期维数: 2", "a 维数: 0", "a shape: []",
                       "b 维数: 2", "b shape: [3, 2]"});
    ExpectMatmulError(Tensor({2, 3}), empty,
                      {"预期维数: 2", "a 维数: 2", "a shape: [2, 3]",
                       "b 维数: 0", "b shape: []"});
}

TEST(OpsMatmulTest, RejectsScalarOperands) {
    const Tensor scalar = TensorWithValues({}, {1});

    ExpectMatmulError(scalar, Tensor({1, 2}),
                      {"预期维数: 2", "a 维数: 0", "a shape: []",
                       "b 维数: 2", "b shape: [1, 2]"});
    ExpectMatmulError(Tensor({2, 1}), scalar,
                      {"预期维数: 2", "a 维数: 2", "a shape: [2, 1]",
                       "b 维数: 0", "b shape: []"});
}

TEST(OpsMatmulTest, RejectsHigherRankOperands) {
    const Tensor matrix({3, 3});
    for (const auto& shape : {std::vector<size_t>{1, 3, 3},
                              std::vector<size_t>{1, 1, 3, 3}}) {
        SCOPED_TRACE(shape.size());
        const Tensor higher_rank(shape);
        EXPECT_THROW(Matmul(higher_rank, matrix), std::runtime_error);
        EXPECT_THROW(Matmul(matrix, higher_rank), std::runtime_error);
    }
}

TEST(OpsMatmulTest, RejectsMismatchedInnerDimension) {
    const Tensor a({2, 3});
    const Tensor b({4, 2});

    ExpectMatmulError(a, b, {"内部维度不匹配", "a.shape[1] == b.shape[0]",
                             "a.shape[1]: 3", "b.shape[0]: 4",
                             "a shape: [2, 3]", "b shape: [4, 2]"});
}

TEST(OpsMatmulTest, RejectsMismatchedInnerDimensionDespiteEqualElementCounts) {
    const Tensor a({2, 3});
    const Tensor b({2, 3});
    ASSERT_EQ(a.size(), b.size());

    ExpectMatmulError(a, b, {"内部维度不匹配", "a.shape[1]: 3", "b.shape[0]: 2",
                             "a shape: [2, 3]", "b shape: [2, 3]"});
}

TEST(OpsQuantizedLinearTest, DispatchesF32AndChecksStorage) {
    QuantizedTensor weight;
    weight.shape = {2, 2};
    weight.f32_data = {1, 2, 3, -1};
    const Tensor x = TensorWithValues({1, 2}, {2, 3});
    ExpectTensorNear(Linear(x, weight), {1, 2}, {8, 3});
    weight.f32_data.pop_back();
    EXPECT_THROW(Linear(x, weight), std::runtime_error);
}

TEST(OpsQuantizedLinearTest, DispatchesQ80AndQ40) {
    const Tensor x = TensorWithValues({2}, {2, 3});
    QuantizedTensor weight;
    weight.shape = {1, 2};
    weight.type = QuantType::Q80;
    weight.q8_0_data = {{0x3c00, {-1, 3}}}; // d = 1
    ExpectTensorNear(Linear(x, weight), {1}, {7});

    weight.type = QuantType::Q40;
    weight.q4_0_data = {{0x3800, {10, 6}}}; // d = 0.5，权重为 [1, -1]
    ExpectTensorNear(Linear(x, weight), {1}, {-1});
}

TEST(OpsQuantizedLinearTest, Q41AppliesOffsetAndDecodesBothNibblesAndTail) {
    QuantizedTensor weight;
    weight.type = QuantType::Q41;
    weight.shape = {1, 33};
    // 第一块 d = 0.5，m = -1，索引 0 和 16 对应 0.5 和 2。尾块首值为 5。
    weight.q4_1_data = {{0x3800, 0xbc00, {0x63}}, {0x3c00, 0x3c00, {4}}};
    Tensor x({2, 33});
    x.At2D(0, 0) = 2;
    x.At2D(0, 16) = 3;
    x.At2D(1, 32) = -2;
    ExpectTensorNear(Linear(x, weight), {2, 1}, {7, -10});
    weight.q4_1_data.pop_back();
    EXPECT_THROW(Linear(x, weight), std::runtime_error);
}

TEST(OpsQuantizedLinearTest, RejectsUnknownType) {
    QuantizedTensor weight;
    weight.type = static_cast<QuantType>(99);
    EXPECT_THROW(Linear(Tensor({1}), weight), std::runtime_error);
}

// Linear：权重按 [out_features, in_features] 存放，不要求方阵。
TEST(OpsLinearTest, VectorInputProducesVectorProjection) {
    const Tensor x = TensorWithValues({3}, {1, 2, 3});
    const Tensor weight = TensorWithValues({2, 3}, {4, 5, 6, 7, 8, 9});

    ExpectTensorNear(Linear(x, weight), {2}, {32, 50});
}

TEST(OpsLinearTest, RowInputKeepsTwoDimensionalOutput) {
    const Tensor x = TensorWithValues({1, 3}, {1, 2, 3});
    const Tensor weight = TensorWithValues({2, 3}, {4, 5, 6, 7, 8, 9});

    ExpectTensorNear(Linear(x, weight), {1, 2}, {32, 50});
}

TEST(OpsLinearTest, ProjectsBothInputRanksAcrossUnevenChunks) {
    const size_t outputs = 16 * ThreadPool::Instance()->GetThreadCount() + 1;
    const Tensor x = TensorWithValues({3}, {0.5f, -2.0f, 1.25f});
    Tensor weight({outputs, 3});
    for (size_t j = 0; j < outputs; ++j) {
        weight.At2D(j, 0) = static_cast<float>(j);
        weight.At2D(j, 1) = static_cast<float>(j % 7);
        weight.At2D(j, 2) = -1.0f;
    }
    const Tensor vector = Linear(x, weight);
    const Tensor row = Linear(x.Reshape({1, 3}, "test"), weight);
    ASSERT_EQ(vector.GetShape(), (std::vector<size_t>{outputs}));
    ASSERT_EQ(row.GetShape(), (std::vector<size_t>{1, outputs}));
    for (size_t j = 0; j < outputs; ++j) {
        const float expected = 0.5f * j - 2.0f * (j % 7) - 1.25f;
        EXPECT_FLOAT_EQ(vector.At1D(j), expected) << j;
        EXPECT_FLOAT_EQ(row.At2D(0, j), expected) << j;
    }
}

TEST(OpsLinearTest, MatchesSerialDotAcrossSimdWidthsAndTails) {
    for (size_t n = 1; n <= 19; ++n) {
        SCOPED_TRACE(n);
        Tensor x({n});
        Tensor weight({3, n});
        for (size_t k = 0; k < n; ++k) {
            x.data[k] = (static_cast<int>(k % 7) - 3) * 0.25f;
        }
        for (size_t i = 0; i < weight.size(); ++i) {
            weight.data[i] = (static_cast<int>(i % 11) - 5) * 0.125f;
        }
        const Tensor y = Linear(x, weight);
        const Tensor simd = LinearSimd(x, weight);
        const Tensor row = LinearSimd(x.Reshape({1, n}, "test"), weight);
        ASSERT_EQ(simd.GetShape(), std::vector<size_t>{3});
        ASSERT_EQ(row.GetShape(), (std::vector<size_t>{1, 3}));
        for (size_t j = 0; j < 3; ++j) {
            float expected = 0.0f;
            for (size_t k = 0; k < n; ++k) {
                expected += x.data[k] * weight.data[j * n + k];
            }
            EXPECT_FLOAT_EQ(y.data[j], expected);
            EXPECT_FLOAT_EQ(simd.data[j], expected);
            EXPECT_FLOAT_EQ(row.data[j], expected);
        }
    }
}

TEST(OpsLinearTest, SupportsSingleInputFeature) {
    const Tensor x = TensorWithValues({1}, {-2});
    const Tensor weight = TensorWithValues({2, 1}, {3, -4});

    ExpectTensorNear(Linear(x, weight), {2}, {-6, 8});
}

TEST(OpsLinearTest, SupportsSignedValuesAndIndependentStorageForBothInputRanks) {
    const Tensor weight = TensorWithValues({2, 3}, {2, 3, -4, -1, 2, 6});
    for (const auto& shape : {std::vector<size_t>{3}, std::vector<size_t>{1, 3}}) {
        SCOPED_TRACE(shape.size());
        const Tensor x = TensorWithValues(shape, {1, -2, 0.5f});
        const std::vector<size_t> output_shape =
            shape.size() == 1 ? std::vector<size_t>{2} : std::vector<size_t>{1, 2};

        Tensor result = Linear(x, weight);
        ExpectTensorNear(result, output_shape, {-6, -2});
        EXPECT_NE(result.data.data(), x.data.data());
        EXPECT_NE(result.data.data(), weight.data.data());
        result.data[0] = 100.0f;

        ExpectTensorNear(x, shape, {1, -2, 0.5f});
        ExpectTensorNear(weight, {2, 3}, {2, 3, -4, -1, 2, 6});
    }
}

TEST(OpsLinearTest, RejectsEmptyAndScalarOperandsBeforeReadingShapes) {
    const Tensor empty;
    const Tensor scalar = TensorWithValues({}, {1});
    const Tensor x({3});
    const Tensor weight({2, 3});

    for (const Tensor* invalid : {&empty, &scalar}) {
        EXPECT_THROW(Linear(*invalid, weight), std::runtime_error);
        EXPECT_THROW(Linear(x, *invalid), std::runtime_error);
    }
}

TEST(OpsLinearTest, RejectsNonMatrixWeight) {
    const Tensor x({3});
    const Tensor weight({3});

    EXPECT_THROW(Linear(x, weight), std::runtime_error);
}

TEST(OpsLinearTest, RejectsUnsupportedInputRank) {
    const Tensor x({1, 1, 3});
    const Tensor weight({2, 3});

    EXPECT_THROW(Linear(x, weight), std::runtime_error);
}

TEST(OpsLinearTest, RejectsMoreThanOneInputRow) {
    const Tensor x({2, 3});
    const Tensor weight({2, 3});

    EXPECT_THROW(Linear(x, weight), std::runtime_error);
}

TEST(OpsLinearTest, RejectsMismatchedInputFeatures) {
    const Tensor x({3});
    const Tensor row({1, 3});
    const Tensor weight({2, 4});

    EXPECT_THROW(Linear(x, weight), std::runtime_error);
    EXPECT_THROW(Linear(row, weight), std::runtime_error);
}

// RMSNorm：用能精确手算的 eps 区分 sqrt(mean(x^2) + eps) 与其他写法。
TEST(OpsRmsNormTest, AppliesWeightAndEpsilonInsideSquareRoot) {
    const Tensor x = TensorWithValues({2}, {-3, 4});
    const Tensor weight = TensorWithValues({2}, {2, 0.5f});

    // mean(x^2) = 12.5；加 eps=3.5 后平方根为 4；输出为 [-1.5, 0.5]。
    ExpectTensorNear(RmsNorm(x, weight, 3.5f), {2}, {-1.5f, 0.5f});
}

TEST(OpsRmsNormTest, DoesNotSubtractMeanFromInput) {
    const Tensor x({2}, 2.0f);
    const Tensor weight({2}, 1.0f);

    ExpectTensorNear(RmsNorm(x, weight, 1e-5f), {2},
                     {0.99999875f, 0.99999875f}, 1e-6f);
}

TEST(OpsRmsNormTest, ZeroInputProducesFiniteZeros) {
    const Tensor x({3}, 0.0f);
    const Tensor weight = TensorWithValues({3}, {1, 2, -3});

    ExpectTensorNear(RmsNorm(x, weight, 1e-5f), {3}, {0, 0, 0});
}

TEST(OpsRmsNormTest, RejectsNonVectorInput) {
    const Tensor x({1, 3});
    const Tensor weight({3});

    EXPECT_THROW(RmsNorm(x, weight, 1e-5f), std::runtime_error);
}

TEST(OpsRmsNormTest, RejectsNonVectorWeight) {
    const Tensor x({3});
    const Tensor weight({1, 3});

    EXPECT_THROW(RmsNorm(x, weight, 1e-5f), std::runtime_error);
}

TEST(OpsRmsNormTest, RejectsMismatchedWeightLength) {
    const Tensor x({3});
    const Tensor weight({2});

    EXPECT_THROW(RmsNorm(x, weight, 1e-5f), std::runtime_error);
}

// Softmax：小数据概率常量与大幅平移后的同一分布。
TEST(OpsSoftmaxTest, ProducesKnownProbabilityDistribution) {
    const Tensor x = TensorWithValues({3}, {1, 2, 3});
    const Tensor result = Softmax(x);

    ExpectTensorNear(result, {3}, {0.09003057f, 0.24472847f, 0.66524096f}, 1e-6f);
    float sum = 0.0f;
    for (size_t i = 0; i < result.size(); ++i) {
        EXPECT_GE(result.data[i], 0.0f);
        EXPECT_LE(result.data[i], 1.0f);
        sum += result.data[i];
    }
    EXPECT_NEAR(sum, 1.0f, 1e-6f);
}

TEST(OpsSoftmaxTest, LargePositiveValuesStayFinite) {
    const Tensor x = TensorWithValues({3}, {1000, 1001, 1002});

    ExpectTensorNear(Softmax(x), {3}, {0.09003057f, 0.24472847f, 0.66524096f}, 1e-6f);
}

TEST(OpsSoftmaxTest, LargeNegativeValuesStayFinite) {
    const Tensor x = TensorWithValues({3}, {-1000, -999, -998});

    ExpectTensorNear(Softmax(x), {3}, {0.09003057f, 0.24472847f, 0.66524096f}, 1e-6f);
}

TEST(OpsSoftmaxTest, EqualScoresProduceUniformProbabilities) {
    const Tensor x({3}, 7.0f);

    ExpectTensorNear(Softmax(x), {3}, {0.33333333f, 0.33333333f, 0.33333333f}, 1e-6f);
}

TEST(OpsSoftmaxTest, SingleScoreHasProbabilityOne) {
    const Tensor x = TensorWithValues({1}, {-1000});

    ExpectTensorNear(Softmax(x), {1}, {1});
}

TEST(OpsSoftmaxTest, RejectsNonVectorInput) {
    const Tensor x({2, 3});

    EXPECT_THROW(Softmax(x), std::runtime_error);
}

TEST(OpsSoftmaxTest, RejectsEmptyInput) {
    const Tensor x;

    EXPECT_THROW(Softmax(x), std::runtime_error);
}

TEST(OpsSwiGluTest, ActivatesGateBeforeMultiplyingUpBranch) {
    const Tensor gate = TensorWithValues({2, 2}, {-1, 0, 1, 2});
    const Tensor up = TensorWithValues({2, 2}, {2, 3, -2, 0.5f});

    ExpectTensorNear(SwiGlu(gate, up), {2, 2},
                     {-0.53788284f, 0, -1.46211716f, 0.88079708f});
}

TEST(OpsSwiGluTest, RejectsMismatchedBranchLengths) {
    const Tensor gate({3});
    const Tensor up({4});

    EXPECT_THROW(SwiGlu(gate, up), std::runtime_error);
}

TEST(OpsSwiGluTest, RejectsDifferentShapesWithSameElementCount) {
    const Tensor gate({2, 2});
    const Tensor up({4});

    EXPECT_THROW(SwiGlu(gate, up), std::runtime_error);
}

// RoPE 的 head_dim=4、pos=1、theta=10000 时，两对旋转角分别为 1 和 0.01。
// 使用固定数值检查结对、方向和频率，并允许 Q 与 K 的 head 数不同。
TEST(OpsRopeTest, NormalModeRotatesAdjacentPairsInPlace) {
    Tensor q = TensorWithValues({1, 4}, {1, 0, 0, 1});
    Tensor k = TensorWithValues({2, 4}, {0, 1, 1, 0, 1, 1, -1, -1});

    Rope(q, k, 1, 10000.0f, RopeType::Normal);

    ExpectTensorNear(q, {1, 4}, {0.54030231f, 0.84147098f, -0.00999983f, 0.99995000f});
    ExpectTensorNear(k, {2, 4},
                     {-0.84147098f, 0.54030231f, 0.99995000f, 0.00999983f,
                      -0.30116868f, 1.38177329f, -0.98995017f, -1.00994983f});
}

TEST(OpsRopeTest, NeoXModeRotatesSplitHalfPairsInPlace) {
    Tensor q = TensorWithValues({1, 4}, {1, 0, 0, 1});
    Tensor k = TensorWithValues({2, 4}, {0, 1, 1, 0, 1, 1, -1, -1});

    Rope(q, k, 1, 10000.0f, RopeType::NeoX);

    ExpectTensorNear(q, {1, 4}, {0.54030231f, -0.00999983f, 0.84147098f, 0.99995000f});
    ExpectTensorNear(k, {2, 4},
                     {-0.84147098f, 0.99995000f, 0.54030231f, 0.00999983f,
                      1.38177329f, 1.00994983f, 0.30116868f, -0.98995017f});
}

TEST(OpsRopeTest, ZeroPositionPreservesAllHeadValues) {
    for (const RopeType type : {RopeType::Normal, RopeType::NeoX}) {
        SCOPED_TRACE(static_cast<int>(type));
        Tensor q = TensorWithValues({1, 4}, {1, 2, 3, 4});
        Tensor k = TensorWithValues({2, 4}, {-1, -2, -3, -4, 5, 6, 7, 8});

        Rope(q, k, 0, 10000.0f, type);

        ExpectTensorNear(q, {1, 4}, {1, 2, 3, 4});
        ExpectTensorNear(k, {2, 4}, {-1, -2, -3, -4, 5, 6, 7, 8});
    }
}

TEST(OpsRopeTest, RejectsNonMatrixQ) {
    Tensor q({4});
    Tensor k({2, 4});

    EXPECT_THROW(Rope(q, k, 0, 10000.0f, RopeType::Normal), std::runtime_error);
}

TEST(OpsRopeTest, RejectsNonMatrixK) {
    Tensor q({2, 4});
    Tensor k({4});

    EXPECT_THROW(Rope(q, k, 0, 10000.0f, RopeType::Normal), std::runtime_error);
}

TEST(OpsRopeTest, RejectsMismatchedHeadDimension) {
    Tensor q({2, 4});
    Tensor k({1, 6});

    EXPECT_THROW(Rope(q, k, 0, 10000.0f, RopeType::Normal), std::runtime_error);
}

TEST(OpsRopeTest, RejectsOddHeadDimension) {
    Tensor q({2, 3});
    Tensor k({1, 3});

    EXPECT_THROW(Rope(q, k, 0, 10000.0f, RopeType::Normal), std::runtime_error);
}

TEST(OpsRopeTest, RejectsNegativePosition) {
    Tensor q({2, 4});
    Tensor k({1, 4});

    EXPECT_THROW(Rope(q, k, -1, 10000.0f, RopeType::Normal), std::out_of_range);
}

TEST(OpsRopeTest, RejectsNonpositiveOrNonfiniteTheta) {
    for (const float theta : {0.0f, -1.0f,
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()}) {
        SCOPED_TRACE(theta);
        Tensor q({2, 4});
        Tensor k({1, 4});

        EXPECT_THROW(Rope(q, k, 0, theta, RopeType::Normal), std::runtime_error);
    }
}

} // namespace

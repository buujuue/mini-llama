// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT
// 适配课程 tests/gtest/test_debug.cc，基准使用本项目的微型 F32 模型夹具。

#include <gtest/gtest.h>

#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli_fixture.h"
#include "debug.h"
#include "loader.h"

namespace {

using mini_llama::test::RedirectStream;
using mini_llama::test::TinyF32ModelTest;

TEST(BenchmarkResultTest, DefaultsToZero) {
    const BenchmarkResult result;
    EXPECT_EQ(result.n_prompt_tokens, 0u);
    EXPECT_EQ(result.n_generated_tokens, 0u);
    EXPECT_EQ(result.n_decode_tokens, 0u);
    EXPECT_DOUBLE_EQ(result.tokens_per_sec(), 0.0);
    EXPECT_DOUBLE_EQ(result.decode_tokens_per_sec(), 0.0);
}

TEST(BenchmarkResultTest, ComputesTotalAndDecodeRates) {
    const BenchmarkResult result{10, 100, 99, 50.0, 450.0};
    EXPECT_DOUBLE_EQ(result.tokens_per_sec(), 200.0);
    EXPECT_DOUBLE_EQ(result.decode_tokens_per_sec(), 220.0);

    const BenchmarkResult first_token_only{10, 1, 0, 50.0, 0.0};
    EXPECT_DOUBLE_EQ(first_token_only.tokens_per_sec(), 20.0);
    EXPECT_DOUBLE_EQ(first_token_only.decode_tokens_per_sec(), 0.0);
}

class DebugDumpTest : public testing::Test {
protected:
    std::ostringstream output_;
    RedirectStream redirect_{std::cout, output_.rdbuf()};
};

TEST_F(DebugDumpTest, ShowsTensorShapeAndType) {
    DumpTensorShape(Tensor({2, 3, 4}, 1.0f), "TestTensor");
    EXPECT_EQ(output_.str(), "  tensor: TestTensor shape=[2, 3, 4] dtype=f32 size=24\n");
}

TEST_F(DebugDumpTest, SortsTopKWithoutChangingStreamFormat) {
    Tensor logits({4});
    logits.data = {-1.0f, 3.0f, 3.0f, 2.5f};
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();

    DumpLogitsTopK(logits, 2);

    EXPECT_EQ(std::cout.flags(flags), flags);
    EXPECT_EQ(std::cout.precision(precision), precision);
    EXPECT_EQ(output_.str(), "  logits top-2:\n"
                             "    [  0] id=   1 value=3.000000\n"
                             "    [  1] id=   2 value=3.000000\n");
}

TEST_F(DebugDumpTest, BoundsTopKAndSortsNaNLast) {
    Tensor logits({3});
    logits.data = {std::numeric_limits<float>::quiet_NaN(), 2.0f, 4.0f};

    for (int k : {10, 0}) {
        output_.str("");
        DumpLogitsTopK(logits, k);
        EXPECT_PRED_FORMAT2(testing::IsSubstring, "logits top-3:\n", output_.str());
        EXPECT_PRED_FORMAT2(testing::IsSubstring, "[  0] id=   2 value=4.000000\n", output_.str());
        EXPECT_PRED_FORMAT2(testing::IsSubstring, "[  2] id=   0 value=", output_.str());
    }
}

TEST_F(DebugDumpTest, RejectsInvalidLogitsShape) {
    DumpLogitsTopK(Tensor({2, 3}), 3);
    EXPECT_EQ(output_.str(), "  logits: invalid shape for top-k dump\n");
}

TEST_F(DebugDumpTest, ShowsKvCacheShapeAndPosition) {
    const KvCache cache(2, 16, 4, 8);
    DumpKvCacheInfo(cache, 3);
    EXPECT_EQ(output_.str(), "  KV cache: layers=2 seq_len=16 n_kv_heads=4 head_dim=8\n"
                             "    current_pos: 3\n"
                             "    keys shape: [2, 16, 4, 8]\n"
                             "    values shape: [2, 16, 4, 8]\n");
}

TEST_F(DebugDumpTest, HandlesUninitializedKvCache) {
    DumpKvCacheInfo(KvCache{});
    EXPECT_EQ(output_.str(), "  KV cache: uninitialized\n");
}

class RunBenchmarkTest : public TinyF32ModelTest {
protected:
    void SetUp() override {
        ASSERT_NO_FATAL_FAILURE(TinyF32ModelTest::SetUp());
        model = LoadModel(config_.string(), model_.string());
        ASSERT_TRUE(model.loaded) << model.load_error;
    }

    Model model;
};

TEST_F(RunBenchmarkTest, PrefillsAndDecodesWithVerboseDumps) {
    std::ostringstream output;
    const RedirectStream redirect(std::cout, output.rdbuf());
    const BenchmarkResult result = RunBenchmark(model, {1, 3}, 4, 42, true);

    EXPECT_EQ(result.n_prompt_tokens, 2u);
    EXPECT_EQ(result.n_generated_tokens, 4u);
    EXPECT_EQ(result.n_decode_tokens, 3u);
    EXPECT_GE(result.prefill_ms, 0.0);
    EXPECT_GE(result.decode_ms, 0.0);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "tensor: logits shape=[6]", output.str());
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Decode step 0: token=4\n", output.str());
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Decode step 1: token=5\n", output.str());
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Decode step 2: token=3\n", output.str());
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Decode step 3: token=4\n", output.str());
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "current_pos: 4\n", output.str());
}

TEST_F(RunBenchmarkTest, ZeroPredictOnlyPrefills) {
    std::ostringstream output;
    const RedirectStream redirect(std::cout, output.rdbuf());
    const BenchmarkResult result = RunBenchmark(model, {1, 3}, 0, 42, false);

    EXPECT_EQ(result.n_prompt_tokens, 2u);
    EXPECT_EQ(result.n_generated_tokens, 0u);
    EXPECT_EQ(result.n_decode_tokens, 0u);
    EXPECT_GE(result.prefill_ms, 0.0);
    EXPECT_DOUBLE_EQ(result.decode_ms, 0.0);
    EXPECT_TRUE(output.str().empty());
}

TEST_F(RunBenchmarkTest, CapsGenerationAtContextCapacity) {
    const auto limited = RunBenchmark(model, std::vector<int>(6, 3), 20, 42, false);
    EXPECT_EQ(limited.n_generated_tokens, 2u);
    EXPECT_EQ(limited.n_decode_tokens, 1u);

    const auto full = RunBenchmark(model, std::vector<int>(8, 3), 20, 42, false);
    EXPECT_EQ(full.n_generated_tokens, 0u);
    EXPECT_EQ(full.n_decode_tokens, 0u);
    EXPECT_DOUBLE_EQ(full.decode_ms, 0.0);
}

TEST_F(RunBenchmarkTest, RejectsEmptyOrOversizedPrompt) {
    EXPECT_THROW(RunBenchmark(model, {}, 4, 42, false), std::runtime_error);
    EXPECT_THROW(RunBenchmark(model, std::vector<int>(9, 3), 4, 42, false), std::out_of_range);
}

}  // namespace

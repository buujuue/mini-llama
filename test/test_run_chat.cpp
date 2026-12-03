// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT
// 启动和退出测试适配自课程 scripts/test_mvp.py 的 test_run_accepts_tokenizer_arg。

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

#include "cli_fixture.h"
#include "../src/main.cpp"

namespace {

namespace fs = std::filesystem;
using mini_llama::test::CliResult;
using mini_llama::test::InvokeCli;
using mini_llama::test::TinyF32ModelTest;

class RunChatTest : public TinyF32ModelTest {
protected:
    RunChatTest() : TinyF32ModelTest(64) {}

    void SetUp() override {
        ASSERT_NO_FATAL_FAILURE(TinyF32ModelTest::SetUp());
        vocab_ = directory_ / "vocab.json";
        WriteVocab(2, 5);
    }

    void WriteVocab(int eos_id, int c_id) const {
        std::ofstream vocab(vocab_);
        // 纯文本提示词的末尾是 Assistant:，贪心采样从 ID 3 开始生成 4、5。
        vocab << R"([{"id":0,"content":"<unk>"},{"id":1,"content":"<bos>"},{"id":)"
              << eos_id << R"(,"content":"<eos>"},{"id":3,"content":"Assistant:"},)"
              << R"({"id":4,"content":"b"},{"id":)" << c_id << R"(,"content":"c"}])";
        vocab.close();
        ASSERT_TRUE(vocab) << vocab_;
    }

    CliResult Chat(const std::string& input, std::initializer_list<std::string> options = {}) const {
        std::vector<std::string> args{directory_.string()};
        args.insert(args.end(), options.begin(), options.end());
        return InvokeCli(RunChat, "run", args, input);
    }

    fs::path vocab_;
};

TEST_F(RunChatTest, AcceptsExplicitTokenizerAndExits) {
    const auto explicit_vocab = directory_ / "explicit.json";
    fs::rename(vocab_, explicit_vocab);

    const auto result = Chat("/exit\n", {"--tokenizer", explicit_vocab.string()});
    ASSERT_EQ(result.code, 0) << result.output << result.error;
    EXPECT_TRUE(result.error.empty()) << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mini-llama.cpp chat\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "backend: cpu\ncompute: cpu\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mini-llama > Goodbye.\n", result.output);
}

TEST(RunChatArgsTest, PrintsHelpWithoutLoadingModel) {
    const auto result = InvokeCli(RunChat, "run", {"--help"});
    EXPECT_EQ(result.code, 0);
    EXPECT_TRUE(result.error.empty()) << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Usage: mini-llama run <model-path|dir>", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "--tokenizer <path>", result.output);
}

TEST(RunChatArgsTest, RequiresModelDirectory) {
    const auto result = InvokeCli(RunChat, "run", {});
    EXPECT_EQ(result.code, 1);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Missing model directory.", result.error);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Usage: mini-llama run", result.output);
}

TEST(RunChatArgsTest, RejectsInvalidOptions) {
    const struct {
        const char* option;
        const char* value;
    } cases[] = {
        {"--temperature", "-0.5"}, {"--top-k", "-1"}, {"--seed", "-1"},
        {"--n-predict", "0"}, {"--backend", "metal"}, {"--device", "-1"},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.option);
        const auto result = InvokeCli(RunChat, "run", {"unused-model", test.option, test.value});
        EXPECT_EQ(result.code, 1);
        EXPECT_PRED_FORMAT2(testing::IsSubstring, std::string("Invalid ") + test.option + " value",
                            result.error);
    }
}

TEST_F(RunChatTest, HandlesCommandsAndEof) {
    const auto result = Chat("/help\n/params\n/stats\n/unknown\n\n",
                             {"--temperature", "0.5", "--top-k", "1", "--seed", "42"});
    ASSERT_EQ(result.code, 0) << result.output << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mini-llama > Commands:\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "temperature: 0.5\n  top_k:       1\n  seed:        42\n",
                        result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "Session stats:\n  messages:           1\n  context tokens:     0\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Unknown command: /unknown\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mini-llama > mini-llama > Goodbye.\n", result.output);
    EXPECT_EQ(result.output.find("trace summary:"), std::string::npos);
}

TEST_F(RunChatTest, ReusesPrefixAcrossTurnsAndClearsSession) {
    const auto result = Chat("a\nb\n/stats\n/clear\n/stats\nc\n/exit\n",
                             {"--n-predict", "2", "--seed", "42"});
    ASSERT_EQ(result.code, 0) << result.output << result.error;
    const auto cleared = result.output.find("Chat history cleared.\n");
    ASSERT_NE(cleared, std::string::npos) << result.output;
    const auto before_clear = result.output.substr(0, cleared);
    const auto after_clear = result.output.substr(cleared);

    // 第二轮的提示词在第一轮的 47 个 token 后追加助手回复和新问题。
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "assistant  > bc\n\n", before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "radix_hit=0, prefix_reuse=0", before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "radix_hit=47, prefix_reuse=47", before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mode=run\nstatus=ok\nbackend=cpu\n", before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "stage=prompt_build\n", before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "stage=sample\ntokens=2\n", before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "prompt_tokens=60\nprefill_tokens=13\ndecode_tokens=2\ngenerated_tokens=2\n",
                        before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "messages:           5\n  context tokens:     62\n"
                        "  total prompt tokens: 60\n  total generated:     4\n", before_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "messages:           1\n  context tokens:     0\n"
                        "  total prompt tokens: 0\n  total generated:     0\n", after_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "radix_hit=0, prefix_reuse=0", after_clear);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "prompt_tokens=47\nprefill_tokens=47\ndecode_tokens=2\ngenerated_tokens=2\n",
                        after_clear);
}

TEST_F(RunChatTest, RejectsFullContextAndAcceptsNextTurn) {
    // BOS、默认系统提示词、角色标记及换行共 46 个 token。
    const auto result = Chat(std::string(18, 'x') + "\na\n/exit\n", {"-n", "1", "--seed", "42"});
    ASSERT_EQ(result.code, 0) << result.output << result.error;
    const auto rejected = result.output.find("Error: prompt uses 64 tokens, context window is 64.");
    ASSERT_NE(rejected, std::string::npos) << result.output;
    const auto before_error = result.output.substr(0, rejected);
    const auto after_error = result.output.substr(rejected);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mode=run\nstatus=error\n", before_error);
    EXPECT_EQ(before_error.find("assistant  > "), std::string::npos);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "assistant  > b\n\n", after_error);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "prompt_tokens=47\nprefill_tokens=47\ndecode_tokens=1\ngenerated_tokens=1\n",
                        after_error);
}

TEST_F(RunChatTest, LimitsResponseToRemainingContext) {
    const auto result = Chat(std::string(17, 'x') + "\n/exit\n", {"-n", "4", "--seed", "42"});
    ASSERT_EQ(result.code, 0) << result.output << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "assistant  > b\n\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "prompt_tokens=63\nprefill_tokens=63\ndecode_tokens=1\ngenerated_tokens=1\n",
                        result.output);
}

TEST_F(RunChatTest, StopsAtEosWithoutPrintingIt) {
    ASSERT_NO_FATAL_FAILURE(WriteVocab(5, 2));
    const auto result = Chat("a\n/exit\n", {"-n", "4", "--seed", "42"});
    ASSERT_EQ(result.code, 0) << result.output << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "assistant  > b\n\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "prompt_tokens=47\nprefill_tokens=47\ndecode_tokens=2\ngenerated_tokens=2\n",
                        result.output);
}

}  // namespace

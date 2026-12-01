// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT
// 适配课程 scripts/test_mvp.py、test_golden.py、test_backend_cli.py、
// test_threaded_cli.py 和 test_quant_cli.py 中的 generate 场景。

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "../src/main.cpp"

namespace {

namespace fs = std::filesystem;

class CaptureStream {
public:
    explicit CaptureStream(std::ostream& stream)
        : stream_(stream), original_(stream.rdbuf(buffer_.rdbuf())) {}

    ~CaptureStream() { stream_.rdbuf(original_); }

    std::string str() const { return buffer_.str(); }

private:
    std::ostream& stream_;
    std::ostringstream buffer_;
    std::streambuf* original_;
};

struct GenerateResult {
    int code;
    std::string output;
    std::string error;
};

GenerateResult InvokeGenerate(const std::vector<std::string>& options) {
    std::vector<std::string> args{"mini-llama", "generate"};
    args.insert(args.end(), options.begin(), options.end());
    std::vector<char*> argv;
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
    CaptureStream output(std::cout);
    CaptureStream error(std::cerr);
    const int code = RunGenerate(static_cast<int>(args.size()), argv.data());
    return {code, output.str(), error.str()};
}

std::string ReadFile(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to read " + path.string());
    }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

class RunGenerateTest : public testing::Test {
protected:
    void SetUp() override {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto* test = testing::UnitTest::GetInstance()->current_test_info();
        const auto directory = fs::current_path() /
            ("generate_" + std::string(test->name()) + "_" + std::to_string(stamp));
        ASSERT_TRUE(fs::create_directory(directory));
        directory_ = directory;
        model_ = directory_ / "model.bin";
        config_ = directory_ / "model.json";
        ASSERT_NO_FATAL_FAILURE(WriteModel());
        WriteVocab(directory_ / "vocab.json", 3, 4, 5);
    }

    void TearDown() override {
        if (!directory_.empty()) {
            std::error_code error;
            fs::remove_all(directory_, error);
            EXPECT_FALSE(error) << error.message();
        }
    }

    GenerateResult Generate(std::initializer_list<std::string> options) const {
        std::vector<std::string> args{"--model", model_.string(), "--config", config_.string()};
        args.insert(args.end(), options.begin(), options.end());
        return InvokeGenerate(args);
    }

    void WriteVocab(const fs::path& path, int a, int b, int c) const {
        std::ofstream vocab(path);
        vocab << R"([{"id":0,"content":"<unk>"},{"id":1,"content":"<bos>"},)"
              << R"({"id":2,"content":"<eos>"},{"id":)" << a << R"(,"content":"a"},)"
              << R"({"id":)" << b << R"(,"content":"b"},{"id":)" << c
              << R"(,"content":"c"}])";
        vocab.close();
        ASSERT_TRUE(vocab) << path;
    }

    static void ExpectLogits(const fs::path& path, const std::array<float, 6>& expected) {
        std::ifstream input(path, std::ios::binary);
        std::array<float, 6> actual{};
        ASSERT_TRUE(input.read(reinterpret_cast<char*>(actual.data()), sizeof(float) * actual.size()))
            << path;
        EXPECT_EQ(input.peek(), std::char_traits<char>::eof()) << path;
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-6f) << path << " token " << i;
        }
    }

    fs::path directory_;
    fs::path model_;
    fs::path config_;

private:
    void WriteModel() const {
        std::ofstream config(config_);
        std::ofstream weights(model_, std::ios::binary);
        config << R"({"config":{"vocab_size":6,"dim":2,"hidden_dim":2,"n_layers":1,)"
               << R"("n_heads":1,"n_kv_heads":1,"max_seq_len":8,)"
               << R"("rope_theta":10000.0,"rms_norm_eps":0.00001},"tensors":[)";

        size_t offset = 0;
        const auto tensor = [&](const char* name, const char* shape,
                                std::initializer_list<float> values) {
            if (offset != 0) {
                config << ',';
            }
            const size_t bytes = values.size() * sizeof(float);
            config << "{\"name\":\"" << name << "\",\"shape\":" << shape
                   << ",\"dtype\":\"float32\",\"offset\":" << offset
                   << ",\"byte_size\":" << bytes << '}';
            weights.write(reinterpret_cast<const char*>(values.begin()), bytes);
            offset += bytes;
        };

        // 注意力和 FFN 的增量为零，末层归一化后可独立算出 a → b → c → a。
        tensor("token_embedding", "[6,2]", {0, 0, 0, 1, 0, 0, 1, 0, 0, 1, -1, 0});
        tensor("layers.0.attention_norm", "[2]", {1, 1});
        tensor("layers.0.wq", "[2,2]", {0, 0, 0, 0});
        tensor("layers.0.wk", "[2,2]", {0, 0, 0, 0});
        tensor("layers.0.wv", "[2,2]", {0, 0, 0, 0});
        tensor("layers.0.wo", "[2,2]", {0, 0, 0, 0});
        tensor("layers.0.ffn_norm", "[2]", {1, 1});
        tensor("layers.0.w_gate", "[2,2]", {0, 0, 0, 0});
        tensor("layers.0.w_up", "[2,2]", {0, 0, 0, 0});
        tensor("layers.0.w_down", "[2,2]", {0, 0, 0, 0});
        tensor("final_norm", "[2]", {1, 1});
        tensor("lm_head", "[6,2]", {0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 1});
        config << "]}";
        config.close();
        weights.close();
        ASSERT_TRUE(config) << config_;
        ASSERT_TRUE(weights) << model_;
    }
};

TEST_F(RunGenerateTest, GreedyGenerationOnCpuReportsTrace) {
    const auto result = Generate({"-p", "a", "-n", "4", "--backend", "cpu"});
    ASSERT_EQ(result.code, 0) << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "backend: cpu\ncompute: cpu\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "tokens: [1, 3]\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "generated tokens: [4, 5, 3, 4]\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "generated text: \"bcab\"\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "trace event: trace_id=req_", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "stage=tokenize\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "stage=prefill\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "stage=decode\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "trace summary: trace_id=req_", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mode=generate\nstatus=ok\nbackend=cpu\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "prompt_tokens=2\nprefill_tokens=2\ndecode_tokens=3\ngenerated_tokens=4\n",
                        result.output);
}

TEST_F(RunGenerateTest, ZeroPredictRunsPrefillWithoutDecoding) {
    const auto result = Generate({"--prompt", "a", "--n-predict", "0"});
    ASSERT_EQ(result.code, 0) << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "decode loop skipped.\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "generated tokens: []\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "prefill_tokens=2\ndecode_tokens=0\ngenerated_tokens=0\n", result.output);
    EXPECT_EQ(result.output.find("stage=decode\n"), std::string::npos);
}

TEST_F(RunGenerateTest, ContextWindowRejectsPredictionWithTrace) {
    const std::string prompt(7, 'a');  // With BOS, the prompt fills all eight positions.
    const auto result = Generate({"-p", prompt, "-n", "1"});
    ASSERT_EQ(result.code, 1) << result.output << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Requested tokens exceed context window.", result.error);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "trace summary: trace_id=req_", result.error);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "mode=generate\nstatus=error\n", result.error);
}

TEST_F(RunGenerateTest, RejectsTruncatedWeights) {
    fs::resize_file(model_, fs::file_size(model_) - sizeof(float));
    const auto result = Generate({"-p", "a", "-n", "1"});
    ASSERT_EQ(result.code, 1) << result.output << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring,
                        "Failed to load model: 读取权重失败，张量: lm_head", result.error);
}

TEST_F(RunGenerateTest, RejectsConfigWithoutHeadCount) {
    std::string config = ReadFile(config_);
    const std::string field = "\"n_heads\":1,";
    const auto pos = config.find(field);
    ASSERT_NE(pos, std::string::npos);
    config.erase(pos, field.size());
    std::ofstream file(config_);
    file << config;
    file.close();
    ASSERT_TRUE(file);

    const auto result = Generate({"-p", "a", "-n", "1"});
    ASSERT_EQ(result.code, 1) << result.output << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Failed to load model:", result.error);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "n_heads", result.error);
}

TEST_F(RunGenerateTest, ExplicitTokenizerOverridesModelDirectoryVocabulary) {
    const auto vocab = directory_ / "override.json";
    WriteVocab(vocab, 4, 5, 3);
    const auto result = Generate({"--tokenizer", vocab.string(), "-p", "a", "-n", "1"});
    ASSERT_EQ(result.code, 0) << result.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "tokens: [1, 4]\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "generated tokens: [5]\n", result.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "generated text: \"b\"\n", result.output);
}

TEST_F(RunGenerateTest, DumpsExpectedLogitsForEachPrefillAndDecodeStep) {
    const auto dump = directory_ / "golden";
    const auto result = Generate({"-p", "a", "-n", "3", "--dump-logits", dump.string()});
    ASSERT_EQ(result.code, 0) << result.error;
    const float scale = 1.0f / std::sqrt(0.5f + 1e-5f);
    ExpectLogits(dump / "logits_step0.bin", {0, 0, 0, 0, 0, scale});  // BOS
    ExpectLogits(dump / "logits_step1.bin", {0, 0, 0, -scale, scale, 0});  // a
    ExpectLogits(dump / "logits_step2.bin", {0, 0, 0, 0, 0, scale});  // b
    ExpectLogits(dump / "logits_step3.bin", {0, 0, 0, scale, -scale, 0});  // c
    EXPECT_FALSE(fs::exists(dump / "logits_step4.bin"));
    std::ifstream tokens(dump / "generation_tokens.txt");
    ASSERT_TRUE(tokens);
    std::string line;
    ASSERT_TRUE(std::getline(tokens, line));
    EXPECT_EQ(line, "4 5 3");
    EXPECT_FALSE(std::getline(tokens, line));
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "generated tokens: [4, 5, 3]\n", result.output);
}

TEST_F(RunGenerateTest, ThreadOptionsProduceIdenticalDumps) {
    const auto one = directory_ / "threads1";
    const auto four = directory_ / "threads4";
    const auto first = Generate({"-p", "a", "-n", "3", "--threads", "1", "--dump-logits", one.string()});
    ASSERT_EQ(first.code, 0) << first.error;
    const auto second = Generate({"-p", "a", "-n", "3", "--threads", "4", "--dump-logits", four.string()});
    ASSERT_EQ(second.code, 0) << second.error;
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "threads: 1\n", first.output);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "threads: 4\n", second.output);
    ASSERT_TRUE(fs::exists(one / "generation_tokens.txt"));
    for (const auto& entry : fs::directory_iterator(one)) {
        const auto name = entry.path().filename();
        EXPECT_EQ(ReadFile(entry.path()), ReadFile(four / name)) << name;
    }
    EXPECT_EQ(std::distance(fs::directory_iterator(one), fs::directory_iterator{}),
              std::distance(fs::directory_iterator(four), fs::directory_iterator{}));
}

TEST(RunGenerateArgsTest, RejectsInvalidBackend) {
    const auto result = InvokeGenerate({"--backend", "metal"});
    EXPECT_EQ(result.code, 1);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Invalid --backend value", result.error);
}

TEST(RunGenerateArgsTest, RejectsNegativeDevice) {
    const auto result = InvokeGenerate({"--device", "-1"});
    EXPECT_EQ(result.code, 1);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Invalid --device value", result.error);
}

TEST(RunGenerateArgsTest, RejectsDeviceOnCpu) {
    const auto result = InvokeGenerate({"--backend", "cpu", "--device", "0"});
    EXPECT_EQ(result.code, 1);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Backend setup failed:", result.error);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "--device 只能与 --backend cuda 一起使用", result.error);
}

TEST(RunGenerateArgsTest, ReportsUnavailableCudaBackend) {
    const auto result = InvokeGenerate({"--backend", "cuda"});
    EXPECT_EQ(result.code, 1);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "Backend setup failed:", result.error);
    EXPECT_PRED_FORMAT2(testing::IsSubstring, "CUDA 后端尚未实现", result.error);
}

TEST_F(RunGenerateTest, ReportsUnimplementedRuntimeQuantization) {
    for (const char* quant : {"q8_0", "q4_0"}) {
        SCOPED_TRACE(quant);
        const auto result = Generate({"-p", "a", "-n", "1", "--quant", quant});
        EXPECT_EQ(result.code, 1);
        EXPECT_PRED_FORMAT2(testing::IsSubstring, "Quantization failed:", result.error);
        EXPECT_PRED_FORMAT2(testing::IsSubstring, "尚未实现", result.error);
    }
}

}  // namespace

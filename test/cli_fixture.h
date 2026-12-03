// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace mini_llama::test {

class RedirectStream {
public:
    RedirectStream(std::ios& stream, std::streambuf* buffer)
        : stream_(stream), state_(stream.rdstate()), original_(stream.rdbuf(buffer)) {}

    ~RedirectStream() {
        stream_.rdbuf(original_);
        stream_.clear(state_);
    }

    RedirectStream(const RedirectStream&) = delete;
    RedirectStream& operator=(const RedirectStream&) = delete;

private:
    std::ios& stream_;
    std::ios::iostate state_;
    std::streambuf* original_;
};

struct CliResult {
    int code;
    std::string output;
    std::string error;
};

inline CliResult InvokeCli(int (*entry)(int, char**), const char* command,
                           const std::vector<std::string>& options, const std::string& input = {}) {
    std::vector<std::string> args{"mini-llama", command};
    args.insert(args.end(), options.begin(), options.end());
    std::vector<char*> argv;
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    std::istringstream input_stream(input);
    std::ostringstream output;
    std::ostringstream error;
    const RedirectStream redirect_input(std::cin, input_stream.rdbuf());
    const RedirectStream redirect_output(std::cout, output.rdbuf());
    const RedirectStream redirect_error(std::cerr, error.rdbuf());
    const int code = entry(static_cast<int>(args.size()), argv.data());
    return {code, output.str(), error.str()};
}

class TinyF32ModelTest : public testing::Test {
protected:
    explicit TinyF32ModelTest(int context_length = 8) : context_length_(context_length) {}

    void SetUp() override {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto* test = testing::UnitTest::GetInstance()->current_test_info();
        const auto directory = std::filesystem::current_path() /
            (std::string(test->test_suite_name()) + "_" + test->name() + "_" + std::to_string(stamp));
        ASSERT_TRUE(std::filesystem::create_directory(directory));
        directory_ = directory;
        model_ = directory_ / "model.bin";
        config_ = directory_ / "model.json";
        WriteModel();
    }

    void TearDown() override {
        if (!directory_.empty()) {
            std::error_code error;
            std::filesystem::remove_all(directory_, error);
            EXPECT_FALSE(error) << error.message();
        }
    }

    std::filesystem::path directory_;
    std::filesystem::path model_;
    std::filesystem::path config_;

private:
    void WriteModel() const {
        std::ofstream config(config_);
        std::ofstream weights(model_, std::ios::binary);
        config << R"({"config":{"vocab_size":6,"dim":2,"hidden_dim":2,"n_layers":1,)"
               << R"("n_heads":1,"n_kv_heads":1,"max_seq_len":)" << context_length_ << ','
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
            weights.write(reinterpret_cast<const char*>(values.begin()),
                          static_cast<std::streamsize>(bytes));
            offset += bytes;
        };

        // 注意力和 FFN 的增量为零，末层归一化后可独立算出 3 → 4 → 5 → 3。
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

    int context_length_;
};

}  // namespace mini_llama::test

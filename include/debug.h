// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "kv_cache.h"
#include "model.h"
#include "tensor.h"

struct BenchmarkResult {
    std::size_t n_prompt_tokens = 0;
    std::size_t n_generated_tokens = 0;
    std::size_t n_decode_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;

    double tokens_per_sec() const {
        const double total_ms = prefill_ms + decode_ms;
        return total_ms > 0.0 ? n_generated_tokens * 1000.0 / total_ms : 0.0;
    }

    double decode_tokens_per_sec() const {
        return decode_ms > 0.0 ? n_decode_tokens * 1000.0 / decode_ms : 0.0;
    }
};

void DumpTensorShape(const Tensor& tensor, const std::string& name);
// k <= 0 或超过词表大小时，输出全部 logits。
void DumpLogitsTopK(const Tensor& logits, int k);
void DumpKvCacheInfo(const KvCache& cache, std::ptrdiff_t current_pos = -1);

// 使用独立的 CPU 上下文运行 prefill 和贪心生成，生成数量受上下文容量限制。
// 首个生成 token 来自 prefill 的 logits，decode 只计后续前向和采样。
BenchmarkResult RunBenchmark(const Model& model, const std::vector<int>& prompt_tokens,
                             int n_predict, unsigned int seed, bool verbose);

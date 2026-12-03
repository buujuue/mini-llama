// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "debug.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>

#include "batch.h"
#include "context.h"
#include "forward.h"
#include "sampler.h"

namespace {

void PrintShape(std::ostream& output, const std::vector<std::size_t>& shape) {
    output << '[';
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            output << ", ";
        }
        output << shape[i];
    }
    output << ']';
}

}  // namespace

void DumpTensorShape(const Tensor& tensor, const std::string& name) {
    std::cout << "  tensor: " << name << " shape=";
    PrintShape(std::cout, tensor.GetShape());
    std::cout << " dtype=f32 size=" << tensor.size() << '\n';
}

void DumpLogitsTopK(const Tensor& logits, int k) {
    if (logits.GetNumDims() != 1 || logits.GetShape()[0] != logits.size()) {
        std::cout << "  logits: invalid shape for top-k dump\n";
        return;
    }

    const std::size_t count = k > 0 ? std::min(static_cast<std::size_t>(k), logits.size())
                                    : logits.size();
    std::vector<std::size_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    std::partial_sort(ids.begin(), ids.begin() + count, ids.end(),
                      [&logits](std::size_t left, std::size_t right) {
        const float left_value = logits.data[left];
        const float right_value = logits.data[right];
        const bool left_nan = std::isnan(left_value);
        if (left_nan != std::isnan(right_value)) {
            return !left_nan;
        }
        if (left_nan || left_value == right_value) {
            return left < right;
        }
        return left_value > right_value;
    });

    std::ostringstream output;
    output << "  logits top-" << count << ":\n" << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < count; ++i) {
        output << "    [" << std::setw(3) << i << "] id=" << std::setw(4) << ids[i]
               << " value=" << logits.data[ids[i]] << '\n';
    }
    std::cout << output.str();
}

void DumpKvCacheInfo(const KvCache& cache, std::ptrdiff_t current_pos) {
    const auto& shape = cache.GetShape();
    if (shape.size() != 4) {
        std::cout << "  KV cache: uninitialized\n";
        return;
    }

    std::cout << "  KV cache: layers=" << shape[0] << " seq_len=" << shape[1]
              << " n_kv_heads=" << shape[2] << " head_dim=" << shape[3] << '\n';
    if (current_pos >= 0) {
        std::cout << "    current_pos: " << current_pos << '\n';
    }
    std::cout << "    keys shape: ";
    PrintShape(std::cout, shape);
    std::cout << "\n    values shape: ";
    PrintShape(std::cout, shape);
    std::cout << '\n';
}

BenchmarkResult RunBenchmark(const Model& model, const std::vector<int>& prompt_tokens,
                             int n_predict, unsigned int seed, bool verbose) {
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;

    BenchmarkResult result;
    result.n_prompt_tokens = prompt_tokens.size();
    Context ctx(model);

    if (verbose) {
        std::cout << "[verbose] prefill " << prompt_tokens.size() << " tokens\n";
    }
    const auto prefill_start = Clock::now();
    Tensor logits = ForwardBatch(ctx, model, Batch(prompt_tokens, 0));
    result.prefill_ms = Milliseconds(Clock::now() - prefill_start).count();

    if (verbose) {
        DumpTensorShape(logits, "logits");
        DumpLogitsTopK(logits, 5);
        DumpKvCacheInfo(ctx.kv_cache, static_cast<std::ptrdiff_t>(ctx.pos));
    }

    const std::size_t remaining = model.config.max_seq_len - prompt_tokens.size();
    const std::size_t n_generate = std::min(static_cast<std::size_t>(std::max(0, n_predict)),
                                           remaining);
    if (n_generate == 0) {
        return result;
    }

    SamplingParams params;
    params.seed = seed;
    Sampler sampler(params);
    int next_token = sampler.Sample(logits, params);
    ++result.n_generated_tokens;
    if (verbose) {
        std::cout << "[verbose] Decode step 0: token=" << next_token << '\n';
    }

    for (std::size_t step = 1; step < n_generate; ++step) {
        const auto decode_start = Clock::now();
        logits = ForwardBatch(ctx, model, Batch(next_token, ctx.pos + 1));
        next_token = sampler.Sample(logits, params);
        result.decode_ms += Milliseconds(Clock::now() - decode_start).count();
        ++result.n_decode_tokens;
        ++result.n_generated_tokens;

        if (verbose) {
            std::cout << "[verbose] Decode step " << step << ": token=" << next_token << '\n';
            DumpLogitsTopK(logits, 5);
        }
    }

    if (verbose && result.n_decode_tokens > 0) {
        DumpKvCacheInfo(ctx.kv_cache, static_cast<std::ptrdiff_t>(ctx.pos));
    }
    return result;
}

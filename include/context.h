#pragma once

#include <cstddef>
#include <vector>
#include "model.h"
#include "kv_cache.h"
#include "backend.h"

struct Context{
    explicit Context(const Model& model, BackendKind backend_kind = BackendKind::Cpu)
        : model_ptr(&model), backend_kind(backend_kind) {
        const auto& config = model_ptr->config;
        kv_cache = KvCache(config.layers_num, config.max_seq_len, config.kv_heads_num, config.head_dim);
    }
    const Model* model_ptr = nullptr;
    BackendKind backend_kind = BackendKind::Cpu;
    KvCache kv_cache;
    size_t pos = 0;
    size_t prefill_len = 0;
    size_t decode_len = 0;
    std::vector<int> token_history;
};

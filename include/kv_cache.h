#pragma once

#include <cstddef>
#include <vector>
#include "tensor.h"


class KvCache {
public:
    KvCache() = default;
    // layer: 层数, seq_len_max: 最大token数, kv_heads_num: KV头数, head_dim: 头的向量数
    KvCache(size_t layers_num, size_t seq_len_max, size_t kv_heads_num, size_t head_dim);
    
    void Write(size_t layer, size_t pos, const Tensor& k, const Tensor& v);

    const float* KeyPtr(int layer, int pos, int kv_head) const;
    const float* ValuePtr(int layer, int pos, int kv_head) const;

    // K 和 V 共用 [layers, max_seq_len, kv_heads, head_dim] 布局。
    const std::vector<size_t>& GetShape() const noexcept { return keys_.GetShape(); }

private:
    Tensor keys_;
    Tensor valves_;
    bool is_start_ = false;

};

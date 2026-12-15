#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

enum class QuantType {
    F32,
    Q80,
    Q40,
    Q41,
};

constexpr int Q80_BLOCK_SIZE = 32;

struct BlockQ80 {
    uint16_t d;
    int8_t qs[32];
};

static_assert(sizeof(BlockQ80) == sizeof(uint16_t) + Q80_BLOCK_SIZE, "wrong Q8_0 block size");

constexpr int Q40_BLOCK_SIZE = 32;

struct BlockQ40 {
    uint16_t d;  
    uint8_t qs[Q40_BLOCK_SIZE / 2];  
};

static_assert(sizeof(BlockQ40) == sizeof(uint16_t) + Q40_BLOCK_SIZE / 2,
              "wrong Q4_0 block size");

constexpr int Q41_BLOCK_SIZE = 32;

struct BlockQ41 {
    uint16_t d; // FP16 缩放因子
    uint16_t m; // FP16 偏移量
    uint8_t qs[Q41_BLOCK_SIZE / 2];
};

static_assert(sizeof(BlockQ41) == 20, "wrong Q4_1 block size");

// type 指定有效的数据成员，线性层的 shape 为 [out_features, in_features]。
struct QuantizedTensor {
    QuantType type = QuantType::F32;
    std::vector<std::size_t> shape;
    std::vector<float> f32_data;
    std::vector<BlockQ80> q8_0_data;
    std::vector<BlockQ40> q4_0_data;
    std::vector<BlockQ41> q4_1_data;
};

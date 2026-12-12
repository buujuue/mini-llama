#pragma once

#include <cstdint>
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

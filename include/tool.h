// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstring>

// Normal: (0, 1), (2, 3)
// NeoX: (0, half), (1, half + 1)
enum class RopeType {
    Normal,
    NeoX,
};

namespace fp16 {

inline float ToFloat(std::uint16_t value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    const std::uint32_t exponent = (value >> 10) & 0x1fu;
    std::uint32_t mantissa = value & 0x03ffu;
    std::uint32_t bits = sign;
    if (exponent == 0) {
        if (mantissa != 0) {
            std::uint32_t exponent32 = 113;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --exponent32;
            }
            bits |= (exponent32 << 23) | ((mantissa & 0x03ffu) << 13);
        }
    } else if (exponent == 31) {
        bits |= 0x7f800000u | (mantissa << 13);
    } else {
        bits |= ((exponent + 112) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

}  // namespace fp16

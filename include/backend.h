// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

enum class BackendKind {
    Cpu,
    Cuda,
};

struct BackendConfig {
    BackendKind kind = BackendKind::Cpu;
    int device_id = 0;
    bool device_id_set = false;
};

// 解析 "cpu"/"cuda"；无法识别时返回 false 并保持 kind 不变。
bool ParseBackendKind(const std::string& text, BackendKind& kind);
std::string BackendKindName(BackendKind kind);

// CUDA 接口仅保留签名。当前构建只实现 CPU，调用会抛出 std::logic_error。
bool CudaBackendBuilt();
bool CudaBackendAvailable(int device_id = 0);
std::string CudaDeviceSummary(int device_id = 0);

// 校验后端配置：CPU 配置合法时返回，CUDA 或非法配置抛出异常。
void CheckBackend(const BackendConfig& config);

// 返回当前执行路径说明；CPU 返回 "compute: cpu"。
std::string BackendExecutionNote(const BackendConfig& config);

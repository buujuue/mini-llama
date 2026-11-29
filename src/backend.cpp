// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "backend.h"

#include <stdexcept>
#include <string>

void ThrowCudaUnsupported(const char* function) {
    throw std::logic_error(std::string(function) +
                           "：CUDA 后端尚未实现，当前构建仅支持 CPU。");
}


bool ParseBackendKind(const std::string& text, BackendKind& kind) {
    if (text == "cpu") {
        kind = BackendKind::Cpu;
        return true;
    }
    if (text == "cuda") {
        kind = BackendKind::Cuda;
        return true;
    }
    return false;
}

std::string BackendKindName(BackendKind kind) {
    switch (kind) {
        case BackendKind::Cpu: 
            return "cpu";
        case BackendKind::Cuda:
            return "cuda";
    }
    return "unknown";
}

bool CudaBackendBuilt() {
    ThrowCudaUnsupported("CudaBackendBuilt");
}

bool CudaBackendAvailable(int device_id) {
    (void)device_id;
    ThrowCudaUnsupported("CudaBackendAvailable");
}

std::string CudaDeviceSummary(int device_id) {
    (void)device_id;
    ThrowCudaUnsupported("CudaDeviceSummary");
}

void CheckBackend(const BackendConfig& config) {
    if (config.kind == BackendKind::Cpu) {
        if (config.device_id_set) {
            throw std::runtime_error(
                "--device 只能与 --backend cuda 一起使用。");
        }
        return;
    }
    if (config.kind == BackendKind::Cuda) {
        ThrowCudaUnsupported("ValidateBackend");
    }
    throw std::runtime_error("未知后端。");
}

std::string BackendExecutionNote(const BackendConfig& config) {
    if (config.kind == BackendKind::Cpu) {
        return "compute: cpu";
    }
    if (config.kind == BackendKind::Cuda) {
        ThrowCudaUnsupported("BackendExecutionNote");
    }
    throw std::runtime_error("未知后端。");
}

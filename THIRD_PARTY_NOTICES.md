# 第三方许可

本项目从 `mini-llama-cpp` 移植的 tokenizer、RadixTree、RequestContext、
前向输入检查、采样器、会话、PromptBuilder、Terminal、后端配置、模型描述解析器、加载失败处理、GGUF 值读取、GGUF 张量名称映射、GGUF 配置构建、GGUF 模型加载及相关测试
遵循以下 MIT 许可。模型描述解析与加载失败处理涉及 `include/loader.h`、`src/loader.cpp` 和
`test/test_loader.cpp`，原始实现位于课程参考源码的 `include/mini_llama/loader.h`、
`src/loader.cc` 和 `tests/gtest/test_loader.cc`。
`include/backend.h` 和 `src/backend.cpp` 的后端名称解析、配置校验与执行说明适配自
课程参考源码的 `include/mini_llama/backend.h` 和 `src/backend.cc`；CUDA 查询接口保留签名，
但在仅实现 CPU 的当前构建中抛出异常，`test/test_backend.cpp` 为对应适配测试。
`src/gguf.cpp` 中的值读取、类型名、类型化元数据读取辅助函数及 `ReadGgufTensorRaw` 适配自课程参考源码的 `src/gguf.cc`。
`src/gguf_loader.cpp` 中的名称映射、形状映射、配置构建、模型加载及权重形状校验适配自课程参考源码的 `src/gguf_loader.cc`。
F16 转换与 Q8_0/Q4_0/Q4_1 解码公式适配自 `src/quant.cc`，加载后使用本项目的 F32 `Tensor`。
`src/quant.cpp` 的 Q8_0 量化、反量化、线性计算和 Q4_0 量化同样适配自课程的 `src/quant.cc`，与 GGUF 加载器复用 `include/tool.h` 中的解码函数。
`include/quantized_tensor.h` 的 `QuantizedTensor`、`BlockQ40`、`BlockQ41` 布局及对应测试适配自课程参考源码的
`include/mini_llama/quantized_tensor.h` 和 `tests/gtest/test_quant.cc`。
`src/ops.cpp` 中的量化 Linear 重载适配自课程的 `src/ops.cc`。
`src/matmul_optimized.cpp` 中的 MatmulThreaded、LinearThreaded、LinearSimd 和 SIMD 点积实现适配自课程的 `src/matmul_optimized.cc`。
`src/forward.cpp` 中按查询头并行计算注意力的逻辑适配自课程的 `src/forward.cc`。
`test/test_ops.cpp` 中的矩阵乘法浮点对照测试适配自课程的 `tests/test_threaded_matmul.cc`。
`test/test_gguf.cpp` 的基础场景移植自 `tests/gtest/test_gguf.cc`，
`test/test_gguf_loader.cpp` 的完整加载、前向衔接与加载失败场景适配自 `tests/gtest/test_gguf_loader.cc`，
自建模型字节布局参考 `tests/gguf_loader_fixture.h`。
`test/gguf_fixture.h` 的字节构造辅助函数与微型 GGUF 布局适配自
`tests/gtest/test_gguf.cc` 和 `scripts/make_test_gguf.py`。
`scripts/export_gguf_tokenizer.py` 移植自课程参考源码的同名脚本，
增加 GGUF 文件头、类型、截断和重复词表检查，输出格式保持兼容。

`include/gguf_tokenizer.h` 和 `src/tokenizer/gguf_tokenizer.cpp` 适配自课程的
`include/mini_llama/gguf_tokenizer.h` 和 `src/gguf_tokenizer.cc`；
`test/test_gguf_tokenizer.cpp` 的基础场景及微型词表适配自
`tests/gtest/test_gguf_tokenizer.cc` 和 `tests/gguf_tokenizer_fixture.h`。

`include/prompt_builder.h` 和 `src/prompt_builder.cpp` 中的 PromptBuilder、
简化 Jinja 解释器与 `LoadChatTemplateFromGguf` 适配自课程同名头文件和
`src/prompt_builder.cc`；`test/test_prompt_builder.cpp` 的基础渲染及 GGUF 模板
加载场景适配自 `tests/gtest/test_chat.cc`、`tests/gtest/test_gguf_tokenizer.cc`
和 `tests/gguf_tokenizer_fixture.h`。

`test/test_generate.cpp` 的生成测试场景适配自课程的 `scripts/test_mvp.py`、
`scripts/test_golden.py`、`scripts/test_backend_cli.py`、`scripts/test_threaded_cli.py`
和 `scripts/test_quant_cli.py`，并使用本项目的自建 F32 模型夹具。
`test/test_run_chat.cpp` 的显式词表和退出场景适配自 `scripts/test_mvp.py` 的
`test_run_accepts_tokenizer_arg`。

`include/debug.h`、`src/debug.cpp` 和 `test/test_debug.cpp` 适配自课程的
`include/mini_llama/debug.h`、`src/debug.cc` 和 `tests/gtest/test_debug.cc`。
`src/main.cpp` 的 `bench` 入口参考课程 `src/main.cc`，复用本项目的模型加载器和 CPU 前向路径。

MIT License

Copyright (c) 2026 yus3nable

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

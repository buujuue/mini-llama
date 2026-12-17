# mini_llama

## 项目介绍

mini_llama 是一个面向 Llama 大语言模型推理的 C++17 学习与实践项目。项目参考 `mini-llama-cpp` 和 `llama.cpp`，通过手写张量与基础算子，理解 Transformer 的核心计算过程，为后续实现完整推理流程打下基础。

目前项目以 CPU 上的 FP32 计算为主，构建产物包括静态库和 `mini-llama` 命令行程序。已实现的功能包括以下模块。

- **张量容器**：`Tensor` 提供连续数据存储、形状查询、通用及 1D–4D 索引访问，并检查形状和索引边界。
- **基础算子**：矩阵乘法（Matmul）、线性变换（Linear）、均方根归一化（RmsNorm）、Softmax、SwiGLU 和旋转位置编码（RoPE，支持 Normal 与 NeoX 两种布局）。
- **分词器**：ASCII、JSON 词表最长匹配和字节级 BPE（课程简化实现），以及 JSON/ASCII 回退和 BPE 创建接口。JSON 词表分词器统一使用 `JsonVocabTokenizer` 名称。
- **前缀树**：`RadixTree` 支持 token 序列插入、压缩节点分裂、最长公共前缀长度查询、去重计数和清空，用于前缀缓存索引；不持有 KV cache 数据。
- **批处理与上下文**：`Batch` 构造单 token 或序列批次，通过 `GetPos(int i)` 按起始位置与下标计算连续位置；`Context` 绑定模型、按配置初始化独立 KV cache 与请求状态。
- **请求跟踪**：`RequestContext` 提供 trace ID、请求计时、事件记录、错误状态与只读摘要/事件格式化。
- **采样器**：`Sampler::Sample` 根据 `SamplingParams` 选择贪心、全词表温度或 Top-k 采样，支持固定种子复现，并校验 logits 与参数。
- **调试与基准测试**使用 `RunBenchmark` 测量 prefill 和 decode 耗时，并可打印 logits 形状及 Top-K、KV cache 形状和位置。
- **会话状态**：`ChatSession` 管理消息、token 历史、前缀缓存和累计统计；`ChatMessage` 使用 `ChatRole` 枚举保存角色。
- **提示词构建**：`PromptBuilder` 将消息历史构造成纯文本、内置 Qwen2 或课程简化 Jinja 模板文本，角色名适配 `ChatRole`；`LoadChatTemplateFromGguf` 读取 GGUF 模板并提供 Qwen2 架构回退。
- **终端交互**使用带 `Terminal` 前缀的函数打印提示符、逐行读取输入、流式输出 token，以及展示帮助、会话统计和采样参数。
- **后端配置**：`BackendConfig`、`ParseBackendKind`、`CheckBackend` 与 `BackendExecutionNote` 提供 CPU/CUDA 名称解析和配置校验；当前仅实现 CPU，CUDA 查询与执行说明抛出异常。
- **GGUF 模型加载**使用 `LoadGgufModel` 读取 GGUF v3 的 F32、F16、Q8_0、Q4_0、Q4_1 权重，统一转换为 F32 `Tensor`，支持 GQA、可选注意力偏置及输出权重回退。
- **单元测试**：使用 GoogleTest 和 CTest 验证张量访问、算子数值结果、形状约束、分词器、KV cache、前缀树、批次构造、上下文初始化与请求跟踪；分词器测试自行生成小词表，无需下载模型。

命令行程序和测试共用静态库中的 Batch、KV cache、前向、请求跟踪和调试实现。GGUF 加载测试覆盖加载后的批次前向调用。学习文档和上游参考源码保存在本地。项目目录和移植代码许可见 [GUIDE.md](GUIDE.md)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

提交代码请遵循 [项目提交规范](CONTRIBUTING.md)。

## 技术栈

- C++17（GCC / MinGW 或 MSVC）
- CMake 3.16+、Ninja
- GoogleTest 1.18.0、CTest

## 运行命令

在项目根目录执行，首次构建测试需要 Git 和网络连接。

**Linux / WSL**

```bash
cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON
cmake --build build/linux --parallel
ctest --test-dir build/linux --output-on-failure
```

**Windows（已配置 C++ 编译器的终端）**

```powershell
cmake -S . -B build/windows -DBUILD_TESTING=ON
cmake --build build/windows --config Debug --parallel
ctest --test-dir build/windows -C Debug --output-on-failure
```

MinGW 构建会把编译器配套的运行库复制到测试程序目录，避免系统 `PATH` 中另一版本的 MinGW 导致“无法定位程序输入点”。已有构建目录重新配置一次即可部署运行库，无需修改系统 `PATH`。

只运行分词器测试时，使用 `ctest --test-dir build/windows -C Debug -L tokenizer --output-on-failure`；Linux / WSL 将构建目录改为 `build/linux`。

只运行前缀树测试时，使用 `ctest --test-dir build/linux -L radix_tree --output-on-failure`；Windows 使用 `build/windows -C Debug`。`RadixTree::size()` 统计不同的完整序列（包含空序列），`LongestPrefix()` 返回与任一已插入序列的最长公共前缀长度，允许查询在压缩节点中间结束。

只运行新增的批次、上下文和请求跟踪测试时，使用：

```powershell
ctest --test-dir build/windows -C Debug -L "^(batch|context|request_context)$" --output-on-failure
```

Linux / WSL 将构建目录改为 `build/linux`。`RequestContext` 的各阶段汇总统计字段尚无公开更新接口，目前只验收其初始零值，事件中的非零耗时和 token 数单独验证。

采样器测试使用 `ctest --test-dir build/linux -L sampler --output-on-failure`。`temperature < 1e-6` 或 `top_k=1` 时贪心，`top_k=0` 时禁用 Top-k，`top_k>1` 时仅从前 k 个候选项中按温度采样。`seed` 仅在构造 `Sampler` 时使用，0 表示使用随机设备；温度采样会推进实例的随机状态，贪心采样不消耗随机数。

会话测试使用 `ctest --test-dir build/linux -L '^chat$' --output-on-failure`，包含 7 项课程移植测试和 5 项补充测试。`AddMessage` 直接接受 `ChatRole` 枚举；`Clear` 清空消息、token 历史、前缀缓存和累计统计，保留采样参数。Windows 使用 `build/windows -C Debug`。

提示词测试使用 `ctest --test-dir build/linux -L prompt_builder --output-on-failure`。默认按 `System: / User: / Assistant: ` 格式输出历史，并追加 `Assistant:`；`SetChatTemplate("qwen2")` 使用 ChatML 格式，在历史中没有 system 消息时注入默认系统提示。`Build(session.messages)` 返回供 tokenizer 编码的字符串，不修改会话状态。

`SetChatTemplate` 还接受以 `{%` 或 `{{` 开头的课程简化 Jinja 模板，支持单引号字符串拼接、消息字段与固定下标访问、`loop.first`、`if/endif`、`for message in messages/endfor`、`and/or`、`==/!=`，`add_generation_prompt` 固定为 true。接受标签内的 `-` 标记，但不实现完整 Jinja 的空白裁剪、`else` 或过滤器；未知模板名称回退到纯文本，空模板恢复默认模式。

`LoadChatTemplateFromGguf(path)` 从小端 GGUF v2/v3 读取原始 `tokenizer.chat_template`，不读取张量权重。模板缺失或类型不符时，仅 `general.architecture == "qwen2"` 返回内置模板名 `"qwen2"`，其他架构返回空字符串；显式存储的空模板保持为空。文件不存在或元数据损坏时返回空字符串。将返回值传给 `SetChatTemplate` 即可，返回空字符串时使用纯文本模式。测试使用自建微型 GGUF，覆盖模板加载、架构回退、异常输入及分词器衔接，无需下载模型。

终端测试使用 `ctest --test-dir build/linux -L terminal --output-on-failure`，包含 7 项课程移植测试和 7 项补充测试，自动重定向标准输入输出，无需人工交互。Windows 使用 `build/windows -C Debug`。`TerminalPrintUserPrompt` 和 `TerminalPrintAssistantPrefix` 输出后刷新，`TerminalPrintTokenText` 不换行、不刷新，调用方可用 `TerminalFlush` 刷新流式输出。`TerminalReadLine` 保留行内空白，空行与 EOF 均返回空字符串，可用 `std::cin.eof()` 区分。统计中的耗时和吞吐保留两位小数，零耗时显示 `n/a`，统计和参数展示不改变 `std::cout` 的浮点格式。帮助列出 `/help`、`/clear`、`/stats`、`/params` 和 `/exit`，命令解析由调用方负责。

前向接口仅公开 `ForwardBatch`，单 token 通过 `Batch(token, pos)` 传入，`ForwardToken` 为内部函数。前向测试使用固定的内存 F32 权重，无需外部模型文件，覆盖批次入口校验、单 token 输出与 KV 写入、连续位置、批次与逐个单 token 批次计算等价、历史更新、位置溢出及非法批次在修改状态前被拒绝；尚未实现的量化测试暂不接入。单独运行前向测试：

```powershell
ctest --test-dir build/windows -C Debug -L forward --output-on-failure
```

单次生成测试使用 `ctest --test-dir build/windows -C Debug -L generate --output-on-failure`。Linux / WSL 使用 `build/linux` 并省略 `-C Debug`。测试使用自建 F32 小模型，覆盖生成 token、上下文上限、加载失败、请求跟踪和逐步 logits。

聊天入口测试使用 `ctest --test-dir build/linux -L run_chat --output-on-failure`。Windows 使用 `build/windows -C Debug`。测试用自建 F32 小模型和脚本化输入直接调用 `RunChat`，覆盖课程示例的 `--tokenizer` 与 `/exit`，以及命令处理、多轮前缀复用、上下文上限和 EOS。

2026-11-03 最新 Windows / MinGW Debug 验证：编译成功，183 项测试全部通过，包含 50 项算子测试及此前失败的 Batch、GQA 和 NeoX 测试。本轮测试适配为 7 处 `Rope` 调用显式传入 `RopeType::Normal`，未修改功能代码；完整输出位于 `build/windows/ctest-run.log`。

JSON 词表使用 `[{"id": 0, "content": "<unk>", "special": true}, ...]` 格式。BPE 使用 `{"token": id, ...}` 词表、每行一对符号的合并规则和可选的 `bos_id` / `eos_id` / `unk_id` 配置。ASCII 与 JSON 编码添加 BOS；BPE 不自动添加 BOS/EOS，`DecodeToken` 返回词表映射符号，`Decode` 还原文本字节。

## 运行推理基准

在 Linux / WSL 构建完成后，可使用课程的 tiny 模型运行 `RunBenchmark`。

```bash
./build/linux/mini-llama bench references/mini-llama-cpp/models/tiny -p hi -n 4 --seed 42 --verbose
```

`bench` 接受模型目录、同目录有 `model.json` 的 F32 权重文件或带分词器的 GGUF 文件。`--verbose` 会打印 logits 形状、Top-K、生成 token ID 和 KV cache 位置。计时从推理开始，诊断输出在计时区间之外。

首个生成 token 取自 prefill 的 logits，因此生成 4 个 token 需要 3 次 decode。`-n 0` 只运行 prefill，生成数量受上下文剩余容量限制。总吞吐按生成 token 数与 prefill、decode 的总耗时计算，decode 吞吐按实际 decode 步数与 decode 耗时计算。

调试模块测试可用 `ctest --test-dir build/linux -L '^debug$' --output-on-failure` 运行。Windows 使用 `build/windows -C Debug`。

## 从 GGUF 加载模型

静态库公开 `gguf_loader.h` 中的模型加载接口。

```cpp
#include "gguf_loader.h"

Model model = LoadGgufModel("path/to/model.gguf");
if (!model.loaded) {
    // model.load_error 保存解析、配置或权重加载失败的原因。
}
```

二维 GGUF 权重 `[in, out]` 映射为行主序 `[out, in]`，原始数据顺序保持一致。量化格式按每块 32 个元素解码，结果保存在连续的 F32 数据中，加载后的内存用量按 F32 权重计算。缺少 `output.weight` 时复制 token embedding 作为输出权重。加载成功前校验全局、逐层和可选偏置的形状。

`ctest --test-dir build/linux -L gguf_loader --output-on-failure` 使用自建两层 GQA 模型验证五种格式、配置和数据边界、输出权重回退，以及加载后的 `ForwardBatch` 调用。Windows 使用 `build/windows -C Debug`。

## 直接从 GGUF 加载 tokenizer

`GgufTokenizer` 移植自课程的 `gguf_tokenizer.cc`，已接入 `mini_llama` 静态库。无需先导出 JSON，也不读取张量权重：

```cpp
#include "gguf_tokenizer.h"
#include "prompt_builder.h"

const std::string model_path =
    "references/mini-llama-cpp/models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf";
auto tokenizer = CreateGgufTokenizer(model_path);
if (tokenizer) {
    PromptBuilder builder;
    builder.SetChatTemplate(LoadChatTemplateFromGguf(model_path));
    auto ids = tokenizer->Encode(builder.Build({{ChatRole::user, "你好！"}}));
    auto text = tokenizer->Decode(ids);
}
```

直接读取小端 GGUF v2/v3 的 `tokenizer.ggml.tokens`、`merges`、`token_type` 和 BOS/EOS/UNK ID，按原数组下标保留 token ID；`token_type=3` 的控制 token 按最长匹配识别。合并规则、类型和特殊 ID 可缺省，ID 默认 `-1`；类型数组长度不符时忽略其特殊 token 标记。词表缺失、为空或重复、元数据损坏或已读取的特殊 ID 越界时加载失败，工厂返回 `nullptr`，实例重新加载失败后清空旧状态。缺少字节词表项时编码输出 `unk_id`，调用方应检查未配置 UNK 时的 `-1`。

行为与现有课程 `BpeTokenizer` 一致：不自动添加 BOS/EOS；`DecodeToken` 返回映射符号（例如空格对应 `Ġ`），`Decode` 将整段还原为原始字节。仅支持 GPT-2 字节级 BPE，未实现模型专用的正则预分词或 SentencePiece；显式声明其他 `tokenizer.ggml.model` 时拒绝加载。测试验证与本项目 BPE 的一致性，不保证与完整 Hugging Face/llama.cpp 分词结果逐项相同。

```bash
ctest --test-dir build/linux -L gguf_tokenizer --output-on-failure
```

测试使用自建微型 GGUF，不依赖模型下载；另有两项可选测试从项目根目录定位本地课程 Qwen2 模型及 `models/chat` 的导出文件，检查真实词表、ChatML 和中英文编解码及 BPE 一致性，文件缺失时跳过。Windows 使用 `build/windows -C Debug`。

## 从 GGUF 导出 BPE tokenizer

`scripts/export_gguf_tokenizer.py` 移植自课程的 Python 路线，仅依赖 Python 3 标准库。脚本读取小端 GGUF v2/v3 的 metadata，不加载模型权重；输入模型需自行准备。使用本地课程模型时，在项目根目录执行：

```bash
python3 scripts/export_gguf_tokenizer.py \
  references/mini-llama-cpp/models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf \
  --out-dir models/chat
```

Windows 可将 `python3` 换成 `python`，命令写为单行。输出包含 `vocab.json`、存在时的 `merges.txt`、`special_tokens.json` 和可选的 `chat_template.txt`。词表 ID 来自原数组下标，合并规则保留原顺序，缺失的特殊 token ID 为 `-1`。`models/` 已被 Git 忽略。

导出的 BPE 文件可直接交给现有工厂：

```cpp
auto tokenizer = CreateBpeTokenizer(
    "models/chat/vocab.json",
    "models/chat/merges.txt",
    "models/chat/special_tokens.json");
if (tokenizer) {
    auto ids = tokenizer->Encode("Hello, 你好！");
    auto text = tokenizer->Decode(ids);
}
```

这一步可独立验证分词，不依赖尚未完成的 GGUF 权重加载或聊天主程序。导出脚本的自建夹具测试单独运行，无需模型文件：

```bash
python3 -m unittest discover -s test -p 'test_export_gguf_tokenizer.py' -v
```

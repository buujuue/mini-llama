# mini_llama 项目目录索引



```text
mini_llama/
├── AGENTS.md                      # 项目约定，索引 GUIDE.md
├── GUIDE.md                       # 本文件：本地目录导航
├── README.md                      # 项目简介
├── CONTRIBUTING.md                # 项目提交规范、验证要求与 PR 审核流程
├── THIRD_PARTY_NOTICES.md          # 课程移植模块、debug 及相关测试的 MIT 许可
├── CMakeLists.txt                 # C++17 静态库、mini-llama 命令行程序、golden-logits CTest 与 Windows 运行库部署
├── .gitignore                     # 本地资料、配置和产物的忽略规则
├── .vscode/                       # Git 忽略：本地 VSCode 配置
│   ├── settings.json              # CMake 按系统构建并同步编译数据库；clangd 在数据库生成前使用 include/ 与 C++17 备用参数
│   └── c_cpp_properties.json      # C/C++ 扩展使用 CMake Tools 和根目录编译数据库
├── .agents/                       # 项目级技能
│   └── skills/
│       └── complete-error-context/ # 用户显式调用：补全 IDE 或指定文件的报错
│           ├── SKILL.md            # 技能说明与诊断工作流
│           └── agents/openai.yaml  # 禁止自动调用的策略
├── skills/
│   └── code-notes/                # 通过 AGENTS.md 手动调用的代码笔记技能
│       ├── SKILL.md               # 按知识点核实源码位置并写入笔记
│       └── agents/openai.yaml     # 禁用隐式调用
├── include/                       # 自己实现的头文件
│   ├── tensor.h                    # Tensor：构造、元信息/数据查询、AssertShape/Reshape、通用/1D–4D 访问和行指针
│   ├── quant.h                     # Q8_0、Q4_0 量化/反量化及 Q8_0、Q4_0、Q4_1 线性计算接口
│   ├── quantized_tensor.h          # QuantizedTensor 权重容器、QuantType 与三种量化块布局
│   ├── tool.h                      # RopeType 枚举与量化器、GGUF 加载器共用的 FP16 转 F32 函数
│   ├── backend.h                   # BackendConfig、后端名称解析/校验与执行说明；CUDA 接口仅保留签名
│   ├── thread_pool.h               # ThreadPool 单例，通过 Instance 获取，Init 配置线程数，提供 AddTask 和 ParallelFor
│   ├── ops.h                       # 六个 F32 基础算子及量化 Linear 重载、RoPE 辅助函数与形状约定
│   ├── matmul_optimized.h          # MatmulThreaded、LinearThreaded 和 LinearSimd 内部接口，输入形状由对应算子校验
│   ├── model.h                     # ModelConfig、LayerWeights 与 Model 的 F32 权重结构
│   ├── loader.h                    # ModelDescriptor、枚举元信息、ParseDescriptor 与 LoadModel 接口
│   ├── gguf.h                      # GGUF v3 元数据/张量信息、GgufReader、InspectGguf、v2/v3 类型化元数据与原始张量读取接口
│   ├── gguf_loader.h               # GGUF 张量名称映射、BuildConfig 配置构建与 F32/F16/Q8_0/Q4_0/Q4_1 模型加载接口
│   ├── batch.h                     # Batch：单 token/序列批次构造、GetToken/GetPos 按下标查询 token 与位置
│   ├── chat.h                      # ChatRole、ChatMessage 与只读角色名转换；ChatSession 会话状态接口
│   ├── prompt_builder.h            # PromptBuilder：纯文本、内置 Qwen2、简化 Jinja 及 GGUF 模板读取接口
│   ├── terminal.h                  # 带 Terminal 前缀的终端函数，提供提示符、逐行输入、token 输出、帮助、统计与参数展示
│   ├── context.h                   # Context：绑定模型，按配置初始化独立 KV cache 与请求状态
│   ├── forward.h                   # 仅公开 ForwardBatch 批次前向接口，单 token 使用 Batch 构造
│   ├── sampler.h                   # Candidate、SamplingParams 与 Sampler：仅公开 Sample 采样入口，Top-k 等辅助函数为私有
│   ├── debug.h                     # BenchmarkResult、RunBenchmark 与张量、logits、KV cache 诊断接口
│   ├── kv_cache.h                  # KvCache 形状查询、写入与按层、位置、KV 头读取指针的接口
│   ├── radix_tree.h                # RadixTree：token 压缩前缀树、去重计数与最长公共前缀查询
│   ├── request_context.h           # RequestContext：请求元数据、事件记录与公开只读 trace 格式化接口
│   ├── tokenizer.h                 # ITokenizer、ASCII/JSON/BPE tokenizer 与创建接口
│   └── gguf_tokenizer.h            # 从 GGUF 元数据直接加载字节级 BPE 的 GgufTokenizer 与工厂
├── src/                           # 自己实现的源文件
│   ├── main.cpp                    # mini-llama 的 generate、run 和 bench 命令入口
│   ├── tensor.cpp                  # Tensor 实现与形状、索引检查
│   ├── quant.cpp                   # CPU Q8_0/Q4_0 按行量化、反量化及 Q8_0/Q4_0/Q4_1 单向量和批量线性计算
│   ├── backend.cpp                 # CPU 后端解析/校验与执行说明；CUDA 查询接口抛出未实现异常
│   ├── thread_pool.cpp             # 首次提交任务时启动工作线程、分配连续区间、等待本批任务及传播异常
│   ├── ops.cpp                     # F32 Matmul 和 Linear 默认并行、量化权重分发，以及 RmsNorm、Softmax、SwiGlu、Rope
│   ├── matmul_optimized.cpp        # 使用 ParallelFor 按输出行计算 Matmul，Linear 支持单线程和多线程 SIMD 点积
│   ├── forward.cpp                 # 批次输入检查、按查询头并行的 CPU 注意力与 SwiGlu/FFN 前向；ForwardToken 为内部函数
│   ├── sampler.cpp                 # 已接入静态库的贪心、温度与 Top-k 采样；Sample 按参数分派并校验输入
│   ├── debug.cpp                   # 已接入静态库的 CPU prefill/decode 基准与诊断输出
│   ├── chat.cpp                    # 已接入静态库的会话消息、token 历史、前缀缓存与累计统计；使用 ChatRole 枚举
│   ├── prompt_builder.cpp          # 已接入静态库的提示词构建、课程简化 Jinja 解释器与 GGUF 模板读取/Qwen2 架构回退；角色名复用 RoleToString
│   ├── terminal.cpp                # 已接入静态库的终端输入输出；数值展示不修改 stdout 的浮点格式
│   ├── loader.cpp                  # 模型描述解析、枚举映射与完整性检查；按 TensorId 读取全局/逐层 F32 权重，LoadFailure 返回并记录加载错误
│   ├── gguf.cpp                    # 已接入静态库的 GGUF v3 结构解析、张量边界检查、信息打印、v2/v3 类型化元数据与 F32/F16/Q4_0/Q4_1/Q8_0 原始张量读取
│   ├── gguf_loader.cpp             # 已接入静态库的 GGUF 模型加载，完成形状映射、F32/F16/量化块解码、可选偏置、输出权重回退和全局/逐层校验
│   ├── batch.cpp                   # 已接入静态库的批次 token 复制与连续位置计算
│   ├── kv_cache.cpp                # 已接入静态库的 KV cache 读写实现
│   ├── radix_tree.cpp              # 已接入静态库的 RadixTree 实现，支持节点分裂、清空和移动
│   ├── request_context.cpp         # 已接入静态库的请求计时、trace ID 与摘要/事件格式化
│   └── tokenizer/                 # 已接入静态库的 tokenizer 实现
│       ├── ascii_tokenizer.cpp     # ASCII 编码与解码
│       ├── json_vocab_tokenizer.cpp # JSON 词表加载、最长匹配编码、解码与 ASCII 回退工厂
│       ├── bpe_tokenizer.cpp       # BPE 加载、字节映射、合并、特殊 token、解码与工厂
│       └── gguf_tokenizer.cpp      # 直接读取 GGUF 词表、合并规则、控制 token 与 BOS/EOS/UNK，复用课程字节级 BPE 行为
├── scripts/                       # Python 参考实现、对齐与离线工具
│   ├── reference_forward.py       # NumPy 朴素前向参考实现，逐 token 计算 logits
│   ├── make_golden.py             # 生成 Python 参考 logits 与 greedy token 序列
│   ├── compare_logits.py          # 比较 C++/Python 逐步 logits、top-1 与生成 token
│   ├── test_golden.py             # golden-logits 一键回归脚本，串联 dump/生成/比较
│   └── export_gguf_tokenizer.py    # GGUF v2/v3 tokenizer metadata → vocab/merges/special_tokens/chat_template
├── models/                        # Git 忽略：本地模型及导出数据
│   ├── tiny/                      # golden-logits 使用的微型 F32 模型（model.json/model.bin/vocab.json 等）
│   └── chat/                      # 默认 tokenizer 导出目录，不复制 GGUF 模型权重
│       ├── vocab.json             # token 字符串到 ID 的 BPE 词表
│       ├── merges.txt             # 按 merge rank 排列的合并规则
│       ├── special_tokens.json     # BOS/EOS/UNK/PAD ID，缺省为 -1
│       └── chat_template.txt      # GGUF 中存在时导出的原始模板
├── test/                          # GoogleTest 单元测试与 Python 脚本测试
│   ├── CMakeLists.txt              # 下载 GoogleTest、构建二十四个测试程序、注册 CTest 并部署 MinGW 运行库
│   ├── test_tensor.cpp             # Tensor 访问、AssertShape、Reshape 移植与边界测试
│   ├── test_thread_pool_init.cpp   # 默认线程数、启动前重新配置与单线程回退，CTest 标签 thread_pool
│   ├── test_thread_pool.cpp        # 单例共享、启动后线程数固定、区间切分、线程复用、串行回退、嵌套调用与异常，CTest 标签 thread_pool
│   ├── test_ops.cpp                # 六个已实现基础算子的数值、形状与边界验收，CTest 标签 ops
│   ├── test_backend.cpp            # 后端名称解析、CPU 校验、执行说明及 CUDA 接口抛错测试，CTest 标签 backend
│   ├── test_sampler.cpp            # Sample 分派、Top-k 范围、并列、种子、温度权重与输入边界的 21 项测试，CTest 标签 sampler
│   ├── test_chat.cpp               # ChatMessage/ChatSession 的 7 项移植测试及 5 项补充测试，CTest 标签 chat
│   ├── test_prompt_builder.cpp     # 纯文本/Qwen2、Jinja 渲染及边界、GGUF v2/v3 模板加载/架构回退、会话与分词器衔接测试，CTest 标签 prompt_builder
│   ├── test_terminal.cpp           # 终端函数的 7 项移植测试及 7 项补充测试，覆盖输出、刷新、逐行输入与 EOF，CTest 标签 terminal
│   ├── test_tokenizer.cpp          # ASCII/JSON/BPE 与工厂测试，自建词表，CTest 标签 tokenizer
│   ├── test_export_gguf_tokenizer.py # 自建 GGUF 验证 Python 导出 CLI、UTF-8/转义、顺序与无效输入；独立运行
│   ├── test_loader.cpp             # 自建两层 GQA 描述和权重，覆盖元信息、全局/逐层赋值、乱序偏移及加载失败返回与日志，CTest 标签 loader
│   ├── gguf_fixture.h             # 自建 GGUF v3 字节夹具及字符串/整数数组构造，独立临时目录与清理
│   ├── test_gguf.cpp              # 15 项移植测试及元数据、数组、存储大小、溢出、信息打印、类型化读取和 8 项原始张量读取补充测试，CTest 标签 gguf
│   ├── test_gguf_tokenizer.cpp    # 20 项独立夹具测试及 2 项可选本地模型/BPE 对比，CTest 标签 gguf_tokenizer
│   ├── test_gguf_loader.cpp       # 名称映射、五种格式完整模型加载、GQA/偏置、输出权重回退、异常返回及 ForwardBatch 测试，CTest 标签 gguf_loader
│   ├── test_gguf_shapes.cpp       # 独立测试目标，覆盖 GGUF 形状映射、F16 特殊值、量化块解码/布局及 Q8_0/Q4_0 量化、反量化与线性计算，CTest 标签 gguf_loader
│   ├── test_kv_cache.cpp           # 移植课程 KV cache 的 6 项测试，CTest 标签 kv_cache
│   ├── test_radix_tree.cpp         # RadixTree 的 8 项移植测试及 7 项补充测试，CTest 标签 radix_tree
│   ├── test_batch.cpp              # 批次构造与下标查询的 4 项移植测试及 3 项补充测试，CTest 标签 batch
│   ├── test_context.cpp            # Context 初始化与请求隔离的 2 项补充测试，CTest 标签 context
│   ├── test_forward.cpp            # 25 项批次入口校验、CPU 前向、并行 GQA 与 RoPE 测试；覆盖位置溢出与失败前状态保护，CTest 标签 forward
│   ├── cli_fixture.h               # 生成、聊天和 debug 测试共用的微型 F32 模型和标准流重定向
│   ├── test_debug.cpp              # 调试输出、吞吐公式与 RunBenchmark 的生成、零预测和上下文边界测试，CTest 标签 debug
│   ├── test_generate.cpp           # RunGenerate 的参数、生成、错误跟踪、逐步 logits 和线程参数测试，CTest 标签 generate
│   ├── test_run_chat.cpp           # RunChat 启动退出、命令、前缀复用、容量限制与 EOS 测试，CTest 标签 run_chat
│   └── test_request_context.cpp    # 请求 trace 的 3 项适配移植测试及 4 项补充测试，CTest 标签 request_context
├── docs/                          # Git 忽略：本地文档
│   ├── 笔记/
│   │   ├── 项目.md                # 实现原理和调用关系
│   │   └── 语法.md                # C++ 语法和语言机制
│   ├── llama-inference-reading.md  # Llama 推理架构资料：中文优先、课程模块对应与阅读顺序
│   ├── q4-0-layout.html           # Q4_0 交互图解：18 字节布局、半字节解码、SIMD 取数与矩阵寻址
│   ├── agents/                    # 工程技能使用的本地约定
│   └── source/
├── references/                    # Git 忽略：上游参考源码
│   ├── mini-llama-cpp/             # 课程配套推理引擎
│   │   ├── build/mini-llama        # Linux/WSL Release CPU 命令行程序，支持 inspect-gguf
│   │   └── models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf # 本地 GGUF 示例模型
│   └── llama.cpp/                 # 工业级实现参考
├── build/                         # Git 忽略：CMake/Ninja 构建产物
│   ├── vscode-linux/               # VSCode WSL/Linux 构建与测试编译数据库
│   ├── vscode-win32/               # VSCode Windows 构建与编译数据库
│   ├── linux/                      # Linux/WSL Debug 构建与 CTest 验证，复用本地 GoogleTest
│   │   └── mini-llama              # Linux/WSL 命令行程序，支持 bench
│   ├── windows/                    # Windows 本机验证使用的独立构建目录
│   │   ├── _deps/                  # CMake 下载的 GoogleTest 源码和构建产物
│   │   ├── mini-llama.exe           # Windows 单配置构建的命令行程序
│   │   ├── test/tensor_tests.exe   # Tensor 测试程序
│   │   ├── test/ops_tests.exe      # 基础算子测试程序
│   │   ├── test/backend_tests.exe  # 后端配置与 CUDA 接口抛错测试程序
│   │   ├── test/tokenizer_tests.exe # tokenizer 测试程序
│   │   ├── test/gguf_tokenizer_tests.exe # GGUF tokenizer 测试程序
│   │   ├── test/gguf_loader_tests.exe # GGUF 加载与前向衔接测试程序
│   │   ├── test/gguf_shape_tests.exe # GGUF 内部形状映射、解码和校验测试程序
│   │   ├── test/loader_tests.exe    # 模型描述解析测试程序
│   │   ├── test/kv_cache_tests.exe # KV cache 测试程序
│   │   ├── test/radix_tree_tests.exe # RadixTree 测试程序
│   │   ├── test/batch_tests.exe    # 批次构造测试程序
│   │   ├── test/context_tests.exe  # Context 初始化与请求隔离测试程序
│   │   ├── test/forward_tests.exe  # 前向输入检查与 CPU 前向测试程序
│   │   ├── test/debug_tests.exe    # 调试输出与基准测试程序
│   │   ├── test/generate_tests.exe # 单次生成入口测试程序
│   │   ├── test/run_chat_tests.exe  # 交互聊天入口测试程序
│   │   ├── test/request_context_tests.exe # 请求 trace 测试程序
│   │   ├── test/*.dll             # 与构建编译器配套的 MinGW 运行库，避免 PATH 中旧版本冲突
│   │   ├── ctest-run.log          # 最新全量测试输出
│   │   └── ctest-results.xml      # 本次全量测试的 JUnit 报告
│   ├── windows-no-tests/           # 验证 BUILD_TESTING=OFF 的纯库构建
│   └── .npm-cache/                # 文档检索工具的本地缓存
├── artifacts/                     # Git 忽略：golden-logits 手动验证输出（logits_step*.bin、python_logits_step*.bin、token 文本）
├── compile_commands.json          # Git 忽略：编译命令数据库
├── .cache/                        # Git 忽略：工具缓存
├── __pycache__/                   # Git 忽略：各级目录下的 Python 字节码缓存
└── .git/                          # 本仓库 Git 元数据
```

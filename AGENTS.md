# mini_llama 项目约定

## 项目索引

- [GUIDE.md](GUIDE.md)：项目目录与重要文件索引，包含被 Git 忽略的本地文档、参考源码、编辑器配置、构建产物和缓存。
- 查找项目文件或了解目录职责时，先阅读 GUIDE.md，再按其中的链接进入对应内容。
- 新增、删除或移动目录及重要入口文件，或修改 Git 忽略规则时，同步更新 GUIDE.md
- 执行复杂或模糊指令时，优先参考 `references/mini-llama-cpp/`；无法满足需求时，再参考 `references/llama.cpp/`。

## 手动技能

- 仅当用户明确调用 `$code-notes` 或要求使用“代码笔记”技能时，读取并执行 [代码笔记](skills/code-notes/SKILL.md)。每条笔记必须链接到核实过的具体代码行。普通问答和讨论技能配置时不触发。

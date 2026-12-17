
#pragma once

#include <string>

#include "chat.h"

// 聊天模式的终端输入输出；命令解析由调用方负责。

// 输出提示符并刷新 stdout。
void TerminalPrintUserPrompt();
void TerminalPrintAssistantPrefix();

// 从 stdin 读取一行；EOF 或读取失败时返回空字符串。
std::string TerminalReadLine();

// 输出已解码的 token 文本，不换行、不刷新。
void TerminalPrintTokenText(const std::string& text);
void TerminalFlush();
void TerminalNewLine();

void TerminalPrintHelp();
void TerminalPrintStats(const ChatSession& session);
void TerminalPrintParams(const SamplingParams& params);
void TerminalPrintMessage(const std::string& msg);

#include "terminal.h"

#include <iomanip>
#include <iostream>
#include <sstream>

void TerminalPrintUserPrompt() {
    std::cout << "mini-llama > ";
    std::cout.flush();
}

std::string TerminalReadLine() {
    std::string line;
    if (std::getline(std::cin, line)) {
        return line;
    }
    return "";
}

void TerminalPrintAssistantPrefix() {
    std::cout << "assistant  > ";
    std::cout.flush();
}

void TerminalPrintTokenText(const std::string& text) {
    std::cout << text;
}

void TerminalFlush() {
    std::cout.flush();
}

void TerminalNewLine() {
    std::cout << "\n";
}

void TerminalPrintHelp() {
    std::cout << "Commands:\n"
              << "  /help    Show this help message\n"
              << "  /clear   Clear chat history and context\n"
              << "  /stats   Show session statistics\n"
              << "  /params  Show current sampling parameters\n"
              << "  /exit    Exit chat\n";
}

void TerminalPrintStats(const ChatSession& session) {
    std::ostringstream output;
    output << "Session stats:\n"
           << "  messages:           " << session.messages.size() << "\n"
           << "  context tokens:     " << session.token_history.size() << "\n"
           << "  total prompt tokens: " << session.total_prompt_tokens << "\n"
           << "  total generated:     " << session.total_generated_tokens << "\n"
           << "  total time:          " << std::fixed << std::setprecision(2)
           << session.total_time_ms << " ms\n"
           << "  tokens/s:            ";
    if (session.total_time_ms > 0.0) {
        output << session.total_generated_tokens * 1000.0 / session.total_time_ms;
    } else {
        output << "n/a";
    }
    output << "\n";
    std::cout << output.str();
}

void TerminalPrintParams(const SamplingParams& params) {
    std::ostringstream output;
    output << "Sampling params:\n"
           << "  temperature: " << params.temperature << "\n"
           << "  top_k:       " << params.top_k << "\n"
           << "  seed:        " << params.seed << "\n";
    std::cout << output.str();
}

void TerminalPrintMessage(const std::string& msg) {
    std::cout << msg << "\n";
}

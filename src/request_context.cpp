#include "request_context.h"
#include <chrono>
#include <cstdio>
#include <ctime>


static std::string FormatMilliseconds(double milliseconds) {
    const int length = std::snprintf(nullptr, 0, "%.3f", milliseconds);
    std::string buffer(static_cast<std::size_t>(length), '\0');
    std::snprintf(buffer.data(), buffer.size() + 1, "%.3f", milliseconds);
    return buffer;
}



std::size_t RequestContext::request_counter_ = 0;

const char* RequestContext::ToString(RequestMode mode) {
    switch (mode) {
        case RequestMode::Generate: return "generate";
        case RequestMode::Run: return "run";
    }
    return "unknown";
}

const char* RequestContext::ToString(BackendKind backend) {
    switch (backend) {
        case BackendKind::Cpu: return "cpu";
        case BackendKind::Cuda: return "cuda";
    }
    return "unknown";
}

const char* RequestContext::ToString(TraceEventType type) {
    switch (type) {
        case TraceEventType::model_load: return "model_load";
        case TraceEventType::quantize: return "quantize";
        case TraceEventType::prompt_build: return "prompt_build";
        case TraceEventType::tokenize: return "tokenize";
        case TraceEventType::prefill: return "prefill";
        case TraceEventType::decode: return "decode";
        case TraceEventType::sample: return "sample";
    }
    return "unknown";
}

void RequestContext::Start() {
    start_time_ = SteadyClock::now();
}

void RequestContext::Finish(){
    total_ms_ = ElapsedMS(start_time_);
}

void RequestContext::RecordEvent(TraceEventType type, double elapsed_ms, size_t tokens, const std::string& detail){
    events_.push_back({type, elapsed_ms, tokens, detail});
}

std::string RequestContext::NewTraceId(){
    const auto now = std::chrono::system_clock::now();
    const auto time = std::chrono::system_clock::to_time_t(now);
    const unsigned long long seq = ++request_counter_;
    std::tm tm_snapshot;
#if defined (_WIN32)
    localtime_s(&tm_snapshot, &time);
#else 
    localtime_r(&time, &tm_snapshot);
#endif
    char timestamp[32];
    std::strftime(timestamp, sizeof(timestamp), "%Y%m%d%H%M%S", &tm_snapshot);

    std::string sequence = std::to_string(seq);
    if (sequence.size() < 6) {
        sequence.insert(0, 6 - sequence.size(), '0');
    }
    return std::string("req_") + timestamp + "_" + sequence;
}
RequestContext::RequestContext(RequestMode mode, BackendKind backend, const std::string& model_path){
    trace_id_ = NewTraceId();
    mode_ = mode;
    backend_ = backend;
    model_path_ = model_path;
    Start();
}

std::string RequestContext::FormatRequestTraceSummary() const {
    std::string out = "trace summary: trace_id=" + trace_id_;
    out += std::string("\nmode=") + ToString(mode_);
    out += std::string("\nstatus=") + (error_.empty() ? "ok" : "error");
    out += std::string("\nbackend=") + ToString(backend_);
    out += "\nmodel=" + model_path_;
    out += "\nprompt_tokens=" + std::to_string(prompt_tokens_);
    out += "\nprefill_tokens=" + std::to_string(prefill_tokens_);
    out += "\ndecode_tokens=" + std::to_string(decode_tokens_);
    out += "\ngenerated_tokens=" + std::to_string(generated_tokens_);
    out += "\nmodel_load_ms=" + FormatMilliseconds(model_load_ms_);
    out += "\ntokenize_ms=" + FormatMilliseconds(tokenize_ms_);
    out += "\nprefill_ms=" + FormatMilliseconds(prefill_ms_);
    out += "\ndecode_ms=" + FormatMilliseconds(decode_ms_);
    out += "\nsample_ms=" + FormatMilliseconds(sample_ms_);
    out += "\ntotal_ms=" + FormatMilliseconds(total_ms_);
    if (!error_.empty()) {
        out += "\nerror=\"" + error_ + "\"";
    }
    return out;
}

std::vector<std::string> RequestContext::FormatRequestTraceEvents() const {
    std::vector<std::string> lines;
    lines.reserve(events_.size());
    for (const TraceEvent& event : events_) {
        std::string out = "trace event: trace_id=" + trace_id_;
        out += std::string("\nstage=") + ToString(event.type);
        out += "\ntokens=" + std::to_string(event.tokens);
        out += "\nelapsed_ms=" + FormatMilliseconds(event.elapsed_ms);
        if (!event.datail.empty()) {
            out += "\ndetail=\"" + event.datail + "\"";
        }
        lines.push_back(out);
    }
    return lines;
}

void RequestContext::ModelLoad(SteadyClock::time_point begin, std::string& model_path) {
    model_load_ms_ = ElapsedMS(begin);
    model_path_ = model_path;
    RecordEvent(TraceEventType::model_load, model_load_ms_, 0, model_path_);
}

void RequestContext::Quantize(SteadyClock::time_point begin, const std::string& detail) {
    const double elapsed_ms = ElapsedMS(begin);
    RecordEvent(TraceEventType::quantize, elapsed_ms, 0, detail);
}

    void RequestContext::BuildPrompt(SteadyClock::time_point begin, std::string prompt_text) {
    const double elapsed_ms = ElapsedMS(begin);
    RecordEvent(TraceEventType::prompt_build, elapsed_ms, 0, "");
}

void RequestContext::Tokenize(SteadyClock::time_point begin, size_t prompt_tokens,
                              const std::string& detail) {
    tokenize_ms_ = ElapsedMS(begin);
    prompt_tokens_ = prompt_tokens;
    RecordEvent(TraceEventType::tokenize, tokenize_ms_, prompt_tokens_, detail);
}

void RequestContext::Prefill(SteadyClock::time_point begin, size_t prefill_tokens,
                             const std::string& detail) {
    prefill_ms_ = ElapsedMS(begin);
    prefill_tokens_ = prefill_tokens;
    RecordEvent(TraceEventType::prefill, prefill_ms_, prefill_tokens_, detail);
}

void RequestContext::Decode(SteadyClock::time_point begin, size_t pos) {
    const double elapsed_ms = ElapsedMS(begin);
    RecordEvent(TraceEventType::decode, elapsed_ms, 1, "pos=" + std::to_string(pos));
    decode_ms_ += elapsed_ms;
}

void RequestContext::Sample(SteadyClock::time_point begin) {
    sample_ms_ += ElapsedMS(begin);
}

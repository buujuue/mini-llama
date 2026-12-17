#pragma once

#include <chrono>
#include <cstddef>
#include <ratio>
#include <string>
#include <vector>

#include "backend.h"

enum class RequestMode {
    Generate,
    Run,
};

enum class TraceEventType{
    model_load,
    quantize,
    prompt_build,
    tokenize,
    prefill,
    decode,
    sample,
};

struct TraceEvent{
    TraceEventType type;
    double elapsed_ms = 0.0;
    size_t tokens = 0;
    std::string datail;
};

using SteadyClock = std::chrono::steady_clock;

inline double ElapsedMS(SteadyClock::time_point begin) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - begin).count();
}

class RequestContext {
public:
    RequestContext(RequestMode mode, BackendKind backend, const std::string& model_path);
    void Finish();
    void RecordEvent(TraceEventType type, double elapsed_ms, size_t tokens,const std::string& detail); 
    void SetError(const std::string& message){error_ = message;}
    bool IsError() const {return !error_.empty();}
    const std::string& error() const {return error_;}
    std::string FormatRequestTraceSummary() const;
    std::vector<std::string> FormatRequestTraceEvents() const;
    void ModelLoad(SteadyClock::time_point begin, std::string& model_path);
    void Quantize(SteadyClock::time_point begin, const std::string& detail);
    void BuildPrompt(SteadyClock::time_point begin, std::string prompt_text);
    void Tokenize(SteadyClock::time_point begin, size_t prompt_tokens,
                  const std::string& detail);
    void Prefill(SteadyClock::time_point begin, size_t prefill_tokens,
                 const std::string& detail);
    void Decode(SteadyClock::time_point begin, size_t pos);
    void Sample(SteadyClock::time_point begin);
 
    
    size_t prompt_tokens_ = 0;
    size_t prefill_tokens_ = 0;
    size_t decode_tokens_ = 0;
    size_t generated_tokens_ = 0;

    double model_load_ms_ = 0.0;
    double tokenize_ms_ = 0.0;
    double prefill_ms_ = 0.0;
    double decode_ms_ = 0.0;
    double sample_ms_ = 0.0;

private: 
    static std::size_t request_counter_;

    std::string trace_id_;
    RequestMode mode_;
    BackendKind backend_;
    std::string model_path_;

    SteadyClock::time_point start_time_;
    double total_ms_ = 0.0;



    std::string error_;
    std::vector<TraceEvent> events_;

    static const char* ToString(RequestMode mode);
    static const char* ToString(BackendKind backend);
    static const char* ToString(TraceEventType type);

    std::string NewTraceId();
    void Start();
};

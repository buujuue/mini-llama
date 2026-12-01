// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "request_context.h"

namespace {

std::string SummaryValue(const std::string& summary, const std::string& key) {
    const std::string marker = key + "=";
    const auto field = summary.find(marker);
    if (field == std::string::npos) {
        return {};
    }
    const auto begin = field + marker.size();
    return summary.substr(begin, summary.find('\n', begin) - begin);
}

// 前三项移植自 references/mini-llama-cpp/tests/test_request_context.cc。
// 通过公开格式化结果验收私有状态，不直接访问或修改内部字段。
TEST(RequestContextTest, StartsWithTraceMetadata) {
    const RequestContext request(RequestMode::Generate, BackendKind::Cpu, "models/tiny");
    const std::string summary = request.FormatRequestTraceSummary();
    EXPECT_EQ(summary.find("trace summary: trace_id=req_"), 0u);
    EXPECT_EQ(SummaryValue(summary, "mode"), "generate");
    EXPECT_EQ(SummaryValue(summary, "backend"), "cpu");
    EXPECT_EQ(SummaryValue(summary, "model"), "models/tiny");
    EXPECT_EQ(SummaryValue(summary, "status"), "ok");
    EXPECT_FALSE(request.IsError());
    EXPECT_TRUE(request.FormatRequestTraceEvents().empty());
}

TEST(RequestContextTest, RecordsEventsAndError) {
    RequestContext request(RequestMode::Run, BackendKind::Cuda, "models/chat");
    request.RecordEvent(TraceEventType::tokenize, 1.25, 4, "prompt");
    request.SetError("boom");
    request.Finish();

    const std::string summary = request.FormatRequestTraceSummary();
    const std::string trace_id = SummaryValue(summary, "trace_id");
    EXPECT_TRUE(request.IsError());
    EXPECT_EQ(SummaryValue(summary, "mode"), "run");
    EXPECT_EQ(SummaryValue(summary, "backend"), "cuda");
    EXPECT_EQ(SummaryValue(summary, "model"), "models/chat");
    EXPECT_EQ(SummaryValue(summary, "status"), "error");
    EXPECT_NE(summary.find("\nerror=\"boom\""), std::string::npos);
    ASSERT_FALSE(SummaryValue(summary, "total_ms").empty());
    EXPECT_GE(std::stod(SummaryValue(summary, "total_ms")), 0.0);
    const std::vector<std::string> events = request.FormatRequestTraceEvents();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0], "trace event: trace_id=" + trace_id
                        + "\nstage=tokenize\ntokens=4\nelapsed_ms=1.250\ndetail=\"prompt\"");
}

TEST(RequestContextTest, TraceFormattingIncludesStableFields) {
    RequestContext request(RequestMode::Generate, BackendKind::Cpu, "models/tiny");
    request.RecordEvent(TraceEventType::prefill, 3.0, 3, "batch");
    const std::string summary = request.FormatRequestTraceSummary();
    const std::string trace_id = SummaryValue(summary, "trace_id");

    EXPECT_EQ(summary, "trace summary: trace_id=" + trace_id
                       + "\nmode=generate\nstatus=ok\nbackend=cpu\nmodel=models/tiny"
                         "\nprompt_tokens=0\nprefill_tokens=0\ndecode_tokens=0\ngenerated_tokens=0"
                         "\nmodel_load_ms=0.000\ntokenize_ms=0.000\nprefill_ms=0.000"
                         "\ndecode_ms=0.000\nsample_ms=0.000\ntotal_ms=0.000");
    const std::vector<std::string> events = request.FormatRequestTraceEvents();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0], "trace event: trace_id=" + trace_id
                        + "\nstage=prefill\ntokens=3\nelapsed_ms=3.000\ndetail=\"batch\"");
}

TEST(RequestContextTest, PrefillRecordsTimingAndTokenCount) {
    for (const char* detail : {"batch", "step_dump"}) {
        SCOPED_TRACE(detail);
        RequestContext request(RequestMode::Generate, BackendKind::Cpu, "model");
        const auto begin = RequestClock::now() - std::chrono::milliseconds(2);
        request.Prefill(begin, 3, detail);

        const auto summary = request.FormatRequestTraceSummary();
        EXPECT_EQ(SummaryValue(summary, "prefill_tokens"), "3");
        const auto elapsed_ms = SummaryValue(summary, "prefill_ms");
        ASSERT_FALSE(elapsed_ms.empty());
        EXPECT_GE(std::stod(elapsed_ms), 2.0);

        const auto events = request.FormatRequestTraceEvents();
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events[0], "trace event: trace_id=" + SummaryValue(summary, "trace_id")
                            + "\nstage=prefill\ntokens=3\nelapsed_ms=" + elapsed_ms
                            + "\ndetail=\"" + detail + "\"");
    }
}

TEST(RequestContextTest, DecodeAccumulatesTimeAndRecordsPositions) {
    RequestContext request(RequestMode::Generate, BackendKind::Cpu, "model");
    request.Decode(RequestClock::now() - std::chrono::milliseconds(2), 5);
    request.Decode(RequestClock::now() - std::chrono::milliseconds(2), 6);

    const auto summary = request.FormatRequestTraceSummary();
    const auto events = request.FormatRequestTraceEvents();
    ASSERT_EQ(events.size(), 2u);
    const auto trace_id = SummaryValue(summary, "trace_id");
    double event_total_ms = 0.0;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto elapsed = SummaryValue(events[i], "elapsed_ms");
        ASSERT_FALSE(elapsed.empty());
        const double elapsed_ms = std::stod(elapsed);
        EXPECT_GE(elapsed_ms, 2.0);
        event_total_ms += elapsed_ms;
        EXPECT_EQ(events[i], "trace event: trace_id=" + trace_id
                            + "\nstage=decode\ntokens=1\nelapsed_ms=" + elapsed
                            + "\ndetail=\"pos=" + std::to_string(5 + i) + "\"");
    }
    // 事件和摘要各自保留三位小数。
    EXPECT_NEAR(std::stod(SummaryValue(summary, "decode_ms")), event_total_ms, 0.002);
}

TEST(RequestContextTest, SampleAccumulatesElapsedTime) {
    RequestContext request(RequestMode::Generate, BackendKind::Cpu, "model");
    request.Sample(RequestClock::now() - std::chrono::milliseconds(3));
    const double first_ms =
        std::stod(SummaryValue(request.FormatRequestTraceSummary(), "sample_ms"));
    EXPECT_GE(first_ms, 3.0);

    request.Sample(RequestClock::now() - std::chrono::milliseconds(2));
    const double total_ms =
        std::stod(SummaryValue(request.FormatRequestTraceSummary(), "sample_ms"));
    // 摘要保留三位小数。
    EXPECT_GE(total_ms - first_ms, 1.999);
}

TEST(RequestContextTest, SequentialRequestsHaveDistinctTraceIds) {
    const RequestContext first(RequestMode::Generate, BackendKind::Cpu, "model");
    const RequestContext second(RequestMode::Generate, BackendKind::Cpu, "model");
    const auto first_id = SummaryValue(first.FormatRequestTraceSummary(), "trace_id");
    const auto second_id = SummaryValue(second.FormatRequestTraceSummary(), "trace_id");
    EXPECT_NE(first_id, second_id);
    ASSERT_NE(first_id.find_last_of('_'), std::string::npos);
    ASSERT_NE(second_id.find_last_of('_'), std::string::npos);
    EXPECT_EQ(std::stoull(second_id.substr(second_id.find_last_of('_') + 1)),
              std::stoull(first_id.substr(first_id.find_last_of('_') + 1)) + 1);
}

TEST(RequestContextTest, EventsPreserveStageOrderAndOmitEmptyDetail) {
    RequestContext request(RequestMode::Generate, BackendKind::Cpu, "model");
    const std::vector<TraceEventType> types{
        TraceEventType::model_load, TraceEventType::quantize, TraceEventType::prompt_build,
        TraceEventType::tokenize, TraceEventType::prefill, TraceEventType::decode,
        TraceEventType::sample};
    const std::vector<std::string> names{
        "model_load", "quantize", "prompt_build", "tokenize", "prefill", "decode", "sample"};
    for (const auto type : types) {
        request.RecordEvent(type, 1.23456, 0, "");
    }
    const auto trace_id = SummaryValue(request.FormatRequestTraceSummary(), "trace_id");
    const auto events = request.FormatRequestTraceEvents();
    ASSERT_EQ(events.size(), names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        SCOPED_TRACE(names[i]);
        EXPECT_EQ(events[i], "trace event: trace_id=" + trace_id + "\nstage=" + names[i]
                            + "\ntokens=0\nelapsed_ms=1.235");
    }
}

TEST(RequestContextTest, FinishMeasuresElapsedTimeFromConstruction) {
    const auto begin = RequestClock::now();
    RequestContext request(RequestMode::Run, BackendKind::Cpu, "model");
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    request.Finish();
    const double upper_ms =
        std::chrono::duration<double, std::milli>(RequestClock::now() - begin).count();
    const auto total = SummaryValue(request.FormatRequestTraceSummary(), "total_ms");
    ASSERT_FALSE(total.empty());
    const double total_ms = std::stod(total);
    EXPECT_GE(total_ms, 2.0);
    EXPECT_LE(total_ms, upper_ms + 0.001);
}

TEST(RequestContextTest, ErrorCanBeReplacedAndCleared) {
    RequestContext request(RequestMode::Run, BackendKind::Cpu, "model");
    const RequestContext& view = request;
    request.SetError("first error");
    request.SetError("latest error");
    EXPECT_TRUE(view.IsError());
    const auto summary = view.FormatRequestTraceSummary();
    EXPECT_NE(summary.find("\nerror=\"latest error\""), std::string::npos);
    EXPECT_EQ(summary.find("first error"), std::string::npos);

    request.SetError("");
    EXPECT_FALSE(view.IsError());
    const auto cleared = view.FormatRequestTraceSummary();
    EXPECT_EQ(SummaryValue(cleared, "status"), "ok");
    EXPECT_EQ(cleared.find("\nerror="), std::string::npos);
}

} // namespace

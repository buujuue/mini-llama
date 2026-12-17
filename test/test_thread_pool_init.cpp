#include "thread_pool.h"

#include <gtest/gtest.h>

#include <thread>

TEST(ThreadPoolInitTest, UsesHardwareCountWhenOmittedOrZero) {
    auto* pool = ThreadPool::Instance();
    const auto hardware = std::thread::hardware_concurrency();
    const auto expected = hardware == 0 ? 4u : hardware;
    pool->Init();
    EXPECT_EQ(pool->GetThreadCount(), expected);
    pool->Init(1);
    pool->Init(0);
    EXPECT_EQ(pool->GetThreadCount(), expected);
}

TEST(ThreadPoolInitTest, SingleThreadRunsInline) {
    auto* pool = ThreadPool::Instance();
    pool->Init(1);
    const auto caller = std::this_thread::get_id();
    int calls = 0;
    pool->ParallelFor(1024, [&](size_t begin, size_t end) {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        EXPECT_EQ(begin, 0u);
        EXPECT_EQ(end, 1024u);
        ++calls;
    });
    EXPECT_EQ(calls, 1);
}

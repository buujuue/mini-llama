#include "thread_pool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>

TEST(ThreadPoolTest, UsesHardwareCountWhenOmittedOrZero) {
    const auto hardware = std::thread::hardware_concurrency();
    const auto expected = hardware == 0 ? 4u : hardware;
    ThreadPool automatic;
    ThreadPool zero(0);
    EXPECT_EQ(automatic.GetThreadCount(), expected);
    EXPECT_EQ(zero.GetThreadCount(), expected);
}

TEST(ThreadPoolTest, EmptySmallAndSingleThread) {
    ThreadPool pool(3);
    pool.ParallelFor(0, [](size_t, size_t) { FAIL(); });
    const auto caller = std::this_thread::get_id();
    auto check_inline = [&](ThreadPool& target, size_t n) {
        int calls = 0;
        target.ParallelFor(n, [&](size_t begin, size_t end) {
            EXPECT_EQ(std::this_thread::get_id(), caller);
            EXPECT_EQ(begin, 0u);
            EXPECT_EQ(end, n);
            ++calls;
        });
        EXPECT_EQ(calls, 1);
    };
    check_inline(pool, 47);
    ThreadPool single(1);
    check_inline(single, 1024);
}

TEST(ThreadPoolTest, SplitsRemainderAndReusesWorkers) {
    ThreadPool pool(3);
    const auto caller = std::this_thread::get_id();
    for (int round = 0; round < 2; ++round) {
        std::atomic<int> started{0};
        std::promise<void> ready;
        auto gate = ready.get_future().share();
        std::vector<int> result(50);
        pool.ParallelFor(50, [&](size_t begin, size_t end) {
            // 三个区间都开始后才放行，确保每个工作线程都参与两轮。
            if (++started == 3) ready.set_value();
            gate.wait();
            thread_local int visits = 0;
            EXPECT_EQ(visits++, round);
            EXPECT_NE(std::this_thread::get_id(), caller);
            for (size_t i = begin; i < end; ++i) result.at(i) = static_cast<int>(end);
        });
        for (size_t i = 0; i < result.size(); ++i) {
            EXPECT_EQ(result[i], i < 17 ? 17 : i < 34 ? 34 : 50);
        }
    }
}

TEST(ThreadPoolTest, WaitsForOtherTasksBeforeRethrowing) {
    ThreadPool pool(3);
    std::atomic<int> completed{0};
    EXPECT_THROW(pool.ParallelFor(48, [&](size_t begin, size_t) {
        if (begin == 0) throw std::runtime_error("worker error");
        ++completed;
    }), std::runtime_error);
    EXPECT_EQ(completed.load(), 2);
    pool.ParallelFor(48, [&](size_t, size_t) { ++completed; });
    EXPECT_EQ(completed.load(), 5);
}

TEST(ThreadPoolTest, NestedCallsRunInline) {
    ThreadPool pool(3);
    std::atomic<int> calls{0};
    pool.ParallelFor(48, [&](size_t, size_t) {
        const auto worker = std::this_thread::get_id();
        pool.ParallelFor(96, [&](size_t begin, size_t end) {
            EXPECT_EQ(std::this_thread::get_id(), worker);
            EXPECT_EQ(end - begin, 96u);
            ++calls;
        });
    });
    EXPECT_EQ(calls.load(), 3);
}

TEST(ThreadPoolTest, ExplicitCountsAreIndependent) {
    ThreadPool three(3);
    ThreadPool two(2);
    EXPECT_EQ(three.GetThreadCount(), 3u);
    EXPECT_EQ(two.GetThreadCount(), 2u);
    std::atomic<int> calls{0};
    three.ParallelFor(96, [&](size_t, size_t) { ++calls; });
    EXPECT_EQ(calls.load(), 3);
    two.ParallelFor(96, [&](size_t, size_t) { ++calls; });
    EXPECT_EQ(calls.load(), 5);
}

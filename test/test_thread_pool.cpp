#include "thread_pool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>

class ThreadPoolTest : public testing::Test {
protected:
    ThreadPool& pool = *ThreadPool::Instance();

    void SetUp() override { pool.Init(3); }
};

TEST_F(ThreadPoolTest, EmptyAndSmallRangesRunInline) {
    pool.ParallelFor(0, [](size_t, size_t) { FAIL(); });
    const auto caller = std::this_thread::get_id();
    int calls = 0;
    pool.ParallelFor(31, [&](size_t begin, size_t end) {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        EXPECT_EQ(begin, 0u);
        EXPECT_EQ(end, 31u);
        ++calls;
    });
    EXPECT_EQ(calls, 1);
}

TEST_F(ThreadPoolTest, UsesTwoChunksWhenThreeWouldBeTooSmall) {
    const auto caller = std::this_thread::get_id();
    for (size_t n : {32u, 47u}) {
        SCOPED_TRACE(n);
        const size_t split = (n + 1) / 2;
        std::atomic<int> first{0}, second{0};
        pool.ParallelFor(n, [&](size_t begin, size_t end) {
            EXPECT_NE(std::this_thread::get_id(), caller);
            if (begin == 0) {
                EXPECT_EQ(end, split);
                ++first;
            } else {
                EXPECT_EQ(begin, split);
                EXPECT_EQ(end, n);
                ++second;
            }
        });
        EXPECT_EQ(first.load(), 1);
        EXPECT_EQ(second.load(), 1);
        EXPECT_EQ(pool.GetThreadCount(), 3u);
    }
}

TEST_F(ThreadPoolTest, SplitsRemainderAndReusesWorkers) {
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
            EXPECT_EQ(visits++ % 2, round);
            EXPECT_NE(std::this_thread::get_id(), caller);
            for (size_t i = begin; i < end; ++i) result.at(i) = static_cast<int>(end);
        });
        for (size_t i = 0; i < result.size(); ++i) {
            EXPECT_EQ(result[i], i < 17 ? 17 : i < 34 ? 34 : 50);
        }
    }
}

TEST_F(ThreadPoolTest, WaitsForOtherTasksBeforeRethrowing) {
    std::atomic<int> completed{0};
    EXPECT_THROW(pool.ParallelFor(48, [&](size_t begin, size_t) {
        if (begin == 0) throw std::runtime_error("worker error");
        ++completed;
    }), std::runtime_error);
    EXPECT_EQ(completed.load(), 2);
    pool.ParallelFor(48, [&](size_t, size_t) { ++completed; });
    EXPECT_EQ(completed.load(), 5);
}

TEST_F(ThreadPoolTest, NestedCallsRunInline) {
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

TEST_F(ThreadPoolTest, SharesInstanceAndKeepsWorkerCount) {
    EXPECT_EQ(ThreadPool::Instance(), &pool);
    pool.AddTask(std::packaged_task<void()>([this] {
        EXPECT_EQ(ThreadPool::Instance(), &pool);
    })).get();
    EXPECT_NO_THROW(pool.Init(3));
    EXPECT_THROW(pool.Init(2), std::logic_error);
    EXPECT_EQ(pool.GetThreadCount(), 3u);
}

TEST_F(ThreadPoolTest, FreeFunctionsUseConfiguredPool) {
    const auto caller = std::this_thread::get_id();
    auto done = AddTask([caller] { EXPECT_NE(std::this_thread::get_id(), caller); });
    done.get();
    EXPECT_THROW(pool.Init(2), std::logic_error);

    std::atomic<int> calls{0};
    ParallelFor(48, [&](size_t begin, size_t end) {
        EXPECT_EQ(end - begin, 16u);
        ++calls;
    });
    EXPECT_EQ(calls.load(), 3);
}

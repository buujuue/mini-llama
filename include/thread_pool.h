#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

// 沿用 MyWebServer 的任务队列和条件变量。线程由池持有，退出时统一回收。
class ThreadPool {
public:
    // 构造时确定线程数。省略或传 0 时使用硬件并发数，查询失败时用 4。
    explicit ThreadPool(std::size_t count = 0);
    ~ThreadPool();

    std::size_t GetThreadCount() const noexcept { return thread_count_; }
    std::future<void> AddTask(std::packaged_task<void()> task);

    // 同步处理 [0, n)，各区间互不重叠。回调需允许并发调用。
    // 小任务和工作线程中的嵌套调用直接串行执行。所有已提交任务完成后再传播异常。
    void ParallelFor(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

private:
    void ThreadWork();
    void Stop();

    std::size_t thread_count_;
    std::mutex mutex_;
    std::condition_variable ready_;
    bool closing_ = false;
    std::queue<std::packaged_task<void()>> tasks_;
    std::vector<std::thread> workers_;
};

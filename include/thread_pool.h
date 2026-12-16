#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

// 沿用 MyWebServer 的任务队列和条件变量。线程由池持有，退出时统一回收。
class ThreadPool {
public:
    static ThreadPool* Instance();
    // 首次提交任务前可配置线程数。0 表示硬件并发数，查询失败时用 4。
    // 工作线程启动后仅允许重复设置相同的线程数。
    void Init(std::size_t count = 0);

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    std::size_t GetThreadCount() const;
    std::future<void> AddTask(std::packaged_task<void()> task);

    // 同步处理 [0, n)，各区间互不重叠。回调需允许并发调用。
    // 小任务和工作线程中的嵌套调用直接串行执行。所有已提交任务完成后再传播异常。
    void ParallelFor(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

private:
    ThreadPool();
    ~ThreadPool();
    void ThreadWork();
    void Stop();

    std::size_t thread_count_;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    bool closing_ = false;
    std::queue<std::packaged_task<void()>> tasks_;
    std::vector<std::thread> workers_;
};

// 直接向默认线程池提交无参任务，调用 get() 可等待完成并接收异常。
template <typename F>
std::future<void> AddTask(F&& fn) {
    return ThreadPool::Instance()->AddTask(std::packaged_task<void()>(std::forward<F>(fn)));
}

// 使用默认线程池同步处理 [0, n)。
inline void ParallelFor(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn) {
    ThreadPool::Instance()->ParallelFor(n, fn);
}

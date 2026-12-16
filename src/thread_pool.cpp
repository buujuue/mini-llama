#include "thread_pool.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

static thread_local bool is_worker = false;

ThreadPool* ThreadPool::Instance() {
    static ThreadPool pool;
    return &pool;
}

ThreadPool::ThreadPool() { Init(); }

void ThreadPool::Init(size_t count) {
    if (count == 0) {
        count = std::thread::hardware_concurrency();
        if (count == 0) count = 4;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!workers_.empty() && count != thread_count_) {
        throw std::logic_error("Cannot change thread count after workers have started");
    }
    thread_count_ = count;
}

size_t ThreadPool::GetThreadCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return thread_count_;
}

ThreadPool::~ThreadPool() { Stop(); }

std::future<void> ThreadPool::AddTask(std::packaged_task<void()> task) {
    auto done = task.get_future();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // 首次提交时启动工作线程，后续任务复用它们。
        if (workers_.empty()) workers_.reserve(thread_count_);
        while (workers_.size() < thread_count_) {
            workers_.emplace_back(&ThreadPool::ThreadWork, this);
        }
        tasks_.push(std::move(task));
    }
    ready_.notify_one();
    return done;
}

void ThreadPool::ThreadWork() {
    is_worker = true;
    while (true) {
        std::packaged_task<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [this] { return closing_ || !tasks_.empty(); });
            if (tasks_.empty()) return;
            task = std::move(tasks_.front());
            tasks_.pop();
        }
        task();
    }
}

void ThreadPool::Stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closing_ = true;
    }
    ready_.notify_all();
    for (auto& worker : workers_) worker.join();
}

void ThreadPool::ParallelFor(size_t n, const std::function<void(size_t, size_t)>& fn) {
    if (n == 0) return;

    constexpr size_t kMinChunk = 16;
    // 只调整本次提交的任务数，线程池大小保持不变。
    const size_t count = std::min(GetThreadCount(), std::max(size_t{1}, n / kMinChunk));
    // 工作线程串行处理嵌套调用，避免所有线程都在等待子任务。
    if (is_worker || count == 1) {
        fn(0, n);
        return;
    }

    const size_t chunk = n / count;
    const size_t remainder = n % count;
    std::vector<std::future<void>> futures;
    futures.reserve(count);
    std::exception_ptr error;
    try {
        size_t begin = 0;
        for (size_t i = 0; i < count; ++i) {
            const size_t end = begin + chunk + (i < remainder ? 1 : 0);
            std::packaged_task<void()> task([&fn, begin, end] { fn(begin, end); });
            futures.push_back(AddTask(std::move(task)));
            begin = end;
        }
    } catch (...) {
        error = std::current_exception();
    }

    // 提交或计算失败时也要等完本批任务，确保回调引用的局部变量仍然有效。
    for (auto& done : futures) {
        try {
            done.get();
        } catch (...) {
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}

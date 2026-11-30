#include "parallel.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>

namespace ed {

int worker_count(int tasks, int threads)
{
    if (tasks <= 1) return 1;
    const int hardware = static_cast<int>(std::thread::hardware_concurrency());
    const int wanted = threads > 0 ? threads : (hardware > 0 ? hardware : 1);
    return std::max(1, std::min(wanted, tasks));
}

void parallel_ranges(int tasks, const std::function<void(int, int)>& body, int threads)
{
    const int workers = worker_count(tasks, threads);
    if (workers <= 1) {
        body(0, tasks);
        return;
    }
    // A throw inside a std::thread body would call std::terminate: catch it there,
    // keep the first one, and rethrow it on the caller's thread once every worker
    // has been joined, so a Python exception raised by the body reaches Python.
    std::mutex failure_mutex;
    std::exception_ptr failure;
    // contiguous ranges, one per worker: the pieces are equal-sized, so there is
    // nothing for a work queue to balance
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workers));
    for (int worker = 0; worker < workers; ++worker) {
        const int begin = static_cast<int>(static_cast<long long>(tasks) * worker / workers);
        const int end = static_cast<int>(static_cast<long long>(tasks) * (worker + 1) / workers);
        pool.emplace_back([&body, &failure_mutex, &failure, begin, end]() {
            try {
                body(begin, end);
            } catch (...) {
                std::lock_guard<std::mutex> lock(failure_mutex);
                if (!failure) failure = std::current_exception();
            }
        });
    }
    for (std::thread& thread : pool) thread.join();
    if (failure) std::rethrow_exception(failure);
}

Workers::Workers(int threads)
{
    const int wanted = worker_count(1 << 30, threads);   // the hardware thread count
    for (int index = 1; index < wanted; ++index) threads_.emplace_back([this, index]() { work(index); });
}

Workers::~Workers()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    for (std::thread& thread : threads_) thread.join();
}

void Workers::run(int tasks, const std::function<void(int, int, int)>& body)
{
    const int workers = std::min(size(), std::max(1, tasks));
    if (workers <= 1) {
        body(0, 0, tasks);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        body_ = &body;
        tasks_ = tasks;
        ranges_ = workers;                            // fixed until the next generation
        pending_ = workers - 1;                       // the caller takes range zero
        failure_ = nullptr;
        ++generation_;
    }
    wake_.notify_all();
    // the caller's own range runs here; a throw does not leave the pool halfway
    // through a generation, it is rethrown once the workers are done
    std::exception_ptr failure;
    try {
        body(0, 0, static_cast<int>(static_cast<long long>(tasks) / workers));
    } catch (...) {
        failure = std::current_exception();
    }
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this]() { return pending_ == 0; });
        body_ = nullptr;
        if (!failure_) failure_ = std::move(failure);
        failure = std::move(failure_);
        failure_ = nullptr;
    }
    if (failure) std::rethrow_exception(failure);
}

void Workers::work(int index)
{
    int served = 0;
    while (true) {
        int begin = 0;
        int end = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&]() { return stopping_ || generation_ != served; });
            if (stopping_) return;
            served = generation_;
            // ranges_ is read, never recomputed from a count the other workers are
            // changing: that is what made a late worker take a different split and
            // skip its decrement
            if (index >= ranges_) continue;           // fewer ranges than workers
            begin = static_cast<int>(static_cast<long long>(tasks_) * index / ranges_);
            end = static_cast<int>(static_cast<long long>(tasks_) * (index + 1) / ranges_);
        }
        // the body runs outside the lock, otherwise the workers would take turns
        std::exception_ptr failure;
        try {
            (*body_)(index, begin, end);
        } catch (...) {
            failure = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (failure && !failure_) failure_ = std::move(failure);
            --pending_;
        }
        done_.notify_one();
    }
}

}  // namespace ed

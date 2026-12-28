// Threads inside a kernel. Off unless SLAMFOUNDRY_THREADS asks for them, because many jobs run one process on each core already. The
// work is cut into chunks whose size does not depend on the number of threads, and the partial sums of the chunks are added in their
// order, so any number of threads gives the same bits. The threads stay and sleep between two calls: starting them costs more than
// a small kernel takes.
//
//     const threads::Team team;                        // with the interpreter lock held
//     team.chunks(n, 256, [&](int64_t chunk, int64_t from, int64_t to) { ... });      // without it
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace threads {

class Pool {
    using Job = std::function<void(int64_t)>;
    std::mutex one, m;                                  // one: a second call at the same time does its work alone
    std::condition_variable start, stop;
    const Job *job = nullptr;
    std::exception_ptr error;                           // the first one thrown in a chunk, handed on to the caller
    std::atomic<int64_t> next{0};
    int64_t count = 0;
    uint64_t round = 0;
    int helpers = 0, seats = 0, busy = 0;

    void work(const Job &f) {
        try {
            for (int64_t c; (c = next.fetch_add(1)) < count;) f(c);
        } catch (...) {
            std::lock_guard<std::mutex> lock(m);
            if (!error) error = std::current_exception();
        }
    }

    void help() {
        std::unique_lock<std::mutex> lock(m);
        for (uint64_t seen = 0;;) {
            start.wait(lock, [&] { return job && seats > 0 && round != seen; });
            seen = round, --seats, ++busy;
            const Job &f = *job;
            lock.unlock();
            work(f);
            lock.lock();
            if (--busy == 0) stop.notify_one();
        }
    }

public:
    void run(int64_t chunks, int threads, const Job &f) {
        std::unique_lock<std::mutex> alone(one, std::defer_lock);
        if (threads < 2 || chunks < 2 || !alone.try_lock()) {
            for (int64_t c = 0; c < chunks; ++c) f(c);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m);
            seats = int(std::min<int64_t>(threads, chunks)) - 1;
            try {
                for (; helpers < seats; ++helpers) std::thread([this] { help(); }).detach();
            } catch (const std::system_error &) {}      // the system gives no more: those there are do it, or the caller alone
            job = &f, count = chunks, next = 0, ++round;
        }
        start.notify_all();
        work(f);
        std::unique_lock<std::mutex> lock(m);
        job = nullptr;                                  // who has not come by now is not waited for
        stop.wait(lock, [&] { return busy == 0; });
        if (std::exception_ptr e = std::exchange(error, nullptr)) std::rethrow_exception(e);
    }
};

class Team {
    Pool *pool = nullptr;
    int threads = 1;

public:
    Team() {
        if (const char *s = std::getenv("SLAMFOUNDRY_THREADS")) threads = int(std::min(64L, std::max(1L, std::strtol(s, nullptr, 10))));
        if (threads == 1) return;
        static Pool *made = nullptr;                    // never destroyed: its threads sleep until the process ends
        static long owner = 0;
#ifdef _WIN32
        const long me = 1;
#else
        const long me = getpid();                       // a fork has the pool, but not its threads
#endif
        if (owner != me) made = new Pool, owner = me;
        pool = made;
    }

    int size() const { return threads; }

    template <class F> void chunks(int64_t n, int64_t size, F &&f) const {
        const auto part = [&](int64_t c) { f(c, c * size, std::min(n, (c + 1) * size)); };
        const int64_t count = (n + size - 1) / size;
        if (pool) pool->run(count, threads, part);
        else for (int64_t c = 0; c < count; ++c) part(c);
    }
};

}  // namespace threads

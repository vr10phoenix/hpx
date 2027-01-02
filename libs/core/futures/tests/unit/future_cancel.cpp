//  Copyright (c) 2026 P Vardhan Reddy
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/errors.hpp>
#include <hpx/modules/futures.hpp>
#include <hpx/modules/synchronization.hpp>
#include <hpx/modules/testing.hpp>
#include <hpx/modules/threading_base.hpp>
#include <hpx/modules/type_support.hpp>

#include <atomic>
#include <chrono>
#include <exception>

namespace {

    template <typename Future>
    void expect_error(Future& f, hpx::error expected)
    {
        bool caught = false;
        try
        {
            f.get();
        }
        catch (hpx::exception const& e)
        {
            caught = (e.get_error() == expected);
        }
        HPX_TEST(caught);
    }

    // 1. Canceling an unstarted continuation must not self-deadlock on mtx_,
    //    and completing the predecessor afterward must not terminate via
    //    task_already_started inside run_on_completed().
    void test_cancel_unstarted_continuation()
    {
        hpx::promise<int> p;
        hpx::future<int> f1 = p.get_future();

        std::atomic<bool> cont_ran{false};
        hpx::future<int> f2 = f1.then([&cont_ran](hpx::future<int> f) {
            cont_ran.store(true, std::memory_order_relaxed);
            return f.get() + 1;
        });

        auto state = hpx::traits::detail::get_shared_state(f2);
        HPX_TEST(state->cancelable());
        state->cancel();

        HPX_TEST(f2.is_ready());
        HPX_TEST(f2.has_exception());
        expect_error(f2, hpx::error::future_cancelled);

        p.set_value(41);
        HPX_TEST(!cont_ran.load(std::memory_order_relaxed));
    }

    // 2. Concurrent cancellation of an unstarted continuation must not throw
    //    future_can_not_be_cancelled to the second canceller.
    void test_concurrent_cancel_unstarted_continuation()
    {
        for (int i = 0; i != 50; ++i)
        {
            hpx::promise<int> p;
            hpx::future<int> f1 = p.get_future();
            hpx::future<int> f2 =
                f1.then([](hpx::future<int> f) { return f.get() + 1; });

            auto state = hpx::traits::detail::get_shared_state(f2);
            hpx::lcos::local::latch start(2);

            auto cancel_fn = [&]() {
                start.arrive_and_wait();
                state->cancel();
            };

            hpx::future<void> c1 = hpx::async(cancel_fn);
            hpx::future<void> c2 = hpx::async(cancel_fn);

            c1.get();
            c2.get();

            HPX_TEST(f2.is_ready());
            expect_error(f2, hpx::error::future_cancelled);
            p.set_value(1);
        }
    }

    // 3. Canceling an unstarted cancelable_task_base must complete the future
    //    with future_cancelled without throwing thread_interrupted into caller.
    void test_cancel_unstarted_task()
    {
        std::atomic<bool> task_ran{false};
        hpx::lcos::local::futures_factory<int(), true> factory([&task_ran]() {
            task_ran.store(true, std::memory_order_relaxed);
            return 42;
        });

        hpx::future<int> f = factory.get_future();
        auto state = hpx::traits::detail::get_shared_state(f);
        HPX_TEST(state->cancelable());

        state->cancel();

        HPX_TEST(f.is_ready());
        HPX_TEST(f.has_exception());
        expect_error(f, hpx::error::future_cancelled);
        HPX_TEST(!task_ran.load(std::memory_order_relaxed));
    }

    // 4. When a cancelable task has been started via factory() on the current
    //    thread (no reset_id), cancel() must throw future_can_not_be_cancelled
    //    WITHOUT poisoning the shared state.
    void test_cancel_not_cancellable_does_not_poison_future()
    {
        hpx::lcos::local::latch entered(1);
        hpx::lcos::local::latch release(1);

        hpx::lcos::local::futures_factory<int(), true> factory([&]() {
            entered.count_down(1);
            release.wait();
            return 99;
        });

        hpx::future<int> f = factory.get_future();
        auto state = hpx::traits::detail::get_shared_state(f);

        hpx::future<void> runner = hpx::async([&factory]() { factory(); });
        entered.wait();

        bool threw_cannot_cancel = false;
        try
        {
            state->cancel();
        }
        catch (hpx::exception const& e)
        {
            threw_cannot_cancel =
                (e.get_error() == hpx::error::future_can_not_be_cancelled);
        }
        HPX_TEST(threw_cannot_cancel);
        HPX_TEST(!f.is_ready());

        release.count_down(1);
        runner.get();

        HPX_TEST(f.is_ready());
        HPX_TEST(f.has_value());
        HPX_TEST_EQ(f.get(), 99);
    }

    // 5. Canceling a running cancelable_task_base posted via futures_factory
    //    must interrupt the worker, always store future_cancelled, and not
    //    terminate when noexcept do_run() unwinds.
    void test_cancel_running_task()
    {
        hpx::lcos::local::latch entered(1);
        hpx::lcos::local::latch exited(1);
        hpx::lcos::local::futures_factory<int(), true> factory([&]() {
            auto on_exit = hpx::experimental::scope_exit(
                [&exited]() noexcept { exited.count_down(1); });
            entered.count_down(1);
            for (int i = 0; i != 1000; ++i)
            {
                hpx::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return 7;
        });

        hpx::future<int> f = factory.get_future();
        factory.post();
        entered.wait();

        auto state = hpx::traits::detail::get_shared_state(f);
        state->cancel();

        HPX_TEST(f.is_ready());
        HPX_TEST(f.has_exception());
        expect_error(f, hpx::error::future_cancelled);

        exited.wait();
    }

    // 6. Canceling a running task while it is already storing its result
    //    (constructing) must NOT interrupt the worker or any inline
    //    continuation attached to it.
    struct synchronized_value
    {
        int value = 0;
        hpx::lcos::local::latch* in_constructing = nullptr;
        hpx::lcos::local::latch* cancel_done = nullptr;

        synchronized_value(
            int v, hpx::lcos::local::latch* ic, hpx::lcos::local::latch* cd)
          : value(v)
          , in_constructing(ic)
          , cancel_done(cd)
        {
        }

        synchronized_value(synchronized_value&& other)
          : value(other.value)
        {
            auto* ic = other.in_constructing;
            auto* cd = other.cancel_done;
            other.in_constructing = nullptr;
            other.cancel_done = nullptr;
            if (ic != nullptr)
            {
                ic->count_down(1);
                cd->wait();
            }
        }

        synchronized_value(synchronized_value const&) = delete;
        synchronized_value& operator=(synchronized_value const&) = delete;
        synchronized_value& operator=(synchronized_value&&) = delete;
    };

    void test_cancel_while_completing_does_not_interrupt_inline_continuation()
    {
        hpx::lcos::local::latch in_constructing(1);
        hpx::lcos::local::latch cancel_done(1);
        std::atomic<bool> cont_interrupted{false};
        std::atomic<bool> cont_ran{false};

        hpx::lcos::local::futures_factory<synchronized_value(), true> factory(
            [&]() {
                return synchronized_value(42, &in_constructing, &cancel_done);
            });

        hpx::future<synchronized_value> f = factory.get_future();
        auto state = hpx::traits::detail::get_shared_state(f);

        factory.post();

        // Wait until the worker has claimed the shared state (constructing)
        // and is constructing the result in storage_.
        in_constructing.wait();

        // Attach the inline continuation while the worker is in 'constructing'
        // (started_ is already true and state_ is not ready yet).
        hpx::future<int> cont = f.then(
            hpx::launch::sync, [&](hpx::future<synchronized_value> prev) {
                cont_ran.store(true, std::memory_order_relaxed);
                try
                {
                    hpx::this_thread::interruption_point();
                    hpx::this_thread::yield();
                }
                catch (hpx::thread_interrupted const&)
                {
                    cont_interrupted.store(true, std::memory_order_relaxed);
                }
                return prev.get().value;
            });

        // cancel() must see the state is already claimed and return without
        // interrupting the worker thread.
        state->cancel();

        cancel_done.count_down(1);

        HPX_TEST_EQ(cont.get(), 42);
        HPX_TEST(cont_ran.load(std::memory_order_relaxed));
        HPX_TEST(!cont_interrupted.load(std::memory_order_relaxed));
    }

    // 7. Canceling an already-ready future/continuation is a no-op.
    void test_cancel_already_ready()
    {
        hpx::promise<int> p;
        hpx::future<int> f1 = p.get_future();
        hpx::future<int> f2 =
            f1.then([](hpx::future<int> f) { return f.get() + 1; });

        p.set_value(41);
        f2.wait();
        HPX_TEST(f2.is_ready());

        auto state = hpx::traits::detail::get_shared_state(f2);
        state->cancel();

        HPX_TEST(f2.has_value());
        HPX_TEST_EQ(f2.get(), 42);
    }

    // 8. Canceling a running synchronous continuation must not publish or
    //    interrupt the predecessor-completing caller thread, nor poison f2.
    void test_cancel_running_sync_continuation_does_not_interrupt_caller()
    {
        hpx::lcos::local::latch entered(1);
        hpx::lcos::local::latch release(1);
        hpx::promise<int> p;
        hpx::future<int> f1 = p.get_future();

        hpx::future<int> f2 =
            f1.then(hpx::launch::sync, [&](hpx::future<int> f) {
                entered.count_down(1);
                release.wait();
                return f.get() + 1;
            });

        hpx::future<void> caller = hpx::async([&]() {
            p.set_value(41);
            hpx::this_thread::interruption_point();
        });

        entered.wait();

        auto state = hpx::traits::detail::get_shared_state(f2);
        bool threw_cannot_cancel = false;
        try
        {
            state->cancel();
        }
        catch (hpx::exception const& e)
        {
            threw_cannot_cancel =
                (e.get_error() == hpx::error::future_can_not_be_cancelled);
        }
        HPX_TEST(threw_cannot_cancel);
        HPX_TEST(!f2.is_ready());

        release.count_down(1);
        caller.get();

        HPX_TEST(f2.is_ready());
        HPX_TEST(f2.has_value());
        HPX_TEST_EQ(f2.get(), 42);
    }
}    // namespace

int hpx_main()
{
    test_cancel_unstarted_continuation();
    test_concurrent_cancel_unstarted_continuation();
    test_cancel_unstarted_task();
    test_cancel_not_cancellable_does_not_poison_future();
    test_cancel_running_task();
    test_cancel_while_completing_does_not_interrupt_inline_continuation();
    test_cancel_already_ready();
    test_cancel_running_sync_continuation_does_not_interrupt_caller();

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    HPX_TEST_EQ_MSG(hpx::local::init(hpx_main, argc, argv), 0,
        "HPX main exited with non-zero status");
    return hpx::util::report_errors();
}
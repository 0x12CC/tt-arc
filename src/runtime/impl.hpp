#pragma once

// The runtime's private types: buffers and their allocators, the context and
// its worker thread, queues, and events.

#include "blackhole_abi.hpp"
#include <arc/detail/buffer.hpp>
#include <arc/detail/data_format.hpp>
#include <arc/detail/device.hpp>
#include <arc/detail/queue.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <umd/device/cluster.hpp>

namespace arc::detail {

class context_impl;

class range_allocator {
public:
  range_allocator() = default;
  range_allocator(std::uint64_t begin, std::uint64_t end);

  void release(std::uint32_t address) noexcept;

  // Reserves `bytes` at the lowest address free in every pool, so a buffer on
  // several cores has one address on all of them.
  static std::uint32_t reserve(std::span<range_allocator *const> pools, std::uint64_t bytes);

private:
  // The lowest address at or above `from` with `bytes` free, if any.
  std::optional<std::uint64_t> find(std::uint64_t from, std::uint64_t bytes) const;
  void reserve_at(std::uint64_t address, std::uint64_t bytes);

  struct block {
    std::uint64_t m_bytes;
    bool m_free;
  };

  std::map<std::uint64_t, block> m_ranges;
};

// A range at one address in each of several pools, which its holder releases
// when it goes. Construct it with the context's pool mutex held; it throws
// std::bad_alloc if the pools have no such range.
class reservation {
public:
  reservation(std::shared_ptr<context_impl> owner, std::vector<range_allocator *> pools,
              std::uint64_t bytes)
      : m_owner(std::move(owner)), m_pools(std::move(pools)),
        m_address(range_allocator::reserve(m_pools, bytes)) {}
  reservation(const reservation &) = delete;
  reservation &operator=(const reservation &) = delete;
  ~reservation();

  std::shared_ptr<context_impl> m_owner;
  std::vector<range_allocator *> m_pools;
  std::uint32_t m_address = 0;
};

// The descriptor of a circular buffer or semaphore names it by an identity
// with this bit set until launch places it. No L1 address has the bit set.
inline constexpr std::uint32_t unplaced_identity_bit = 0x80000000;
// The stream an unplaced circular buffer's descriptor names, which no
// circular buffer has.
inline constexpr std::uint32_t unplaced_stream = max_circular_buffers;

class buffer_impl {
public:
  std::shared_ptr<context_impl> m_owner;
  // DRAM banks, or the cores an L1 buffer lives on, in NoC0 coordinates.
  std::vector<tt::umd::CoreCoord> m_targets;
  // The logical cores an L1 buffer lives on, in the order of m_targets.
  core_set m_cores;
  // A queue-owned buffer's range, in the DRAM pool or in each core's L1 pool.
  // Empty for a circular buffer or semaphore, which launch places, or which
  // uses a backing buffer's pages.
  std::shared_ptr<reservation> m_range;
  std::uint32_t m_address = 0;
  std::uint32_t m_page_bytes = 0;
  std::size_t m_bytes = 0;
  address_space m_location = address_space::dram;
  bool m_sharded = false;
  // The pages an L1 buffer holds on each of its cores: all of them, or a
  // sharded buffer's block. A sharded buffer's last cores can hold fewer
  // real pages, or none, but each core has room for this many.
  std::size_t m_core_pages = 0;

  // A circular buffer or semaphore's identity, unique in its context, which
  // its descriptor carries in place of an address until launch. Zero for
  // other buffers.
  std::uint32_t m_identity = 0;
  bool m_circular = false;
  // A circular buffer's stream, which submit picks as launch uses it: the
  // lowest that the submission's earlier circular buffers leave free on all
  // its cores.
  std::uint32_t m_stream = 0;
  // The submission's circular buffer whose pages this one shares, if any.
  const buffer_impl *m_shares = nullptr;
  // A circular buffer's tile format, data_format or no_data_format.
  std::uint32_t m_format = no_data_format;
  // The L1 buffer whose pages a backed circular buffer uses, at m_address.
  // Holding it keeps the pages allocated until the submission completes.
  std::shared_ptr<const buffer_impl> m_backing;
  // Whether a backed circular buffer starts each launch with its pages pushed.
  bool m_filled = false;
  // A semaphore's value at the start of its submission; empty for others.
  std::optional<std::uint32_t> m_initial_value;

  bool circular() const noexcept { return m_circular; }
  bool semaphore() const noexcept { return m_initial_value.has_value(); }
};

// The L1 pool of a logical worker core. Call with the context's pool mutex
// held.
range_allocator &l1_pool(context_impl &owner, const core_coord &core);

// An operation's completion. The context's worker completes it once, and
// any number of event copies wait on it.
class event_impl {
public:
  event_impl() : m_completion(m_promise.get_future().share()) {}

  void complete(std::exception_ptr failure = {}) noexcept {
    try {
      if (failure) {
        m_promise.set_exception(std::move(failure));
      } else {
        m_promise.set_value();
      }
    } catch (...) {
    }
  }

  std::promise<void> m_promise;
  std::shared_future<void> m_completion;
};

// How long a submission's kernels may run.
// Workaround for ttsim's speed: a simulator runs them much slower than
// hardware, so it gets longer.
inline constexpr std::chrono::seconds hardware_launch_timeout{10};
inline constexpr std::chrono::seconds simulator_launch_timeout{60};

// The NoC settings that board firmware programs and launch reads, for one NoC.
struct noc_configuration {
  // Whether kernels address other nodes by translated coordinates.
  bool m_translates = false;
  // ROUTER_CFG_1 and ROUTER_CFG_3, the columns and rows that routers leave out
  // of multicasts.
  std::uint32_t m_broadcast_disable_x = 0;
  std::uint32_t m_broadcast_disable_y = 0;
  // The logical worker grid's table for a kernel on this NoC.
  blackhole::worker_grid m_grid{};
};

// An operation's own failure, which fails its event and nothing else. An
// operation returns one when nothing it did can affect later work, and throws
// when the device is left in a state the context cannot vouch for: the
// context then fails its pending and later work.
using operation_failure = std::exception_ptr;

class context_impl {
public:
  explicit context_impl(const discovery_options &options);
  ~context_impl();

  std::shared_ptr<event_impl> enqueue(std::function<operation_failure()> operation);
  void drain() noexcept;

  // The UMD cluster, for device I/O. Only the worker thread may call it, so
  // no two threads ever call UMD at once; UMD does not document whether its
  // calls are thread-safe. Throws std::logic_error on any other thread.
  tt::umd::Cluster &device();
  // UMD reads the SoC description once when it opens the device, so any
  // thread may read it.
  const tt::umd::SocDescriptor &soc() const noexcept { return *m_soc; }
  tt::umd::CoreCoord worker_noc0(const core_coord &core) const;
  // The logical worker grid's width and height. Throws std::runtime_error if
  // the workers do not fill it.
  core_coord grid_size() const;

  // Holds the device's key, its simulator library's path or "hardware", for
  // the context's life, so a second context on the device throws. Declared
  // first, so it throws before the device opens and frees the key after the
  // device closes.
  struct device_lease {
    explicit device_lease(const tt::umd::ClusterOptions &options);
    ~device_lease();
    static inline std::mutex m_mutex;
    static inline std::set<std::string> m_active;
    std::string m_key;
  } m_lease;
  std::uint32_t m_chip = 0;
  // Fixed at construction, so any thread can read them.
  std::set<std::pair<std::size_t, std::size_t>> m_workers;
  std::vector<tt::umd::CoreCoord> m_dram_banks;
  // By NoC index. Read at construction.
  std::array<noc_configuration, blackhole::noc_count> m_nocs{};
  bool m_simulator = false;
  std::chrono::seconds m_launch_timeout = hardware_launch_timeout;

  // Guards the pools, and nothing else. Launch takes it to place a
  // submission's circular buffers and semaphores and to free them; buffers
  // take it to allocate and release. It is never held during device I/O, so
  // creating or dropping a buffer never waits for a kernel.
  std::mutex m_pool_mutex;
  range_allocator m_dram_pool;
  std::map<std::pair<std::size_t, std::size_t>, range_allocator> m_l1_pools;
  std::atomic<std::uint32_t> m_last_identity{0};
  // The image each RISC last loaded, by the core's NoC0 x and y and the RISC's
  // image window: its read-only segments are in the window, and the RISC
  // starts at its entry. Launch writes neither again for that image. Only the
  // worker thread uses it.
  std::map<std::tuple<std::size_t, std::size_t, std::uint32_t>, const void *> m_resident;
  // The cores, by NoC0 x and y, whose RISCs a launch left in reset. Only the
  // worker thread uses it.
  std::set<std::pair<std::size_t, std::size_t>> m_held_in_reset;

private:
  struct work_item {
    std::function<operation_failure()> m_operation;
    std::shared_ptr<event_impl> m_completion;
  };

  explicit context_impl(const tt::umd::ClusterOptions &options);
  void read_noc_configuration();
  void run();

  std::unique_ptr<tt::umd::Cluster> m_cluster;
  const tt::umd::SocDescriptor *m_soc = nullptr;
  bool m_started = false;
  // Set by the worker thread when it starts.
  std::atomic<std::thread::id> m_worker_id;
  std::mutex m_work_mutex;
  std::condition_variable m_work_ready;
  std::deque<work_item> m_work;
  std::exception_ptr m_failure;
  std::thread m_worker;
  bool m_stopping = false;
  bool m_worker_done = false;
};

// What copies of a queue share. The last copy to go waits for the work
// queued before it, as the context outlives it: the default context lives
// until the process exits.
class queue_impl {
public:
  explicit queue_impl(std::shared_ptr<context_impl> context) : m_context(std::move(context)) {
    if (!m_context) {
      throw std::invalid_argument("Cannot create a queue from a moved-from context");
    }
  }
  ~queue_impl() { m_context->drain(); }

  std::shared_ptr<context_impl> m_context;
};

struct access {
  static auto &context(handler &submission) { return submission.m_context; }
  static auto &buffers(handler &submission) { return submission.m_buffers; }
  static auto &impl(queue &owner) { return owner.m_impl; }
};

// Throws unless `options` name a backend this build supports, and a
// simulator path exactly when they name the simulator. `what` is "queue" or
// "discovery", for the message.
void check_discovery_options(const discovery_options &options, const std::string &what);

class launch_plan;

// Checks a submission against the context and prepares it for launch. Throws
// std::invalid_argument for a kernel the context cannot run as submitted.
std::shared_ptr<launch_plan> plan_launch(const std::shared_ptr<context_impl> &owner,
                                         handler submission);
// Runs a planned submission on the context's worker thread.
operation_failure launch(const std::shared_ptr<context_impl> &owner, const launch_plan &plan);
// Copies `host` into `buffer` if `to_device`, else `buffer` into `host`, on
// the context's worker thread. A read's `host` came from
// std::as_writable_bytes, so the copy may write it.
void copy_buffer(context_impl &owner, const buffer_impl &buffer, std::span<const std::byte> host,
                 bool to_device);

} // namespace arc::detail

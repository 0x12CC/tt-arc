#include <arc/detail/buffer.hpp>
#include <arc/detail/circular_buffer.hpp>
#include <arc/detail/handler.hpp>
#include <arc/detail/queue.hpp>
#include <arc/detail/semaphore.hpp>

#include "impl.hpp"

#include <algorithm>
#include <bit>
#include <iterator>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace arc::detail {
namespace {

void place_on(buffer_impl &result, const core_set &cores) {
  auto &owner = *result.m_owner;
  for (auto core = cores.begin(); core != cores.end(); ++core) {
    const auto name = describe(*core);
    if (!owner.m_workers.contains({core->x, core->y})) {
      throw std::invalid_argument("L1 buffer targets unavailable logical worker core " + name);
    }
    if (std::find(cores.begin(), core, *core) != core) {
      throw std::invalid_argument("L1 buffer lists core " + name + " twice");
    }
    result.m_cores.push_back(*core);
    result.m_targets.push_back(owner.worker_noc0(*core));
  }
}

std::uint32_t checked_page_bytes(std::size_t page_element_count, std::size_t element_bytes) {
  if (page_element_count > std::numeric_limits<std::uint32_t>::max() / element_bytes) {
    throw std::length_error("Page size overflows the address representation");
  }
  const auto bytes = page_element_count * element_bytes;
  if (bytes % blackhole::noc_alignment != 0) {
    throw std::invalid_argument("ARC buffer pages must be a multiple of " +
                                std::to_string(blackhole::noc_alignment) + " bytes");
  }
  return static_cast<std::uint32_t>(bytes);
}

} // namespace

std::shared_ptr<buffer_impl> create_buffer(queue &owner, const buffer_config &config,
                                           std::size_t element_bytes) {
  const auto &impl = access::impl(owner);
  if (!impl) {
    throw std::logic_error("Cannot allocate using a moved-from queue");
  }
  if (config.element_count == 0 || config.page_element_count == 0 ||
      (config.layout != layout::interleaved && config.layout != layout::sharded) ||
      (config.location != address_space::dram && config.location != address_space::l1)) {
    throw std::invalid_argument("ARC requires nonempty buffers with nonzero pages");
  }
  if (config.layout == layout::sharded && config.location != address_space::l1) {
    throw std::invalid_argument("A sharded buffer must be in L1");
  }
  if (element_bytes == 0 ||
      config.element_count > std::numeric_limits<std::size_t>::max() / element_bytes) {
    throw std::length_error("Buffer size overflows the address representation");
  }
  const auto page_bytes = checked_page_bytes(config.page_element_count, element_bytes);
  if (config.location == address_space::dram && !config.cores.empty()) {
    throw std::invalid_argument("A DRAM buffer uses every bank and takes no cores");
  }

  auto result = std::make_shared<buffer_impl>();
  result->m_owner = impl->m_context;
  result->m_page_bytes = page_bytes;
  result->m_bytes = config.element_count * element_bytes;
  result->m_location = config.location;
  std::lock_guard lock(result->m_owner->m_pool_mutex);
  std::vector<range_allocator *> pools;
  // An interleaved L1 buffer holds every page on each of its cores. A sharded
  // one divides them among its cores, like DRAM among its banks.
  std::size_t banks = 1;
  if (config.location == address_space::dram) {
    result->m_targets = result->m_owner->m_dram_banks;
    pools = {&result->m_owner->m_dram_pool};
    banks = result->m_targets.size();
  } else {
    place_on(*result, config.cores.empty() ? core_set{{0, 0}} : config.cores);
    for (const auto &core : result->m_cores) {
      pools.push_back(&l1_pool(*result->m_owner, core));
    }
    result->m_sharded = config.layout == layout::sharded;
    if (result->m_sharded) {
      banks = result->m_cores.size();
    }
  }

  const auto pages = result->m_bytes / page_bytes + (result->m_bytes % page_bytes != 0);
  const auto pages_per_bank = pages / banks + (pages % banks != 0);
  if (pages_per_bank > std::numeric_limits<std::uint64_t>::max() / page_bytes) {
    throw std::length_error("Padded buffer allocation size overflows");
  }
  if (config.location == address_space::l1) {
    result->m_core_pages = pages_per_bank;
  }
  result->m_range =
      std::make_shared<reservation>(result->m_owner, std::move(pools), pages_per_bank * page_bytes);
  result->m_address = result->m_range->m_address;
  return result;
}

namespace {

// A new circular buffer or semaphore on `cores`, for a submission on `owner`.
// Launch places it; until then its descriptor carries its identity.
std::shared_ptr<buffer_impl> unplaced(const std::shared_ptr<context_impl> &owner,
                                      const core_set &cores) {
  auto result = std::make_shared<buffer_impl>();
  result->m_owner = owner;
  result->m_location = address_space::l1;
  result->m_identity =
      unplaced_identity_bit | (++result->m_owner->m_last_identity & ~unplaced_identity_bit);
  place_on(*result, cores.empty() ? core_set{{0, 0}} : cores);
  return result;
}

std::uint64_t core_key(const core_coord &core) { return std::uint64_t{core.x} << 32 | core.y; }

bool on_core(const buffer_impl &buffer, const core_coord &core) {
  return std::find(buffer.m_cores.begin(), buffer.m_cores.end(), core) != buffer.m_cores.end();
}

// A circular buffer that shares pages, or uses a backing buffer's, takes no
// L1 of its own.
bool takes_l1(const buffer_impl &buffer) { return !buffer.m_shares && !buffer.m_backing; }

// Throws unless `buffer` fits beside the submission's other circular buffers
// and semaphores in each of its cores' user L1, with no queue buffers there.
// Launch places them all at once, so a submission that fails this could never
// launch.
void check_fits(const std::vector<std::shared_ptr<buffer_impl>> &buffers,
                const buffer_impl &buffer) {
  if (!takes_l1(buffer)) {
    return;
  }
  const auto &owner = *buffer.m_owner;
  const auto &soc = owner.soc();
  const auto user_l1 = static_cast<std::uint64_t>(soc.worker_l1_size) / blackhole::noc_alignment *
                           blackhole::noc_alignment -
                       blackhole::user_l1_begin;
  // Buffers on the same cores as `buffer`, usually all of them, count once
  // for every core. Checking each core against each other buffer's core list
  // took milliseconds per circular buffer on a 130-core grid.
  std::uint64_t everywhere = buffer.m_bytes;
  std::unordered_map<std::uint64_t, std::uint64_t> used;
  for (const auto &other : buffers) {
    if (!(other->circular() || other->semaphore()) || !takes_l1(*other)) {
      continue;
    }
    if (other->m_cores == buffer.m_cores) {
      everywhere += other->m_bytes;
      continue;
    }
    for (const auto &core : other->m_cores) {
      used[core_key(core)] += other->m_bytes;
    }
  }
  for (const auto &core : buffer.m_cores) {
    const auto found = used.find(core_key(core));
    const std::uint64_t bytes = everywhere + (found == used.end() ? 0 : found->second);
    if (bytes > user_l1) {
      throw std::length_error("The submission's circular buffers and semaphores need " +
                              std::to_string(bytes) + " bytes of L1 on core " + describe(core) +
                              ", which has " + std::to_string(user_l1) + " bytes of user L1");
    }
  }
}

// Adds a circular buffer to a submission's `buffers` and gives it the stream
// launch will use: the lowest that the submission's earlier circular buffers
// leave free on all its cores. Throws if there is none, even when each core
// holds fewer than 64 circular buffers. Returns the buffer's descriptor.
circular_buffer_descriptor add_circular_buffer(std::vector<std::shared_ptr<buffer_impl>> &buffers,
                                               std::shared_ptr<buffer_impl> buffer) {
  buffer->m_circular = true;
  check_fits(buffers, *buffer);
  std::unordered_set<std::uint64_t> cores;
  const auto shares_a_core = [&](const buffer_impl &other) {
    if (other.m_cores == buffer->m_cores) {
      return true;
    }
    if (cores.empty()) {
      for (const auto &core : buffer->m_cores) {
        cores.insert(core_key(core));
      }
    }
    return std::any_of(other.m_cores.begin(), other.m_cores.end(),
                       [&](const auto &core) { return cores.contains(core_key(core)); });
  };
  std::uint64_t used = 0;
  for (const auto &other : buffers) {
    if (other->circular() && shares_a_core(*other)) {
      used |= std::uint64_t{1} << other->m_stream;
    }
  }
  const auto stream = static_cast<std::uint32_t>(std::countr_one(used));
  if (stream >= max_circular_buffers) {
    throw std::length_error("A core supports at most " + std::to_string(max_circular_buffers) +
                            " circular buffers, and a circular buffer needs a stream free on "
                            "all its cores");
  }
  buffer->m_stream = stream;
  buffers.push_back(buffer);
  return describe_circular_buffer(*buffer);
}

// A circular buffer's format: `named`, checked against `page_bytes`, or else
// `default_format`. A named format is checked here; a format that follows the
// element type may describe pages that are not tiles, and only compute
// operations check it.
std::uint32_t circular_buffer_format(const std::optional<data_format> &named,
                                     std::uint32_t page_bytes, std::uint32_t default_format) {
  if (!named) {
    return default_format;
  }
  if (*named != data_format::float16_b && *named != data_format::bfp8_b) {
    throw std::invalid_argument("Circular buffers support data_format float16_b and bfp8_b");
  }
  if (page_bytes != tile_bytes(*named)) {
    throw std::invalid_argument("A circular buffer's pages must hold one tile of its format, " +
                                std::to_string(tile_bytes(*named)) + " bytes, not " +
                                std::to_string(page_bytes));
  }
  return static_cast<std::uint32_t>(*named);
}

// A checked circular buffer for `owner`'s submission, not yet added to it.
std::shared_ptr<buffer_impl> new_circular_buffer(handler &owner, const core_set &cores,
                                                 std::uint32_t page_bytes, std::size_t page_count,
                                                 const std::optional<data_format> &format,
                                                 std::uint32_t default_format) {
  if (page_count == 0 || page_count > max_circular_buffer_pages) {
    throw std::invalid_argument("Circular buffers hold 1 to " +
                                std::to_string(max_circular_buffer_pages) + " pages");
  }
  if (page_count > std::numeric_limits<std::uint32_t>::max() / page_bytes) {
    throw std::length_error("Circular buffer size overflows the address representation");
  }
  const auto checked_format = circular_buffer_format(format, page_bytes, default_format);
  auto result = unplaced(access::context(owner), cores);
  result->m_page_bytes = page_bytes;
  result->m_bytes = page_count * page_bytes;
  result->m_format = checked_format;
  return result;
}

} // namespace

circular_buffer_descriptor create_circular_buffer(handler &owner,
                                                  const circular_buffer_config &config,
                                                  std::size_t element_bytes,
                                                  std::uint32_t default_format) {
  if (config.page_element_count == 0 || element_bytes == 0) {
    throw std::invalid_argument("Circular buffer pages must hold at least one element");
  }
  const auto page_bytes = checked_page_bytes(config.page_element_count, element_bytes);
  return add_circular_buffer(access::buffers(owner),
                             new_circular_buffer(owner, config.cores, page_bytes, config.page_count,
                                                 config.format, default_format));
}

// Finds the pages by identity, so only a circular buffer of this submission
// matches.
circular_buffer_descriptor share_circular_buffer(handler &owner,
                                                 const circular_buffer_descriptor &pages) {
  auto &buffers = access::buffers(owner);
  const auto shared = std::find_if(buffers.begin(), buffers.end(), [&](const auto &candidate) {
    return candidate->circular() && candidate->m_identity == pages.storage.base_address;
  });
  if (shared == buffers.end()) {
    throw std::invalid_argument(
        "A circular buffer can share pages only with one from the same submission");
  }
  const auto &source = **shared;
  auto result = unplaced(access::context(owner), source.m_cores);
  result->m_page_bytes = source.m_page_bytes;
  result->m_bytes = source.m_bytes;
  result->m_format = source.m_format;
  result->m_shares = source.m_shares ? source.m_shares : &source;
  return add_circular_buffer(buffers, result);
}

// The buffer must already hold the pages on every core of the circular buffer,
// so launch only points the descriptor at them.
circular_buffer_descriptor
create_backed_circular_buffer(handler &owner, const std::shared_ptr<buffer_impl> &pages,
                              const backed_circular_buffer_config &config,
                              std::uint32_t default_format) {
  if (!pages) {
    throw std::logic_error("Cannot back a circular buffer with a moved-from buffer");
  }
  if (pages->m_owner != access::context(owner)) {
    throw std::invalid_argument(
        "A circular buffer can be backed only by a buffer of its submission's context");
  }
  if (pages->m_location != address_space::l1) {
    throw std::invalid_argument("A circular buffer can be backed only by an L1 buffer");
  }
  auto result =
      new_circular_buffer(owner, config.cores.empty() ? pages->m_cores : config.cores,
                          pages->m_page_bytes, config.page_count, config.format, default_format);
  // The circular buffer's pages are each core's own, so a sharded buffer's
  // range counts one core's block.
  const auto buffer_pages = pages->m_core_pages;
  if (config.first_page > buffer_pages || config.page_count > buffer_pages - config.first_page) {
    throw std::invalid_argument("A backed circular buffer's pages " +
                                std::to_string(config.first_page) + " to " +
                                std::to_string(config.first_page + config.page_count - 1) +
                                " pass the end of its buffer, which has " +
                                std::to_string(buffer_pages) + " pages on each core");
  }
  for (const auto &core : result->m_cores) {
    if (!on_core(*pages, core)) {
      throw std::invalid_argument("A backed circular buffer's buffer is not on core " +
                                  describe(core));
    }
  }
  result->m_address =
      pages->m_address + static_cast<std::uint32_t>(config.first_page * pages->m_page_bytes);
  result->m_backing = pages;
  result->m_filled = config.filled;
  return add_circular_buffer(access::buffers(owner), result);
}

// Launch gives a semaphore one NoC-aligned block, so the atomic that targets
// it touches no other allocation's 16-byte block.
semaphore_descriptor create_semaphore(handler &owner, const semaphore_config &config) {
  auto result = unplaced(access::context(owner), config.cores);
  result->m_page_bytes = blackhole::noc_alignment;
  result->m_bytes = blackhole::noc_alignment;
  result->m_initial_value = config.initial_value;
  check_fits(access::buffers(owner), *result);
  access::buffers(owner).push_back(result);
  return {.address = result->m_identity};
}

circular_buffer_descriptor describe_circular_buffer(const buffer_impl &buffer) {
  return {.storage = {.base_address = buffer.m_identity, .page_bytes = buffer.m_page_bytes},
          .page_count = static_cast<std::uint32_t>(buffer.m_bytes / buffer.m_page_bytes),
          .stream = unplaced_stream,
          .format = buffer.m_format};
}

range_allocator &l1_pool(context_impl &owner, const core_coord &core) {
  const auto &soc = owner.soc();
  return owner.m_l1_pools
      .try_emplace(std::pair{core.x, core.y}, blackhole::user_l1_begin,
                   static_cast<std::uint64_t>(soc.worker_l1_size))
      .first->second;
}

std::size_t buffer_size_bytes(const std::shared_ptr<buffer_impl> &implementation) noexcept {
  return implementation ? implementation->m_bytes : 0;
}

accessor_descriptor describe(const buffer_impl &buffer) {
  return {.base_address = buffer.m_address,
          .page_bytes = buffer.m_page_bytes,
          .bank_count = buffer.m_location == address_space::dram
                            ? static_cast<std::uint32_t>(buffer.m_targets.size())
                            : 0,
          .bank_table_address = 0};
}

range_allocator::range_allocator(std::uint64_t begin, std::uint64_t end) {
  end -= end % blackhole::noc_alignment;
  if (end <= begin) {
    throw std::runtime_error("Device memory is smaller than ARC's reservation");
  }
  m_ranges.emplace(begin, block{end - begin, true});
}

std::optional<std::uint64_t> range_allocator::find(std::uint64_t from, std::uint64_t bytes) const {
  for (const auto &[address, range] : m_ranges) {
    const auto start = std::max(address, from);
    if (range.m_free && start < address + range.m_bytes &&
        address + range.m_bytes - start >= bytes) {
      return start;
    }
  }
  return std::nullopt;
}

void range_allocator::reserve_at(std::uint64_t address, std::uint64_t bytes) {
  auto position = std::prev(m_ranges.upper_bound(address));
  const auto end = position->first + position->second.m_bytes;
  if (position->first < address) {
    position->second.m_bytes = address - position->first;
    position = m_ranges.emplace_hint(std::next(position), address, block{0, true});
  }
  if (end > address + bytes) {
    m_ranges.emplace_hint(std::next(position), address + bytes, block{end - address - bytes, true});
  }
  position->second = {bytes, false};
}

std::uint32_t range_allocator::reserve(std::span<range_allocator *const> pools,
                                       std::uint64_t bytes) {
  // Each pass moves the candidate up to the first fit in some pool, until all
  // pools agree.
  std::uint64_t address = 0;
  for (bool agreed = false; !agreed;) {
    agreed = true;
    for (const auto *pool : pools) {
      const auto found = pool->find(address, bytes);
      if (!found) {
        throw std::bad_alloc();
      }
      agreed = agreed && *found == address;
      address = *found;
    }
  }
  for (auto *pool : pools) {
    pool->reserve_at(address, bytes);
  }
  return static_cast<std::uint32_t>(address);
}

void range_allocator::release(std::uint32_t address) noexcept {
  auto position = m_ranges.find(address);
  if (position == m_ranges.end() || position->second.m_free) {
    std::terminate();
  }
  position->second.m_free = true;
  const auto next = std::next(position);
  if (next != m_ranges.end() && next->second.m_free) {
    position->second.m_bytes += next->second.m_bytes;
    m_ranges.erase(next);
  }
  if (position != m_ranges.begin()) {
    const auto previous = std::prev(position);
    if (previous->second.m_free) {
      previous->second.m_bytes += position->second.m_bytes;
      m_ranges.erase(position);
    }
  }
}

reservation::~reservation() {
  std::lock_guard lock(m_owner->m_pool_mutex);
  for (auto *pool : m_pools) {
    pool->release(m_address);
  }
}
} // namespace arc::detail
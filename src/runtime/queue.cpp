#include <arc/detail/queue.hpp>

#include "impl.hpp"

#include <stdexcept>
#include <string>

namespace arc::detail {
std::shared_ptr<event_impl> queue_submit(const std::shared_ptr<queue_impl> &owner,
                                         handler submission) {
  if (!owner) {
    throw std::logic_error("Cannot submit using a moved-from queue");
  }
  auto context = owner->m_context;
  // Check the submission here, so the caller gets an exception instead of a
  // failed event.
  auto plan = plan_launch(context, std::move(submission));
  return context->enqueue([context, plan] { return launch(context, *plan); });
}

// Checks the copy before it is queued, so the caller gets the exception
// rather than a failed event. A copy that fails leaves the buffer's contents
// unknown, so it ends the context.
std::shared_ptr<event_impl> queue_copy(const std::shared_ptr<queue_impl> &owner,
                                       const std::shared_ptr<buffer_impl> &buffer,
                                       std::span<const std::byte> host, bool to_device) {
  if (!owner) {
    throw std::logic_error("Cannot copy using a moved-from queue");
  }
  if (!buffer || buffer->m_owner != owner->m_context) {
    throw std::invalid_argument("Buffer does not belong to this queue context");
  }
  if (host.size() != buffer->m_bytes) {
    throw std::invalid_argument("Copy span must match the entire buffer size");
  }
  // An interleaved L1 buffer holds every page on each core, so a copy would
  // have to pick a core or write them all.
  if (buffer->m_location == address_space::l1 && buffer->m_targets.size() > 1 &&
      !buffer->m_sharded) {
    throw std::invalid_argument(
        "Cannot copy to or from an interleaved L1 buffer on more than one core");
  }
  auto context = owner->m_context;
  return context->enqueue([context, buffer, host, to_device] {
    copy_buffer(*context, *buffer, host, to_device);
    return operation_failure();
  });
}

} // namespace arc::detail

namespace arc {

void event::wait() const {
  if (m_impl) {
    m_impl->m_completion.wait();
  }
}

void event::wait_and_throw() const {
  if (m_impl) {
    m_impl->m_completion.get();
  }
}

handler::handler(const std::shared_ptr<detail::queue_impl> &owner) : m_context(owner->m_context) {}

queue::queue() : queue(context{}) {}

queue::queue(const context &owner) : m_impl(std::make_shared<detail::queue_impl>(owner.m_impl)) {}

core_coord queue::compute_grid_size() const {
  if (!m_impl) {
    throw std::logic_error("Cannot query a moved-from queue");
  }
  return m_impl->m_context->grid_size();
}

} // namespace arc
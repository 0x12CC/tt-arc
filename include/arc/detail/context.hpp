#pragma once

#include <memory>

namespace arc {
struct discovery_options;

namespace detail {
class context_impl;
// The runtime's way into the private members of handler and queue, defined
// in src/runtime/impl.hpp.
struct access;
} // namespace detail

class context {
public:
  context();
  explicit context(const discovery_options &options);

private:
  friend class queue;
  std::shared_ptr<detail::context_impl> m_impl;
};

} // namespace arc

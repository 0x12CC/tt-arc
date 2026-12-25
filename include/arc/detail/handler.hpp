#pragma once

#include "abi.hpp"
#include "accessor.hpp"
#include "buffer.hpp"
#include "circular_buffer.hpp"
#include "compute.hpp"
#include "context.hpp"
#include "core.hpp"
#include "kernel_arguments.hpp"
#include "semaphore.hpp"

#include <algorithm>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#ifndef ARC_DEVICE_MANIFEST_PATH
#define ARC_DEVICE_MANIFEST_PATH ""
#endif

namespace arc {

// The data-movement RISC a kernel runs on, like tt-metal's
// DataMovementProcessor: riscv_0 is BRISC and riscv_1 is NCRISC.
enum struct data_movement_processor {
  riscv_0,
  riscv_1,
};

enum struct noc {
  noc_0,
  noc_1,
};

struct data_movement_config {
  core_set cores;
  data_movement_processor processor;
  noc noc;
};

namespace detail {
class context_impl;
class queue_impl;
template <typename KernelName> inline constexpr unsigned char kernel_identity = 0;

#ifdef ARC_COMPILING_DEVICE
extern "C" void arc_device_kernel_identity(const void *identity, const void *closure,
                                           std::uint32_t empty_closure, std::uint32_t kind);
// Tells arc++ that the translation unit has a compute kernel, so it also
// compiles the TRISC passes.
extern "C" void arc_device_compute_kernel_present();

template <kernel_kind Kind, typename KernelName, typename KernelType>
void kernel_entry(const KernelType &kernel) {
  static_assert(__is_trivially_copyable(KernelType),
                "ARC device captures must be trivially copyable");
  // The plugin reads the closure's type from this copy. Nothing else reads it,
  // so the optimizer deletes it: running the kernel on a copy would cost a
  // memcpy call for a closure of hundreds of bytes. On the device, `kernel` is
  // the closure the plugin's entry builds from the launch packet. It is not
  // const, so a mutable kernel may change it.
  KernelType type_of_closure = kernel;
  arc_device_kernel_identity(&kernel_identity<KernelName>, &type_of_closure, __is_empty(KernelType),
                             Kind);
  const_cast<KernelType &>(kernel)();
}
#else
template <kernel_kind Kind, typename KernelName, typename KernelType>
void host_kernel_entry(kernel_arguments &arguments, const KernelType &kernel) {
  static_assert(__is_trivially_copyable(KernelType),
                "ARC device captures must be trivially copyable");
  KernelType captured = kernel;
  arc_host_pack_uncompiled(&arguments, &captured, ARC_DEVICE_MANIFEST_PATH,
                           &kernel_identity<KernelName>, __is_empty(KernelType), Kind);
}
#endif
} // namespace detail

struct kernel_invocation {
  std::variant<data_movement_config, compute_config> config;
  detail::kernel_arguments arguments;

  const core_set &cores() const {
    return std::visit([](const auto &config) -> const core_set & { return config.cores; }, config);
  }
};

class handler {
public:
  template <typename KernelName, typename KernelType>
  void create_kernel(const data_movement_config &config, const KernelType &kernel) {
    add_kernel<detail::kernel_data_movement, KernelName>(config, kernel);
  }

  // A compute kernel runs on all three TRISCs. arc++ compiles it once per
  // TRISC, and the compute operations do each TRISC's part. See compute.hpp.
  template <typename KernelName, typename KernelType>
  void create_kernel(const compute_config &config, const KernelType &kernel) {
    add_kernel<detail::kernel_compute, KernelName>(config, kernel);
  }

  template <typename DataT> accessor<DataT> get_access(buffer<DataT> &b) {
    const auto descriptor = b.device_descriptor();
    m_buffers.push_back(b.m_impl);
    return accessor<DataT>{.descriptor = descriptor};
  }

  std::span<const kernel_invocation> kernels() const noexcept { return m_kernels; }

private:
  friend class queue;
  friend struct detail::access;

  // queue::submit makes the handler for a submission on `owner`'s context.
  explicit handler(const std::shared_ptr<detail::queue_impl> &owner);

  // Each device pass compiles only its own kind of kernel. See Device passes
  // in docs/compiler.md.
  template <detail::kernel_kind Kind, typename KernelName, typename Config, typename KernelType>
  void add_kernel([[maybe_unused]] const Config &config,
                  [[maybe_unused]] const KernelType &kernel) {
#if defined(ARC_COMPILING_DATA_MOVEMENT)
    if constexpr (Kind == detail::kernel_data_movement) {
      detail::kernel_entry<Kind, KernelName>(kernel);
    } else {
      detail::arc_device_compute_kernel_present();
    }
#elif defined(ARC_COMPILING_COMPUTE)
    if constexpr (Kind == detail::kernel_compute) {
      detail::kernel_entry<Kind, KernelName>(kernel);
    }
#elif !defined(ARC_COMPILING_DEVICE)
    kernel_invocation invocation{config, {}};
    check_placement(invocation);
    detail::host_kernel_entry<Kind, KernelName>(invocation.arguments, kernel);
    m_kernels.push_back(std::move(invocation));
#endif
  }

  // A submission's kernels start together, so kernels on one core can pass
  // data through L1 while they run. Each core runs at most one kernel per
  // processor, and each data-movement kernel on a core uses its own NoC,
  // because every RISC that issues on a NoC shares its barrier counters.
  void check_placement(const kernel_invocation &kernel) const {
    const auto &cores = kernel.cores();
    if (cores.empty()) {
      throw std::invalid_argument("A kernel must target at least one core");
    }
    for (auto core = cores.begin(); core != cores.end(); ++core) {
      if (std::find(cores.begin(), core, *core) != core) {
        throw std::invalid_argument("A kernel's core set lists core " + detail::describe(*core) +
                                    " twice");
      }
    }
    const auto *movement = std::get_if<data_movement_config>(&kernel.config);
    if (movement && movement->processor != data_movement_processor::riscv_0 &&
        movement->processor != data_movement_processor::riscv_1) {
      throw std::invalid_argument("Unknown data-movement processor");
    }
    if (movement && movement->noc != noc::noc_0 && movement->noc != noc::noc_1) {
      throw std::invalid_argument("Unknown NoC");
    }
    for (const auto &other : m_kernels) {
      if (other.config.index() != kernel.config.index()) {
        continue;
      }
      const auto *other_movement = std::get_if<data_movement_config>(&other.config);
      const bool same_processor = !movement || other_movement->processor == movement->processor;
      if (!same_processor && other_movement->noc != movement->noc) {
        continue;
      }
      for (const auto &core : cores) {
        if (std::find(other.cores().begin(), other.cores().end(), core) != other.cores().end()) {
          throw std::invalid_argument(
              same_processor
                  ? "Core " + detail::describe(core) + " runs at most one kernel per processor"
                  : "Kernels on core " + detail::describe(core) + " must use different NoCs");
        }
      }
    }
  }

  std::shared_ptr<detail::context_impl> m_context;
  std::vector<kernel_invocation> m_kernels;
  // Buffers the kernels may use, including the submission's circular buffers
  // and semaphores, which launch places.
  std::vector<std::shared_ptr<detail::buffer_impl>> m_buffers;
};

} // namespace arc

#include <arc/detail/kernel_arguments.hpp>

#include <mutex>
#include <stdexcept>

namespace arc::detail {
extern "C" void arc_host_pack_uncompiled(void *, const void *, const char *, const void *,
                                         std::uint32_t, std::uint32_t) {
  throw std::logic_error("ARC kernels must be compiled with arc++");
}

extern "C" unsigned char *arc_host_begin_arguments(void *destination, const char *kernel_id,
                                                   std::uint32_t bytes) {
  auto &arguments = *static_cast<kernel_arguments *>(destination);
  arguments.kernel_id = kernel_id;
  arguments.bytes.assign(bytes, std::byte{0});
  return reinterpret_cast<unsigned char *>(arguments.bytes.data());
}

namespace {

constexpr std::uint64_t max_image_bytes = 16 * 1024 * 1024;

struct image_registry {
  std::mutex m_mutex;
  std::vector<std::span<const std::byte>> m_images;
};

image_registry &registry() {
  static image_registry value;
  return value;
}

} // namespace

extern "C" void arc_register_device_image(const unsigned char *image, std::uint64_t bytes) {
  if (!image || bytes == 0 || bytes > max_image_bytes) {
    throw std::invalid_argument("Invalid embedded ARC device image");
  }
  auto &state = registry();
  std::lock_guard lock(state.m_mutex);
  state.m_images.emplace_back(reinterpret_cast<const std::byte *>(image),
                              static_cast<std::size_t>(bytes));
}

std::vector<std::span<const std::byte>> embedded_device_images() {
  auto &state = registry();
  std::lock_guard lock(state.m_mutex);
  return state.m_images;
}
} // namespace arc::detail
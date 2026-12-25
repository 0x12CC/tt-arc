#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace arc::detail {
struct kernel_arguments {
  std::string kernel_id;
  std::vector<std::byte> bytes;
};

extern "C" void arc_host_pack_uncompiled(void *destination, const void *closure,
                                         const char *manifest_path, const void *kernel_identity,
                                         std::uint32_t empty_closure, std::uint32_t kind);
extern "C" unsigned char *arc_host_begin_arguments(void *destination, const char *kernel_id,
                                                   std::uint32_t bytes);

// The device images that arc++ embedded in the program, each registered by a
// static constructor.
extern "C" void arc_register_device_image(const unsigned char *image, std::uint64_t bytes);
std::vector<std::span<const std::byte>> embedded_device_images();
} // namespace arc::detail

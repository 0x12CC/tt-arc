#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace arc {

enum class backend {
  hardware,
  simulator,
};

struct discovery_options {
  arc::backend backend = arc::backend::hardware;
  std::filesystem::path simulator_path;
};

// A device that discovery found. A simulated device has no PCI identity.
struct device {
  static std::vector<device> get_devices(const discovery_options &options = {});

  std::string name;
  std::string vendor = "Tenstorrent";
  std::string architecture;
  arc::backend backend = arc::backend::hardware;
  std::optional<std::uint16_t> vendor_id;
  std::optional<std::uint16_t> device_id;
  std::optional<std::string> pci_address;
  std::optional<int> driver_device_number;
};

} // namespace arc

#include "impl.hpp"

#include <stdexcept>

#include <umd/device/pcie/pci_device.hpp>
#ifdef TT_UMD_BUILD_SIMULATION
#include <umd/device/simulation/simulation_connector.hpp>
#include <umd/device/tt_device/tt_device.hpp>
#endif

namespace arc::detail {

void check_discovery_options(const discovery_options &options, const std::string &what) {
  if (options.backend == backend::hardware) {
    if (!options.simulator_path.empty()) {
      throw std::invalid_argument("Hardware " + what + " does not accept a simulator path");
    }
    return;
  }
  if (options.backend != backend::simulator) {
    throw std::invalid_argument("Unknown " + what + " backend");
  }
  if (options.simulator_path.empty() || !std::filesystem::exists(options.simulator_path)) {
    throw std::invalid_argument("Simulator " + what + " requires an existing simulator path");
  }
#ifndef TT_UMD_BUILD_SIMULATION
  throw std::runtime_error("UMD was built without simulator support");
#endif
}

} // namespace arc::detail

namespace arc {
namespace {
device make_device(std::string architecture, arc::backend backend) {
  return {.name = architecture == "blackhole" ? "Tenstorrent Blackhole"
                  : architecture == "quasar"  ? "Tenstorrent Quasar"
                                              : "Tenstorrent (unknown architecture)",
          .architecture = std::move(architecture),
          .backend = backend};
}
} // namespace

std::vector<device> device::get_devices(const discovery_options &options) {
  detail::check_discovery_options(options, "discovery");
  std::vector<device> devices;
  if (options.backend == backend::hardware) {
    for (const auto &[number, info] : tt::umd::PCIDevice::enumerate_devices_info()) {
      auto &found =
          devices.emplace_back(make_device(tt::arch_to_str(info.get_arch()), backend::hardware));
      found.vendor_id = info.vendor_id;
      found.device_id = info.device_id;
      found.pci_address = info.pci_bdf;
      found.driver_device_number = number;
    }
    return devices;
  }
#ifdef TT_UMD_BUILD_SIMULATION
  tt::umd::SimulationConnectorOptions simulator_options;
  simulator_options.simulator_directory = options.simulator_path;
  auto simulation = tt::umd::SimulationConnector::discover(simulator_options);
  for (const auto &entry : simulation.devices) {
    devices.push_back(make_device(tt::arch_to_str(entry.second->get_arch()), backend::simulator));
  }
#endif
  return devices;
}

} // namespace arc

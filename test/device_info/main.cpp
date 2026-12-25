#include <arc/arc.hpp>

#include <exception>
#include <print>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv) {
  try {
    arc::discovery_options options;
    if (argc == 3 && std::string_view(argv[1]) == "--simulator") {
      options.backend = arc::backend::simulator;
      options.simulator_path = argv[2];
    } else if (argc != 1) {
      throw std::invalid_argument("Usage: device_info [--simulator PATH]");
    }

    const auto devices = arc::device::get_devices(options);
    std::println("Devices: {}", devices.size());
    if (devices.empty()) {
      throw std::runtime_error("Discovery returned no devices");
    }
    for (const auto &device : devices) {
      const auto backend = device.backend;
      if (backend != options.backend) {
        throw std::runtime_error("Device backend does not match discovery options");
      }
      const auto vendor_id = device.vendor_id;
      const auto product_id = device.device_id;
      const auto address = device.pci_address;
      const auto number = device.driver_device_number;
      if (backend == arc::backend::simulator && (vendor_id || product_id || address || number)) {
        throw std::runtime_error("Simulator must not report physical PCI identity");
      }
      if (backend == arc::backend::hardware && (!vendor_id || !product_id || !address || !number)) {
        throw std::runtime_error("PCI device is missing PCI identity");
      }
      std::println("Name: {}", device.name);
      std::println("Vendor: {}", device.vendor);
      std::println("Architecture: {}", device.architecture);
      std::println("Backend: {}", backend == arc::backend::hardware ? "hardware" : "simulator");
      if (vendor_id) {
        std::println("Vendor ID: {:#06x}", *vendor_id);
      }
      if (product_id) {
        std::println("Device ID: {:#06x}", *product_id);
      }
      if (address) {
        std::println("PCI address: {}", *address);
      }
      if (number) {
        std::println("Driver device number: {}", *number);
      }
    }
    return 0;
  } catch (const std::exception &error) {
    std::println(stderr, "Device discovery failed: {}", error.what());
    return 1;
  }
}

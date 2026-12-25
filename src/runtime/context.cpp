#include "impl.hpp"
#include <arc/arc.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <elf.h>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>
#include <umd/device/cluster.hpp>

namespace arc::detail {
namespace {
constexpr std::uint32_t instruction_bytes = 4;

struct processor_target {
  const blackhole::processor_layout &m_layout;
  tt::umd::RiscType m_risc;
};

// In blackhole::processors order: data_movement_processor riscv_0 and riscv_1,
// then the three TRISCs, which a compute kernel runs on.
const processor_target targets[] = {
    {blackhole::brisc, tt::umd::RiscType::BRISC},   {blackhole::ncrisc, tt::umd::RiscType::NCRISC},
    {blackhole::trisc0, tt::umd::RiscType::TRISC0}, {blackhole::trisc1, tt::umd::RiscType::TRISC1},
    {blackhole::trisc2, tt::umd::RiscType::TRISC2},
};

std::uint32_t noc_index(noc selected) { return selected == noc::noc_1 ? 1 : 0; }

std::uint32_t align_up(std::uint32_t value, std::uint32_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Encodes `jal x0, destination` for an instruction at address 0: the J-type
// immediate's bits [20|10:1|11|19:12] go to instruction bits [31|30:21|20|19:12].
std::uint32_t jump_from_zero(std::uint32_t destination) {
  constexpr std::uint32_t jal_opcode = 0x6f;
  return ((destination & 0x100000) << 11) | ((destination & 0x7fe) << 20) |
         ((destination & 0x800) << 9) | (destination & 0xff000) | jal_opcode;
}

std::string device_error_name(std::uint32_t error) {
  // Indexed by blackhole::device_error.
  static constexpr const char *names[] = {
      nullptr,
      "NoC timeout",
      "invalid argument",
      "invalid launch packet",
      "more than eight SFPU registers in use (live vfloat values and float operands)",
      "compute operation without its init",
      "SFPU tile operation inside for_each_face or with live SFPU values",
      "multicast on a grid whose non-worker columns or rows the routers do not exclude",
      "more NoC write acknowledgements than the kernel's writes expect",
      "circular buffer call for no pages or past the end of the buffer",
      "DST index past the half of DST in use",
      "core outside the worker grid",
      "multicast rectangle outside the grid or with first after last",
      "multicast rectangle with no core but the sender",
      "NoC transfer of no bytes, of bytes not a multiple of 64, or between addresses that "
      "differ modulo 64",
  };
  static_assert(std::size(names) == blackhole::error_noc_alignment + 1);
  return error < std::size(names) && names[error] ? names[error] : "error " + std::to_string(error);
}

void barrier(context_impl &owner, const buffer_impl &buffer) {
  const std::unordered_set<tt::umd::CoreCoord> cores(buffer.m_targets.begin(),
                                                     buffer.m_targets.end());
  if (buffer.m_location == address_space::dram) {
    owner.device().dram_membar(owner.m_chip, cores);
  } else {
    owner.device().l1_membar(owner.m_chip, cores);
  }
}

// Throws unless an image's manifest field holds what this runtime expects.
// The image was built by another ARC version, which ARC does not support.
void expect(const nlohmann::json &object, const char *key, const nlohmann::json &expected,
            const std::string &what) {
  const auto found = object.find(key);
  const auto actual = found == object.end() ? nlohmann::json() : *found;
  if (actual != expected) {
    throw std::runtime_error("Embedded device image has " + what + " " + actual.dump() +
                             ", but this runtime expects " + what + " " + expected.dump() +
                             ". Rebuild the program with this ARC's arc++");
  }
}

// A registered device image, parsed and checked once.
struct kernel_image {
  // The registered bytes, which stay mapped for the life of the process.
  std::span<const std::byte> m_bytes;
  std::vector<Elf32_Phdr> m_segments;
  std::uint32_t m_entry = 0;
  std::uint32_t m_launch = 0;
  nlohmann::json m_manifest;
  const blackhole::processor_layout *m_processor = nullptr;

  void require_bytes(std::uint64_t offset, std::uint64_t bytes) const {
    if (offset > m_bytes.size() || bytes > m_bytes.size() - offset) {
      throw std::runtime_error("Truncated kernel ELF");
    }
  }

  template <typename T> T object(std::uint64_t offset) const {
    require_bytes(offset, sizeof(T));
    T result;
    std::memcpy(&result, m_bytes.data() + offset, sizeof(T));
    return result;
  }

  // Checks that every load segment and section the runtime reads lies in the
  // image, and that the image stays in its processor's window.
  explicit kernel_image(std::span<const std::byte> embedded) : m_bytes(embedded) {
    static_assert(std::endian::native == std::endian::little);
    const auto header = object<Elf32_Ehdr>(0);
    if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
        header.e_ident[EI_CLASS] != ELFCLASS32 || header.e_machine != EM_RISCV ||
        header.e_phentsize != sizeof(Elf32_Phdr) || header.e_shentsize != sizeof(Elf32_Shdr)) {
      throw std::runtime_error("Unsupported ARC kernel ELF format");
    }
    m_entry = header.e_entry;
    for (unsigned index = 0; index < header.e_phnum; ++index) {
      const auto segment =
          object<Elf32_Phdr>(std::uint64_t{header.e_phoff} + index * sizeof(Elf32_Phdr));
      if (segment.p_type == PT_LOAD) {
        require_bytes(segment.p_offset, segment.p_filesz);
        m_segments.push_back(segment);
      }
    }
    const auto section = [&](unsigned index) {
      return object<Elf32_Shdr>(std::uint64_t{header.e_shoff} + index * sizeof(Elf32_Shdr));
    };
    const auto names = section(header.e_shstrndx);
    require_bytes(names.sh_offset, names.sh_size);
    for (unsigned index = 0; index < header.e_shnum; ++index) {
      const auto current = section(index);
      const auto offset = std::min(current.sh_name, names.sh_size);
      const auto *start = reinterpret_cast<const char *>(m_bytes.data() + names.sh_offset + offset);
      const std::string_view name(start, strnlen(start, names.sh_size - offset));
      if (name == ".arc.launch" && current.sh_size == sizeof(blackhole::launch_packet)) {
        m_launch = current.sh_addr;
      }
      if (name == ".arc.kernel") {
        require_bytes(current.sh_offset, current.sh_size);
        const auto *data = reinterpret_cast<const char *>(m_bytes.data() + current.sh_offset);
        m_manifest = nlohmann::json::parse(data, data + current.sh_size);
      }
    }
    if (m_manifest.is_null()) {
      throw std::runtime_error("Kernel ELF lacks ARC ABI metadata");
    }
    expect(m_manifest, "format", blackhole::linked_image_format, "format");
    expect(m_manifest, "launch_abi", blackhole::launch_abi, "launch ABI");
    expect(m_manifest, "profile", blackhole::profile, "profile");
    const auto &kernels = m_manifest.at("kernels");
    for (const auto &schema : kernels) {
      expect(schema, "abi_version", blackhole::capture_abi, "capture ABI");
      if (!schema.at("kernel_id").is_string()) {
        throw std::runtime_error("Kernel ELF names a kernel without an ID");
      }
    }
    for (const auto &processor : blackhole::processors) {
      if (m_manifest.at("processor") == processor.name) {
        m_processor = &processor;
      }
    }
    // The image, and its launch packet, must be in its processor's window.
    const auto inside = [&](std::uint32_t address, std::uint32_t bytes) {
      return address >= m_processor->window &&
             bytes <= blackhole::image_window_bytes - (address - m_processor->window);
    };
    if (!m_processor || m_launch != m_processor->window || !inside(m_entry, instruction_bytes) ||
        !std::all_of(m_segments.begin(), m_segments.end(), [&](const auto &segment) {
          return inside(segment.p_paddr, std::max(segment.p_filesz, segment.p_memsz));
        })) {
      throw std::runtime_error("Kernel ELF does not fit its processor's image window");
    }
  }
};

struct image_kernel {
  const kernel_image *m_image;
  const nlohmann::json *m_schema;
  std::uint32_t m_index; // in the image's kernel table
};

// Finds a kernel by processor and kernel ID. Each image is parsed and checked
// once, by the first lookup after it registers, and its kernels indexed. An
// image that fails its checks adds no kernels, and a lookup that finds
// nothing reports why each such image failed, since a version mismatch is
// then the likely cause.
const image_kernel &find_kernel(const blackhole::processor_layout &processor,
                                const std::string &kernel_id) {
  struct image_index {
    std::mutex m_mutex;
    std::size_t m_parsed = 0;
    std::deque<kernel_image> m_images;
    std::map<std::pair<std::string_view, std::string>, image_kernel> m_kernels;
    std::string m_rejected;
  };
  // Never destroyed, so a launch that runs while the process exits can still
  // use it.
  static auto &index = *new image_index;
  std::lock_guard lock(index.m_mutex);
  const auto registered = embedded_device_images();
  for (; index.m_parsed < registered.size(); ++index.m_parsed) {
    const kernel_image *parsed = nullptr;
    try {
      parsed = &index.m_images.emplace_back(registered[index.m_parsed]);
    } catch (const std::exception &error) {
      index.m_rejected += std::string(". Rejected an embedded device image: ") + error.what();
      continue;
    }
    const auto &image = *parsed;
    const auto &kernels = image.m_manifest.at("kernels");
    for (std::uint32_t position = 0; position < kernels.size(); ++position) {
      index.m_kernels.try_emplace(
          {image.m_processor->name, kernels[position].at("kernel_id").get<std::string>()},
          image_kernel{&image, &kernels[position], position});
    }
  }
  const auto found = index.m_kernels.find({processor.name, kernel_id});
  if (found == index.m_kernels.end()) {
    throw std::runtime_error("No embedded device image matches the requested kernel" +
                             index.m_rejected);
  }
  return found->second;
}

// A DRAM accessor in a kernel's captures, which launch gives a bank table,
// or a circular buffer or semaphore, which launch gives an address.
struct captured_buffer {
  std::size_t m_offset;
  const buffer_impl *m_buffer;
};

struct prepared_kernel {
  const kernel_invocation *m_kernel;
  const processor_target *m_target;
  std::optional<noc> m_noc; // empty for a compute kernel
  const image_kernel *m_image;
  std::vector<captured_buffer> m_dram;
  std::vector<captured_buffer> m_unplaced;
};

prepared_kernel prepare(const kernel_invocation &kernel, const processor_target &target,
                        std::optional<noc> selected) {
  const auto &image = find_kernel(target.m_layout, kernel.arguments.kernel_id);
  if (image.m_schema->at("capture_bytes") != kernel.arguments.bytes.size()) {
    throw std::runtime_error("No embedded device image matches the requested kernel");
  }
  return {&kernel, &target, selected, &image, {}, {}};
}

// A strict write costs about 3 us per KiB on hardware, and a relaxed one
// about 1 us per call and 0.15 us per KiB. A launch writes with relaxed
// ordering, to ranges that do not overlap, and its L1 barrier then makes sure
// every write has landed before any RISC starts.
void write_local(context_impl &owner, tt::umd::CoreCoord core, std::uint32_t address,
                 const void *data, std::size_t bytes, std::size_t reserved_bytes = 0,
                 tt::umd::IoOrdering ordering = tt::umd::IoOrdering::Strict) {
  const auto count = std::max(bytes, reserved_bytes);
  if (count == 0) {
    return;
  }
  // UMD writes whole 32-bit words.
  std::vector<std::uint32_t> staging((count + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t));
  if (bytes) {
    std::memcpy(staging.data(), data, bytes);
  }
  owner.device().write_to_device(staging.data(), staging.size() * sizeof(std::uint32_t),
                                 owner.m_chip, core, address, ordering);
}

std::uint32_t packet_word(const std::vector<std::byte> &packet, std::size_t offset) {
  std::uint32_t value;
  if (offset > packet.size() || sizeof(value) > packet.size() - offset) {
    throw std::runtime_error("Invalid accessor argument offset");
  }
  std::memcpy(&value, packet.data() + offset, sizeof(value));
  return value;
}

bool holds(const buffer_impl &buffer, const core_coord &core) {
  return buffer.m_location == address_space::dram ||
         std::find(buffer.m_cores.begin(), buffer.m_cores.end(), core) != buffer.m_cores.end();
}

// Returns the candidate that holds every core in `cores`. Otherwise throws,
// naming a core that the candidate holding the first core lacks. A circular
// buffer or semaphore with no candidate was not created by this submission's
// handler, or its descriptor was changed.
const buffer_impl &held_everywhere(const std::vector<const buffer_impl *> &candidates,
                                   const core_set &cores, const std::string &what,
                                   bool submission_owned = false) {
  const auto everywhere = std::find_if(candidates.begin(), candidates.end(), [&](const auto *c) {
    return std::all_of(cores.begin(), cores.end(),
                       [&](const auto &core) { return holds(*c, core); });
  });
  if (everywhere != candidates.end()) {
    return **everywhere;
  }
  if (submission_owned && candidates.empty()) {
    throw std::invalid_argument(what + " was not created by this submission's handler, or its "
                                       "descriptor was changed");
  }
  std::string message = what + (submission_owned ? " is not" : " has no matching queue allocation");
  const auto first = std::find_if(candidates.begin(), candidates.end(),
                                  [&](const auto *c) { return holds(*c, cores.front()); });
  const auto *closest = first != candidates.end() ? *first
                        : candidates.empty()      ? nullptr
                                                  : candidates.front();
  if (closest) {
    const auto missing = std::find_if(cores.begin(), cores.end(),
                                      [&](const auto &core) { return !holds(*closest, core); });
    message += " on core " + describe(*missing);
  }
  throw std::invalid_argument(message);
}

// Matches each accessor, circular buffer, and semaphore in the kernel's
// captures to the one retained allocation that holds it on every core of the
// kernel, and records the DRAM accessors, circular buffers, and semaphores for
// launch. Two buffers on different cores can have equal descriptors, so a
// match on each core separately could bind different buffers on different
// cores. A circular buffer or semaphore matches by its identity, so a copy
// kept from another submission matches nothing.
void resolve_accessors(const context_impl &owner,
                       std::span<const std::shared_ptr<buffer_impl>> buffers,
                       prepared_kernel &kernel) {
  const auto &packet = kernel.m_kernel->arguments.bytes;
  const auto &cores = kernel.m_kernel->cores();
  const auto &fields = kernel.m_image->m_schema->at("fields");
  const auto tag = [](const nlohmann::json &field) {
    return field.at("accessor_member").get<int>();
  };
  // Each field's offset and tag, read from the JSON once: searching the JSON
  // for each accessor took 2.5 ms of a 130-core grid launch.
  std::set<std::pair<std::size_t, int>> tags;
  for (const auto &field : fields) {
    tags.emplace(field.at("offset").get<std::size_t>(), tag(field));
  }
  const auto tagged = [&](std::size_t offset, blackhole::capture_tag expected) {
    return tags.contains({offset, static_cast<int>(expected)});
  };
  for (const auto &field : fields) {
    if (tag(field) != blackhole::capture_base_address) {
      continue;
    }
    const auto offset = field.at("offset").get<std::size_t>();
    const auto word = [&](std::size_t member) { return packet_word(packet, offset + member); };
    const accessor_descriptor descriptor{word(offsetof(accessor_descriptor, base_address)),
                                         word(offsetof(accessor_descriptor, page_bytes)),
                                         word(offsetof(accessor_descriptor, bank_count)),
                                         word(offsetof(accessor_descriptor, bank_table_address))};
    // Only a circular-buffer descriptor may name a circular buffer, and its page
    // count, stream, and format must match the allocation. The device trusts
    // the page count and stream, and unpacks pages in the format.
    constexpr auto page_count = offsetof(circular_buffer_descriptor, page_count);
    constexpr auto stream = offsetof(circular_buffer_descriptor, stream);
    constexpr auto format = offsetof(circular_buffer_descriptor, format);
    const bool circular = tagged(offset + page_count, blackhole::capture_page_count) &&
                          tagged(offset + stream, blackhole::capture_stream) &&
                          tagged(offset + format, blackhole::capture_format);
    std::vector<const buffer_impl *> matches;
    for (const auto &candidate : buffers) {
      if (candidate->m_owner.get() != &owner || candidate->semaphore() ||
          circular != candidate->circular() || descriptor.bank_table_address != 0) {
        continue;
      }
      const auto actual =
          circular ? describe_circular_buffer(*candidate).storage : describe(*candidate);
      if (actual.base_address == descriptor.base_address &&
          actual.page_bytes == descriptor.page_bytes &&
          actual.bank_count == descriptor.bank_count &&
          (!circular || (word(page_count) == describe_circular_buffer(*candidate).page_count &&
                         word(stream) == unplaced_stream && word(format) == candidate->m_format))) {
        matches.push_back(candidate.get());
      }
    }
    const auto &allocation = held_everywhere(
        matches, cores, circular ? "Kernel circular buffer" : "Kernel accessor", circular);
    if (circular) {
      kernel.m_unplaced.push_back({offset, &allocation});
      continue;
    }
    if (descriptor.bank_count == 0) {
      continue;
    }
    // The TRISCs have no NoC, so a compute kernel reaches DRAM only through a
    // data-movement kernel and a circular buffer.
    if (!kernel.m_noc) {
      throw std::invalid_argument("A compute kernel cannot access a DRAM buffer");
    }
    kernel.m_dram.push_back({offset, &allocation});
  }
  for (const auto &field : fields) {
    if (tag(field) != blackhole::capture_semaphore) {
      continue;
    }
    // The semaphore operations are data-movement operations, like the NoC
    // operations they use.
    if (!kernel.m_noc) {
      throw std::invalid_argument("A compute kernel cannot capture a semaphore");
    }
    const auto address = packet_word(packet, field.at("offset").get<std::size_t>());
    std::vector<const buffer_impl *> matches;
    for (const auto &candidate : buffers) {
      if (candidate->m_owner.get() == &owner && candidate->semaphore() &&
          candidate->m_identity == address) {
        matches.push_back(candidate.get());
      }
    }
    kernel.m_unplaced.push_back({field.at("offset").get<std::size_t>(),
                                 &held_everywhere(matches, cores, "Kernel semaphore", true)});
  }
}

// Where `node` sits on `selected` in the coordinates a kernel addresses it
// with.
//
// NoC1 runs the opposite way across the same grid, so a node's untranslated
// NoC1 coordinates are its NoC0 coordinates mirrored. They are computed here
// rather than with UMD's NOC1 system: UMD reads its NoC1 tables from the SoC
// descriptor when one is given, and tt-metalium's blackhole_140_arch.yaml,
// which CI's ttsim uses, has none, so UMD throws for every node.
tt::xy_pair noc_address(const tt::umd::SocDescriptor &soc, tt::umd::CoreCoord node, noc selected,
                        bool translated) {
  const bool noc1 = selected == noc::noc_1;
  if (translated) {
    return soc.translate_chip_coord_to_translated(node, noc1 ? tt::umd::NocId::NOC1
                                                             : tt::umd::NocId::NOC0);
  }
  const auto noc0 = soc.translate_coord_to(node, tt::CoordSystem::NOC0).to_pair();
  if (!noc1) {
    return noc0;
  }
  return {soc.grid_size.x - 1 - noc0.x, soc.grid_size.y - 1 - noc0.y};
}

tt::xy_pair worker_address(const context_impl &owner, const core_coord &core, noc selected,
                           bool translated) {
  return noc_address(owner.soc(), owner.worker_noc0(core), selected, translated);
}

// True when the routers on `selected` leave out of multicasts every column
// and row inside the workers' span that holds no worker, such as column 8
// (L2CPU, security and router-only nodes) and column 9 (DRAM), which a
// rectangle of workers can span.
// tt-metal relies on board firmware for these masks too. A node they let
// through would receive the data, and its acknowledgement would break the
// multicast's count.
//
// Workaround for ttsim v1.11.5: on a simulator, both NoCs are checked
// against NoC0's masks, in NoC0 coordinates; see
// context_impl::read_noc_configuration.
bool routers_exclude_gaps(const context_impl &owner, noc selected, std::uint32_t width,
                          std::uint32_t height) {
  if (owner.m_simulator) {
    selected = noc::noc_0;
  }
  const auto &configuration = owner.m_nocs[noc_index(selected)];
  // The coordinates between the lowest and highest in `used` that are not in
  // it.
  const auto gaps = [](std::uint32_t used) {
    if (used == 0) {
      return std::uint32_t{0};
    }
    const auto low = std::countr_zero(used), high = 31 - std::countl_zero(used);
    const auto span =
        high - low == 31 ? ~std::uint32_t{0} : ((std::uint32_t{1} << (high - low + 1)) - 1) << low;
    return span & ~used;
  };
  std::uint32_t columns = 0, rows = 0;
  for (std::uint32_t x = 0; x < width; ++x) {
    columns |= std::uint32_t{1} << worker_address(owner, {x, 0}, selected, false).x;
  }
  for (std::uint32_t y = 0; y < height; ++y) {
    rows |= std::uint32_t{1} << worker_address(owner, {0, y}, selected, false).y;
  }
  const auto column_gaps = gaps(columns), row_gaps = gaps(rows);
  return (configuration.m_broadcast_disable_x & column_gaps) == column_gaps &&
         (configuration.m_broadcast_disable_y & row_gaps) == row_gaps;
}

// The logical worker grid's table for a kernel on `selected`. Blackhole
// harvests whole columns, so each logical column is one NoC column and each
// logical row one NoC row; the table relies on that and checks it.
blackhole::worker_grid make_worker_grid(const context_impl &owner, noc selected, bool translated) {
  const auto [width, height] = owner.grid_size();
  if (width > blackhole::max_grid_side || height > blackhole::max_grid_side) {
    throw std::runtime_error("Logical worker grid exceeds " +
                             std::to_string(blackhole::max_grid_side) + " cores a side");
  }
  const auto address = [&](std::uint32_t x, std::uint32_t y) {
    return worker_address(owner, {x, y}, selected, translated);
  };
  blackhole::worker_grid grid{.width = static_cast<std::uint8_t>(width),
                              .height = static_cast<std::uint8_t>(height),
                              .descending = 0,
                              .multicast = 0,
                              .columns = {},
                              .rows = {}};
  for (std::uint32_t x = 0; x < width; ++x) {
    grid.columns[x] = static_cast<std::uint8_t>(address(x, 0).x);
  }
  for (std::uint32_t y = 0; y < height; ++y) {
    grid.rows[y] = static_cast<std::uint8_t>(address(0, y).y);
  }
  for (std::uint32_t y = 0; y < height; ++y) {
    for (std::uint32_t x = 0; x < width; ++x) {
      const auto actual = address(x, y);
      if (actual.x != grid.columns[x] || actual.y != grid.rows[y] ||
          actual.x > blackhole::noc_coordinate_max || actual.y > blackhole::noc_coordinate_max) {
        throw std::runtime_error("Worker core (" + std::to_string(x) + ", " + std::to_string(y) +
                                 ") breaks the NoC's row and column layout");
      }
    }
  }
  const auto physical = [&](std::uint32_t x, std::uint32_t y) {
    return worker_address(owner, {x, y}, selected, false);
  };
  if (width > 1 && physical(1, 0).x < physical(0, 0).x) {
    grid.descending |= 1;
  }
  if (height > 1 && physical(0, 1).y < physical(0, 0).y) {
    grid.descending |= 2;
  }
  grid.multicast = routers_exclude_gaps(owner, selected, width, height);
  return grid;
}

struct bank_table {
  std::uint32_t m_address;
  std::vector<blackhole::bank_entry> m_entries;
};

// Adds to `tables` a bank table for each of the kernel's DRAM accessors, from
// `table_address` up, with coordinates for the kernel's NoC, and patches its
// address into `packet`. Throws std::bad_alloc when the tables overflow
// their reserved L1.
void bind_bank_tables(const context_impl &owner, const prepared_kernel &kernel, bool translated,
                      std::vector<std::byte> &packet, std::uint32_t &table_address,
                      std::vector<bank_table> &tables) {
  const auto &soc = owner.soc();
  for (const auto &[offset, buffer] : kernel.m_dram) {
    std::vector<blackhole::bank_entry> table;
    for (const auto &bank : buffer->m_targets) {
      const auto coordinates = noc_address(soc, bank, *kernel.m_noc, translated);
      if (coordinates.x > blackhole::noc_coordinate_max ||
          coordinates.y > blackhole::noc_coordinate_max) {
        throw std::runtime_error("DRAM bank coordinates exceed NoC address encoding");
      }
      table.push_back({blackhole::noc_coordinates(static_cast<std::uint32_t>(coordinates.x),
                                                  static_cast<std::uint32_t>(coordinates.y)),
                       0});
    }
    const auto bytes = static_cast<std::uint32_t>(table.size() * sizeof(table.front()));
    if (table_address >= blackhole::user_l1_begin ||
        bytes > blackhole::user_l1_begin - table_address) {
      throw std::bad_alloc();
    }
    std::memcpy(packet.data() + offset + offsetof(accessor_descriptor, bank_table_address),
                &table_address, sizeof(table_address));
    tables.push_back({table_address, std::move(table)});
    table_address = align_up(table_address + bytes, blackhole::noc_alignment);
  }
}

// One kernel's processor on one core, and where the kernel finds itself.
struct placed_kernel {
  const prepared_kernel *m_kernel;
  core_identity m_identity;
};

struct core_launch {
  core_coord m_logical;
  tt::umd::CoreCoord m_core; // NoC0
  std::vector<placed_kernel> m_kernels;
};

// Where one launch puts its submission's circular buffers and semaphores. It
// holds their L1 in the cores' pools, beside the queue's buffers, until it
// goes. Launch runs one submission at a time, so the next launch can reuse the
// same L1 and streams. It takes the pool mutex only while it places and frees.
class placements {
public:
  struct placement {
    std::uint32_t m_address = 0;
    std::uint32_t m_stream = 0;
  };

  explicit placements(std::shared_ptr<context_impl> owner) : m_owner(std::move(owner)) {}

  // Places each circular buffer and semaphore in `buffers`, in submission
  // order. A circular buffer takes the stream submit picked for it.
  void place(std::span<const buffer_impl *const> buffers) {
    std::lock_guard lock(m_owner->m_pool_mutex);
    for (const auto *buffer : buffers) {
      auto &where = m_placed[buffer];
      where.m_stream = buffer->m_stream;
      if (buffer->m_shares) {
        where.m_address = m_placed.at(buffer->m_shares).m_address;
      } else if (buffer->m_backing) {
        where.m_address = buffer->m_address;
      } else {
        std::vector<range_allocator *> pools;
        for (const auto &core : buffer->m_cores) {
          pools.push_back(&l1_pool(*m_owner, core));
        }
        try {
          where.m_address =
              m_ranges.emplace_back(m_owner, std::move(pools), buffer->m_bytes).m_address;
        } catch (const std::bad_alloc &) {
          throw std::runtime_error(
              "A circular buffer or semaphore needs " + std::to_string(buffer->m_bytes) +
              " bytes of L1 on core " + describe(buffer->m_cores.front()) +
              (buffer->m_cores.size() > 1 ? " and its other cores" : "") +
              " at one address, beside the queue's L1 buffers and the submission's others");
        }
      }
    }
  }

  const placement &at(const buffer_impl &buffer) const { return m_placed.at(&buffer); }

private:
  std::shared_ptr<context_impl> m_owner;
  std::deque<reservation> m_ranges;
  std::map<const buffer_impl *, placement> m_placed;
};

// Writes the launch addresses and streams of the kernel's circular buffers and
// semaphores into `packet`, over the identities submit matched.
void bind_placements(const prepared_kernel &kernel, const placements &placed,
                     std::vector<std::byte> &packet) {
  static_assert(offsetof(circular_buffer_descriptor, storage.base_address) == 0 &&
                offsetof(semaphore_descriptor, address) == 0);
  for (const auto &[offset, buffer] : kernel.m_unplaced) {
    const auto &where = placed.at(*buffer);
    std::memcpy(packet.data() + offset, &where.m_address, sizeof(where.m_address));
    if (buffer->circular()) {
      std::memcpy(packet.data() + offset + offsetof(circular_buffer_descriptor, stream),
                  &where.m_stream, sizeof(where.m_stream));
    }
  }
}
} // namespace

// A submission checked against its context and grouped by core, ready to run.
class launch_plan {
public:
  explicit launch_plan(handler submission) : m_submission(std::move(submission)) {}

  // Owns the kernels' arguments and retains their buffers.
  handler m_submission;
  std::vector<prepared_kernel> m_kernels;
  // In the order the submission first names each core.
  std::vector<core_launch> m_cores;
  // The circular buffers and semaphores, in creation order.
  std::vector<const buffer_impl *> m_unplaced;
};

namespace {
// What launch writes to one core: each kernel's launch packet, and the bank
// tables its DRAM accessors use.
struct core_load {
  struct kernel_load {
    const prepared_kernel *m_kernel;
    blackhole::launch_packet m_packet;
  };

  const core_launch *m_core;
  std::vector<kernel_load> m_kernels;
  std::vector<bank_table> m_tables;
};

// Builds each kernel's launch packet and bank tables for one core, without
// device I/O.
core_load prepare_core(context_impl &owner, const core_launch &core, const placements &placed) {
  core_load result{&core, {}, {}};
  result.m_kernels.reserve(core.m_kernels.size());
  auto table_address = blackhole::bank_table_begin;
  for (const auto &[kernel, identity] : core.m_kernels) {
    auto packet = kernel->m_kernel->arguments.bytes;
    bind_placements(*kernel, placed, packet);
    blackhole::worker_grid grid{};
    if (kernel->m_noc) {
      const auto &configuration = owner.m_nocs[noc_index(*kernel->m_noc)];
      bind_bank_tables(owner, *kernel, configuration.m_translates, packet, table_address,
                       result.m_tables);
      grid = configuration.m_grid;
    }
    result.m_kernels.push_back({kernel,
                                {.abi_version = blackhole::launch_abi,
                                 .capture_bytes = static_cast<std::uint32_t>(packet.size()),
                                 .status = blackhole::launch_pending,
                                 .kernel_index = kernel->m_image->m_index,
                                 .noc = kernel->m_noc ? noc_index(*kernel->m_noc) : 0,
                                 .core = identity,
                                 .grid = grid,
                                 .captures = {}}});
    if (!packet.empty()) {
      std::memcpy(result.m_kernels.back().m_packet.captures, packet.data(), packet.size());
    }
  }
  return result;
}

std::tuple<std::size_t, std::size_t, std::uint32_t>
resident_key(tt::umd::CoreCoord core, const blackhole::processor_layout &layout) {
  return {core.x, core.y, layout.window};
}

// Loads each kernel's image, bank tables, and launch packet on one core and
// points each RISC at its entry. An image the RISC already holds needs only
// the initial values of its .data, which the last kernel may have changed;
// startup zeroes .bss, the rest of the writable segment.
void load_core(context_impl &owner, const core_load &load) {
  const auto core = load.m_core->m_core;
  const auto write = [&](std::uint32_t address, const void *data, std::size_t bytes,
                         std::size_t reserved_bytes = 0) {
    write_local(owner, core, address, data, bytes, reserved_bytes, tt::umd::IoOrdering::Relaxed);
  };
  const std::array<std::uint32_t, blackhole::processor_count> summary{};
  write(blackhole::status_summary_address, summary.data(), sizeof(summary));
  for (const auto &table : load.m_tables) {
    write(table.m_address, table.m_entries.data(),
          table.m_entries.size() * sizeof(blackhole::bank_entry));
  }
  // Each override register's bits for this core's RISCs, and whether one of
  // them has a new start address.
  std::map<std::uint32_t, std::pair<std::uint32_t, bool>> reset_pc_overrides;
  for (const auto &[kernel, packet] : load.m_kernels) {
    const auto &image = *kernel->m_image->m_image;
    const auto &layout = kernel->m_target->m_layout;
    auto &resident = owner.m_resident[resident_key(core, layout)];
    const bool loaded = resident == &image;
    if (kernel->m_target->m_risc != tt::umd::RiscType::BRISC) {
      auto &[bits, changed] = reset_pc_overrides[layout.reset_pc_override];
      bits |= layout.reset_pc_override_bit;
      changed |= !loaded;
    }
    for (const auto &segment : image.m_segments) {
      // The launch packet takes the place of the image's own.
      if (segment.p_paddr == image.m_launch) {
        continue;
      }
      if (!loaded) {
        write(segment.p_paddr, image.m_bytes.data() + segment.p_offset, segment.p_filesz,
              segment.p_memsz);
      } else if ((segment.p_flags & PF_W) != 0) {
        write(segment.p_paddr, image.m_bytes.data() + segment.p_offset, segment.p_filesz);
      }
    }
    // The kernel reads no further than its captures.
    write(layout.window, &packet,
          offsetof(blackhole::launch_packet, captures) + packet.capture_bytes);
    if (loaded) {
      continue;
    }
    resident = &image;
    const auto destination = image.m_entry;
    if (kernel->m_target->m_risc == tt::umd::RiscType::BRISC) {
      const auto jump = jump_from_zero(destination);
      write(blackhole::brisc_reset_address, &jump, sizeof(jump));
    } else {
      owner.device().write_to_device_reg(&destination, sizeof(destination), owner.m_chip, core,
                                         layout.reset_pc);
    }
  }
  // The three TRISCs share one override register, and RISC reset keeps it.
  for (const auto &[address, override] : reset_pc_overrides) {
    if (override.second) {
      owner.device().write_to_device_reg(&override.first, sizeof(override.first), owner.m_chip,
                                         core, address);
    }
  }
}

// Sets the page counters of the circular buffers on `core`, so each
// submission starts with them empty, or full for a backed circular buffer
// that starts filled.
void reset_circular_buffers(context_impl &owner, std::span<const buffer_impl *const> buffers,
                            const placements &placed, const core_launch &core) {
  for (const auto *buffer : buffers) {
    if (!buffer->circular() || !holds(*buffer, core.m_logical)) {
      continue;
    }
    const auto stream = placed.at(*buffer).m_stream;
    const std::uint32_t popped = 0;
    const std::uint32_t pushed =
        buffer->m_filled ? static_cast<std::uint32_t>(buffer->m_bytes / buffer->m_page_bytes) : 0;
    owner.device().write_to_device_reg(
        &popped, sizeof(popped), owner.m_chip, core.m_core,
        blackhole::stream_register(stream, blackhole::stream_pages_popped));
    owner.device().write_to_device_reg(
        &pushed, sizeof(pushed), owner.m_chip, core.m_core,
        blackhole::stream_register(stream, blackhole::stream_pages_pushed));
  }
}

// Writes each semaphore's initial value, and adds its cores to `targets`.
void initialize_semaphores(context_impl &owner, std::span<const buffer_impl *const> buffers,
                           const placements &placed,
                           std::unordered_set<tt::umd::CoreCoord> &targets) {
  for (const auto *buffer : buffers) {
    if (!buffer->semaphore()) {
      continue;
    }
    for (const auto &core : buffer->m_targets) {
      write_local(owner, core, placed.at(*buffer).m_address, &*buffer->m_initial_value,
                  sizeof(*buffer->m_initial_value), 0, tt::umd::IoOrdering::Relaxed);
      targets.insert(core);
    }
  }
}

// Polls every kernel's status until all complete. Throws for the first
// failure it reads, or when the deadline passes. One read of a core's status
// summary gives the status of each of its RISCs.
void wait_for_kernels(context_impl &owner, const std::vector<core_launch> &cores) {
  using summary = std::array<std::uint32_t, blackhole::processor_count>;
  const auto status = [](const summary &statuses, const placed_kernel &placed) {
    return statuses[blackhole::status_summary_word(placed.m_kernel->m_target->m_layout.window)];
  };
  struct running {
    const core_launch *m_core;
    summary m_statuses{};
  };
  std::vector<running> pending;
  for (const auto &core : cores) {
    pending.push_back({&core});
  }
  const auto deadline = std::chrono::steady_clock::now() + owner.m_launch_timeout;
  while (!pending.empty()) {
    for (auto entry = pending.begin(); entry != pending.end();) {
      owner.device().read_from_device(entry->m_statuses.data(), owner.m_chip, entry->m_core->m_core,
                                      blackhole::status_summary_address, sizeof(entry->m_statuses));
      bool complete = true;
      for (const auto &placed : entry->m_core->m_kernels) {
        const auto value = status(entry->m_statuses, placed);
        if ((value & blackhole::launch_failed) != 0) {
          throw std::runtime_error(
              std::string("Device kernel on ") + placed.m_kernel->m_target->m_layout.name +
              " of core " + describe(entry->m_core->m_logical) +
              " failed: " + device_error_name(value & ~blackhole::launch_failed));
        }
        complete &= value == blackhole::launch_complete;
      }
      entry = complete ? pending.erase(entry) : entry + 1;
    }
    if (!pending.empty() && std::chrono::steady_clock::now() >= deadline) {
      std::size_t running_riscs = 0;
      std::string statuses;
      for (const auto &entry : pending) {
        for (const auto &placed : entry.m_core->m_kernels) {
          const auto value = status(entry.m_statuses, placed);
          if (value == blackhole::launch_complete) {
            continue;
          }
          if (++running_riscs <= 8) {
            statuses += " " + describe(entry.m_core->m_logical) + " " +
                        placed.m_kernel->m_target->m_layout.name + "=" + std::to_string(value);
          }
        }
      }
      throw std::runtime_error("Kernel launch timed out, " + std::to_string(running_riscs) +
                               " RISCs still running:" + statuses);
    }
  }
}
} // namespace

std::shared_ptr<launch_plan> plan_launch(const std::shared_ptr<context_impl> &owner,
                                         handler submission) {
  if (!owner) {
    throw std::logic_error("Cannot launch using a moved-from queue");
  }
  auto plan = std::make_shared<launch_plan>(std::move(submission));
  const auto invocations = plan->m_submission.kernels();
  if (invocations.empty()) {
    return plan;
  }
  for (const auto &kernel : invocations) {
    for (const auto &core : kernel.cores()) {
      if (!owner->m_workers.contains({core.x, core.y})) {
        throw std::invalid_argument("Kernel targets unavailable logical core " + describe(core));
      }
    }
  }
  const auto &buffers = access::buffers(plan->m_submission);
  for (const auto &kernel : invocations) {
    if (const auto *movement = std::get_if<data_movement_config>(&kernel.config)) {
      const auto processor = static_cast<std::size_t>(movement->processor);
      plan->m_kernels.push_back(prepare(kernel, targets[processor], movement->noc));
    } else {
      for (const auto &trisc : std::span(targets).subspan(2)) {
        plan->m_kernels.push_back(prepare(kernel, trisc, std::nullopt));
      }
    }
  }
  for (auto &kernel : plan->m_kernels) {
    resolve_accessors(*owner, buffers, kernel);
  }
  for (const auto &buffer : buffers) {
    if (buffer->m_owner != owner) {
      continue;
    }
    if (buffer->circular() || buffer->semaphore()) {
      plan->m_unplaced.push_back(buffer.get());
    }
  }

  std::map<std::pair<std::size_t, std::size_t>, std::size_t> core_positions;
  for (const auto &kernel : plan->m_kernels) {
    const auto &set = kernel.m_kernel->cores();
    for (std::size_t index = 0; index < set.size(); ++index) {
      const auto logical = set[index];
      auto [position, inserted] =
          core_positions.try_emplace({logical.x, logical.y}, plan->m_cores.size());
      if (inserted) {
        plan->m_cores.push_back({logical, owner->worker_noc0(logical), {}});
      }
      plan->m_cores[position->second].m_kernels.push_back(
          {&kernel,
           {.index = static_cast<std::uint32_t>(index),
            .count = static_cast<std::uint32_t>(set.size()),
            .x = logical.x,
            .y = logical.y}});
    }
  }
  return plan;
}

operation_failure launch(const std::shared_ptr<context_impl> &owner, const launch_plan &plan) {
  const auto &cores = plan.m_cores;
  if (cores.empty()) {
    return {};
  }
  // Places the submission and builds everything launch writes before any
  // device I/O, so a failure here, such as too little L1 beside the queue's
  // buffers or too many bank tables, leaves the device as it was and fails
  // only this submission. Declared first, so it frees its L1 last.
  placements placed(owner);
  std::vector<core_load> loads;
  loads.reserve(cores.size());
  try {
    placed.place(plan.m_unplaced);
    for (const auto &core : cores) {
      loads.push_back(prepare_core(*owner, core, placed));
    }
  } catch (...) {
    return std::current_exception();
  }

  // From here, an exception ends the context: a UMD call failed, or a kernel
  // failed or timed out, and the device's state is unknown.
  const auto reset_all = [&] {
    for (const auto &core : cores) {
      owner->device().assert_risc_reset(owner->m_chip, core.m_core, tt::umd::RiscType::ALL);
    }
  };
  // A core that an earlier launch reset holds its RISCs in reset still.
  const auto reset_running = [&] {
    for (const auto &core : cores) {
      if (!owner->m_held_in_reset.contains({core.m_core.x, core.m_core.y})) {
        owner->device().assert_risc_reset(owner->m_chip, core.m_core, tt::umd::RiscType::ALL);
      }
    }
  };
  try {
    reset_running();
    std::unordered_set<tt::umd::CoreCoord> targets;
    for (const auto &load : loads) {
      load_core(*owner, load);
      reset_circular_buffers(*owner, plan.m_unplaced, placed, *load.m_core);
      targets.insert(load.m_core->m_core);
    }
    // Before any RISC starts, so no kernel's increment reaches a semaphore
    // that still holds the last submission's value.
    initialize_semaphores(*owner, plan.m_unplaced, placed, targets);
    owner->device().l1_membar(owner->m_chip, targets);
    // One release per core starts its RISCs together.
    for (const auto &core : cores) {
      owner->m_held_in_reset.erase({core.m_core.x, core.m_core.y});
      auto riscs = tt::umd::RiscType::NONE;
      for (const auto &placed : core.m_kernels) {
        riscs |= placed.m_kernel->m_target->m_risc;
      }
      owner->device().deassert_risc_reset(owner->m_chip, core.m_core, riscs, false);
    }
    wait_for_kernels(*owner, cores);
  } catch (...) {
    reset_all();
    throw;
  }
  reset_all();
  for (const auto &core : cores) {
    owner->m_held_in_reset.insert({core.m_core.x, core.m_core.y});
  }
  return {};
}

namespace {
struct page_location {
  tt::umd::CoreCoord m_target;
  std::uint64_t m_address;
};

// Where host copies find page `page` of `buffer`. DRAM deals pages round-robin
// over its banks, a sharded L1 buffer gives each core a block, and an
// interleaved L1 buffer, which host copies reach on one core only, holds every
// page there.
page_location locate(const buffer_impl &buffer, std::size_t page) {
  if (buffer.m_sharded) {
    return {buffer.m_targets[page / buffer.m_core_pages],
            buffer.m_address + page % buffer.m_core_pages * buffer.m_page_bytes};
  }
  const auto banks = buffer.m_targets.size();
  return {buffer.m_targets[page % banks], buffer.m_address + page / banks * buffer.m_page_bytes};
}
} // namespace

// One UMD call per page. Writing a sharded buffer's block per core in one
// call measured no faster: 130 MiB over 130 cores takes 0.43 s either way.
void copy_buffer(context_impl &owner, const buffer_impl &buffer, std::span<const std::byte> host,
                 bool to_device) {
  if (!to_device) {
    barrier(owner, buffer);
  }
  auto *const data = const_cast<std::byte *>(host.data());
  std::vector<std::uint32_t> staging(buffer.m_page_bytes / sizeof(std::uint32_t));
  for (std::size_t offset = 0, page = 0; offset < host.size();
       offset += buffer.m_page_bytes, ++page) {
    const auto count = std::min<std::size_t>(buffer.m_page_bytes, host.size() - offset);
    const auto location = locate(buffer, page);
    if (to_device) {
      std::fill(staging.begin(), staging.end(), 0);
      std::memcpy(staging.data(), data + offset, count);
      owner.device().write_to_device(staging.data(), buffer.m_page_bytes, owner.m_chip,
                                     location.m_target, location.m_address);
    } else {
      owner.device().read_from_device(staging.data(), owner.m_chip, location.m_target,
                                      location.m_address, buffer.m_page_bytes);
      std::memcpy(data + offset, staging.data(), count);
    }
  }
  if (to_device) {
    barrier(owner, buffer);
  }
}

namespace {

// ARC leaves the first 1 MiB of each DRAM bank unused.
constexpr std::uint64_t dram_begin = 0x100000;
constexpr std::uint64_t address_limit = std::uint64_t{1} << 32;

// UMD's dram_membar sets and clears a 4-byte flag at this address in each
// bank a buffer copy touches. It must stay inside the unused first MiB, or
// every copy would overwrite a buffer's bytes.
constexpr std::uint32_t dram_barrier_address = 0x40;
static_assert(dram_barrier_address + sizeof(std::uint32_t) <= dram_begin);

// The DRAM endpoint ARC uses for each physical channel: each dram_view's NoC0
// worker_endpoint in tt-metal's blackhole_140_arch.yaml. tt-metal runs no
// DRISC code on these, so they always reach GDDR, from both NoCs. Every
// endpoint reaches GDDR after a chip reset, but a program can switch the
// others' NIUs to stream mode (NIU_CFG_0 bit 15 clear), which sends all
// traffic to the DRISC's 128 KiB L1 and lasts until the next reset. A buffer
// there wraps onto itself, and its offset 0x100040 lands on the barrier flag.
constexpr std::array<int, 8> dram_gddr_endpoint = {2, 0, 0, 0, 2, 2, 2, 2};

tt::umd::ClusterOptions cluster_options(const discovery_options &options) {
  check_discovery_options(options, "queue");
  tt::umd::ClusterOptions result;
  result.chip_type = tt::umd::ChipType::SILICON;
#ifdef TT_UMD_BUILD_SIMULATION
  if (options.backend == backend::simulator) {
    result.chip_type = tt::umd::ChipType::SIMULATION;
    result.simulator_directory = options.simulator_path;
  }
#endif
  return result;
}

} // namespace

context_impl::device_lease::device_lease(const tt::umd::ClusterOptions &options) {
  if (options.chip_type == tt::umd::ChipType::SIMULATION) {
    auto path = options.simulator_directory;
    if (std::filesystem::is_directory(path)) {
      path /= "libttsim.so";
    }
    m_key = std::filesystem::canonical(path).string();
  } else {
    m_key = "hardware";
  }
  std::lock_guard lock(m_mutex);
  if (!m_active.insert(m_key).second) {
    throw std::logic_error("Device already has a live ARC queue context");
  }
}

context_impl::device_lease::~device_lease() {
  std::lock_guard lock(m_mutex);
  m_active.erase(m_key);
}

context_impl::context_impl(const discovery_options &options)
    : context_impl(cluster_options(options)) {}

context_impl::context_impl(const tt::umd::ClusterOptions &options)
    : m_lease(options), m_simulator(options.chip_type == tt::umd::ChipType::SIMULATION),
      m_launch_timeout(m_simulator ? simulator_launch_timeout : hardware_launch_timeout),
      m_cluster(std::make_unique<tt::umd::Cluster>(options)) {
  const auto devices = m_cluster->get_target_device_ids();
  if (devices.size() != 1 || !m_cluster->get_target_remote_device_ids().empty()) {
    throw std::runtime_error(
        "ARC queues require one local device; select hardware with TT_VISIBLE_DEVICES");
  }
  m_chip = *devices.begin();
  m_soc = &m_cluster->get_soc_descriptor(m_chip);
  const auto &soc = *m_soc;
  // Allocation, copies, launch, and the barrier address below all use
  // Blackhole's memory map.
  if (soc.arch != tt::ARCH::BLACKHOLE) {
    throw std::runtime_error("ARC supports Blackhole devices only, but the device is " +
                             tt::arch_to_str(soc.arch));
  }
  for (const auto &worker : soc.get_cores(tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL)) {
    m_workers.emplace(worker.x, worker.y);
  }
  // UMD numbers the unharvested channels from 0, so logical channel n is the
  // nth physical channel whose harvesting bit is clear.
  int channel = 0;
  for (std::size_t physical = 0;
       physical < dram_gddr_endpoint.size() && channel < soc.get_num_dram_channels(); ++physical) {
    if ((soc.harvesting_masks.dram_harvesting_mask >> physical) & 1) {
      continue;
    }
    m_dram_banks.push_back(soc.get_dram_core_for_channel(channel++, dram_gddr_endpoint[physical]));
  }
  if (m_dram_banks.empty()) {
    throw std::runtime_error("Device has no usable DRAM channels");
  }
  m_dram_pool =
      range_allocator(dram_begin, std::min<std::uint64_t>(soc.dram_bank_size, address_limit));
  m_cluster->set_barrier_address_params({.tensix_l1_barrier_base = blackhole::l1_barrier_address,
                                         .eth_l1_barrier_base = blackhole::l1_barrier_address,
                                         .dram_barrier_base = dram_barrier_address});
  try {
    m_cluster->start_device({});
    m_started = true;
    read_noc_configuration();
  } catch (...) {
    try {
      m_cluster->close_device();
    } catch (...) {
    }
    throw;
  }
  m_worker = std::thread(&context_impl::run, this);
}

// Reads each NoC's settings from the NIU and router of worker (0, 0), and
// builds each NoC's worker grid from them. They are chip-wide and do not
// change while the device is open. Reading them here keeps launch's checks
// free of device I/O, so a launch that fails them has not touched the device.
//
// Workaround for ttsim v1.11.5: ttsim reports NoC0's router masks, in NoC0
// coordinates, on both NoCs, and routes NoC1 multicasts correctly with them,
// so on a simulator both NoCs take NoC0's masks.
void context_impl::read_noc_configuration() {
  const auto origin = worker_noc0({0, 0});
  const auto read = [&](std::uint32_t index, std::uint32_t offset) {
    std::uint32_t value = 0;
    m_cluster->read_from_device_reg(
        &value, m_chip, origin, blackhole::noc0_registers + index * blackhole::noc_stride + offset,
        sizeof(value));
    return value;
  };
  for (std::uint32_t index = 0; index < m_nocs.size(); ++index) {
    auto &noc = m_nocs[index];
    noc.m_translates = read(index, blackhole::noc_niu_config) & blackhole::noc_translate_enable;
    const auto routers = m_simulator ? 0 : index;
    noc.m_broadcast_disable_x = read(routers, blackhole::noc_broadcast_disable_x);
    noc.m_broadcast_disable_y = read(routers, blackhole::noc_broadcast_disable_y);
  }
  for (std::uint32_t index = 0; index < m_nocs.size(); ++index) {
    m_nocs[index].m_grid =
        make_worker_grid(*this, static_cast<noc>(index), m_nocs[index].m_translates);
  }
}

tt::umd::CoreCoord context_impl::worker_noc0(const core_coord &core) const {
  return soc().translate_coord_to(
      tt::umd::CoreCoord(core.x, core.y, tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL),
      tt::CoordSystem::NOC0);
}

core_coord context_impl::grid_size() const {
  std::size_t width = 0, height = 0;
  for (const auto &[x, y] : m_workers) {
    width = std::max(width, x + 1);
    height = std::max(height, y + 1);
  }
  if (m_workers.size() != width * height) {
    throw std::runtime_error("Logical worker cores do not form a grid");
  }
  // The sides count worker cores, so they fit in 32 bits.
  return {static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
}

tt::umd::Cluster &context_impl::device() {
  if (std::this_thread::get_id() != m_worker_id.load(std::memory_order_relaxed)) {
    throw std::logic_error("Only the context's worker thread may call UMD");
  }
  return *m_cluster;
}

context_impl::~context_impl() {
  {
    std::lock_guard lock(m_work_mutex);
    m_stopping = true;
  }
  m_work_ready.notify_one();
  if (m_worker.joinable()) {
    m_worker.join();
  }
  if (m_started) {
    try {
      m_cluster->close_device();
    } catch (...) {
    }
  }
}

std::shared_ptr<event_impl> context_impl::enqueue(std::function<operation_failure()> operation) {
  auto completion = std::make_shared<event_impl>();
  {
    std::lock_guard lock(m_work_mutex);
    if (m_failure) {
      std::rethrow_exception(m_failure);
    }
    if (m_stopping) {
      throw std::logic_error("Cannot enqueue work on a stopping context");
    }
    m_work.push_back({std::move(operation), completion});
  }
  m_work_ready.notify_one();
  return completion;
}

void context_impl::drain() noexcept {
  try {
    enqueue([] { return operation_failure(); })->m_completion.wait();
    return;
  } catch (...) {
  }
  // After a failure, wait until the worker has released its operations.
  std::unique_lock lock(m_work_mutex);
  m_work_ready.wait(lock, [this] { return m_worker_done; });
}

void context_impl::run() {
  m_worker_id = std::this_thread::get_id();
  for (;;) {
    work_item item;
    {
      std::unique_lock lock(m_work_mutex);
      m_work_ready.wait(lock, [this] { return m_stopping || !m_work.empty(); });
      if (m_work.empty()) {
        break;
      }
      item = std::move(m_work.front());
      m_work.pop_front();
    }

    operation_failure failure;
    bool fatal = false;
    try {
      failure = item.m_operation();
    } catch (...) {
      failure = std::current_exception();
      fatal = true;
    }
    // An operation can own this context through its captures. Release it before
    // waking a waiter, or the last reference can drop on this thread, and the
    // destructor would join the thread it runs on.
    item.m_operation = nullptr;
    if (!fatal) {
      item.m_completion->complete(failure);
      continue;
    }

    std::deque<work_item> cancelled;
    {
      std::lock_guard lock(m_work_mutex);
      m_failure = failure;
      m_stopping = true;
      cancelled.swap(m_work);
    }
    for (auto &pending : cancelled) {
      pending.m_operation = nullptr;
    }
    item.m_completion->complete(failure);
    for (auto &pending : cancelled) {
      pending.m_completion->complete(failure);
    }
    break;
  }
  {
    std::lock_guard lock(m_work_mutex);
    m_worker_done = true;
  }
  m_work_ready.notify_all();
}

} // namespace arc::detail

namespace arc {
namespace {
discovery_options default_context_options() {
  discovery_options options;
  if (const auto *path = std::getenv("ARC_SIMULATOR_PATH"); path && *path) {
    options.backend = backend::simulator;
    options.simulator_path = path;
  }
  return options;
}
} // namespace

context::context() {
  static auto default_implementation =
      std::make_shared<detail::context_impl>(default_context_options());
  m_impl = default_implementation;
}

context::context(const discovery_options &options)
    : m_impl(std::make_shared<detail::context_impl>(options)) {}

} // namespace arc

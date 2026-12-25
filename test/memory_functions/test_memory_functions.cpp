// Data the device works on from its captures, checked against the host
// doing the same: captured fields of every size, and device calls to memcpy,
// memmove, memset, and memcmp. Each kernel works on its own 4 KiB slice of
// an L1 buffer, and the host runs the same function on its own copy.
//
// The wire format puts each captured field at a multiple of its size, up to
// 4 bytes, so `mixed` needs padding on the wire. Clang turns copies, fills,
// and comparisons that are large or have a size it does not know into calls
// to the C library functions, and the device image must define them: each
// `exercise` kernel captures 608 bytes of fields.
#include "../common/arc_catch.hpp"

#include <arc/arc.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <vector>

namespace {

constexpr arc::core_coord core{0, 0};
constexpr std::uint32_t slice_bytes = 4096;
constexpr std::uint32_t slices = 3;

// Kernel names declared inside a function can mangle differently on the host
// and the device.
struct brisc_memory;
struct ncrisc_memory;
struct compute_memory;
struct data_movement_captures;
struct compute_captures;

// The plugin accepts captures of scalars nested in structs, but no arrays.
struct quad {
  std::uint32_t a, b, c, d;
};
struct block {
  quad a, b, c, d;
};
struct fields {
  block a, b, c, d, e, f, g, h, i;
  quad j, k;
};
static_assert(sizeof(fields) == 608);

// Sizes and offsets the kernel reads from its captures, so Clang cannot
// expand the calls that use them inline.
struct sizes {
  std::uint32_t count;
  std::uint32_t head;
  std::uint32_t fill;
  std::uint32_t shift;
};

// Packed without padding, every field after `a` would be misaligned. The
// plugin rejects a closure with tail padding, so the fields fill 32 bytes.
struct mixed {
  std::uint8_t a;
  std::uint16_t b;
  std::uint32_t c;
  std::uint8_t d;
  std::uint32_t e;
  std::uint64_t f;
  std::uint16_t g;
  std::uint8_t h;
  std::uint8_t i;
  float j;
};
static_assert(sizeof(mixed) == 32);

constexpr mixed values{.a = 0xa1,
                       .b = 0xb2c3,
                       .c = 0xc4d5e6f7,
                       .d = 0xd8,
                       .e = 0xe9fa0b1c,
                       .f = 0x0123456789abcdef,
                       .g = 0x2d3e,
                       .h = 0x4f,
                       .i = 0x50,
                       .j = 1.5f};

// Runs on the device and on the host: writes each field of `m` widened to a
// word, `f` as two.
void record(const mixed &m, unsigned char *slice) {
  auto *out = reinterpret_cast<volatile std::uint32_t *>(slice);
  out[0] = m.a;
  out[1] = m.b;
  out[2] = m.c;
  out[3] = m.d;
  out[4] = m.e;
  out[5] = static_cast<std::uint32_t>(m.f);
  out[6] = static_cast<std::uint32_t>(m.f >> 32);
  out[7] = m.g;
  out[8] = m.h;
  out[9] = m.i;
  out[10] = std::bit_cast<std::uint32_t>(m.j);
}

std::int32_t sign(int value) { return (value > 0) - (value < 0); }

// Runs on the device and on the host. Odd offsets and lengths take the byte
// loops before and after the words. Every region stays inside the 4 KiB slice
// for the sizes in `run`.
inline void exercise(unsigned char *m, const fields &f, const sizes &s) {
  // 608 bytes of what the host wrote: too many stores to expand, so this is a
  // memcpy call whatever the optimizer does with the captures.
  __builtin_memcpy(m + 640, m, sizeof f);
  __builtin_memcpy(m, &f, sizeof f);
  __builtin_memset(m + 1280 + s.head, static_cast<int>(s.fill), s.count);
  // Source and destination aligned differently, then alike.
  __builtin_memcpy(m + 1600 + s.head, m + 3, s.count);
  __builtin_memcpy(m + 1920 + s.head, m + 640 + s.head, s.count);
  // Overlapping moves up and down, by bytes and by words.
  __builtin_memmove(m + 2240 + s.shift, m + 2240, s.count);
  __builtin_memmove(m + 2560, m + 2560 + s.shift, s.count);
  __builtin_memmove(m + 2880 + 4 * s.shift, m + 2880, s.count);
  __builtin_memmove(m + 3200, m + 3200 + 4 * s.shift, s.count);
  auto *results = reinterpret_cast<std::int32_t *>(m + 3584);
  results[0] = sign(__builtin_memcmp(m, m + 640, s.count));
  results[1] = sign(__builtin_memcmp(m + 1600 + s.head, m + 3, s.count));
  results[2] = sign(__builtin_memcmp(m, m + 1, s.count));
  results[3] = sign(__builtin_memcmp(m + 1, m, s.count));
  // The fill byte 0xa5 against 0x79, the second byte of the fields: memcmp
  // compares unsigned bytes, so this is 1, and -1 if it compared signed ones.
  results[4] = sign(__builtin_memcmp(m + 1280 + s.head, m + 1, s.count));
}

fields make_fields() {
  std::array<std::uint32_t, sizeof(fields) / 4> words;
  for (std::size_t i = 0; i < words.size(); ++i) {
    words[i] = static_cast<std::uint32_t>(0x9e3779b9u * (i + 1));
  }
  return std::bit_cast<fields>(words);
}

constexpr sizes memory_sizes{.count = 301, .head = 1, .fill = 0xa5, .shift = 3};

// Runs the kernels `submit` creates on an L1 buffer of three slices, then
// checks that each slice in `used` holds what `apply` leaves in it on the
// host, and that the others are unchanged.
template <typename Submit>
void run(std::span<const std::uint32_t> used, void (*apply)(unsigned char *slice), Submit submit) {
  arc::queue q;
  constexpr std::uint32_t words = slices * slice_bytes / 4;
  arc::buffer<std::uint32_t> l1(q, {.element_count = words,
                                    .page_element_count = words,
                                    .location = arc::address_space::l1,
                                    .cores = {core}});
  std::vector<std::uint32_t> expected(words), result(words);
  for (std::uint32_t i = 0; i < words; ++i) {
    expected[i] = i * 2654435761u + 12345;
  }
  q.copy(std::span<const std::uint32_t>(expected), l1);
  q.submit([&](arc::handler &h) { submit(h, h.get_access(l1)); });
  q.copy(l1, std::span(result)).wait_and_throw();

  auto *bytes = reinterpret_cast<unsigned char *>(expected.data());
  for (const std::uint32_t slice : used) {
    apply(bytes + slice * slice_bytes);
  }
  for (std::uint32_t i = 0; i < words; ++i) {
    if (result[i] != expected[i]) {
      FAIL(std::format("Byte {} of slice {}: got {:#010x}, expected {:#010x}", i * 4 % slice_bytes,
                       i * 4 / slice_bytes, result[i], expected[i]));
    }
  }
}

void exercise_on_host(unsigned char *slice) { exercise(slice, make_fields(), memory_sizes); }
void record_on_host(unsigned char *slice) { record(values, slice); }

// Device code. Without the alignment, Clang would store the captures to L1 a
// byte at a time.
unsigned char *slice_of(const arc::accessor<std::uint32_t> &l1, std::uint32_t slice) {
  auto *base =
      reinterpret_cast<unsigned char *>(static_cast<std::uintptr_t>(l1.descriptor.base_address));
  return static_cast<unsigned char *>(__builtin_assume_aligned(base + slice * slice_bytes, 4));
}

const arc::data_movement_config brisc{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_0, .noc = arc::noc::noc_0};
const arc::data_movement_config ncrisc{
    .cores = {core}, .processor = arc::data_movement_processor::riscv_1, .noc = arc::noc::noc_1};

// BRISC works on slice 0 and NCRISC on slice 1.
TEST_CASE("data_movement") {
  const fields f = make_fields();
  const sizes s = memory_sizes;
  const std::uint32_t used[] = {0, 1};
  run(used, exercise_on_host, [&](arc::handler &h, arc::accessor<std::uint32_t> l1) {
    h.create_kernel<brisc_memory>(brisc, [=] { exercise(slice_of(l1, 0), f, s); });
    h.create_kernel<ncrisc_memory>(ncrisc, [=] { exercise(slice_of(l1, 1), f, s); });
  });
}

// TRISC0 to TRISC2 work on slices 0 to 2.
TEST_CASE("compute") {
  const fields f = make_fields();
  const sizes s = memory_sizes;
  const std::uint32_t used[] = {0, 1, 2};
  run(used, exercise_on_host, [&](arc::handler &h, arc::accessor<std::uint32_t> l1) {
    h.create_kernel<compute_memory>(arc::compute_config{.cores = {core}}, [=] {
      exercise(slice_of(l1, static_cast<std::uint32_t>(arc::current_trisc) - 1), f, s);
    });
  });
}

// The kernel records the `mixed` it captured in slice 0.
TEST_CASE("captures_data_movement") {
  const mixed m = values;
  const std::uint32_t used[] = {0};
  run(used, record_on_host, [&](arc::handler &h, arc::accessor<std::uint32_t> l1) {
    h.create_kernel<data_movement_captures>(brisc, [=] { record(m, slice_of(l1, 0)); });
  });
}

// TRISC0 to TRISC2 record the `mixed` they captured in slices 0 to 2.
TEST_CASE("captures_compute") {
  const mixed m = values;
  const std::uint32_t used[] = {0, 1, 2};
  run(used, record_on_host, [&](arc::handler &h, arc::accessor<std::uint32_t> l1) {
    h.create_kernel<compute_captures>(arc::compute_config{.cores = {core}}, [=] {
      record(m, slice_of(l1, static_cast<std::uint32_t>(arc::current_trisc) - 1));
    });
  });
}

} // namespace

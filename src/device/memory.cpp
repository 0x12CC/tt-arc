// The C library's memory functions, for device images, which link no C
// library. Clang lowers a copy, fill, or comparison that is large or has a
// size it does not know to a call to one of these, and the backend can add
// such a call after the linker wrapper's optimization has dropped every
// function nothing called. So these are not support bitcode: the wrapper links
// this object into every image as a lazy member, which the linker includes
// only when the image calls one of them.
//
// CMake builds this file with -fno-builtin, so Clang does not turn these loops
// back into calls to the functions they define.

#include <cstddef>
#include <cstdint>

namespace {

// A word access may alias any object, as a byte access may.
typedef std::uint32_t __attribute__((may_alias)) word;
constexpr std::uintptr_t word_mask = sizeof(word) - 1;

std::uintptr_t address(const void *pointer) { return reinterpret_cast<std::uintptr_t>(pointer); }

// The RISCs have no misaligned word access, so only addresses that share an
// alignment can copy by words.
bool same_alignment(const void *a, const void *b) {
  return ((address(a) ^ address(b)) & word_mask) == 0;
}

// Copies from the first byte. Correct for an overlap with `to` below `from`:
// each store reaches only bytes already read.
void copy_up(unsigned char *to, const unsigned char *from, std::size_t bytes) {
  if (same_alignment(to, from)) {
    for (; bytes > 0 && (address(to) & word_mask) != 0; --bytes)
      *to++ = *from++;
    for (; bytes >= sizeof(word); bytes -= sizeof(word), to += sizeof(word), from += sizeof(word))
      *reinterpret_cast<word *>(to) = *reinterpret_cast<const word *>(from);
  }
  for (; bytes > 0; --bytes)
    *to++ = *from++;
}

// Copies from the last byte, for an overlap with `to` above `from`. Only
// memmove of an overlap comes here, so it copies by bytes.
void copy_down(unsigned char *to, const unsigned char *from, std::size_t bytes) {
  while (bytes-- > 0)
    to[bytes] = from[bytes];
}

} // namespace

extern "C" {

void *memcpy(void *destination, const void *source, std::size_t bytes) {
  copy_up(static_cast<unsigned char *>(destination), static_cast<const unsigned char *>(source),
          bytes);
  return destination;
}

void *memmove(void *destination, const void *source, std::size_t bytes) {
  auto *to = static_cast<unsigned char *>(destination);
  const auto *from = static_cast<const unsigned char *>(source);
  // Unsigned, so a destination below the source also counts as clear of it.
  if (address(to) - address(from) >= bytes)
    copy_up(to, from, bytes);
  else
    copy_down(to, from, bytes);
  return destination;
}

void *memset(void *destination, int value, std::size_t bytes) {
  auto *to = static_cast<unsigned char *>(destination);
  const auto byte = static_cast<unsigned char>(value);
  for (; bytes > 0 && (address(to) & word_mask) != 0; --bytes)
    *to++ = byte;
  const word pattern = byte * 0x01010101u;
  for (; bytes >= sizeof(word); bytes -= sizeof(word), to += sizeof(word))
    *reinterpret_cast<word *>(to) = pattern;
  for (; bytes > 0; --bytes)
    *to++ = byte;
  return destination;
}

int memcmp(const void *a, const void *b, std::size_t bytes) {
  const auto *left = static_cast<const unsigned char *>(a);
  const auto *right = static_cast<const unsigned char *>(b);
  for (; bytes > 0; --bytes, ++left, ++right)
    if (*left != *right)
      return *left - *right;
  return 0;
}
}

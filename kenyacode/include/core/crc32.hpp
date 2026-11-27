#pragma once

#include <cstddef>
#include <cstdint>

namespace kenyacode {

inline uint32_t crc32_update(uint32_t crc, const void* data, size_t len) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  crc = ~crc;
  for (size_t i = 0; i < len; ++i) {
    crc ^= bytes[i];
    for (int bit = 0; bit < 8; ++bit) {
      const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1U)));
      crc = (crc >> 1) ^ (0xEDB88320U & mask);
    }
  }
  return ~crc;
}

inline uint32_t crc32_compute(const void* data, size_t len) {
  return crc32_update(0U, data, len);
}

}  // namespace kenyacode

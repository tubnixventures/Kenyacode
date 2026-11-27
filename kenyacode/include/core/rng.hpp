#pragma once

#include <cmath>
#include <cstdint>

namespace kenyacode {

struct RNGState {
  uint64_t s0 = 0x9E3779B97F4A7C15ULL;
  uint64_t s1 = 0xBF58476D1CE4E5B9ULL;
};

class DeterministicRNG {
 public:
  explicit DeterministicRNG(uint64_t seed = 42) { reseed(seed); }

  void reseed(uint64_t seed) {
    state_.s0 = splitmix64(seed);
    state_.s1 = splitmix64(state_.s0 + 0x9E3779B97F4A7C15ULL);
    if (state_.s0 == 0 && state_.s1 == 0) {
      state_.s0 = 0x123456789ABCDEF0ULL;
      state_.s1 = 0x0FEDCBA987654321ULL;
    }
  }

  RNGState state() const { return state_; }
  void set_state(const RNGState& st) { state_ = st; }

  // Xoroshiro128+
  uint64_t next_u64() {
    const uint64_t s0 = state_.s0;
    uint64_t s1 = state_.s1;
    const uint64_t result = s0 + s1;
    s1 ^= s0;
    state_.s0 = rotl(s0, 24) ^ s1 ^ (s1 << 16);
    state_.s1 = rotl(s1, 37);
    return result;
  }

  // Uniform [0, 1)
  float next_f32() {
    const uint32_t top24 = static_cast<uint32_t>(next_u64() >> 40);
    return static_cast<float>(top24) * (1.0f / 16777216.0f);
  }

  // Uniform [a, b)
  float uniform(float a, float b) { return a + (b - a) * next_f32(); }

  // Standard normal via Box-Muller
  float normal(float mean = 0.0f, float stddev = 1.0f) {
    float u1 = next_f32();
    if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = next_f32();
    float r = std::sqrt(-2.0f * std::log(u1));
    float theta = 6.28318530717958647692f * u2;
    return mean + stddev * r * std::cos(theta);
  }

  uint32_t uniform_u32(uint32_t bound) {
    if (bound == 0) return 0;
    return static_cast<uint32_t>(next_u64() % bound);
  }

 private:
  RNGState state_{};

  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

  static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  }
};

}  // namespace kenyacode

#pragma once

#include <bit>
#include <stdint.h>
#include <type_traits>

namespace tl {

// Scalar GM access that bypasses the per-core DCache. AscendC::{Read,Write}
// GmByPassDCache only accept unsigned integer pointers, so we bit-cast through
// the matching-width uintN_t and reinterpret on the way out. This is the
// scalar-core fallback for GM loads/stores whose addresses may not be aligned
// to the 512B DCache line.

template <typename T>
__aicore__ inline std::remove_cv_t<T> read_gm_bypass_dcache(__gm__ T *addr) {
  using ValueT = std::remove_cv_t<T>;
  static_assert(sizeof(ValueT) == 1 || sizeof(ValueT) == 2 ||
                    sizeof(ValueT) == 4 || sizeof(ValueT) == 8,
                "read_gm_bypass_dcache only supports 1/2/4/8-byte scalar "
                "types");
  if constexpr (std::is_same_v<ValueT, bool>) {
    return asc_load_dev(reinterpret_cast<__gm__ uint8_t *>(
               const_cast<__gm__ ValueT *>(addr))) != 0;
  } else if constexpr (sizeof(ValueT) == 8) {
    return std::bit_cast<ValueT>(
        asc_load_dev(reinterpret_cast<__gm__ uint64_t *>(
            const_cast<__gm__ ValueT *>(addr))));
  } else if constexpr (sizeof(ValueT) == 4) {
    return std::bit_cast<ValueT>(
        asc_load_dev(reinterpret_cast<__gm__ uint32_t *>(
            const_cast<__gm__ ValueT *>(addr))));
  } else if constexpr (sizeof(ValueT) == 2) {
    return std::bit_cast<ValueT>(
        asc_load_dev(reinterpret_cast<__gm__ uint16_t *>(
            const_cast<__gm__ ValueT *>(addr))));
  } else {
    return std::bit_cast<ValueT>(asc_load_dev(
        reinterpret_cast<__gm__ uint8_t *>(const_cast<__gm__ ValueT *>(addr))));
  }
}

template <typename T>
__aicore__ inline void write_gm_bypass_dcache(__gm__ T *addr,
                                              std::type_identity_t<T> value) {
  using ValueT = std::remove_cv_t<T>;
  static_assert(sizeof(ValueT) == 1 || sizeof(ValueT) == 2 ||
                    sizeof(ValueT) == 4 || sizeof(ValueT) == 8,
                "write_gm_bypass_dcache only supports 1/2/4/8-byte scalar "
                "types");
  if constexpr (std::is_same_v<ValueT, bool>) {
    asc_store_dev(reinterpret_cast<__gm__ uint8_t *>(addr),
                  static_cast<uint8_t>(value ? 1 : 0));
  } else if constexpr (sizeof(ValueT) == 8) {
    asc_store_dev(reinterpret_cast<__gm__ uint64_t *>(addr),
                  std::bit_cast<uint64_t>(value));
  } else if constexpr (sizeof(ValueT) == 4) {
    asc_store_dev(reinterpret_cast<__gm__ uint32_t *>(addr),
                  std::bit_cast<uint32_t>(value));
  } else if constexpr (sizeof(ValueT) == 2) {
    asc_store_dev(reinterpret_cast<__gm__ uint16_t *>(addr),
                  std::bit_cast<uint16_t>(value));
  } else {
    asc_store_dev(reinterpret_cast<__gm__ uint8_t *>(addr),
                  std::bit_cast<uint8_t>(value));
  }
}

} // namespace tl

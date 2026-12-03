#pragma once

#include <cstdint>
#include <type_traits>

#include "c_api/asc_simd.h"
#include "tl_templates/ascend/ascend_fp8.h"

// ---------------------------------------------------------------------------
// Ascend debug-print runtime.
// Defined in both __asc_aicore and __asc_simt_vf namespaces so that
// unqualified calls work from both __global__ __vector__ (aicore) and
// __simt_vf__ contexts – same mechanism as AscendC::printf.
// ---------------------------------------------------------------------------

#define TL_DEFINE_ASCEND_DEBUG(ATTR, BLOCK_IDX)                                \
                                                                               \
  template <typename T> struct PrintTraits {                                   \
    static ATTR inline void print_var(__gm__ const char *msg, T val) {         \
      static_assert(!std::is_same_v<T, double>,                                \
                    "TileLang Ascend T.print does not support float64");       \
      printf("msg='%s' BlockIdx=%d: dtype=unknown value=%p\n", msg, BLOCK_IDX, \
             reinterpret_cast<const void *>(&val));                            \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, T val) {                   \
      static_assert(!std::is_same_v<T, double>,                                \
                    "TileLang Ascend T.print does not support float64");       \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=unknown "       \
             "value=%p\n",                                                     \
             msg, BLOCK_IDX, buf_name, index,                                  \
             reinterpret_cast<const void *>(&val));                            \
    }                                                                          \
  };                                                                           \
                                                                               \
  template <> struct PrintTraits<char> {                                       \
    static ATTR inline void print_var(__gm__ const char *msg, char val) {      \
      printf("msg='%s' BlockIdx=%d: dtype=char value=%d\n", msg, BLOCK_IDX,    \
             (int)val);                                                        \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, char val) {                \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=char "          \
             "value=%d\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, (int)val);                       \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<signed char> {                                \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      signed char val) {                       \
      printf("msg='%s' BlockIdx=%d: dtype=signed char value=%d\n", msg,        \
             BLOCK_IDX, (int)val);                                             \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, signed char val) {         \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=signed char "   \
             "value=%d\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, (int)val);                       \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<unsigned char> {                              \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      unsigned char val) {                     \
      printf("msg='%s' BlockIdx=%d: dtype=unsigned char value=%u\n", msg,      \
             BLOCK_IDX, (unsigned int)val);                                    \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, unsigned char val) {       \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, "                     \
             "dtype=unsigned char value=%u\n",                                 \
             msg, BLOCK_IDX, buf_name, index, (unsigned int)val);              \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<short> {                                      \
    static ATTR inline void print_var(__gm__ const char *msg, short val) {     \
      printf("msg='%s' BlockIdx=%d: dtype=short value=%d\n", msg, BLOCK_IDX,   \
             (int)val);                                                        \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, short val) {               \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=short "         \
             "value=%d\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, (int)val);                       \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<unsigned short> {                             \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      unsigned short val) {                    \
      printf("msg='%s' BlockIdx=%d: dtype=unsigned short value=%u\n", msg,     \
             BLOCK_IDX, (unsigned int)val);                                    \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, unsigned short val) {      \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, "                     \
             "dtype=unsigned short value=%u\n",                                \
             msg, BLOCK_IDX, buf_name, index, (unsigned int)val);              \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<int> {                                        \
    static ATTR inline void print_var(__gm__ const char *msg, int val) {       \
      printf("msg='%s' BlockIdx=%d: dtype=int value=%d\n", msg, BLOCK_IDX,     \
             val);                                                             \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, int val) {                 \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=int "           \
             "value=%d\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, val);                            \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<unsigned int> {                               \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      unsigned int val) {                      \
      printf("msg='%s' BlockIdx=%d: dtype=uint value=%u\n", msg, BLOCK_IDX,    \
             val);                                                             \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, unsigned int val) {        \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=uint "          \
             "value=%u\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, val);                            \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<long> {                                       \
    static ATTR inline void print_var(__gm__ const char *msg, long val) {      \
      printf("msg='%s' BlockIdx=%d: dtype=long value=%ld\n", msg, BLOCK_IDX,   \
             val);                                                             \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, long val) {                \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=long "          \
             "value=%ld\n",                                                    \
             msg, BLOCK_IDX, buf_name, index, val);                            \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<unsigned long> {                              \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      unsigned long val) {                     \
      printf("msg='%s' BlockIdx=%d: dtype=ulong value=%lu\n", msg, BLOCK_IDX,  \
             val);                                                             \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, unsigned long val) {       \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=ulong "         \
             "value=%lu\n",                                                    \
             msg, BLOCK_IDX, buf_name, index, val);                            \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<long long> {                                  \
    static ATTR inline void print_var(__gm__ const char *msg, long long val) { \
      printf("msg='%s' BlockIdx=%d: dtype=long long value=%lld\n", msg,        \
             BLOCK_IDX, val);                                                  \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, long long val) {           \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=long long "     \
             "value=%lld\n",                                                   \
             msg, BLOCK_IDX, buf_name, index, val);                            \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<unsigned long long> {                         \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      unsigned long long val) {                \
      printf("msg='%s' BlockIdx=%d: dtype=unsigned long long value=%llu\n",    \
             msg, BLOCK_IDX, val);                                             \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, unsigned long long val) {  \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, "                     \
             "dtype=unsigned long long value=%llu\n",                          \
             msg, BLOCK_IDX, buf_name, index, val);                            \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<float> {                                      \
    static ATTR inline void print_var(__gm__ const char *msg, float val) {     \
      printf("msg='%s' BlockIdx=%d: dtype=float32 value=%f\n", msg, BLOCK_IDX, \
             val);                                                             \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, float val) {               \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=float32 "       \
             "value=%f\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, val);                            \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<half> {                                       \
    static ATTR inline void print_var(__gm__ const char *msg, half val) {      \
      printf("msg='%s' BlockIdx=%d: dtype=float16 value=%f\n", msg, BLOCK_IDX, \
             (float)val);                                                      \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, half val) {                \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=float16 "       \
             "value=%f\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, (float)val);                     \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<bfloat16_t> {                                 \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      bfloat16_t val) {                        \
      printf("msg='%s' BlockIdx=%d: dtype=bfloat16 value=%f\n", msg,           \
             BLOCK_IDX, (float)val);                                           \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, bfloat16_t val) {          \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=bfloat16 "      \
             "value=%f\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, (float)val);                     \
    }                                                                          \
  };                                                                           \
  ATTR inline float fp8_e4m3fn_bits_to_float(uint8_t bits) {                   \
    const uint32_t sign = static_cast<uint32_t>(bits >> 7);                    \
    const uint32_t exp = static_cast<uint32_t>((bits >> 3) & 0x0fu);           \
    const uint32_t mant = static_cast<uint32_t>(bits & 0x07u);                 \
    float out = 0.0f;                                                          \
    if (exp == 15u && mant == 7u) {                                            \
      uint32_t nan_bits = (sign << 31) | 0x7fc00000u;                          \
      __builtin_memcpy(&out, &nan_bits, sizeof(float));                        \
      return out;                                                              \
    }                                                                          \
    if (exp == 0u) {                                                           \
      out = static_cast<float>(mant) * (1.0f / 512.0f);                        \
      return sign ? -out : out;                                                \
    }                                                                          \
    uint32_t f32_bits = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);    \
    __builtin_memcpy(&out, &f32_bits, sizeof(float));                          \
    return out;                                                                \
  }                                                                            \
  ATTR inline float fp8_e5m2_bits_to_float(uint8_t bits) {                     \
    const uint32_t sign = static_cast<uint32_t>(bits >> 7);                    \
    const uint32_t exp = static_cast<uint32_t>((bits >> 2) & 0x1fu);           \
    const uint32_t mant = static_cast<uint32_t>(bits & 0x03u);                 \
    float out = 0.0f;                                                          \
    if (exp == 31u) {                                                          \
      uint32_t sp_bits =                                                       \
          (sign << 31) | 0x7f800000u | (mant ? 0x00400000u : 0u);              \
      __builtin_memcpy(&out, &sp_bits, sizeof(float));                         \
      return out;                                                              \
    }                                                                          \
    if (exp == 0u) {                                                           \
      out = static_cast<float>(mant) * (1.0f / 65536.0f);                      \
      return sign ? -out : out;                                                \
    }                                                                          \
    uint32_t f32_bits = (sign << 31) | ((exp + 112u) << 23) | (mant << 21);    \
    __builtin_memcpy(&out, &f32_bits, sizeof(float));                          \
    return out;                                                                \
  }                                                                            \
  template <> struct PrintTraits<tl::float_e4m3_t> {                           \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      tl::float_e4m3_t val) {                  \
      printf("msg='%s' BlockIdx=%d: dtype=float8_e4m3fn value=%f\n", msg,      \
             BLOCK_IDX, fp8_e4m3fn_bits_to_float(val.data));                   \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, tl::float_e4m3_t val) {    \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, "                     \
             "dtype=float8_e4m3fn value=%f\n",                                 \
             msg, BLOCK_IDX, buf_name, index,                                  \
             fp8_e4m3fn_bits_to_float(val.data));                              \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<float8_e4m3_t> {                              \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      float8_e4m3_t val) {                     \
      static_assert(sizeof(float8_e4m3_t) == 1, "expected 1-byte fp8");        \
      uint8_t bits = *reinterpret_cast<const uint8_t *>(&val);                 \
      printf("msg='%s' BlockIdx=%d: dtype=float8_e4m3fn value=%f\n", msg,      \
             BLOCK_IDX, fp8_e4m3fn_bits_to_float(bits));                       \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, float8_e4m3_t val) {       \
      static_assert(sizeof(float8_e4m3_t) == 1, "expected 1-byte fp8");        \
      uint8_t bits = *reinterpret_cast<const uint8_t *>(&val);                 \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, "                     \
             "dtype=float8_e4m3fn value=%f\n",                                 \
             msg, BLOCK_IDX, buf_name, index, fp8_e4m3fn_bits_to_float(bits)); \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<tl::float_e5m2_t> {                           \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      tl::float_e5m2_t val) {                  \
      printf("msg='%s' BlockIdx=%d: dtype=float8_e5m2 value=%f\n", msg,        \
             BLOCK_IDX, fp8_e5m2_bits_to_float(val.data));                     \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, tl::float_e5m2_t val) {    \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=float8_e5m2 "   \
             "value=%f\n",                                                     \
             msg, BLOCK_IDX, buf_name, index,                                  \
             fp8_e5m2_bits_to_float(val.data));                                \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<float8_e5m2_t> {                              \
    static ATTR inline void print_var(__gm__ const char *msg,                  \
                                      float8_e5m2_t val) {                     \
      static_assert(sizeof(float8_e5m2_t) == 1, "expected 1-byte fp8");        \
      uint8_t bits = *reinterpret_cast<const uint8_t *>(&val);                 \
      printf("msg='%s' BlockIdx=%d: dtype=float8_e5m2 value=%f\n", msg,        \
             BLOCK_IDX, fp8_e5m2_bits_to_float(bits));                         \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, float8_e5m2_t val) {       \
      static_assert(sizeof(float8_e5m2_t) == 1, "expected 1-byte fp8");        \
      uint8_t bits = *reinterpret_cast<const uint8_t *>(&val);                 \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=float8_e5m2 "   \
             "value=%f\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, fp8_e5m2_bits_to_float(bits));   \
    }                                                                          \
  };                                                                           \
  template <> struct PrintTraits<bool> {                                       \
    static ATTR inline void print_var(__gm__ const char *msg, bool val) {      \
      printf("msg='%s' BlockIdx=%d: dtype=bool value=%s\n", msg, BLOCK_IDX,    \
             val ? "true" : "false");                                          \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, bool val) {                \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=bool "          \
             "value=%s\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, val ? "true" : "false");         \
    }                                                                          \
  };                                                                           \
  template <typename T> struct PrintTraits<T *> {                              \
    static ATTR inline void print_var(__gm__ const char *msg, T *val) {        \
      printf("msg='%s' BlockIdx=%d: dtype=pointer value=%p\n", msg, BLOCK_IDX, \
             reinterpret_cast<void *>(val));                                   \
    }                                                                          \
    static ATTR inline void print_buffer(__gm__ const char *msg,               \
                                         __gm__ const char *buf_name,          \
                                         int index, T *val) {                  \
      printf("msg='%s' BlockIdx=%d: buffer=%s, index=%d, dtype=pointer "       \
             "value=%p\n",                                                     \
             msg, BLOCK_IDX, buf_name, index, reinterpret_cast<void *>(val));  \
    }                                                                          \
  };                                                                           \
                                                                               \
  template <typename T>                                                        \
  ATTR inline void debug_print_var(__gm__ const char *msg, T var) {            \
    PrintTraits<T>::print_var(msg, var);                                       \
  }                                                                            \
                                                                               \
  template <typename T>                                                        \
  ATTR inline void debug_print_buffer_value(                                   \
      __gm__ const char *msg, __gm__ const char *buf_name, int index, T var) { \
    PrintTraits<T>::print_buffer(msg, buf_name, index, var);                   \
  }                                                                            \
                                                                               \
  ATTR inline void debug_print_msg(__gm__ const char *msg) {                   \
    printf("msg='%s' BlockIdx=%d\n", msg, BLOCK_IDX);                          \
  }                                                                            \
                                                                               \
  ATTR inline void device_assert(bool cond) { assert(cond); }                  \
                                                                               \
  /* Inlining this failure path before a sync wait can produce unsupported */  \
  /* stacksave instructions in Bisheng. Keep the condition in the caller. */   \
  ATTR __attribute__((noinline)) inline void device_assert_fail_with_msg(      \
      __gm__ const char *msg) {                                                \
    printf("Device assert failed: %s BlockIdx=%d\n", msg, BLOCK_IDX);          \
    assert(false);                                                             \
  }                                                                            \
                                                                               \
  ATTR inline void device_assert_with_msg(bool cond, __gm__ const char *msg) { \
    if (!cond) {                                                               \
      device_assert_fail_with_msg(msg);                                        \
    }                                                                          \
  }

namespace __asc_aicore {
TL_DEFINE_ASCEND_DEBUG(__aicore__, block_idx)
} // namespace __asc_aicore

namespace __asc_simt_vf {
TL_DEFINE_ASCEND_DEBUG(__simt_callee__, blockIdx.x)
} // namespace __asc_simt_vf

#undef TL_DEFINE_ASCEND_DEBUG

#ifndef SIMD_HPP
#define SIMD_HPP

#include "types.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace util {

#if __x86_64__
#include <immintrin.h>
#if defined(__AVX512F__)
constexpr auto NATIVE_VECTOR_BYTES = 64;
#elif defined(__AVX2__)
constexpr auto NATIVE_VECTOR_BYTES = 32;
#elif defined(__SSE__)
constexpr auto NATIVE_VECTOR_BYTES = 16;
#else
constexpr auto NATIVE_VECTOR_BYTES = 0;
#endif
#elif defined(__arm__) || defined(__aarch64__)
#if defined(__ARM_NEON)
#include <arm_neon.h>
constexpr auto NATIVE_VECTOR_BYTES = 16;
#else
constexpr auto NATIVE_VECTOR_BYTES = 0;
#endif
#endif

// Useful for calculating sizes of structs aligned for simd purposes
[[nodiscard]] constexpr auto next_multiple(auto x, auto m) {
    return x + (m - x % m) % m;
}

namespace impl {

template <class T, usize N>
struct VectorHelper {
    using Type __attribute__((__vector_size__(N * sizeof(T)))) = T; // get around GCC restriction
};
} // namespace impl

constexpr auto NATIVE_VECTOR_ALIGNMENT = NATIVE_VECTOR_BYTES;

template <class T, usize N>
using SimdVector = typename impl::VectorHelper<T, N>::Type;

template <class T>
constexpr auto NATIVE_SIZE = NATIVE_VECTOR_BYTES / sizeof(T);

template <class T>
using NativeVector = SimdVector<T, NATIVE_SIZE<T>>;

template <class T = i16, usize N = NATIVE_SIZE<T>>
inline SimdVector<T, N> max(SimdVector<T, N> a, SimdVector<T, N> b) {
#if defined(__ARM_NEON)
    if constexpr (std::is_same_v<T, i16> && N == 8) {
        return std::bit_cast<SimdVector<T, N>>(vmaxq_s16(std::bit_cast<int16x8_t>(a),
                                                         std::bit_cast<int16x8_t>(b)));
    } else if constexpr (std::is_same_v<T, f32> && N == 4) {
        return std::bit_cast<SimdVector<T, N>>(vmaxq_f32(std::bit_cast<float32x4_t>(a),
                                                         std::bit_cast<float32x4_t>(b)));
    } else
#endif
    {
        return a > b ? a : b;
    }
}

template <class T = i16, usize N = NATIVE_SIZE<T>>
inline SimdVector<T, N> min(SimdVector<T, N> a, SimdVector<T, N> b) {
#if defined(__ARM_NEON)
    if constexpr (std::is_same_v<T, i16> && N == 8) {
        return std::bit_cast<SimdVector<T, N>>(vminq_s16(std::bit_cast<int16x8_t>(a),
                                                         std::bit_cast<int16x8_t>(b)));
    } else if constexpr (std::is_same_v<T, f32> && N == 4) {
        return std::bit_cast<SimdVector<T, N>>(vminq_f32(std::bit_cast<float32x4_t>(a),
                                                         std::bit_cast<float32x4_t>(b)));
    } else
#endif
    {
        return a < b ? a : b;
    }
}

template <class T = i16, usize N = NATIVE_SIZE<T>>
inline SimdVector<T, N> set1(T val) {
    std::array<T, N> vals;
    vals.fill(val);
    SimdVector<T, N> res;
    std::memcpy(&res, vals.data(), sizeof(res));
    return res;
}

template <class T = i16, usize N = NATIVE_SIZE<T>>
inline SimdVector<T, N> clamp_scalar(SimdVector<T, N> a, T lo, T hi) {
    return min<T, N>(set1<T, N>(hi), max<T, N>(set1<T, N>(lo), a));
}

template <class T = i16, usize N = NATIVE_SIZE<T>>
inline SimdVector<T, N> loadu(const T *ptr) {
    SimdVector<T, N> res;
    std::memcpy(&res, ptr, sizeof(res));
    return res;
}

template <class T = i16, usize N = NATIVE_SIZE<T>>
inline void storeu(T *ptr, SimdVector<T, N> v) {
    std::memcpy(ptr, &v, sizeof(v));
}

template <class To, class From, usize N>
inline SimdVector<To, N> convert_vector(SimdVector<From, N> v) {
    return __builtin_convertvector(v, SimdVector<To, N>);
}

template <class T, usize N>
inline SimdVector<T, N> select_vector64(SimdVector<T, N> a, SimdVector<T, N> b, auto m) {
    static_assert(sizeof(T) == 8, "T has to be a 64 bit type");

    const auto mask = __builtin_convertvector(m, SimdVector<i64, N>);

#if defined(__AVX512F__)
    if constexpr (N == 16) {
        return _mm512_mask_blend_pd(_mm512_cmpneq_epi64_mask(mask, _mm512_set1_epi64(0)), a, b);
    }
#endif
#if defined(__AVX2__)
    if constexpr (N == 8) {
        return _mm256_blendv_pd(a, b, mask);
    }
#endif
#if defined(__SSE2__)
    if constexpr (N == 4) {
        return _mm_blendv_pd(a, b, mask);
    }
#endif

    const auto ai = std::bit_cast<SimdVector<i64, N>>(a);
    const auto bi = std::bit_cast<SimdVector<i64, N>>(b);

    return std::bit_cast<SimdVector<T, N>>(ai & ~mask | bi & mask);
}

template <class T, usize N>
inline SimdVector<T, N> select_vector32(SimdVector<T, N> a, SimdVector<T, N> b, auto m) {
    static_assert(sizeof(T) == 4, "T has to be a 32 bit type");

    const auto mask = __builtin_convertvector(m, SimdVector<i32, N>);

#if defined(__AVX512F__)
    if constexpr (N == 16) {
        return _mm512_mask_blend_ps(_mm512_cmpneq_epi32_mask(mask, _mm512_set1_epi32(0)), a, b);
    }
#endif
#if defined(__AVX2__)
    if constexpr (N == 8) {
        return _mm256_blendv_ps(a, b, mask);
    }
#endif
#if defined(__SSE2__)
    if constexpr (N == 4) {
        return _mm_blendv_ps(a, b, mask);
    }
#endif

    const auto ai = std::bit_cast<SimdVector<i32, N>>(a);
    const auto bi = std::bit_cast<SimdVector<i32, N>>(b);

    return std::bit_cast<SimdVector<T, N>>(ai & ~mask | bi & mask);
}

template <class T, usize N>
inline SimdVector<T, N / 2> lower_half(SimdVector<T, N> v) {
    SimdVector<T, N / 2> res;
    std::memcpy(&res, &v, sizeof(res));
    return res;
}

template <class T, usize N>
inline SimdVector<T, N / 2> upper_half(SimdVector<T, N> v) {
    SimdVector<T, N / 2> res;
    std::memcpy(&res, reinterpret_cast<const T *>(&v) + N / 2, sizeof(res));
    return res;
}

template <class T, usize N>
inline T reduce_vector(SimdVector<T, N> v) {
    T vals[N];
    std::memcpy(vals, &v, sizeof(vals));
    T res = 0;
    for (auto val : vals) {
        res += val;
    }
    return res;
}

template <class T, usize N>
inline SimdVector<T, N> fma(SimdVector<T, N> a, SimdVector<T, N> b, SimdVector<T, N> c) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if constexpr (std::is_same_v<T, f32> && N == 4) {
        const auto av = std::bit_cast<float32x4_t>(a);
        const auto bv = std::bit_cast<float32x4_t>(b);
        const auto cv = std::bit_cast<float32x4_t>(c);
        return std::bit_cast<SimdVector<T, N>>(vfmaq_f32(cv, av, bv));
    } else
#endif
    {
        for (usize i = 0; i < N; ++i)
            a[i] = std::fma(a[i], b[i], c[i]);
        return a;
    }
}

#ifdef __x86_64__
#if defined(__AVX512F__)
inline SimdVector<i32, 16> madd_epi16(SimdVector<i16, 32> a, SimdVector<i16, 32> b) {
    return _mm512_madd_epi16(a, b);
}
#endif
#if defined(__AVX2__)
inline SimdVector<i32, 8> madd_epi16(SimdVector<i16, 16> a, SimdVector<i16, 16> b) {
    return _mm256_madd_epi16(a, b);
}
#endif
#if defined(__SSE__)
inline SimdVector<i32, 4> madd_epi16(SimdVector<i16, 8> a, SimdVector<i16, 8> b) {
    return _mm_madd_epi16(a, b);
}
#endif

#endif

#if defined(__arm__) || defined(__aarch64__)

#if defined(__ARM_NEON)
inline SimdVector<i32, 4> madd_epi16(SimdVector<i16, 8> a, SimdVector<i16, 8> b) {
    const auto av = std::bit_cast<int16x8_t>(a);
    const auto bv = std::bit_cast<int16x8_t>(b);
    const int32x4_t mul_low = vmull_s16(vget_low_s16(av), vget_low_s16(bv));
    const int32x4_t mul_high = vmull_s16(vget_high_s16(av), vget_high_s16(bv));

    // Match _mm_madd_epi16: sum adjacent products, not corresponding halves.
    return std::bit_cast<SimdVector<i32, 4>>(vpaddq_s32(mul_low, mul_high));
}
#endif

#endif

inline NativeVector<i16> mulhi_round_epi16(NativeVector<i16> a, NativeVector<i16> b) {
#if defined(__AVX512BW__)
    return _mm512_mulhrs_epi16(a, b);
#elif defined(__AVX2__)
    return _mm256_mulhrs_epi16(a, b);
#elif defined(__SSSE3__)
    return _mm_mulhrs_epi16(a, b);
#elif defined(__ARM_NEON)
    return std::bit_cast<NativeVector<i16>>(vqrdmulhq_s16(std::bit_cast<int16x8_t>(a),
                                                          std::bit_cast<int16x8_t>(b)));
#else
    NativeVector<i16> result;
    for (usize i = 0; i < NATIVE_SIZE<i16>; ++i) {
        result[i] = i16((i32(a[i]) * b[i] + 16384) >> 15);
    }
    return result;
#endif
}

inline NativeVector<u8> packus(NativeVector<i16> a, NativeVector<i16> b) {
#if defined(__AVX512BW__)
    return _mm512_packus_epi16(a, b);
#elif defined(__AVX2__)
    return _mm256_packus_epi16(a, b);
#elif defined(__SSE2__)
    return _mm_packus_epi16(a, b);
#elif defined(__ARM_NEON)
    const auto av = std::bit_cast<int16x8_t>(a);
    const auto bv = std::bit_cast<int16x8_t>(b);
    return std::bit_cast<NativeVector<u8>>(vcombine_u8(vqmovun_s16(av), vqmovun_s16(bv)));
#else
    NativeVector<u8> res;
    for (usize i = 0; i < NATIVE_SIZE<u8>; ++i) {
        const usize lane = i / 16 * 8, k = i % 16;
        const i16 v = k < 8 ? a[lane + k] : b[lane + k - 8];
        res[i] = u8(std::clamp<i16>(v, 0, 255));
    }
    return res;
#endif
}

inline NativeVector<i32> dpbusd(NativeVector<i32> sum, NativeVector<u8> a, NativeVector<i8> b) {
#if defined(__AVX512VNNI__)
    return _mm512_dpbusd_epi32(sum, a, b);
#elif defined(__AVX512BW__)
    return sum + _mm512_madd_epi16(_mm512_maddubs_epi16(a, b), _mm512_set1_epi16(1));
#elif defined(__AVX2__)
    return sum + _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1));
#elif defined(__SSSE3__)
    return sum + _mm_madd_epi16(_mm_maddubs_epi16(a, b), _mm_set1_epi16(1));
#elif defined(__ARM_FEATURE_DOTPROD)
    const auto sv = std::bit_cast<int32x4_t>(sum);
    const auto av = std::bit_cast<uint8x16_t>(a);
    const auto bv = std::bit_cast<int8x16_t>(b);

    // SDOT is signed-by-signed. Center each unsigned activation around zero,
    // then add 128 * sum(weights) to recover the exact unsigned-by-signed dot.
    const int8x16_t centered = vreinterpretq_s8_u8(vsubq_u8(av, vdupq_n_u8(128)));
    const int32x4_t dot = vdotq_s32(sv, centered, bv);
    const int32x4_t weight_sums = vpaddlq_s16(vpaddlq_s8(bv));
    const int32x4_t correction = vmulq_n_s32(weight_sums, 128);
    return std::bit_cast<NativeVector<i32>>(vaddq_s32(dot, correction));
#elif defined(__ARM_NEON)
    const auto sv = std::bit_cast<int32x4_t>(sum);
    const auto av = std::bit_cast<uint8x16_t>(a);
    const auto bv = std::bit_cast<int8x16_t>(b);

    // Widen before multiplying: unsigned activations are 0..255 and weights
    // are signed int8. Pairwise widening sums produce four 4-byte dot products.
    const int16x8_t products_low = vmulq_s16(
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(av))), vmovl_s8(vget_low_s8(bv)));
    const int16x8_t products_high = vmulq_s16(
        vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(av))), vmovl_s8(vget_high_s8(bv)));
    const int32x4_t pairs_low = vpaddlq_s16(products_low);
    const int32x4_t pairs_high = vpaddlq_s16(products_high);
    const int32x2_t dots_low = vpadd_s32(vget_low_s32(pairs_low), vget_high_s32(pairs_low));
    const int32x2_t dots_high = vpadd_s32(vget_low_s32(pairs_high), vget_high_s32(pairs_high));
    return std::bit_cast<NativeVector<i32>>(vaddq_s32(sv, vcombine_s32(dots_low, dots_high)));
#else
    for (usize i = 0; i < NATIVE_SIZE<i32>; ++i) {
        for (usize j = 0; j < 4; ++j) {
            sum[i] += a[4 * i + j] * b[4 * i + j];
        }
    }
    return sum;
#endif
}

} // namespace util

#endif // SIMD_HPP

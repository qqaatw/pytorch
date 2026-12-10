#pragma once

#include <torch/csrc/stable/symint.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/TypeCast.h>
#include <torch/headeronly/util/bit_cast.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)

/// Scalar for stable ABI extensions. Signed 61-bit integers, booleans and
/// finite doubles exactly representable as float are stored inline. Other
/// values share an immutable reference-counted record. The Scalar's numeric
/// type and precision are independent of the storage choice.
///
/// Copying shares ownership. Moving transfers ownership and leaves integer
/// zero. Boxing an lvalue gives the receiver its own reference; boxing an
/// rvalue transfers the reference. Unbox each owning stack word once.
/// Available for targets 2.16+ with the Scalar record shims in LibTorch.
class HeaderOnlyScalar {
 public:
  using Kind = StableScalarValue::Kind;
  HeaderOnlyScalar() = default;

  HeaderOnlyScalar(const HeaderOnlyScalar& other) noexcept
      : word_(other.word_) {
    if (is_heap_allocated()) {
      torch_retain_scalar_record(record());
    }
  }

  HeaderOnlyScalar(HeaderOnlyScalar&& other) noexcept
      : word_(other.release()) {}

  HeaderOnlyScalar& operator=(const HeaderOnlyScalar& other) noexcept {
    HeaderOnlyScalar copy(other);
    std::swap(word_, copy.word_);
    return *this;
  }

  HeaderOnlyScalar& operator=(HeaderOnlyScalar&& other) noexcept {
    HeaderOnlyScalar moved(std::move(other));
    std::swap(word_, moved.word_);
    return *this;
  }

  ~HeaderOnlyScalar() {
    if (is_heap_allocated()) {
      torch_release_scalar_record(record());
    }
  }

  template <typename T, std::enable_if_t<std::is_same_v<T, bool>, int> = 0>
  HeaderOnlyScalar(T value) : word_((uint64_t(value) << 3) | kBool) {}

  template <
      typename T,
      std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int> =
          0>
  HeaderOnlyScalar(T value) {
    if constexpr (std::is_unsigned_v<T>) {
      if (value > uint64_t(std::numeric_limits<int64_t>::max())) {
        new_record({Kind::UInt, static_cast<uint64_t>(value), 0});
        return;
      }
    }
    const auto i = static_cast<int64_t>(value);
    if (i >= -(INT64_C(1) << 60) && i < (INT64_C(1) << 60)) {
      word_ = static_cast<uint64_t>(i) << 3;
    } else {
      new_record({Kind::Int, static_cast<uint64_t>(i), 0});
    }
  }

  HeaderOnlyScalar(double value) {
    constexpr double limit = std::numeric_limits<float>::max();
    if (value >= -limit && value <= limit) {
      const auto narrow = static_cast<float>(value);
      if (static_cast<double>(narrow) == value &&
          std::signbit(narrow) == std::signbit(value)) {
        word_ = (uint64_t(bit_cast<uint32_t>(narrow)) << 3) | kDouble;
        return;
      }
    }
    new_record({Kind::Double, bit_cast<uint64_t>(value), 0});
  }

#define HEADER_ONLY_SCALAR_FLOAT_CTOR(type, name) \
  HeaderOnlyScalar(type value) : HeaderOnlyScalar(static_cast<double>(value)) {}

  HEADER_ONLY_SCALAR_FLOAT_CTOR(float, Float)
  HEADER_ONLY_SCALAR_FLOAT_CTOR(c10::Half, Half)
  HEADER_ONLY_SCALAR_FLOAT_CTOR(c10::BFloat16, BFloat16)
  AT_FORALL_FLOAT8_TYPES(HEADER_ONLY_SCALAR_FLOAT_CTOR)
#undef HEADER_ONLY_SCALAR_FLOAT_CTOR

  template <typename T>
  HeaderOnlyScalar(c10::complex<T> value) {
    new_record(
        {Kind::Complex,
         bit_cast<uint64_t>(static_cast<double>(value.real())),
         bit_cast<uint64_t>(static_cast<double>(value.imag()))});
  }

  HeaderOnlyScalar(torch::stable::SymInt value) {
    if (const auto i = value.maybe_as_int()) {
      *this = HeaderOnlyScalar(*i);
    } else {
      new_record({Kind::SymInt, static_cast<uint64_t>(value.raw_word()), 0});
      (void)value.release();
    }
  }

  torch::stable::SymInt toSymInt() const {
    const auto data = readValue();
    if (data.kind != Kind::SymInt) {
      return torch::stable::SymInt(convert<int64_t>(data));
    }
    const auto word = bit_cast<int64_t>(data.bits);
    STABLE_TORCH_ERROR_CODE_CHECK(torch_incref_symint(word));
    return torch::stable::SymInt::reclaim(word);
  }

  /// Transfers this word's reference to the caller and leaves integer zero.
  [[nodiscard]] uint64_t release() noexcept {
    return std::exchange(word_, 0);
  }

  /// Adopts a word produced by release(), including its reference, if any.
  static HeaderOnlyScalar reclaim(uint64_t word) noexcept {
    HeaderOnlyScalar scalar;
    scalar.word_ = word;
    return scalar;
  }

  Kind kind() const {
    return readValue().kind;
  }

  bool isSymInt() const {
    return kind() == Kind::SymInt;
  }
  bool isSymbolic() const {
    return isSymInt();
  }
  bool isBoolean() const {
    return kind() == Kind::Bool;
  }
  bool isIntegral(bool includeBool) const {
    const auto k = kind();
    return k == Kind::Int || k == Kind::UInt || k == Kind::SymInt ||
        (includeBool && k == Kind::Bool);
  }
  bool isFloatingPoint() const {
    return kind() == Kind::Double;
  }
  bool isComplex() const {
    return kind() == Kind::Complex;
  }
  bool isUnsigned() const {
    const auto data = readValue();
    return data.kind == Kind::UInt ||
        (data.kind == Kind::Int && bit_cast<int64_t>(data.bits) >= 0);
  }

  ScalarType type() const {
    switch (kind()) {
      case Kind::Int:
      case Kind::SymInt:
        return ScalarType::Long;
      case Kind::UInt:
        return ScalarType::UInt64;
      case Kind::Double:
        return ScalarType::Double;
      case Kind::Bool:
        return ScalarType::Bool;
      case Kind::Complex:
        return ScalarType::ComplexDouble;
    }
    STD_TORCH_CHECK(false, "Unknown Scalar kind");
  }

  template <typename T>
  T to() const {
    return convert<T>(readValue());
  }

#define HEADER_ONLY_SCALAR_ACCESSOR(type, name) \
  type to##name() const {                       \
    return to<type>();                          \
  }

  AT_FORALL_SCALAR_TYPES_WITH_COMPLEX(HEADER_ONLY_SCALAR_ACCESSOR)
  HEADER_ONLY_SCALAR_ACCESSOR(uint16_t, UInt16)
  HEADER_ONLY_SCALAR_ACCESSOR(uint32_t, UInt32)
  HEADER_ONLY_SCALAR_ACCESSOR(uint64_t, UInt64)
  HEADER_ONLY_SCALAR_ACCESSOR(c10::complex<c10::BFloat16>, BComplex32)
#undef HEADER_ONLY_SCALAR_ACCESSOR

 private:
  // Stable wire tags. kHeap always carries one owning reference.
  static constexpr uint64_t kMask = 7, kInt = 0, kDouble = 1, kBool = 2,
                            kHeap = 4;
  uint64_t word_ = 0;

  bool is_heap_allocated() const noexcept {
    return (word_ & kMask) == kHeap;
  }

  StableScalarRecordHandle record() const noexcept {
    // Removing the tag recovers the address originally converted to uintptr_t.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<StableScalarRecordHandle>(
        static_cast<uintptr_t>(word_ & ~kMask));
  }

  void new_record(StableScalarValue value) {
    StableScalarRecordHandle handle = nullptr;
    STABLE_TORCH_ERROR_CODE_CHECK(torch_new_scalar_record(&value, &handle));
    word_ = reinterpret_cast<uintptr_t>(handle) | kHeap;
  }

  StableScalarValue readValue() const {
    switch (word_ & kMask) {
      case kInt:
        return {
            Kind::Int, static_cast<uint64_t>(bit_cast<int64_t>(word_) / 8), 0};
      case kDouble: {
        const double d = bit_cast<float>(static_cast<uint32_t>(word_ >> 3));
        return {Kind::Double, bit_cast<uint64_t>(d), 0};
      }
      case kBool:
        return {Kind::Bool, word_ >> 3, 0};
      case kHeap: {
        StableScalarValue value{};
        torch_read_scalar_record(record(), &value);
        return value;
      }
      default:
        STD_TORCH_CHECK(false, "Invalid Scalar tag");
    }
  }

  template <typename T>
  static T convert(const StableScalarValue& data) {
    switch (data.kind) {
      case Kind::Int:
        return unsafe_wrapping_convert<T>(
            bit_cast<int64_t>(data.bits), "Scalar");
      case Kind::UInt:
        return checked_convert<T>(data.bits, "Scalar");
      case Kind::Double:
        return checked_convert<T>(bit_cast<double>(data.bits), "Scalar");
      case Kind::Bool:
        return checked_convert<T>(static_cast<bool>(data.bits), "Scalar");
      case Kind::Complex:
        return checked_convert<T>(
            c10::complex<double>(
                bit_cast<double>(data.bits), bit_cast<double>(data.imag_bits)),
            "Scalar");
      default:
        STD_TORCH_CHECK(
            false, "Symbolic Scalars cannot be converted to concrete values");
    }
  }
};
static_assert(sizeof(uintptr_t) <= sizeof(uint64_t));
static_assert(sizeof(HeaderOnlyScalar) == sizeof(uint64_t));

HIDDEN_NAMESPACE_END(torch, headeronly)

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

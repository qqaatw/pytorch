#pragma once

#include <torch/csrc/stable/symint.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/TypeCast.h>
#include <torch/headeronly/util/bit_cast.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

// Fixed-layout payload shared across the extension/runtime boundary. Reference
// counting and destruction run in the module that allocated the record.
struct alignas(8) HeaderOnlyScalarData {
  enum class Kind : uint32_t { Int, UInt, Double, Bool, Complex, SymInt };
  Kind kind;
  union {
    int64_t integer;
    uint64_t unsigned_integer;
    double floating;
    struct {
      double real;
      double imag;
    } complex;
    int64_t symint;
  } value;
  void (*retain)(HeaderOnlyScalarData*) noexcept;
  void (*release)(HeaderOnlyScalarData*) noexcept;
};
static_assert(std::is_standard_layout_v<HeaderOnlyScalarData>);
static_assert(alignof(HeaderOnlyScalarData) >= 8);
static_assert(sizeof(uintptr_t) <= sizeof(uint64_t));

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)

#if TORCH_FEATURE_VERSION < TORCH_VERSION_2_16_0
inline namespace scalar_pre_2_16 {
#endif

/// Scalar for stable ABI extensions. Signed 61-bit integers, booleans and
/// finite doubles exactly representable as float are stored inline. Other
/// values share an immutable reference-counted record. The Scalar's numeric
/// type and precision are independent of the storage choice.
///
/// Copying shares ownership. Moving transfers ownership and leaves integer
/// zero. Boxing an lvalue gives the receiver its own reference; boxing an
/// rvalue transfers the reference. Unbox each owning stack word once.
/// Symbolic integers and dispatcher conversions require PyTorch 2.16+.
class HeaderOnlyScalar {
 public:
  using Kind = HeaderOnlyScalarData::Kind;
  HeaderOnlyScalar() = default;

  HeaderOnlyScalar(const HeaderOnlyScalar& other) noexcept
      : word_(other.word_) {
    if (isHeap()) {
      record()->retain(record());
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
    if (isHeap()) {
      record()->release(record());
    }
  }

  template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
  HeaderOnlyScalar(T value) {
    if constexpr (std::is_same_v<T, bool>) {
      word_ = (uint64_t(value) << 3) | kBool;
      return;
    } else if constexpr (std::is_unsigned_v<T>) {
      if (value > uint64_t(std::numeric_limits<int64_t>::max())) {
        newRecord(Kind::UInt)->value.unsigned_integer = value;
        return;
      }
    }
    const auto i = static_cast<int64_t>(value);
    if (i >= -(INT64_C(1) << 60) && i < (INT64_C(1) << 60)) {
      word_ = static_cast<uint64_t>(i) << 3;
    } else {
      newRecord(Kind::Int)->value.integer = i;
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
    newRecord(Kind::Double)->value.floating = value;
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
    newRecord(Kind::Complex)->value.complex = {
        static_cast<double>(value.real()), static_cast<double>(value.imag())};
  }

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  HeaderOnlyScalar(torch::stable::SymInt value) {
    if (const auto i = value.maybe_as_int()) {
      *this = HeaderOnlyScalar(*i);
    } else {
      auto* data = newRecord(Kind::SymInt);
      data->value.symint = value.release();
    }
  }

  torch::stable::SymInt toSymInt() const {
    if (!isSymInt()) {
      return torch::stable::SymInt(toLong());
    }
    const auto word = record()->value.symint;
    STABLE_TORCH_ERROR_CODE_CHECK(torch_incref_symint(word));
    return torch::stable::SymInt::reclaim(word);
  }
#endif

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
    switch (word_ & kMask) {
      case kInt:
        return Kind::Int;
      case kDouble:
        return Kind::Double;
      case kBool:
        return Kind::Bool;
      case kHeap:
        return record()->kind;
      default:
        STD_TORCH_CHECK(false, "Invalid Scalar tag");
    }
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
    return kind() == Kind::Int || kind() == Kind::UInt || isSymInt() ||
        (includeBool && isBoolean());
  }
  bool isFloatingPoint() const {
    return kind() == Kind::Double;
  }
  bool isComplex() const {
    return kind() == Kind::Complex;
  }
  bool isUnsigned() const {
    return kind() == Kind::UInt || (kind() == Kind::Int && toLong() >= 0);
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
    switch (kind()) {
      case Kind::Int: {
        const auto i =
            isHeap() ? record()->value.integer : bit_cast<int64_t>(word_) / 8;
        return unsafe_wrapping_convert<T>(i, "Scalar");
      }
      case Kind::UInt:
        return checked_convert<T>(record()->value.unsigned_integer, "Scalar");
      case Kind::Double: {
        const double d = isHeap()
            ? record()->value.floating
            : bit_cast<float>(static_cast<uint32_t>(word_ >> 3));
        return checked_convert<T>(d, "Scalar");
      }
      case Kind::Bool:
        return checked_convert<T>(static_cast<bool>(word_ >> 3), "Scalar");
      case Kind::Complex: {
        const auto z = record()->value.complex;
        return checked_convert<T>(
            c10::complex<double>(z.real, z.imag), "Scalar");
      }
      default:
        STD_TORCH_CHECK(
            false, "Symbolic Scalars cannot be converted to concrete values");
    }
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

  bool isHeap() const noexcept {
    return (word_ & kMask) == kHeap;
  }

  HeaderOnlyScalarData* record() const noexcept {
    // Removing the tag recovers the address originally converted to uintptr_t.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<HeaderOnlyScalarData*>(
        static_cast<uintptr_t>(word_ & ~kMask));
  }

  struct Record : HeaderOnlyScalarData {
    std::atomic<size_t> refs{1};
  };

  HeaderOnlyScalarData* newRecord(Kind kind) {
    auto* data = new Record{};
    data->kind = kind;
    data->retain = [](HeaderOnlyScalarData* p) noexcept {
      static_cast<Record*>(p)->refs.fetch_add(1, std::memory_order_relaxed);
    };
    data->release = [](HeaderOnlyScalarData* p) noexcept {
      auto* r = static_cast<Record*>(p);
      if (r->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
        if (r->kind == Kind::SymInt) {
          torch::stable::SymInt::reclaim(r->value.symint);
        }
#endif
        delete r;
      }
    };
    word_ =
        reinterpret_cast<uintptr_t>(static_cast<HeaderOnlyScalarData*>(data)) |
        kHeap;
    return data;
  }
};
static_assert(sizeof(HeaderOnlyScalar) == sizeof(uint64_t));

#if TORCH_FEATURE_VERSION < TORCH_VERSION_2_16_0
} // namespace scalar_pre_2_16
#endif

HIDDEN_NAMESPACE_END(torch, headeronly)

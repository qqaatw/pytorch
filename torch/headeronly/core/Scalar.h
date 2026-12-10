#pragma once

#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/TypeCast.h>

#include <torch/csrc/stable/symint.h>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

// This layout is shared across the stable ABI. Numeric values are stored
// inline. Symbolic integers use the stable SymInt encoded word.
struct HeaderOnlyScalarData {
  HeaderOnlyScalarData() = default;
  HeaderOnlyScalarData(const HeaderOnlyScalarData&) = delete;
  HeaderOnlyScalarData& operator=(const HeaderOnlyScalarData&) = delete;
  HeaderOnlyScalarData(HeaderOnlyScalarData&&) = delete;
  HeaderOnlyScalarData& operator=(HeaderOnlyScalarData&&) = delete;
  ~HeaderOnlyScalarData() = default;

  enum class Kind : uint32_t {
    Int,
    UInt,
    Double,
    Bool,
    Complex,
    SymInt,
  };

  static constexpr uint32_t OwnsSymbolic = 1;
  Kind kind = Kind::Int;
  uint32_t flags = 0;
  union Payload {
    int64_t integer;
    uint64_t unsigned_integer;
    double floating;
    struct {
      double real;
      double imag;
    } complex;
    // Owning records relinquish the encoded word when unboxed. Borrowed records
    // never permit ownership transfer, even though this slot is mutable.
    mutable int64_t symint;
  } value{};
  // Null for borrowed storage; otherwise releases storage in its allocating
  // module.
  void (*destroy)(const HeaderOnlyScalarData*) = nullptr;
};

static_assert(std::is_standard_layout_v<HeaderOnlyScalarData>);
static_assert(!std::is_copy_constructible_v<HeaderOnlyScalarData>);

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)

// Older targets have no SymInt member and need a distinct type when linked
// into the same extension as code targeting 2.16 or later.
#if TORCH_FEATURE_VERSION < TORCH_VERSION_2_16_0
inline namespace scalar_pre_2_16 {
#endif

/// HeaderOnlyScalar - A Scalar value for stable ABI extensions. Numeric values
/// are stored inline. Symbolic integers share a torch::stable::SymInt node.
///
/// [HeaderOnlyScalar vs Scalar note]
/// Unlike c10::Scalar:
/// 1. Numeric construction, copying, and access use header-only
/// implementations.
///    Numeric payloads use int64_t, uint64_t, double, or a pair of doubles for
///    complex values. Boolean values retain a separate kind.
/// 2. Symbolic support is limited to integers. Use toSymInt() to keep the
///    expression symbolic or to explicitly guard it through stable::SymInt.
/// 3. Errors use STD_TORCH_CHECK, which throws std::runtime_error rather than
///    c10::Error.
///
/// Symbolic support and stable dispatcher conversions require PyTorch 2.16+.
/// This header depends on stable shim declarations; unlike HeaderOnlyArrayRef,
/// Scalar lifetime code can require linking against libtorch.
///
/// [Ownership cheatsheet for extension authors]
/// - Construct numeric values directly, e.g. HeaderOnlyScalar(3). The default
///   constructor creates integer zero. Construct symbolic values from
///   stable::SymInt or receive them as kernel arguments or dispatcher results.
/// - Copy construction/assignment produces an independently usable Scalar.
///   Symbolic copies share the expression and keep it alive even if the
///   original Scalar is destroyed or reassigned.
/// - Moving transfers the value and resets the source to integer zero. The
///   source remains valid and can be reassigned or destroyed.
/// - Scope exit and reassignment automatically release the previous value.
///   Normal Scalar use requires no manual retain, release, or delete calls.
/// - Return Scalars by value from TORCH_BOX kernels; boxing handles ownership
///   automatically, including Scalars inside optional/vector results.
/// - For manual dispatcher calls, detail::from(scalar) borrows the Scalar.
///   Keep it alive and unmodified until dispatch returns. Do not invalidate
///   Scalar elements in input containers during that interval.
/// - Unbox an owning dispatcher result once with detail::to<HeaderOnlyScalar>.
///   The resulting Scalar manages its lifetime and may be copied or moved.
class HeaderOnlyScalar {
 public:
  using Kind = HeaderOnlyScalarData::Kind;

  HeaderOnlyScalar() = default;
  ~HeaderOnlyScalar() = default;

  HeaderOnlyScalar(const HeaderOnlyScalar& other) {
    *this = other;
  }

  HeaderOnlyScalar& operator=(const HeaderOnlyScalar& other) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
    symint_ = other.symint_;
#endif
    copy_payload(other.data_);
    return *this;
  }

  HeaderOnlyScalar(HeaderOnlyScalar&& other) noexcept {
    *this = std::move(other);
  }

  HeaderOnlyScalar& operator=(HeaderOnlyScalar&& other) noexcept {
    if (this != &other) {
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
      symint_ = std::move(other.symint_);
#endif
      copy_payload(other.data_);
      other.data_.kind = Kind::Int;
      other.data_.value.integer = 0;
    }
    return *this;
  }

  template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
  HeaderOnlyScalar(T value) {
    if constexpr (std::is_same_v<T, bool>) {
      data_.kind = Kind::Bool;
      data_.value.integer = value;
    } else if constexpr (std::is_unsigned_v<T>) {
      if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        data_.kind = Kind::UInt;
        data_.value.unsigned_integer = value;
      } else {
        data_.value.integer = static_cast<int64_t>(value);
      }
    } else {
      data_.value.integer = value;
    }
  }

  HeaderOnlyScalar(double value) {
    data_.kind = Kind::Double;
    data_.value.floating = value;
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
    data_.kind = Kind::Complex;
    data_.value.complex = {
        static_cast<double>(value.real()), static_cast<double>(value.imag())};
  }

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  HeaderOnlyScalar(torch::stable::SymInt value) {
    if (auto integer = value.maybe_as_int()) {
      data_.value.integer = *integer;
    } else {
      symint_ = std::move(value);
      data_.kind = Kind::SymInt;
      data_.value.symint = symint_.raw_word();
    }
  }

  torch::stable::SymInt toSymInt() const {
    return isSymInt() ? symint_ : torch::stable::SymInt(toLong());
  }
#endif

  static HeaderOnlyScalar fromData(const HeaderOnlyScalarData& data) {
    STD_TORCH_CHECK(
        data.kind <= Kind::Complex, "Symbolic Scalar data requires an owner");
    HeaderOnlyScalar result;
    result.copy_payload(data);
    result.data_.flags = 0;
    result.data_.destroy = nullptr;
    return result;
  }

  const HeaderOnlyScalarData& data() const {
    return data_;
  }

  bool isSymInt() const {
    return data_.kind == Kind::SymInt;
  }

  bool isSymbolic() const {
    return isSymInt();
  }

  bool isBoolean() const {
    return data_.kind == Kind::Bool;
  }

  bool isIntegral(bool includeBool) const {
    return data_.kind == Kind::Int || data_.kind == Kind::UInt || isSymInt() ||
        (includeBool && isBoolean());
  }

  bool isFloatingPoint() const {
    return data_.kind == Kind::Double;
  }

  bool isComplex() const {
    return data_.kind == Kind::Complex;
  }

  bool isUnsigned() const {
    return data_.kind == Kind::UInt ||
        (data_.kind == Kind::Int && data_.value.integer >= 0);
  }

  ScalarType type() const {
    switch (data_.kind) {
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
    switch (data_.kind) {
      case Kind::Int:
        return unsafe_wrapping_convert<T>(data_.value.integer, "Scalar");
      case Kind::UInt:
        return checked_convert<T>(data_.value.unsigned_integer, "Scalar");
      case Kind::Double:
        return checked_convert<T>(data_.value.floating, "Scalar");
      case Kind::Bool:
        return checked_convert<T>(
            static_cast<bool>(data_.value.integer), "Scalar");
      case Kind::Complex:
        return checked_convert<T>(
            c10::complex<double>(
                data_.value.complex.real, data_.value.complex.imag),
            "Scalar");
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
  HeaderOnlyScalarData data_;
  void copy_payload(const HeaderOnlyScalarData& data) {
    data_.kind = data.kind;
    data_.value = data.value;
  }

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  // data_ borrows this owner's encoded word for dispatcher input boxing.
  torch::stable::SymInt symint_;
#endif
};

#if TORCH_FEATURE_VERSION < TORCH_VERSION_2_16_0
} // namespace scalar_pre_2_16
#endif

HIDDEN_NAMESPACE_END(torch, headeronly)

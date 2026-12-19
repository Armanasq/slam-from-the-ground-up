// ch31: torch 2.12 dropped the overload that let AT_DISPATCH_* take tensor.type() (DeprecatedTypeProperties).
// Restores it so DPVO's unmodified sources compile; it only converts the deprecated type object to its ScalarType.
#pragma once
#include <ATen/core/DeprecatedTypeProperties.h>
namespace detail {
inline c10::ScalarType scalar_type(const at::DeprecatedTypeProperties& t) { return t.scalarType(); }
}

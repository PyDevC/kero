#ifndef CONVERSION_KERO_TO_LINALG_H_
#define CONVERSION_KERO_TO_LINALG_H_

#include <memory>

#include "mlir/Pass/Pass.h"

namespace mlir {

#define GEN_PASS_DECL
#include "Conversion/KeroToLinalg/KeroToLinalg.h.inc"

#define GEN_PASS_REGISTRATION
#include "Conversion/KeroToLinalg/KeroToLinalg.h.inc"

} // namespace mlir

#endif // CONVERSION_KERO_TO_LINALG_H_

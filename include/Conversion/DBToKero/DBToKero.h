#ifndef CONVERSION_DB_TO_KERO_H_
#define CONVERSION_DB_TO_KERO_H_

#include <memory>

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace db {

#define GEN_PASS_DECL
#include "Conversion/DBToKero/DBToKero.h.inc"

#define GEN_PASS_REGISTRATION
#include "Conversion/DBToKero/DBToKero.h.inc"

} // namespace db
} // namespace mlir

#endif // CONVERSION_DB_TO_KERO_H_

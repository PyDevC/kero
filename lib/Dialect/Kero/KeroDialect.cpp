#include "Dialect/Kero/IR/KeroDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/Support/Casting.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/LogicalResult.h"

#include "Dialect/Kero/IR/KeroDialect.cpp.inc"
#include "mlir/Support/LLVM.h"

#define GET_ATTRDEF_CLASSES
#include "Dialect/Kero/IR/KeroAttrs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/Kero/IR/KeroType.cpp.inc"

#define GET_OP_CLASSES
#include "Dialect/Kero/IR/KeroOps.cpp.inc"

namespace mlir::kero {

void KeroDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Dialect/Kero/IR/KeroType.cpp.inc"
      >();

  addAttributes<
#define GET_ATTRDEF_LIST
#include "Dialect/Kero/IR/KeroAttrs.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "Dialect/Kero/IR/KeroOps.cpp.inc"
      >();
}

} // namespace mlir::kero

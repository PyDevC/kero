//===---- KeroDialect.h - Kero dialect ----------------------------*- C++-*-==//

#ifndef DIALECT_KERO_IR_KERODIALECT_H_
#define DIALECT_KERO_IR_KERODIALECT_H_

#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"

//===----------------------------------------------------------------------===//
// Kero Dialect
//===----------------------------------------------------------------------===//

#include "Dialect/Kero/IR/KeroDialect.h.inc"

#define GET_ATTRDEF_CLASSES
#include "Dialect/Kero/IR/KeroAttrs.h.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/Kero/IR/KeroType.h.inc"

#define GET_OP_CLASSES
#include "Dialect/Kero/IR/KeroOps.h.inc"

#endif // DIALECT_KERO_IR_KERODIALECT_H_

//===---- DBDialect.h - DB dialect --------------------------------*- C++-*-==//

#ifndef DIALECT_DB_IR_DBDIALECT_H_
#define DIALECT_DB_IR_DBDIALECT_H_

#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"

//===----------------------------------------------------------------------===//
// DB Dialect
//===----------------------------------------------------------------------===//

#include "Dialect/DB/IR/DBDialect.h.inc"

#include "Dialect/DB/IR/DBDialectEnum.h.inc"

#define GET_ATTRDEF_CLASSES
#include "Dialect/DB/IR/DBDialectAttrs.h.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/DB/IR/DBDialectType.h.inc"

namespace mlir::db {

// Custom Column printer and parser for DBTable.
using StringVector = llvm::SmallVector<StringAttr>;
using TypeVector = llvm::SmallVector<Type>;
using StringArray = llvm::ArrayRef<StringAttr>;
using TypeArray = llvm::ArrayRef<Type>;
ParseResult parseColumns(AsmParser &parser, StringVector &names,
                         TypeVector &types);
void printColumns(AsmPrinter &printer, StringArray names, TypeArray types);

} // namespace mlir::db

#define GET_OP_CLASSES
#include "Dialect/DB/IR/DBOps.h.inc"

#endif // DIALECT_DB_IR_DBDIALECT_H_

#include "Dialect/DB/IR/DBDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/Support/Casting.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/LogicalResult.h"

#include "Dialect/DB/IR/DBDialect.cpp.inc"
#include "mlir/Support/LLVM.h"

#define GET_ATTRDEF_CLASSES
#include "Dialect/DB/IR/DBDialectAttrs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/DB/IR/DBDialectType.cpp.inc"

#define GET_OP_CLASSES
#include "Dialect/DB/IR/DBOps.cpp.inc"

#include "Dialect/DB/IR/DBDialectEnum.cpp.inc"

namespace mlir::db {

void DBDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Dialect/DB/IR/DBDialectType.cpp.inc"
      >();

  addAttributes<
#define GET_ATTRDEF_LIST
#include "Dialect/DB/IR/DBDialectAttrs.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "Dialect/DB/IR/DBOps.cpp.inc"
      >();
}

using StringVector = llvm::SmallVector<StringAttr>;
using TypeVector = llvm::SmallVector<Type>;
ParseResult parseColumns(AsmParser &parser, StringVector &names,
                         TypeVector &types) {
  auto parseColumn = [&]() -> ParseResult {
    std::string name;
    Type type;
    if (parser.parseString(&name)) {
      return failure();
    }
    if (parser.parseColon()) {
      return failure();
    }
    if (parser.parseType(type)) {
      return failure();
    }
    names.push_back(StringAttr::get(parser.getContext(), name));
    types.push_back(type);
    return success();
  };

  return parser.parseCommaSeparatedList(parseColumn);
}

using StringArray = llvm::ArrayRef<::mlir::StringAttr>;
using TypeArray = llvm::ArrayRef<::mlir::Type>;
void printColumns(AsmPrinter &printer, StringArray names, TypeArray types) {
  printer << "[";
  llvm::interleaveComma(llvm::zip(names, types), printer, [&](auto pair) {
    auto [name, type] = pair;
    printer << name << ": " << type;
  });
  printer << "]";
}

} // namespace mlir::db

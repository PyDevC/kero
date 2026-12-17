set(LLVM_TARGET_DEFINITIONS DBDialect.td)
mlir_tablegen(DBDialect.h.inc -gen-dialect-decls -name=db)
mlir_tablegen(DBDialect.cpp.inc -gen-dialect-defs -name=db)

set(LLVM_TARGET_DEFINITIONS DBAttrs.td)
mlir_tablegen(DBDialectAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=db)
mlir_tablegen(DBDialectAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=db)
mlir_tablegen(DBDialectEnum.h.inc -gen-enum-decls -name=db)
mlir_tablegen(DBDialectEnum.cpp.inc -gen-enum-defs -name=db)

set(LLVM_TARGET_DEFINITIONS DBTypes.td)
mlir_tablegen(DBDialectType.h.inc -gen-typedef-decls -name=db)
mlir_tablegen(DBDialectType.cpp.inc -gen-typedef-defs -name=db)

set(LLVM_TARGET_DEFINITIONS DBOps.td)
mlir_tablegen(DBOps.h.inc -gen-op-decls -name=db)
mlir_tablegen(DBOps.cpp.inc -gen-op-defs -name=db)

add_public_tablegen_target(DBDialectIncGen)
add_public_tablegen_target(DBDialectTypeIncGen)
add_public_tablegen_target(DBDialectAttrsIncGen)
add_public_tablegen_target(DBOpsIncGen)

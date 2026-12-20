set(LLVM_TARGET_DEFINITIONS KeroDialect.td)
mlir_tablegen(KeroDialect.h.inc -gen-dialect-decls -name=kero)
mlir_tablegen(KeroDialect.cpp.inc -gen-dialect-defs -name=kero)

set(LLVM_TARGET_DEFINITIONS KeroAttrs.td)
mlir_tablegen(KeroAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=kero)
mlir_tablegen(KeroAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=kero)

set(LLVM_TARGET_DEFINITIONS KeroTypes.td)
mlir_tablegen(KeroType.h.inc -gen-typedef-decls -name=kero)
mlir_tablegen(KeroType.cpp.inc -gen-typedef-defs -name=kero)

set(LLVM_TARGET_DEFINITIONS KeroOps.td)
mlir_tablegen(KeroOps.h.inc -gen-op-decls -name=kero)
mlir_tablegen(KeroOps.cpp.inc -gen-op-defs -name=kero)

add_public_tablegen_target(KeroDialectIncGen)
add_public_tablegen_target(KeroDialectTypeIncGen)
add_public_tablegen_target(KeroDialectAttrsIncGen)
add_public_tablegen_target(KeroOpsIncGen)

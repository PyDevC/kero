set(LLVM_TARGET_DEFINITIONS DBToKero.td)
mlir_tablegen(DBToKero.h.inc -gen-pass-decls -name=DBToKero)
add_public_tablegen_target(DBToKeroIncGen)

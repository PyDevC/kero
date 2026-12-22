set(LLVM_TARGET_DEFINITIONS KeroToLinalg.td)
mlir_tablegen(KeroToLinalg.h.inc -gen-pass-decls -name=KeroToLinalg)
add_public_tablegen_target(KeroToLinalgIncGen)

#include "Compile.h"

mlir::LogicalResult lowerToLLVM(mlir::ModuleOp module) {
  mlir::PassManager pm(module->getContext());
  module->getContext()->enableMultithreading(true);

  // Full lowering pipeline till cpu execution
  std::string pipeline = "db-to-kero-convert,"
                         "kero-to-linalg-convert,"
                         "canonicalize,"
                         "cse,"
                         "linalg-fuse-elementwise-ops,"
                         "one-shot-bufferize{"
                         "bufferize-function-boundaries "
                         "allow-return-allocs-from-loops "
                         "function-boundary-type-conversion="
                         "identity-layout-map},"
                         "convert-linalg-to-parallel-loops,"
                         "convert-scf-to-cf,"
                         "expand-strided-metadata,"
                         "lower-affine,"
                         "convert-cf-to-llvm,"
                         "convert-arith-to-llvm,"
                         "convert-index-to-llvm,"
                         "convert-func-to-llvm,"
                         "finalize-memref-to-llvm,"
                         "reconcile-unrealized-casts";

  if (failed(mlir::parsePassPipeline(pipeline, pm, llvm::errs()))) {
    return mlir::failure();
  }
  return pm.run(module);
}

mlir::LogicalResult codegenLLVMIR(mlir::ModuleOp module) {
  return mlir::success();
}

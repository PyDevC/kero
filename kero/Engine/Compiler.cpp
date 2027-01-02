#include "Compiler.h"
#include "Integrate/DuckDBInterface.hpp"

struct Compiler {
  DuckDBInterface interface;
  RunnerConfig &config;
};

mlir::LogicalResult compile(RunnerConfig &config) {
  DuckDBInterface interface(config);
  auto module = interface.emitIR();
  return lowerToLLVM(module.get());
}

mlir::LogicalResult lowerToLLVM(mlir::ModuleOp module) {
  mlir::PassManager pm(module->getContext());
  module->getContext()->enableMultithreading(true);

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
                         "convert-scf-to-openmp,"
                         "expand-strided-metadata,"
                         "lower-affine,"
                         "finalize-memref-to-llvm,"
                         "convert-scf-to-cf,"
                         "convert-cf-to-llvm,"
                         "convert-math-to-llvm,"
                         "convert-arith-to-llvm,"
                         "convert-index-to-llvm,"
                         "convert-func-to-llvm,"
                         "convert-openmp-to-llvm,"
                         "reconcile-unrealized-casts";

  if (failed(mlir::parsePassPipeline(pipeline, pm, llvm::errs()))) {
    return mlir::failure();
  }
  return pm.run(module);
}

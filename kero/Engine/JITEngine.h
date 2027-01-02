#pragma once

#include "Runtime/Storage.h"

#include <mlir/ExecutionEngine/ExecutionEngine.h>
#include <mlir/IR/BuiltinOps.h>

class JITEngine {
public:
  JITEngine() {}

  void init();
  bool load_engine(mlir::ModuleOp module);
  bool run(Chunks &input, Chunks &output);

private:
  mlir::ExecutionEngineOptions options;
  std::function<llvm::Error(llvm::Module *)> optimizer;
  std::unique_ptr<mlir::ExecutionEngine> engine;
};

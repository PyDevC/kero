#include <mlir/ExecutionEngine/CRunnerUtils.h>
#include <mlir/ExecutionEngine/ExecutionEngine.h>
#include <mlir/IR/BuiltinOps.h>

#include <cstdint>
#include <vector>

struct Chunks {
  std::vector<StridedMemRefType<int8_t, 1>> data;

  StridedMemRefType<int8_t, 1> load(int64_t idx);
};

extern "C" {
StridedMemRefType<int8_t, 1> kero_load(Chunks *chunks, int64_t idx);
}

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

#include "JITEngine.h"

#include <llvm/Support/DynamicLibrary.h>
#include <llvm/Support/TargetSelect.h>
#include <mlir/ExecutionEngine/OptUtils.h>

extern "C" {
StridedMemRefType<int8_t, 1> kero_load(Chunks *chunks, int64_t idx) {
  return chunks->load(idx);
}
}

StridedMemRefType<int8_t, 1> Chunks::load(int64_t idx) { return data[idx]; }

void JITEngine::init() {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();

  std::string err;
  if (llvm::sys::DynamicLibrary::LoadLibraryPermanently("libomp.so", &err))
    llvm::errs() << "failed to load libomp: " << err << "\n";

  optimizer = mlir::makeOptimizingTransformer(
      /*optLevel=*/3, /*sizeLevel=*/0, /*targetMachine=*/nullptr);
  options.transformer = optimizer;
}

bool JITEngine::load_engine(mlir::ModuleOp module) {
  auto engineOrError = mlir::ExecutionEngine::create(module, options);
  if (!engineOrError) {
    llvm::errs() << "engine creation failed: "
                 << llvm::toString(engineOrError.takeError()) << "\n";
    return false;
  }
  engine = std::move(*engineOrError);
  engine->registerSymbols([](llvm::orc::MangleAndInterner interner) {
    llvm::orc::SymbolMap map;
    map[interner("kero_load")] = {llvm::orc::ExecutorAddr::fromPtr(&kero_load),
                                  llvm::JITSymbolFlags::Exported};
    map[interner("memrefCopy")] = {
        llvm::orc::ExecutorAddr::fromPtr(&memrefCopy),
        llvm::JITSymbolFlags::Exported};
    return map;
  });
  return true;
}

bool JITEngine::run(Chunks &input, Chunks &output) {
  if (!engine) {
    return false;
  }
  auto func = engine->lookup("execute_query");
  if (!func) {
    llvm::errs() << llvm::toString(func.takeError()) << "\n";
    return false;
  }

  auto fn = reinterpret_cast<void (*)(Chunks *, Chunks *output)>(*func);
  fn(&input, &output);
  return true;
}

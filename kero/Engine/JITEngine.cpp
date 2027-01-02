#include "Runtime/RuntimeFunctions.h"

#include <llvm/Support/DynamicLibrary.h>
#include <llvm/Support/TargetSelect.h>
#include <mlir/ExecutionEngine/OptUtils.h>

#include "JITEngine.h"

void JITEngine::init() {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();

  std::string err;
  if (llvm::sys::DynamicLibrary::LoadLibraryPermanently("libomp.so", &err))
    llvm::errs() << "failed to load libomp: " << err << "\n";

  optimizer = mlir::makeOptimizingTransformer(
      /*optLevel=*/0, /*sizeLevel=*/0, /*targetMachine=*/nullptr);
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
    auto add = [&](const char *name, auto *fn) {
      map[interner(name)] = {llvm::orc::ExecutorAddr::fromPtr(fn),
                             llvm::JITSymbolFlags::Exported};
    };
    add("_mlir_ciface_kero_load", &_mlir_ciface_kero_load);
    add("_mlir_ciface_kero_alloc", &_mlir_ciface_kero_alloc);
    add("memrefCopy", &memrefCopy);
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

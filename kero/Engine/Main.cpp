#include "Compiler.h"
#include "JITEngine.h"

#include "Conversion/Passes.h"
#include "Dialect/DB/IR/DBDialect.h"
#include "Dialect/Kero/IR/KeroDialect.h"

#include <mlir/CAPI/IR.h>
#include <mlir/Conversion/ConvertToLLVM/ToLLVMPass.h>
#include <mlir/IR/Dialect.h>
#include <mlir/InitAllDialects.h>
#include <mlir/InitAllExtensions.h>
#include <mlir/InitAllPasses.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.h>

#include <llvm/Support/Format.h>
#include <llvm/Support/raw_ostream.h>

#include <chrono>
#include <iostream>
#include <string>

// DB dialect IR source code
mlir::OwningOpRef<mlir::ModuleOp> parseStringToModule(mlir::MLIRContext &ctx,
                                                      std::string filepath) {
  mlir::ParserConfig config(&ctx);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(filepath, config);
  if (!module) {
    return nullptr;
  }

  return module;
}

void registerEverything(mlir::MLIRContext *ctx) {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  registry.insert<mlir::db::DBDialect>();
  registry.insert<mlir::kero::KeroDialect>();
  mlir::registerConvertToLLVMDependentDialectLoading(registry);
  mlir::registerOpenMPDialectTranslation(registry);
  mlir::registerAllPasses();
  mlir::registerDBToKeroPasses();
  mlir::registerKeroToLinalgPasses();
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  ctx->appendDialectRegistry(registry);
  ctx->loadAllAvailableDialects();
}

Chunks createData() {
  int64_t size = 1000000;
  int32_t *col0 = new int32_t[size];

  for (int64_t i = 0; i < size; ++i) {
    col0[i] = static_cast<int32_t>(i);
  }

  Chunks data;
  StridedMemRefType<int8_t, 1> col_memref;
  col_memref.basePtr = reinterpret_cast<int8_t *>(col0);
  col_memref.data = reinterpret_cast<int8_t *>(col0);
  col_memref.offset = 0;
  int64_t bytesize = size * static_cast<int64_t>(sizeof(int32_t));
  col_memref.sizes[0] = bytesize;
  col_memref.strides[0] = 1;
  data.data.push_back(col_memref);
  return data;
}

// Runs a stage, prints how long it took to stderr, and returns its result.
template <typename F> auto timed(const char *label, F &&stage) {
  auto start = std::chrono::steady_clock::now();
  auto value = stage();
  std::chrono::duration<double, std::milli> ms =
      std::chrono::steady_clock::now() - start;
  llvm::errs() << label << ": " << llvm::format("%.3f", ms.count()) << " ms\n";
  return value;
}

int main(int argc, char *argv[]) {
  if (argc < 2) {
    llvm::errs() << "usage: " << argv[0] << " <query.mlir>\n";
    return 1;
  }

  mlir::MLIRContext ctx;
  registerEverything(&ctx);
  auto module =
      timed("parse", [&] { return parseStringToModule(ctx, argv[1]); });
  if (!module) {
    llvm::errs() << "failed to parse " << argv[1] << "\n";
    return 1;
  }
  if (failed(
          timed("mlir lowering", [&] { return lowerToLLVM(module.get()); }))) {
    return 1;
  }

  auto input = createData();
  auto output = createData();
  JITEngine engine;
  engine.init();
  if (!timed("llvm translate + optimize",
             [&] { return engine.load_engine(module.get()); })) {
    return 1;
  }

  auto run = [&] { return engine.run(input, output); };

  if (!timed("first run (codegen + execute)", run) ||
      !timed("second run (execute)", run)) {
    return 1;
  }

  return 0;
}

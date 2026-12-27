#include "Compile.h"
#include "Runtime.h"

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

KeroContext createData() {
  // static: the context only keeps pointers, so the arrays must stay alive.
  size_t size = 1000000;
  static int32_t *col0 = new int32_t[size];
  // static double *col1 = new double[size];
  // static double *col2 = new double[size];

  for (size_t i = 0; i < size; ++i) {
    col0[i] = i;
    // col1[i] = i;
    // col2[i] = i;
  }

  KeroContext data;
  data.addColumn(col0, size); // index 0
  // data.addColumn(col1, size); // index 1
  // data.addColumn(col2, size); // index 2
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

  auto keroCtx = createData();
  QueryEngine engine;
  engine.initialize();
  if (!timed("llvm translate + optimize",
             [&] { return engine.load_engine(module.get()); })) {
    return 1;
  }

  StridedMemRefType<int32_t, 1> result{};
  auto run = [&] { return engine.run_query("test_query", keroCtx, result); };

  // The first call also generates machine code; the second only executes.
  if (!timed("first run (codegen + execute)", run) ||
      !timed("second run (execute)", run) ||
      !timed("third run (execute)", run) ||
      !timed("fourth run (execute)", run) ||
      !timed("fifth run (execute)", run)) {
    return 1;
  }

  return 0;
}

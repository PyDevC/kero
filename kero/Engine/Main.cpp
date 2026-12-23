#include "Compile.h"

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
  mlir::registerAllPasses();
  mlir::registerDBToKeroPasses();
  mlir::registerKeroToLinalgPasses();
  ctx->appendDialectRegistry(registry);
  ctx->loadAllAvailableDialects();
}

int main(int argc, char *argv[]) {
  if (argc < 2) {
    return 0;
  }

  mlir::MLIRContext ctx;
  registerEverything(&ctx);
  auto module = parseStringToModule(ctx, argv[1]);
  module->print(llvm::outs());
  if (failed(lowerToLLVM(module.get()))) {
    return 1;
  }
  module->print(llvm::outs());
  return 0;
}

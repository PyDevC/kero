#include "../Engine/Runtime.h"

#include "Conversion/Passes.h"
#include "Dialect/DB/IR/DBDialect.h"
#include "Dialect/Kero/IR/KeroDialect.h"

#include <mlir/Conversion/ConvertToLLVM/ToLLVMPass.h>
#include <mlir/InitAllDialects.h>
#include <mlir/InitAllExtensions.h>
#include <mlir/InitAllPasses.h>
#include <mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h>
#include <mlir/Target/LLVMIR/Dialect/OpenMP/OpenMPToLLVMIRTranslation.h>

#include <iostream>

void helpCmd() {
  std::cout << "-o\tOutput query result (default stdout)" << "\n";
  std::cout << "-f\tRead SQL from file" << "\n";
  std::cout << "-s\tReal inline SQL query" << "\n";
  std::cout << "-p\tPath to parquet file" << std::endl;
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

RunnerConfig readFlags(int argc, char *argv[]) {
  RunnerConfig config;
  bool typeSet = false;
  int i = 1;
  while (i < argc) {
    // Short flags are 1 char long so read [1]
    switch (argv[i][1]) {
    case 'o': {
      config.out_path = argv[++i];
    } break;
    case 'f': {
      config.sql_path = argv[++i];
      if (!typeSet)
        config.runner_type = RunnerType::kFILEQUERY;
    } break;
    case 's': {
      config.inline_query = argv[++i];
      if (!typeSet)
        config.runner_type = RunnerType::kINLINEQUERY;
    } break;
    case 'p': {
      config.pq_path = argv[++i];
    } break;
    default:
      helpCmd();
      return {};
    };
    ++i;
  }

  // Check full config
  return config;
}

int main(int argc, char *argv[]) {
  RunnerConfig config;
  // CLI Interface
  if (argc < 2) {
    // Start JIT Interpreter
    config.runner_type = RunnerType::kINTERPRETER;
    return 0;
  }

  config = readFlags(argc, argv);
  Runtime runtime(config);
  registerEverything(&runtime.getContext());
  auto output = runtime.run();
  // output.owner->Print();

  return 0;
}

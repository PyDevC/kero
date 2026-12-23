#include "kero-c/Registration.h"
#include "Conversion/Passes.h"
#include "Dialect/DB/IR/DBDialect.h"
#include "Dialect/Kero/IR/KeroDialect.h"

#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMPass.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

void keroRegisterAllDialects(MlirContext context) {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  registry.insert<mlir::db::DBDialect>();
  registry.insert<mlir::kero::KeroDialect>();
  mlir::registerConvertToLLVMDependentDialectLoading(registry);
  mlir::registerAllToLLVMIRTranslations(registry);
  unwrap(context)->appendDialectRegistry(registry);
}
void keroRegisterAllPasses() {
  mlir::registerDBToKeroPasses();
  mlir::registerKeroToLinalgPasses();
}

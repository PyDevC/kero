#include "DuckDBInterface.hpp"
#include "DuckDBToMLIR.hpp"

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>

void DuckDBInterface::emitIR() {
  mlir::MLIRContext context;
  auto plan = con.ExtractPlan(queries[0]);
  auto module = convertDuckDBPlanToDBIR(context, *plan);

  module->print(llvm::outs());
  llvm::outs() << "\n";
}

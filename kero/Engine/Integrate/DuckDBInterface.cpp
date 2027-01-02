#include "DuckDBInterface.hpp"
#include "DuckDBToMLIR.hpp"

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>

mlir::OwningOpRef<mlir::ModuleOp> DuckDBInterface::emitIR() {
  con.Query("PRAGMA disable_optimizer");
  auto plan = con.ExtractPlan(queries[0]);
  return convertDuckDBPlanToDBIR(context, *plan);
}

std::vector<std::string> DuckDBInterface::fetchColumns() {
  return collectColumns();
}

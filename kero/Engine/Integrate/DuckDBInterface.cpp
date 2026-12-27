#include "DuckDBInterface.hpp"
#include "DuckDBToMLIR.hpp"

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>

ResultHolder DuckDBInterface::run_query() {
  ResultHolder holder;
  con.Query("PRAGMA disable_optimizer");
  mlir::MLIRContext context;
  for (auto &q : queries) {
    auto plan = con.ExtractPlan(q);
    auto module = planToMLIRGen(context, catalog, *plan);

    module->print(llvm::outs());
    llvm::outs() << "\n";

    // if (failed(lowerToLLVM(module.get()))) {
    //   return holder;
    // }
  }

  return holder;
}

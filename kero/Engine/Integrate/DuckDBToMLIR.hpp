#include <string>
#include <vector>

namespace mlir {
class MLIRContext;
template <typename OpTy> class OwningOpRef;
class ModuleOp;
} // namespace mlir

namespace duckdb {
class LogicalOperator;
class Connection;
} // namespace duckdb

mlir::OwningOpRef<mlir::ModuleOp>
convertDuckDBPlanToDBIR(mlir::MLIRContext &context,
                        duckdb::LogicalOperator &op);

std::vector<std::string> collectColumns();

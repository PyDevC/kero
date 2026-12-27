namespace mlir {
class MLIRContext;
template <typename OpTy> class OwningOpRef;
class ModuleOp;
} // namespace mlir

namespace duckdb {
class LogicalOperator;
class Connection;
} // namespace duckdb

class DataBaseCatalog;
mlir::OwningOpRef<mlir::ModuleOp> planToMLIRGen(mlir::MLIRContext &context,
                                                DataBaseCatalog &catalog,
                                                duckdb::LogicalOperator &op);

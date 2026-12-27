#include "DuckDBToMLIR.hpp"
#include "DuckDBInterface.hpp"

#include "Dialect/DB/IR/DBDialect.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Verifier.h>

#include <llvm/ADT/SmallVector.h>

#include <string>

class PlanDBIRGenerator {
private:
  mlir::Type convertType(const duckdb::LogicalType &type) {
    switch (type.id()) {
    case duckdb::LogicalTypeId::BOOLEAN:
      return builder.getI1Type();
    case duckdb::LogicalTypeId::INTEGER:
      return builder.getI32Type();
    case duckdb::LogicalTypeId::BIGINT:
      return builder.getI64Type();
    case duckdb::LogicalTypeId::FLOAT:
      return builder.getF32Type();
    case duckdb::LogicalTypeId::DOUBLE:
      return builder.getF64Type();
    default:
      return nullptr;
    }
  }

  mlir::Value lowerScan(mlir::Location loc) {
    llvm::SmallVector<mlir::StringAttr> names;
    llvm::SmallVector<mlir::Attribute> columns;
    llvm::SmallVector<mlir::Type> types;
    for (const auto &col : catalog.columns) {
      mlir::Type type = convertType(col.Type());
      if (!type) {
        return nullptr;
      }
      names.push_back(builder.getStringAttr(col.Name()));
      columns.push_back(names.back());
      types.push_back(type);
    }

    auto tblType = mlir::db::TableType::get(builder.getContext(), names, types);
    // Just for now it's called items
    auto tblSym = mlir::SymbolRefAttr::get(builder.getContext(), "items");
    return mlir::db::ScanOp::create(builder, loc, tblType, tblSym,
                                    builder.getArrayAttr(columns), nullptr);
  }

  mlir::Value lowerProjection(duckdb::LogicalOperator &op, mlir::Value input,
                              mlir::Location loc) {
    auto inputType = mlir::cast<mlir::db::TableType>(input.getType());

    llvm::SmallVector<mlir::StringAttr> names;
    llvm::SmallVector<mlir::Attribute> columns;
    llvm::SmallVector<mlir::Type> types;

    for (auto &expr : op.expressions) {
      std::string column = expr->ToString();

      mlir::StringAttr match;
      for (mlir::StringAttr name : inputType.getNames())
        if (name.getValue() == column)
          match = name;

      mlir::Type type = convertType(expr->return_type);
      if (!match || !type) {
        return nullptr;
      }

      names.push_back(match);
      columns.push_back(match);
      types.push_back(type);
    }

    auto outputType =
        mlir::db::TableType::get(builder.getContext(), names, types);
    auto projectOp = mlir::db::ProjectionOp::create(
        builder, loc, outputType, input, builder.getArrayAttr(columns));
    return projectOp.getOutput();
  }

  mlir::Value lowerOperations(duckdb::LogicalOperator &op, mlir::Location loc) {
    using DBOpType = duckdb::LogicalOperatorType;
    llvm::SmallVector<mlir::Value> inputs;
    for (auto &child : op.children) {
      mlir::Value value = lowerOperations(*child, loc);
      if (!value)
        return nullptr;
      inputs.push_back(value);
    }

    switch (op.type) {
    case DBOpType::LOGICAL_GET:
      return lowerScan(loc);
    case DBOpType::LOGICAL_PROJECTION:
      if (inputs.size() == 1)
        return lowerProjection(op, inputs.front(), loc);
      break;
    default:
      break;
    }

    return nullptr;
  }

public:
  PlanDBIRGenerator(mlir::MLIRContext &context, DataBaseCatalog &catalog,
                    duckdb::LogicalOperator &op)
      : builder(&context), catalog(catalog), plan(op) {
    context.loadDialect<mlir::db::DBDialect, mlir::arith::ArithDialect,
                        mlir::func::FuncDialect>();
  }

  mlir::ModuleOp generate() {
    module = mlir::ModuleOp::create(builder.getUnknownLoc());
    builder.setInsertionPointToEnd(module.getBody());

    auto fn = mlir::func::FuncOp::create(builder, module.getLoc(), "query",
                                         builder.getFunctionType({}, {}));
    builder.setInsertionPointToStart(fn.addEntryBlock());
    mlir::Value out = lowerOperations(plan, fn.getLoc());
    mlir::func::ReturnOp::create(builder, fn.getLoc(), mlir::ValueRange{out});
    fn.setType(builder.getFunctionType({}, {out.getType()}));
    return module;
  }

private:
  mlir::ModuleOp module;
  mlir::OpBuilder builder;
  DataBaseCatalog &catalog;
  duckdb::LogicalOperator &plan;
};

mlir::OwningOpRef<mlir::ModuleOp> planToMLIRGen(mlir::MLIRContext &context,
                                                DataBaseCatalog &catalog,
                                                duckdb::LogicalOperator &op) {
  PlanDBIRGenerator ir_generator(context, catalog, op);
  return ir_generator.generate();
}

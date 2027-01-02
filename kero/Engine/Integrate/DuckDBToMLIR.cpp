#include "DuckDBToMLIR.hpp"
#include "DuckDBInterface.hpp"

#include "Dialect/DB/IR/DBDialect.h"

#include "duckdb/catalog/catalog_entry/list.hpp"
#include "duckdb/planner/expression/list.hpp"
#include "duckdb/planner/operator/list.hpp"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Verifier.h>

#include <llvm/ADT/SmallVector.h>

static std::vector<std::string> fetchColumns;

// TableRef is the representation of the TableType with fixed mapping to a value
// such as result of db.scan, db.filter, etc.
struct TableRef {
  mlir::Value value;
  llvm::SmallVector<mlir::StringAttr> names;
  llvm::SmallVector<mlir::Type> types;
};

using namespace mlir::db;
class PlanToDBIRGenerator {
private:
  mlir::Type convertType(const duckdb::LogicalType &type) {
    switch (type.id()) {
    case duckdb::LogicalTypeId::BOOLEAN:
      return builder.getI1Type();
    case duckdb::LogicalTypeId::INTEGER:
      return builder.getI32Type();
    case duckdb::LogicalTypeId::BIGINT:
      return builder.getI64Type();
    case duckdb::LogicalTypeId::HUGEINT:
      return builder.getIntegerType(128);
    case duckdb::LogicalTypeId::FLOAT:
      return builder.getF32Type();
    case duckdb::LogicalTypeId::DOUBLE:
      return builder.getF64Type();
    default:
      return nullptr;
    }
  }

  // Expression resolutions
  mlir::Value getArithConstantValue(const duckdb::Value &value,
                                    mlir::Location loc) {
    auto type = convertType(value.type().id());
    mlir::TypedAttr attr;
    if (mlir::isa<mlir::FloatType>(type)) {
      attr = builder.getFloatAttr(type, value.GetValue<double>());
    } else {
      attr = builder.getIntegerAttr(type, value.GetValue<int64_t>());
    }

    return mlir::arith::ConstantOp::create(builder, loc, type, attr);
  }

  mlir::Value resolveCastingTypes(const mlir::Value &castIn,
                                  const mlir::Type castTo, mlir::Location loc) {
    auto originalType = castIn.getType();
    mlir::Value value;
    if (originalType.isInteger()) {
      if (castTo.isFloat()) {
        value = mlir::arith::UIToFPOp::create(builder, loc, castTo, castIn);
      } else {
        auto ogBit = originalType.getIntOrFloatBitWidth();
        auto toBit = castTo.getIntOrFloatBitWidth();
        if (ogBit > toBit) {
          value = mlir::arith::TruncIOp::create(builder, loc, castTo, castIn);
        } else if (ogBit == toBit) {
          return castIn;
        } else {
          value = mlir::arith::ExtUIOp::create(builder, loc, castTo, castIn);
        }
      }
    } else if (originalType.isFloat()) {
      if (castTo.isInteger()) {
        value = mlir::arith::FPToUIOp::create(builder, loc, castTo, castIn);
      } else {
        auto ogBit = originalType.getIntOrFloatBitWidth();
        auto toBit = castTo.getIntOrFloatBitWidth();
        if (ogBit > toBit) {
          value = mlir::arith::TruncFOp::create(builder, loc, castTo, castIn);
        } else if (ogBit == toBit) {
          return castIn;
        } else {
          value = mlir::arith::ExtFOp::create(builder, loc, castTo, castIn, {});
        }
      }
    }

    return value;
  }

  mlir::FailureOr<mlir::Value> walkExpression(const duckdb::Expression &expr,
                                              mlir::Location loc) {
    using Expr = duckdb::ExpressionClass;
    switch (expr.GetExpressionClass()) {
    // Not supported for now: waiting for DB dialect changes
    // case Expr::BOUND_AGGREGATE: {
    //   auto &aggr = expr.Cast<duckdb::BoundAggregateExpression>();
    // } break;
    case Expr::BOUND_CAST: {
      auto &cast = expr.Cast<duckdb::BoundCastExpression>();
      auto castIn = walkExpression(*cast.child, loc);
      if (failed(castIn)) {
        return mlir::failure();
      }
      auto castTo = convertType(cast.return_type);
      // Check which conversion is possible
      return resolveCastingTypes(*castIn, castTo, loc);
    } break;
    case Expr::BOUND_REF: {
      auto &ref = expr.Cast<duckdb::BoundReferenceExpression>();
      return columnRefMap.at(ref.index);
    } break;
    case Expr::BOUND_COMPARISON: {
      auto &cmp = expr.Cast<duckdb::BoundComparisonExpression>();
      auto lhs = walkExpression(*cmp.left, loc);
      auto rhs = walkExpression(*cmp.right, loc);
      if (failed(lhs) || failed(rhs)) {
        return mlir::failure();
      }

      using ExpType = duckdb::ExpressionType;

      mlir::arith::CmpIPredicate predi;
      mlir::arith::CmpFPredicate predf;

      // Comparision Ops
      switch (expr.GetExpressionType()) {
      case ExpType::COMPARE_EQUAL: {
        predi = mlir::arith::CmpIPredicate::eq;
        predf = mlir::arith::CmpFPredicate::OEQ;
      } break;
      case ExpType::COMPARE_NOTEQUAL: {
        predi = mlir::arith::CmpIPredicate::ne;
        predf = mlir::arith::CmpFPredicate::ONE;
      } break;
      case ExpType::COMPARE_LESSTHAN: {
        predi = mlir::arith::CmpIPredicate::ult;
        predf = mlir::arith::CmpFPredicate::OLT;
      } break;
      case ExpType::COMPARE_GREATERTHAN: {
        predi = mlir::arith::CmpIPredicate::ugt;
        predf = mlir::arith::CmpFPredicate::OGT;
      } break;
      case ExpType::COMPARE_LESSTHANOREQUALTO: {
        predi = mlir::arith::CmpIPredicate::ule;
        predf = mlir::arith::CmpFPredicate::OLE;
      } break;
      case ExpType::COMPARE_GREATERTHANOREQUALTO: {
        predi = mlir::arith::CmpIPredicate::uge;
        predf = mlir::arith::CmpFPredicate::OGE;
      } break;
      default:
        return mlir::failure();
      };

      if (lhs->getType().isFloat() || rhs->getType().isFloat()) {
        auto cmpOp = mlir::arith::CmpFOp::create(
            builder, loc, builder.getI1Type(), predf, *lhs, *rhs);
        return cmpOp.getResult();
      } else {
        auto cmpOp = mlir::arith::CmpIOp::create(
            builder, loc, builder.getI1Type(), predi, *lhs, *rhs);
        return cmpOp.getResult();
      }
    } break;
    case Expr::BOUND_CONJUNCTION: {
      auto &conj = expr.Cast<duckdb::BoundConjunctionExpression>();
      auto lhs = walkExpression(*conj.children[0], loc);
      auto rhs = walkExpression(*conj.children[1], loc);
      if (failed(lhs) || failed(rhs)) {
        return mlir::failure();
      }

      if (expr.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_OR) {
        auto value = mlir::arith::OrIOp::create(
            builder, loc, builder.getI1Type(), *lhs, *rhs);
        return value.getResult();
      } else {
        auto value = mlir::arith::AndIOp::create(
            builder, loc, builder.getI1Type(), *lhs, *rhs);
        return value.getResult();
      }
    } break;
    case Expr::BOUND_CONSTANT: {
      auto &constant = expr.Cast<duckdb::BoundConstantExpression>();
      return getArithConstantValue(constant.value, loc);
    } break;
    // case Expr::BOUND_OPERATOR: {
    //   auto &op = expr.Cast<duckdb::BoundOperatorExpression>();
    // } break;
    default:
      return mlir::failure();
    };
  }

  // Get mlir::db::TableType from TableRef
  TableType getTableType(TableRef &ref) {
    return TableType::get(builder.getContext(), ref.names, ref.types);
  }

  // Get ArrayAttr from String Attribute names
  mlir::ArrayAttr getNamesAttr(const TableRef &ref) {
    llvm::SmallVector<mlir::Attribute> attrs(ref.names.begin(),
                                             ref.names.end());
    return builder.getArrayAttr(attrs);
  }

  TableRef emitProject(duckdb::LogicalProjection &op, TableRef &ref,
                       mlir::Location loc) {
    TableRef output;
    for (auto &expr : op.expressions) {
      auto idx = expr->Cast<duckdb::BoundReferenceExpression>().index;
      output.names.push_back(ref.names[idx]);
      output.types.push_back(ref.types[idx]);
    }
    auto outputType = getTableType(output);

    output.value = ProjectionOp::create(builder, loc, outputType, ref.value,
                                        getNamesAttr(output));
    return output;
  }

  void exploreBoundReferences(const duckdb::Expression &expr,
                              std::set<duckdb::idx_t> &used) {
    if (expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
      used.insert(expr.Cast<duckdb::BoundReferenceExpression>().index);
    }
    duckdb::ExpressionIterator::EnumerateChildren(
        expr, [&](const duckdb::Expression &child) {
          exploreBoundReferences(child, used);
        });
  }

  mlir::FailureOr<TableRef> emitFilter(duckdb::LogicalFilter &op, TableRef &ref,
                                       mlir::Location loc) {
    if (op.HasProjectionMap()) {
      return mlir::failure();
    }

    std::set<duckdb::idx_t> used;
    // Collect all columns getting used.
    for (auto &expr : op.expressions) {
      exploreBoundReferences(*expr, used);
    }

    llvm::SmallVector<mlir::Attribute> usedNames;
    llvm::SmallVector<mlir::Type> argTypes;
    for (auto i : used) {
      usedNames.push_back(ref.names[i]);
      argTypes.push_back(ref.types[i]);
    }

    auto filter = FilterOp::create(builder, loc, getTableType(ref), ref.value,
                                   {}, builder.getArrayAttr(usedNames));
    // Adding operations to filter region from expressions
    mlir::OpBuilder::InsertionGuard guard(builder);
    llvm::SmallVector<mlir::Location> locs(argTypes.size(), loc);
    auto *block = builder.createBlock(&filter.getRegion(), {}, argTypes, locs);
    int n = 0;
    for (auto i : used) {
      columnRefMap[i] = block->getArgument(n++);
    }

    // NOTE: I discovered weird thing in duckdb Plan.
    // When you have simple conjunction AND query, you might expect the tree to
    // have one expression node `AND` and that AND have children. But in case
    // you have only AND conjunction(s), the planner does not create AND Expr
    // at all, instead there are expressions inside LogicalFilter itself; where
    // you get expressions of AND conjunction in a linear order.
    //
    // Ex: Op: PROJECTION
    // ├── Expr:COLUMN #salary
    // └── Op: FILTER
    //     ├── Expr:LESSTHAN
    //     │   ├── Expr:COLUMN #rating
    //     │   └── Expr:CAST
    //     │       └── Expr:CONST 100
    //     ├── Expr:GREATERTHAN
    //     │   ├── Expr:COLUMN #age
    //     │   └── Expr:CAST
    //     │       └── Expr:CONST 10
    //     ├── Expr:GREATERTHAN
    //     │   ├── Expr:COLUMN #salary
    //     │   └── Expr:CAST
    //     │       └── Expr:CONST 10
    //     └── Op: SCAN #parquet_scan

    //
    // Due to which I am performing this loop over expression and creating
    // arith.andi op if we have more than one expression.
    mlir::Value output;
    for (auto &expr : op.expressions) {
      auto predicate = walkExpression(*expr, loc);
      if (failed(predicate)) {
        return mlir::failure();
      }

      if (!output) {
        output = *predicate;
      } else {
        output = mlir::arith::AndIOp::create(builder, loc, builder.getI1Type(),
                                             *predicate, output);
      }
    }

    YieldOp::create(builder, loc, output);

    ref.value = filter.getResult();
    return ref;
  }

  mlir::FailureOr<TableRef> emitScan(duckdb::LogicalGet &op,
                                     mlir::Location loc) {
    TableRef ref;
    auto table = op.GetTable();
    auto tableName = table ? std::string(table->name) : op.function.name;
    auto &ids = op.GetColumnIds();

    for (size_t n = 0; n < ids.size(); n++) {
      auto i = ids[n].GetPrimaryIndex();
      if (i >= op.names.size()) {
        return mlir::failure();
      }

      auto type = convertType(op.returned_types[i]);
      if (!type) {
        return mlir::failure();
      }

      fetchColumns.push_back(op.names[i]);
      ref.names.push_back(
          builder.getStringAttr(tableName + "." + std::string(op.names[i])));
      ref.types.push_back(type);
    }

    auto outputType = getTableType(ref);
    auto symbol = mlir::FlatSymbolRefAttr::get(builder.getContext(), tableName);
    ref.value = ScanOp::create(builder, loc, outputType, symbol,
                               getNamesAttr(ref), nullptr);
    return ref;
  }

  mlir::FailureOr<TableRef> walkDuckDBPlan(duckdb::LogicalOperator &op,
                                           mlir::Location loc) {
    // Walk children first: requires us to read the tree in reverse order.
    llvm::SmallVector<TableRef> refs;
    for (auto &child : op.children) {
      auto ref = walkDuckDBPlan(*child, loc);
      if (failed(ref)) {
        return mlir::failure();
      }
      refs.push_back(*ref);
    }

    using OP = duckdb::LogicalOperatorType;
    switch (op.type) {
    case OP::LOGICAL_PROJECTION: {
      auto &proj = op.Cast<duckdb::LogicalProjection>();
      return emitProject(proj, refs[0], loc);
    } break;
    case OP::LOGICAL_FILTER: {
      auto &filter = op.Cast<duckdb::LogicalFilter>();
      return emitFilter(filter, refs[0], loc);
    } break;
    case OP::LOGICAL_GET: {
      auto &get = op.Cast<duckdb::LogicalGet>();
      return emitScan(get, loc);
    } break;
    default: {
      return mlir::failure();
    } break;
    };
  }

public:
  PlanToDBIRGenerator(mlir::MLIRContext &context, duckdb::LogicalOperator &op)
      : builder(&context), plan(op) {
    context.loadDialect<mlir::db::DBDialect, mlir::arith::ArithDialect,
                        mlir::func::FuncDialect>();
  }

  mlir::ModuleOp emitIR() {
    module = mlir::ModuleOp::create(builder.getUnknownLoc());
    builder.setInsertionPointToEnd(module.getBody());

    auto fn = mlir::func::FuncOp::create(builder, module.getLoc(), "execute_query",
                                         builder.getFunctionType({}, {}));
    builder.setInsertionPointToStart(fn.addEntryBlock());
    auto out = walkDuckDBPlan(plan, fn.getLoc());
    if (failed(out)) {
      module.erase();
      return nullptr;
    }

    mlir::func::ReturnOp::create(builder, fn.getLoc(),
                                 mlir::ValueRange{out->value});
    fn.setType(builder.getFunctionType({}, {out->value.getType()}));

    if (failed(mlir::verify(module))) {
      module.erase();
      return nullptr;
    }
    return module;
  }

private:
  mlir::ModuleOp module;
  mlir::OpBuilder builder;
  duckdb::LogicalOperator &plan;
  std::map<duckdb::idx_t, mlir::Value> columnRefMap;
};

mlir::OwningOpRef<mlir::ModuleOp>
convertDuckDBPlanToDBIR(mlir::MLIRContext &context,
                        duckdb::LogicalOperator &op) {
  PlanToDBIRGenerator IRGeneartor(context, op);
  return IRGeneartor.emitIR();
}

std::vector<std::string> collectColumns() { return fetchColumns; }

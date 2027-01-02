#include "Conversion/DBToKero/DBToKero.h"
#include "Dialect/DB/IR/DBDialect.h"
#include "Dialect/Kero/IR/KeroDialect.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinDialect.h>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/DialectConversion.h>

#include <optional>

namespace mlir {

#define GEN_PASS_DEF_DBTOKERO
#include "Conversion/DBToKero/DBToKero.h.inc"

SmallVector<Value> selectColumnTensors(ArrayAttr opColumns,
                                       db::TableType tableType,
                                       ValueRange tableTensors) {
  llvm::DenseSet<StringAttr> selectedColumnSet;
  for (auto column : opColumns) {
    selectedColumnSet.insert(cast<StringAttr>(column));
  }

  auto tableColumns = tableType.getNames();
  SmallVector<Value> selectedTensors;
  selectedTensors.reserve(opColumns.size());
  for (auto [idx, val] : llvm::enumerate(tableTensors)) {
    if (selectedColumnSet.contains(tableColumns[idx])) {
      selectedTensors.push_back(val);
    }
  }

  return selectedTensors;
}

struct ScanOpConversion : OpConversionPattern<db::ScanOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(db::ScanOp op, db::ScanOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    auto fn = op->getParentOfType<FunctionOpInterface>();
    if (!fn || fn.getNumArguments() == 0) {
      return rewriter.notifyMatchFailure(
          op, "missing enclosing function context arg");
    }

    auto keroContext = fn.getArgument(0);

    SmallVector<Type> results;
    auto table = op.getType();
    auto columnTypes = table.getTypes();
    if (failed(getTypeConverter()->convertType(table, results))) {
      return failure();
    }

    SmallVector<Value> loads;
    for (auto [colIdx, resultType] : llvm::enumerate(results)) {
      loads.push_back(kero::LoadOp::create(rewriter, op.getLoc(), resultType,
                                           keroContext, colIdx));
    }

    rewriter.replaceOpWithMultiple(op, {loads});
    return success();
  }
};

struct FilterOpConversion : public OpConversionPattern<db::FilterOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(db::FilterOp op, OneToNOpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    // Result of map op here will be tensor<?xi1> which will be used as mask.
    auto tableTensors = adaptor.getTable();
    auto tableType = op.getTable().getType();
    auto filterCol = op.getColumns();
    auto mapInput = selectColumnTensors(filterCol, tableType, tableTensors);
    auto mapResult =
        RankedTensorType::get({ShapedType::kDynamic}, rewriter.getI1Type());
    auto mapOp =
        kero::MapOp::create(rewriter, op.getLoc(), {mapResult}, mapInput);

    // Copy filter region to mask region
    auto &source = op->getRegion(0);
    auto &dest = mapOp->getRegion(0);
    rewriter.inlineRegionBefore(source, dest, dest.end());

    // Index from mask
    auto indexTensor =
        RankedTensorType::get({ShapedType::kDynamic}, rewriter.getIndexType());
    auto maskOp = kero::FromMaskOp::create(rewriter, op.getLoc(), indexTensor,
                                           mapOp.getResult(0));

    // Apply indices to input tensors from whole table
    SmallVector<Type> applyOpResult;
    for (auto tableTensor : tableTensors) {
      applyOpResult.push_back(tableTensor.getType());
    }

    auto applyOp = kero::ApplyOp::create(rewriter, op.getLoc(), applyOpResult,
                                         maskOp.getResult(), tableTensors);

    rewriter.replaceOpWithMultiple(op, {applyOp.getResults()});
    return success();
  }
};

struct YieldOpConversion : public OpConversionPattern<db::YieldOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(db::YieldOp op, db::YieldOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {

    rewriter.replaceOpWithNewOp<kero::YieldOp>(op, adaptor.getOperands());
    return success();
  }
};

struct ProjectionOpConversion : public OpConversionPattern<db::ProjectionOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(db::ProjectionOp op, OneToNOpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    auto selectCols = op.getColumns();
    auto tableType = op.getTable().getType();
    auto tableTensors = adaptor.getTable();
    auto projected = selectColumnTensors(selectCols, tableType, tableTensors);

    rewriter.replaceOpWithMultiple(op, {projected});
    return success();
  }
};

struct ReturnOpConversion : public OpConversionPattern<func::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(func::ReturnOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto fn = op->getParentOfType<func::FuncOp>();
    if (fn && fn.getNumArguments() >= 2) {
      auto outCtx = fn.getArgument(1);
      if (mlir::isa<kero::ContextType>(outCtx.getType())) {
        llvm::SmallVector<Value> operands;
        for (auto &vals : adaptor.getOperands()) {
          operands.append(vals.begin(), vals.end());
        }

        for (auto [idx, val] : llvm::enumerate(operands)) {
          if (mlir::isa<RankedTensorType>(val.getType())) {
            kero::StoreOp::create(rewriter, op.getLoc(), outCtx, idx, val);
          }
        }

        rewriter.replaceOpWithNewOp<func::ReturnOp>(op);
        fn.setType(rewriter.getFunctionType(fn.getArgumentTypes(), {}));
        return success();
      }
    }

    llvm::SmallVector<Value> flattened;
    for (auto &vals : adaptor.getOperands())
      flattened.append(vals.begin(), vals.end());
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, flattened);
    return success();
  }
};

void populateDBConversionPatterns(ConversionTarget &target,
                                  TypeConverter &typeConverter,
                                  RewritePatternSet &patternSet) {
  // Dialect legality
  target.addLegalDialect<mlir::BuiltinDialect, func::FuncDialect,
                         tensor::TensorDialect, arith::ArithDialect,
                         kero::KeroDialect>();

  target.addIllegalDialect<db::DBDialect>();
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
    return typeConverter.isSignatureLegal(op.getFunctionType());
  });
  target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
    return typeConverter.isLegal(op.getOperandTypes());
  });
  target.addDynamicallyLegalOp<func::CallOp>(
      [&](func::CallOp op) { return typeConverter.isLegal(op); });

  // Set type converter
  typeConverter.addConversion([](Type type) { return type; });
  typeConverter.addConversion(
      [](db::TableType type,
         SmallVectorImpl<Type> &result) -> std::optional<LogicalResult> {
        for (auto &columnType : type.getTypes()) {
          result.push_back(
              RankedTensorType::get({ShapedType::kDynamic}, columnType));
        }
        return success();
      });

  // Set pattern set
  auto ctx = &target.getContext();
  patternSet.add<ScanOpConversion, FilterOpConversion, YieldOpConversion,
                 ProjectionOpConversion, ReturnOpConversion>(typeConverter,
                                                             ctx);
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patternSet,
                                                                 typeConverter);
  populateCallOpTypeConversionPattern(patternSet, typeConverter);
}

static LogicalResult addContextArgs(ModuleOp module) {
  auto ctxTy = kero::ContextType::get(module.getContext());
  for (auto func : module.getOps<func::FuncOp>()) {
    if (func.isExternal()) {
      continue;
    }

    bool hasScan = false;
    func.walk([&](db::ScanOp) {
      hasScan = true;
      return WalkResult::interrupt();
    });

    if (!hasScan)
      continue;

    if (func.getNumArguments() == 0 || func.getArgument(0).getType() != ctxTy) {
      if (failed(func.insertArgument(0, ctxTy, nullptr, func.getLoc())))
        return failure();
    }
    if (func.getNumArguments() < 2 || func.getArgument(1).getType() != ctxTy) {
      if (failed(func.insertArgument(1, ctxTy, nullptr, func.getLoc())))
        return failure();
    }
  }
  return success();
}

struct DBToKero : impl::DBToKeroBase<DBToKero> {
  using DBToKeroBase::DBToKeroBase;

  void runOnOperation() override {
    auto module = dyn_cast<ModuleOp>(getOperation());
    auto ctx = &getContext();
    // Add KeroContext before type converter
    if (failed(addContextArgs(module))) {
      return signalPassFailure();
    }

    ConversionTarget target(*ctx);
    TypeConverter typeConverter;
    RewritePatternSet patterns(ctx);
    populateDBConversionPatterns(target, typeConverter, patterns);
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace mlir

#include "Conversion/DBToKero/DBToKero.h"
#include "Dialect/DB/IR/DBDialect.h"
#include "Dialect/Kero/IR/KeroDialect.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinDialect.h>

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

struct ScanOpConversion : OpConversionPattern<db::ScanOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(db::ScanOp op, db::ScanOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    auto table = op.getType();
    auto fn = op->getParentOfType<FunctionOpInterface>();
    auto keroContext = fn.getArgument(0);

    SmallVector<Type> results;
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
  patternSet.add<ScanOpConversion>(typeConverter, ctx);
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patternSet,
                                                                 typeConverter);
  populateReturnOpTypeConversionPattern(patternSet, typeConverter);
  populateCallOpTypeConversionPattern(patternSet, typeConverter);
}

static LogicalResult addContextArgs(ModuleOp module) {
  auto ctxTy = kero::ContextType::get(module.getContext());
  for (auto func : module.getOps<func::FuncOp>()) {
    if (func.isExternal())
      continue;
    bool hasScan = false;
    func.walk([&](db::ScanOp) {
      hasScan = true;
      return WalkResult::interrupt();
    });
    if (!hasScan)
      continue;
    if (func.getNumArguments() > 0 && func.getArgument(0).getType() == ctxTy)
      continue;
    if (failed(
            func.insertArgument(0, ctxTy, /*argAttrs=*/nullptr, func.getLoc())))
      return failure();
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

#include "Conversion/DBToKero/DBToKero.h"
#include "Dialect/DB/IR/DBDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <variant>

namespace mlir {
namespace db {

#define GEN_PASS_DEF_DBTOKERO
#include "Conversion/DBToKero/DBToKero.h.inc"

struct DBToKero : impl::DBToKeroBase<DBToKero> {
  using DBToKeroBase::DBToKeroBase;

  void runOnOperation() override {
    auto module = getOperation();
    auto ctx = &getContext();
    ConversionTarget target(*ctx);

    target.addLegalDialect<mlir::BuiltinDialect, func::FuncDialect,
                           tensor::TensorDialect, arith::ArithDialect>();

    RewritePatternSet patterns(ctx);
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace db
} // namespace mlir

#include "Conversion/KeroToLinalg/KeroToLinalg.h"
#include "Dialect/Kero/IR/KeroDialect.h"

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Bufferization/IR/Bufferization.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Func/Transforms/FuncConversions.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>
#include <mlir/Dialect/Linalg/IR/Linalg.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinDialect.h>
#include <mlir/Transforms/DialectConversion.h>

#include <llvm/ADT/SmallVector.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>

#include <optional>

namespace mlir {

#define GEN_PASS_DEF_KEROTOLINALG
#include "Conversion/KeroToLinalg/KeroToLinalg.h.inc"

struct LoadOpConversion : public OpConversionPattern<kero::LoadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(kero::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType || resultType.getRank() != 1)
      return rewriter.notifyMatchFailure(op, "expected a 1-D ranked tensor");

    // Only whole-byte int/float types can be viewed over raw bytes.
    Type elemType = resultType.getElementType();
    if (!elemType.isIntOrFloat() || elemType.getIntOrFloatBitWidth() % 8 != 0)
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    int64_t elemBytes = elemType.getIntOrFloatBitWidth() / 8;

    Value llvmPtr = adaptor.getContext();
    Value indexVal =
        arith::ConstantIntOp::create(rewriter, loc, rewriter.getI64Type(),
                                     static_cast<int64_t>(op.getIndex()));

    auto bytesType =
        MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type());

    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto decl = moduleOp.lookupSymbol<func::FuncOp>("kero_load");
    if (!decl) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());
      auto funcType = rewriter.getFunctionType(
          {llvmPtr.getType(), indexVal.getType()}, {bytesType});
      decl = func::FuncOp::create(rewriter, loc, "kero_load", funcType);
      decl.setPrivate();
    }

    Value bytes =
        func::CallOp::create(rewriter, loc, decl, ValueRange{llvmPtr, indexVal})
            .getResult(0);

    // number of elements = number of bytes / element size
    Value byteLen = memref::DimOp::create(rewriter, loc, bytes, 0);
    Value width = arith::ConstantIndexOp::create(rewriter, loc, elemBytes);
    Value numElems = arith::DivUIOp::create(rewriter, loc, byteLen, width);

    auto typedType = MemRefType::get({ShapedType::kDynamic}, elemType);
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value typed = memref::ViewOp::create(rewriter, loc, typedType, bytes, zero,
                                         ValueRange{numElems});

    auto dynType = RankedTensorType::get({ShapedType::kDynamic}, elemType);
    Value result = bufferization::ToTensorOp::create(
        rewriter, loc, dynType, typed, /*restrict=*/true, /*writable=*/false);

    // Restore a static shape if the original type had one.
    if (resultType != dynType)
      result = tensor::CastOp::create(rewriter, loc, resultType, result);

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct YieldOpConversion : public OpConversionPattern<kero::YieldOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(kero::YieldOp op, OneToNOpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    rewriter.replaceOpWithNewOp<linalg::YieldOp>(op,
                                                 adaptor.getOperands().back());
    return success();
  }
};

struct MapOpConversion : public OpConversionPattern<kero::MapOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(kero::MapOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {

    auto inputTensors = adaptor.getInputs();
    auto outputTensors = op.getOutputs();
    SmallVector<Type> resultTypes(op->getResultTypes());
    SmallVector<OpFoldResult> sizes =
        tensor::getMixedSizes(rewriter, op.getLoc(), inputTensors.front());

    SmallVector<Value> inits;
    for (Type type : resultTypes) {
      Type elemType = cast<RankedTensorType>(type).getElementType();
      inits.push_back(
          tensor::EmptyOp::create(rewriter, op.getLoc(), sizes, elemType));
    }

    SmallVector<AffineMap> indexingMaps(inputTensors.size() + inits.size(),
                                        rewriter.getMultiDimIdentityMap(1));
    SmallVector<utils::IteratorType> iteratorTypes(
        1, utils::IteratorType::parallel);

    auto generic = linalg::GenericOp::create(
        rewriter, op.getLoc(), resultTypes, inputTensors, inits, indexingMaps,
        iteratorTypes, [&](OpBuilder &b, Location loc, ValueRange args) {
          Block &oldBlock = op->getRegion(0).front();

          IRMapping mapping;
          mapping.map(oldBlock.getArguments(),
                      args.take_front(inputTensors.size()));

          for (Operation &inner : oldBlock.without_terminator())
            b.clone(inner, mapping);

          // TODO: Fix later when formalizing lowering pipeline
          // For now casting it here because it's not working through
          // YieldOpConversion
          auto yield = cast<kero::YieldOp>(oldBlock.getTerminator());
          SmallVector<Value> results;
          for (Value v : yield->getOperands())
            results.push_back(mapping.lookupOrDefault(v));
          linalg::YieldOp::create(b, loc, results);
        });

    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct FromMaskOpConversion : public OpConversionPattern<kero::FromMaskOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(kero::FromMaskOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value mask = adaptor.getInput();
    auto resultType = cast<RankedTensorType>(op.getOutput().getType());
    Type idxType = rewriter.getIndexType();

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value c2 = arith::ConstantIndexOp::create(rewriter, loc, 2);
    Value n = tensor::DimOp::create(rewriter, loc, mask, 0);

    SmallVector<AffineMap> maps(2, rewriter.getMultiDimIdentityMap(1));
    SmallVector<utils::IteratorType> iters(1, utils::IteratorType::parallel);
    Value empty = tensor::EmptyOp::create(rewriter, loc,
                                          ArrayRef<OpFoldResult>{n}, idxType);

    // i1 -> 0/1 (unsigned cast, so true is 1 and not -1)
    Value flags =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{empty.getType()}, ValueRange{mask},
            ValueRange{empty}, maps, iters,
            [&](OpBuilder &b, Location l, ValueRange args) {
              Value f = arith::IndexCastUIOp::create(b, l, idxType, args[0]);
              linalg::YieldOp::create(b, l, f);
            })
            .getResult(0);

    // Inclusive prefix sum: offset = 1, 2, 4, ...
    auto loop = scf::WhileOp::create(
        rewriter, loc, TypeRange{flags.getType(), idxType},
        ValueRange{flags, c1},
        [&](OpBuilder &b, Location l, ValueRange args) {
          Value more = arith::CmpIOp::create(b, l, arith::CmpIPredicate::slt,
                                             args[1], n);
          scf::ConditionOp::create(b, l, more, args);
        },
        [&](OpBuilder &b, Location l, ValueRange args) {
          Value prevScan = args[0];
          Value offset = args[1];
          Value out =
              tensor::EmptyOp::create(b, l, ArrayRef<OpFoldResult>{n}, idxType);
          auto step = linalg::GenericOp::create(
              b, l, TypeRange{out.getType()}, ValueRange{prevScan},
              ValueRange{out}, maps, iters,
              [&](OpBuilder &nb, Location nl, ValueRange inner) {
                Value i = linalg::IndexOp::create(nb, nl, 0);
                Value has = arith::CmpIOp::create(
                    nb, nl, arith::CmpIPredicate::sge, i, offset);
                Value diff = arith::SubIOp::create(nb, nl, i, offset);
                // Clamp so the extract is always in bounds
                Value j = arith::SelectOp::create(nb, nl, has, diff, i);
                Value left =
                    tensor::ExtractOp::create(nb, nl, prevScan, ValueRange{j});
                Value add = arith::SelectOp::create(nb, nl, has, left, c0);
                Value sum = arith::AddIOp::create(nb, nl, inner[0], add);
                linalg::YieldOp::create(nb, nl, sum);
              });
          Value nextOffset = arith::MulIOp::create(b, l, offset, c2);
          scf::YieldOp::create(b, l, ValueRange{step.getResult(0), nextOffset});
        });
    Value scan = loop.getResult(0);

    // count = n == 0 ? 0 : scan[n - 1]
    Value isEmpty =
        arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq, n, c0);
    auto countIf = scf::IfOp::create(
        rewriter, loc, isEmpty,
        [&](OpBuilder &b, Location l) {
          scf::YieldOp::create(b, l, ValueRange{c0});
        },
        [&](OpBuilder &b, Location l) {
          Value last = arith::SubIOp::create(b, l, n, c1);
          Value total = tensor::ExtractOp::create(b, l, scan, ValueRange{last});
          scf::YieldOp::create(b, l, ValueRange{total});
        });
    Value count = countIf.getResult(0);

    // Scatter: each i writes 0 or 1 elements at its own position
    Value output = tensor::EmptyOp::create(
        rewriter, loc, ArrayRef<OpFoldResult>{count}, idxType);
    auto forall = scf::ForallOp::create(
        rewriter, loc, ArrayRef<OpFoldResult>{n}, ValueRange{output},
        std::nullopt, [&](OpBuilder &b, Location l, ValueRange args) {
          Value i = args[0];
          Value out = args[1];
          Value flag = tensor::ExtractOp::create(b, l, flags, ValueRange{i});
          Value incl = tensor::ExtractOp::create(b, l, scan, ValueRange{i});
          Value pos = arith::SubIOp::create(b, l, incl, flag);

          Value one = tensor::FromElementsOp::create(b, l, ValueRange{i});
          OpFoldResult zero = b.getIndexAttr(0);
          OpFoldResult stride = b.getIndexAttr(1);
          Value src = tensor::ExtractSliceOp::create(
              b, l, one, ArrayRef<OpFoldResult>{zero},
              ArrayRef<OpFoldResult>{flag}, ArrayRef<OpFoldResult>{stride});

          auto par = scf::InParallelOp::create(b, l);
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToStart(&par.getRegion().front());
          tensor::ParallelInsertSliceOp::create(
              b, l, src, out, ArrayRef<OpFoldResult>{pos},
              ArrayRef<OpFoldResult>{flag}, ArrayRef<OpFoldResult>{stride});
        });

    Value result = forall.getResult(0);
    if (result.getType() != resultType)
      result = tensor::CastOp::create(rewriter, loc, resultType, result);

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct ApplyOpConversion : public OpConversionPattern<kero::ApplyOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(kero::ApplyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value indices = adaptor.getIndices();
    ValueRange inputs = adaptor.getInputs();
    SmallVector<Type> resultTypes(op->getResultTypes());

    if (inputs.empty() || inputs.size() != resultTypes.size())
      return rewriter.notifyMatchFailure(op, "input/output count mismatch");

    // Every output has as many elements as `indices`
    SmallVector<OpFoldResult> sizes =
        tensor::getMixedSizes(rewriter, loc, indices);

    SmallVector<Value> inits;
    for (Type type : resultTypes) {
      Type elemType = cast<RankedTensorType>(type).getElementType();
      inits.push_back(tensor::EmptyOp::create(rewriter, loc, sizes, elemType));
    }

    // One map for `indices`, one per output
    SmallVector<AffineMap> maps(1 + inits.size(),
                                rewriter.getMultiDimIdentityMap(1));
    SmallVector<utils::IteratorType> iters(1, utils::IteratorType::parallel);

    auto generic = linalg::GenericOp::create(
        rewriter, loc, resultTypes, ValueRange{indices}, inits, maps, iters,
        [&](OpBuilder &b, Location l, ValueRange args) {
          Value idx = args[0];
          SmallVector<Value> results;
          for (Value input : inputs)
            results.push_back(
                tensor::ExtractOp::create(b, l, input, ValueRange{idx}));
          linalg::YieldOp::create(b, l, results);
        });

    rewriter.replaceOp(op, generic.getResults());
    return success();
  }
};

struct StoreOpConversion : public OpConversionPattern<kero::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(kero::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    if (!inputType || inputType.getRank() != 1)
      return rewriter.notifyMatchFailure(op, "expected a 1-D ranked tensor");

    Type elemType = inputType.getElementType();
    if (!elemType.isIntOrFloat() || elemType.getIntOrFloatBitWidth() % 8 != 0)
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    int64_t elemBytes = elemType.getIntOrFloatBitWidth() / 8;

    Value llvmPtr = adaptor.getContext();
    Value indexVal =
        arith::ConstantIntOp::create(rewriter, loc, rewriter.getI64Type(),
                                     static_cast<int64_t>(op.getIndex()));
    auto bytesType =
        MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type());

    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto decl = moduleOp.lookupSymbol<func::FuncOp>("kero_load");
    if (!decl) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(moduleOp.getBody());
      auto funcType = rewriter.getFunctionType(
          {llvmPtr.getType(), indexVal.getType()}, {bytesType});
      decl = func::FuncOp::create(rewriter, loc, "kero_load", funcType);
      decl.setPrivate();
    }

    Value bytes =
        func::CallOp::create(rewriter, loc, decl, ValueRange{llvmPtr, indexVal})
            .getResult(0);

    Value byteLen = memref::DimOp::create(rewriter, loc, bytes, 0);
    Value width = arith::ConstantIndexOp::create(rewriter, loc, elemBytes);
    Value numElems = arith::DivUIOp::create(rewriter, loc, byteLen, width);

    auto typedType = MemRefType::get({ShapedType::kDynamic}, elemType);
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value outBuf = memref::ViewOp::create(rewriter, loc, typedType, bytes, zero,
                                          ValueRange{numElems});

    Value inTensor = adaptor.getInput();
    Value inBuf =
        bufferization::ToBufferOp::create(rewriter, loc, typedType, inTensor);
    Value n = tensor::DimOp::create(rewriter, loc, inTensor, 0);
    Value outSlice = memref::SubViewOp::create(
        rewriter, loc, outBuf, ArrayRef<OpFoldResult>{rewriter.getIndexAttr(0)},
        ArrayRef<OpFoldResult>{n},
        ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
    memref::CopyOp::create(rewriter, loc, inBuf, outSlice);
    rewriter.eraseOp(op);
    return success();
  }
};

void populateKeroConversionPatterns(ConversionTarget &target,
                                    TypeConverter &typeConverter,
                                    RewritePatternSet &patternSet) {
  // Dialect legality
  target.addLegalDialect<mlir::BuiltinDialect, func::FuncDialect,
                         tensor::TensorDialect, arith::ArithDialect,
                         linalg::LinalgDialect, LLVM::LLVMDialect,
                         scf::SCFDialect, bufferization::BufferizationDialect,
                         memref::MemRefDialect>();

  target.addIllegalDialect<kero::KeroDialect>();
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
  typeConverter.addConversion([&](kero::ContextType type) {
    return LLVM::LLVMPointerType::get(&target.getContext());
  });

  // Set pattern set
  patternSet.add<LoadOpConversion, YieldOpConversion, MapOpConversion,
                 FromMaskOpConversion, ApplyOpConversion, StoreOpConversion>(
      typeConverter, &target.getContext());
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patternSet,
                                                                 typeConverter);
  populateReturnOpTypeConversionPattern(patternSet, typeConverter);
  populateCallOpTypeConversionPattern(patternSet, typeConverter);
}

struct KeroToLinalg : impl::KeroToLinalgBase<KeroToLinalg> {
  using KeroToLinalgBase::KeroToLinalgBase;

  void runOnOperation() override {
    auto module = dyn_cast<ModuleOp>(getOperation());
    auto ctx = &getContext();

    ConversionTarget target(*ctx);
    TypeConverter typeConverter;
    RewritePatternSet patterns(ctx);
    populateKeroConversionPatterns(target, typeConverter, patterns);
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace mlir

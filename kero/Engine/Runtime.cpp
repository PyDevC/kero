#include "Runtime.h"

#include <llvm/Support/Error.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/ExecutionEngine/CRunnerUtils.h>

#include <cstdint>

// Loading memref
extern "C" {

StridedMemRefType<int8_t, 1> kero_load_i8(void *ctx, int64_t idx) {
  return static_cast<KeroContext *>(ctx)->load<int8_t>(idx);
}

StridedMemRefType<int16_t, 1> kero_load_i16(void *ctx, int64_t idx) {
  return static_cast<KeroContext *>(ctx)->load<int16_t>(idx);
}

StridedMemRefType<int32_t, 1> kero_load_i32(void *ctx, int64_t idx) {
  return static_cast<KeroContext *>(ctx)->load<int32_t>(idx);
}

StridedMemRefType<int64_t, 1> kero_load_i64(void *ctx, int64_t idx) {
  return static_cast<KeroContext *>(ctx)->load<int64_t>(idx);
}

StridedMemRefType<float, 1> kero_load_f32(void *ctx, int64_t idx) {
  return static_cast<KeroContext *>(ctx)->load<float>(idx);
}

StridedMemRefType<double, 1> kero_load_f64(void *ctx, int64_t idx) {
  return static_cast<KeroContext *>(ctx)->load<double>(idx);
}
}

void QueryEngine::initialize() {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  optimizer = mlir::makeOptimizingTransformer(
      /*optLevel=*/3, /*sizeLevel=*/0, /*targetMachine=*/nullptr);
  static const llvm::StringRef libs[] = {KERO_LIBOMP_PATH};
  options.sharedLibPaths = libs;
  options.transformer = optimizer;
}

bool QueryEngine::load_engine(mlir::ModuleOp module) {
  auto engineOrError = mlir::ExecutionEngine::create(module, options);
  if (!engineOrError) {
    llvm::errs() << "engine creation failed: "
                 << llvm::toString(engineOrError.takeError()) << "\n";
    return false;
  }
  engine = std::move(*engineOrError);
  engine->registerSymbols([](llvm::orc::MangleAndInterner interner) {
    llvm::orc::SymbolMap map;
    map[interner("kero_load_i8")] = {
        llvm::orc::ExecutorAddr::fromPtr(&kero_load_i8),
        llvm::JITSymbolFlags::Exported};
    map[interner("kero_load_i16")] = {
        llvm::orc::ExecutorAddr::fromPtr(&kero_load_i16),
        llvm::JITSymbolFlags::Exported};
    map[interner("kero_load_i32")] = {
        llvm::orc::ExecutorAddr::fromPtr(&kero_load_i32),
        llvm::JITSymbolFlags::Exported};
    map[interner("kero_load_i64")] = {
        llvm::orc::ExecutorAddr::fromPtr(&kero_load_i64),
        llvm::JITSymbolFlags::Exported};
    map[interner("kero_load_f32")] = {
        llvm::orc::ExecutorAddr::fromPtr(&kero_load_f32),
        llvm::JITSymbolFlags::Exported};
    map[interner("kero_load_f64")] = {
        llvm::orc::ExecutorAddr::fromPtr(&kero_load_f64),
        llvm::JITSymbolFlags::Exported};
    map[interner("memrefCopy")] = {
        llvm::orc::ExecutorAddr::fromPtr(&memrefCopy),
        llvm::JITSymbolFlags::Exported};
    return map;
  });
  return true;
}

bool QueryEngine::run_query(const std::string &name, KeroContext &ctx,
                            StridedMemRefType<int32_t, 1> &result) {
  if (!engine) {
    return false;
  }
  auto func = engine->lookup(name);
  if (!func) {
    llvm::errs() << llvm::toString(func.takeError()) << "\n";
    return false;
  }
  auto fn = reinterpret_cast<StridedMemRefType<int32_t, 1> (*)(void *)>(*func);
  result = fn(&ctx);
  return true;
}

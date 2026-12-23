#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <llvm/ExecutionEngine/Orc/Mangling.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/TargetSelect.h>
#include <mlir/ExecutionEngine/CRunnerUtils.h>
#include <mlir/ExecutionEngine/ExecutionEngine.h>
#include <mlir/ExecutionEngine/OptUtils.h>

#include "Compile.h"

template <typename T> const void *typeTag() {
  static char tag;
  return &tag;
}

class KeroContext {
  struct Column {
    void *data;
    int64_t rows;
    const void *type;
  };
  std::vector<Column> columns;

public:
  // Does not copy: data must outlive the query and its results.
  template <typename T> void addColumn(T *data, int64_t rows) {
    columns.push_back({data, rows, typeTag<T>()});
  }

  template <typename T> StridedMemRefType<T, 1> load(int64_t idx) const {
    if (idx < 0 || idx >= static_cast<int64_t>(columns.size()) ||
        columns[idx].type != typeTag<T>())
      llvm::report_fatal_error("bad column index or type");
    T *data = static_cast<T *>(columns[idx].data);
    return {data, data, 0, {columns[idx].rows}, {1}};
  }
};

extern "C" {
StridedMemRefType<int8_t, 1> kero_load_i8(void *ctx, int64_t idx);
StridedMemRefType<int16_t, 1> kero_load_i16(void *ctx, int64_t idx);
StridedMemRefType<int32_t, 1> kero_load_i32(void *ctx, int64_t idx);
StridedMemRefType<int64_t, 1> kero_load_i64(void *ctx, int64_t idx);
StridedMemRefType<float, 1> kero_load_f32(void *ctx, int64_t idx);
StridedMemRefType<double, 1> kero_load_f64(void *ctx, int64_t idx);
}

class QueryEngine {
  mlir::ExecutionEngineOptions options;
  std::function<llvm::Error(llvm::Module *)> optimizer;
  std::unique_ptr<mlir::ExecutionEngine> engine;

public:
  void initialize();
  bool load_engine(mlir::ModuleOp module);
  bool run_query(const std::string &name, KeroContext &ctx,
                 StridedMemRefType<int32_t, 1> &result);
};

#pragma once

#include "duckdb.hpp"

#include <mlir/ExecutionEngine/CRunnerUtils.h>
#include <mlir/ExecutionEngine/ExecutionEngine.h>
#include <mlir/IR/BuiltinOps.h>

#include <cstdint>
#include <vector>

struct Chunks {
  std::unique_ptr<duckdb::DataChunk> owner; // keeps the column memory alive
  std::vector<StridedMemRefType<int8_t, 1>> data;

  StridedMemRefType<int8_t, 1> load(int64_t idx) { return data.at(idx); }

  void append(duckdb::Vector &vec, int64_t rows) {
    auto *ptr = reinterpret_cast<int8_t *>(duckdb::FlatVector::GetData(vec));
    int64_t bytes = rows * duckdb::GetTypeIdSize(vec.GetType().InternalType());
    // {basePtr, data, offset, sizes, strides}
    data.push_back({ptr, ptr, 0, {bytes}, {1}});
  }
};

extern "C" {
StridedMemRefType<int8_t, 1> kero_load(Chunks *chunks, int64_t idx);
}

class JITEngine {
public:
  JITEngine() {}

  void init();
  bool load_engine(mlir::ModuleOp module);
  bool run(Chunks &input, Chunks &output);

private:
  mlir::ExecutionEngineOptions options;
  std::function<llvm::Error(llvm::Module *)> optimizer;
  std::unique_ptr<mlir::ExecutionEngine> engine;
};

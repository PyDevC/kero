#pragma once

#include "duckdb.hpp"

#include <mlir/ExecutionEngine/CRunnerUtils.h>
#include <mlir/ExecutionEngine/ExecutionEngine.h>

#include <cstdint>
#include <memory>
#include <vector>

struct Chunks {
  std::unique_ptr<duckdb::DataChunk> owner; // keeps the column memory alive
  std::vector<StridedMemRefType<int8_t, 1>> data;
  struct FreeDeleter {
    void operator()(void *p) const { std::free(p); }
  };
  std::vector<std::unique_ptr<void, FreeDeleter>> buffers;

  StridedMemRefType<int8_t, 1> load(int64_t idx) { return data.at(idx); }

  void append(duckdb::Vector &vec, int64_t rows) {
    auto *ptr = reinterpret_cast<int8_t *>(duckdb::FlatVector::GetData(vec));
    int64_t bytes = rows * duckdb::GetTypeIdSize(vec.GetType().InternalType());
    // {basePtr, data, offset, sizes, strides}
    data.push_back({ptr, ptr, 0, {bytes}, {1}});
  }
};

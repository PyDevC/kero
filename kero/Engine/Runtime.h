// Runtime.h
#pragma once

#include "Compiler.h"
#include "Integrate/DuckDBInterface.hpp"
#include "JITEngine.h"

#include <mlir/Support/LogicalResult.h>

#include <iostream>
#include <stdexcept>

inline StridedMemRefType<int8_t, 1> makeStridedMemRefType(duckdb::Vector &d,
                                                          int64_t rows) {
  auto *ptr = reinterpret_cast<int8_t *>(duckdb::FlatVector::GetData(d));
  auto bytes = rows * static_cast<int64_t>(
                          duckdb::GetTypeIdSize(d.GetType().InternalType()));
  return {ptr, ptr, 0, {bytes}, {1}};
}

// - Get IR from interface
// - Fetch Data from interface
// - Lower IR from lowerToLLVM
// - load JITEngine
// - Convert fetched data into chunks
// - pass chunks to JITEngine and run
// - collect the data from JITEngine and output from runner
class Runtime {
private:
  // Get data from interface and convert to chunks
  Chunks fetchDataFromInterface() {
    Chunks chunks;
    chunks.owner = dbinterface.fetchChunkFromPQInstance();
    if (!chunks.owner)
      return chunks;

    chunks.owner->Flatten();
    for (auto &d : chunks.owner->data)
      chunks.data.push_back(makeStridedMemRefType(d, chunks.owner->size()));
    return chunks;
  }

public:
  Runtime(RunnerConfig &conf) : dbinterface(conf) {}

  mlir::MLIRContext &getContext() { return dbinterface.getContext(); }

  Chunks run() {
    mlir::OwningOpRef<mlir::ModuleOp> module = dbinterface.emitIR();
    if (!module) {
      if (dbinterface.isEmptyResult())
        return {};
      throw std::runtime_error("failed to emit IR");
    }
    llvm::outs() << "DB IR\n";
    module->print(llvm::outs());
    llvm::outs() << "\n";

    if (mlir::failed(lowerToLLVM(*module)))
      throw std::runtime_error("failed to lower IR");

    // llvm::outs() << "Lowered IR\n";
    // module->print(llvm::outs());
    // llvm::outs() << "\n";

    engine.init();
    if (!engine.load_engine(*module))
      throw std::runtime_error("failed to load JIT engine");

    Chunks input = fetchDataFromInterface();
    Chunks output;
    if (!input.owner)
      return output; // no rows

    output.owner = std::make_unique<duckdb::DataChunk>();
    output.owner->Initialize(duckdb::Allocator::DefaultAllocator(),
                             input.owner->GetTypes());
    output.owner->SetCardinality(input.owner->size());
    output.owner->Flatten();
    for (auto &d : output.owner->data)
      output.data.push_back(makeStridedMemRefType(d, output.owner->size()));

    if (!engine.run(input, output))
      throw std::runtime_error("JIT execution failed");

    return output;
  }

private:
  DuckDBInterface dbinterface;
  JITEngine engine;
};

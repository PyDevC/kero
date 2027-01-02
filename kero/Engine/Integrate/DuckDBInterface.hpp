#pragma once

#include "duckdb.hpp"

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/OwningOpRef.h>

enum class RunnerType {
  kINTERPRETER = 1,
  kINLINEQUERY = 2,
  kFILEQUERY = 3,
};

struct RunnerConfig {
  const char *pq_path;
  const char *out_path;
  const char *sql_path;
  const char *inline_query;
  RunnerType runner_type;
};

class DuckDBInterface {
private:
  std::vector<std::string> readSQLFile(const char *path) { return {}; }

public:
  DuckDBInterface(RunnerConfig &conf) : config(conf), db(nullptr), con(db) {
    pqInstance = con.ReadParquet(config.pq_path, false);

    if (config.runner_type == RunnerType::kFILEQUERY) {
      queries = readSQLFile(config.sql_path);
    } else if (config.runner_type == RunnerType::kINLINEQUERY) {
      queries.push_back(config.inline_query);
    }
  }

  std::unique_ptr<duckdb::DataChunk> fetchChunkFromPQInstance() {
    auto result = pqInstance->Project(fetchColumns())->Execute();
    return result->Fetch();
  }

  std::vector<std::string> fetchColumns();
  mlir::OwningOpRef<mlir::ModuleOp> emitIR();
  bool isEmptyResult() const { return emptyResult; }
  mlir::MLIRContext &getContext() { return context; }

private:
  duckdb::DuckDB db;
  duckdb::Connection con;
  RunnerConfig &config;
  std::vector<std::string> queries;
  duckdb::shared_ptr<duckdb::Relation> pqInstance;
  bool emptyResult = false;
  mlir::MLIRContext context;
};

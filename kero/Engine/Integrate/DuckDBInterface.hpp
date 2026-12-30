#include "duckdb.hpp"

namespace mlir {
class MLIRContext;
template <typename OpTy> class OwningOpRef;
class ModuleOp;
} // namespace mlir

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

struct ResultHolder {};

class DuckDBInterface {
private:
  std::vector<std::string> readSQLFile(const char *path) { return {}; }

public:
  DuckDBInterface(RunnerConfig &conf) : config(conf), db(nullptr), con(db) {
    parquetFile = con.ReadParquet(config.pq_path, false);

    if (config.runner_type == RunnerType::kFILEQUERY) {
      queries = readSQLFile(config.sql_path);
    } else if (config.runner_type == RunnerType::kINLINEQUERY) {
      queries.push_back(config.inline_query);
    }
  }

  void emitIR();

private:
  duckdb::DuckDB db;
  duckdb::Connection con;
  RunnerConfig &config;
  std::vector<std::string> queries;
  duckdb::shared_ptr<duckdb::Relation> parquetFile;
};

#include "duckdb.hpp"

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

// In-Memory Catalog representation for easier access and faster query
// generation.
struct DataBaseCatalog {
  // Only one table supported for now;
  std::string tableName;
  std::vector<duckdb::ColumnDefinition> columns;
  duckdb::case_insensitive_map_t<duckdb::LogicalType> columnMap;
};

class DuckDBInterface {
private:
  std::vector<std::string> readSQLFile(const char *path) { return {}; }

  DataBaseCatalog getCatalog() {
    const auto &source = parquetFile->Columns();

    std::vector<duckdb::ColumnDefinition> columns;
    columns.reserve(source.size());
    for (const auto &col : source)
      columns.push_back(col.Copy());

    auto columnMap = buildColumnMap(columns);
    return {config.pq_path, std::move(columns), std::move(columnMap)};
  }

  duckdb::case_insensitive_map_t<duckdb::LogicalType>
  buildColumnMap(const std::vector<duckdb::ColumnDefinition> &columns) {
    duckdb::case_insensitive_map_t<duckdb::LogicalType> types;
    types.reserve(columns.size());
    for (const auto &col : columns)
      types.emplace(col.Name(), col.Type());
    return types;
  }

public:
  DuckDBInterface(RunnerConfig &conf) : config(conf), db(nullptr), con(db) {
    parquetFile = con.ReadParquet(config.pq_path, false);
    catalog = getCatalog();

    if (config.runner_type == RunnerType::kFILEQUERY) {
      queries = readSQLFile(config.sql_path);
    } else if (config.runner_type == RunnerType::kINLINEQUERY) {
      queries.push_back(config.inline_query);
    }
  }

  ResultHolder run_query();

private:
  duckdb::DuckDB db;
  duckdb::Connection con;
  RunnerConfig &config;
  std::vector<std::string> queries;
  duckdb::shared_ptr<duckdb::Relation> parquetFile;
  DataBaseCatalog catalog;
};

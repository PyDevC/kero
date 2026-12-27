#include "../Engine/Integrate/DuckDBInterface.hpp"

#include <iostream>

void helpCmd() {
  std::cout << "-o\tOutput query result (default stdout)" << "\n";
  std::cout << "-f\tRead SQL from file" << "\n";
  std::cout << "-s\tReal inline SQL query" << "\n";
  std::cout << "-p\tPath to parquet file" << std::endl;
}

RunnerConfig readFlags(int argc, char *argv[]) {
  RunnerConfig config;
  bool typeSet = false;
  int i = 1;
  while (i < argc) {
    // Short flags are 1 char long so read [1]
    switch (argv[i][1]) {
    case 'o': {
      config.out_path = argv[++i];
    } break;
    case 'f': {
      config.sql_path = argv[++i];
      if (!typeSet)
        config.runner_type = RunnerType::kFILEQUERY;
    } break;
    case 's': {
      config.inline_query = argv[++i];
      if (!typeSet)
        config.runner_type = RunnerType::kINLINEQUERY;
    } break;
    case 'p': {
      config.pq_path = argv[++i];
    } break;
    default:
      helpCmd();
      return {};
    };
    ++i;
  }

  // Check full config
  return config;
}

void outputResult(ResultHolder &holder) {}

int main(int argc, char *argv[]) {
  RunnerConfig config;
  // CLI Interface
  if (argc < 2) {
    // Start JIT Interpreter
    config.runner_type = RunnerType::kINTERPRETER;
    return 0;
  }

  config = readFlags(argc, argv);
  DuckDBInterface interface(config);
  auto result = interface.run_query();
  outputResult(result);
  return 0;
}

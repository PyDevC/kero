# Integration Library

set(DUCKDB_DIR ${PROJECT_SOURCE_DIR}/extra-lib/libduckdb)

add_library(duckdb_prebuilt SHARED IMPORTED GLOBAL)
set_target_properties(duckdb_prebuilt PROPERTIES
  IMPORTED_LOCATION ${DUCKDB_DIR}/libduckdb.so)

set(LLVM_REQUIRES_EH ON)
set(LLVM_REQUIRES_RTTI ON)

add_mlir_library(KeroDuckDBIntegrate
  DuckDBInterface.cpp
  DuckDBToMLIR.cpp

  LINK_LIBS PUBLIC
  duckdb_prebuilt
  DB
  MLIRIR
  MLIRFuncDialect
  MLIRArithDialect
)

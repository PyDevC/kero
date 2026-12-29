set(LLVM_REQUIRES_EH ON)
set(LLVM_REQUIRES_RTTI ON)

add_executable(duckdb-tree duckdb-tree.cpp)
target_link_libraries(duckdb-tree PUBLIC duckdb_prebuilt)

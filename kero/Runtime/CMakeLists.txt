set(LLVM_REQUIRES_EH ON)
set(LLVM_REQUIRES_RTTI ON)

# Runtime Library
add_mlir_library(KeroRuntimeLib RuntimeFunctions.cpp PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(KeroRuntimeLib)
target_link_libraries(KeroRuntimeLib PRIVATE
    MLIRExecutionEngine
    mlir_c_runner_utils
    KeroDuckDBIntegrate
)

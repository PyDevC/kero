get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

set(LIBS
  ${dialect_libs}
  ${conversion_libs}
  MLIRIR

  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions

  MLIRPass
  MLIROptLib
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRRegisterAllExtensions
  MLIRTransforms

  MLIRExecutionEngine
  mlir_c_runner_utils
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
)

set(LLVM_LINK_COMPONENTS Support)

add_llvm_executable(kero_runtime Main.cpp Compile.cpp Runtime.cpp)
llvm_update_compile_flags(kero_runtime)
target_link_libraries(kero_runtime PRIVATE ${LIBS})
mlir_check_all_link_libraries(kero_runtime)

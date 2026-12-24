find_package(Python 3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
get_property(translation_libs GLOBAL PROPERTY MLIR_TRANSLATION_LIBS)

set(LIBS
  ${dialect_libs}
  ${conversion_libs}
  ${extension_libs}
  ${translation_libs}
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
  ${translation_libs}
)

set(LLVM_LINK_COMPONENTS Support)

add_llvm_executable(kero_runtime Main.cpp Compile.cpp Runtime.cpp PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(kero_runtime)
target_link_libraries(kero_runtime PRIVATE ${LIBS})
mlir_check_all_link_libraries(kero_runtime)

## Python Module Setup
nanobind_add_module(kero_module Module.cpp Compile.cpp Runtime.cpp)
target_link_libraries(kero_module PRIVATE ${LIBS} KeroCAPI)
mlir_check_all_link_libraries(kero_module)
set_target_properties(kero_module PROPERTIES INSTALL_RPATH "$ORIGIN/.libs")
install(TARGETS kero_module RUNTIME_DEPENDENCY_SET kero_runtime_deps LIBRARY DESTINATION kero)
install(RUNTIME_DEPENDENCY_SET kero_runtime_deps DESTINATION kero/.libs DIRECTORIES "${LLVM_LIBRARY_DIR}")

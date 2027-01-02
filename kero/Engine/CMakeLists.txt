# Only Compilation Library

find_package(Python 3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

set(LLVM_REQUIRES_EH ON)
set(LLVM_REQUIRES_RTTI ON)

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
  MLIRPass
  MLIROptLib
  MLIRTransforms
  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions
  MLIRRegisterAllPasses
  MLIRExecutionEngine
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIROpenMPToLLVMIRTranslation
  KeroDuckDBIntegrate
  KeroRuntimeLib
  mlir_c_runner_utils)

add_subdirectory(Integrate)
set(LLVM_LINK_COMPONENTS Support)

add_mlir_library(KeroEngineLib JITEngine.cpp Compiler.cpp PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(KeroEngineLib)
target_link_libraries(KeroEngineLib PRIVATE ${LIBS})

## Command-line runtime
add_llvm_executable(kero_runtime Main.cpp Compiler.cpp JITEngine.cpp PARTIAL_SOURCES_INTENDED)
llvm_update_compile_flags(kero_runtime)
target_link_libraries(kero_runtime PRIVATE ${LIBS})
target_compile_definitions(kero_runtime PRIVATE)
mlir_check_all_link_libraries(kero_runtime)

## Python module
nanobind_add_module(kero_module Module.cpp Compiler.cpp JITEngine.cpp)
target_link_libraries(kero_module PRIVATE ${LIBS} KeroCAPI)
target_compile_definitions(kero_module PRIVATE)
mlir_check_all_link_libraries(kero_module)
set_target_properties(kero_module PROPERTIES INSTALL_RPATH "$ORIGIN/.libs")

install(TARGETS kero_module RUNTIME_DEPENDENCY_SET kero_runtime_deps LIBRARY DESTINATION kero)
install(RUNTIME_DEPENDENCY_SET kero_runtime_deps DESTINATION kero/.libs DIRECTORIES "${LLVM_LIBRARY_DIR}")

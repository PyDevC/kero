# Runner Executable

set(LLVM_REQUIRES_EH ON)
set(LLVM_REQUIRES_RTTI ON)

add_llvm_executable(runtime Runner.cpp)
llvm_update_compile_flags(runtime)
target_link_libraries(runtime PRIVATE KeroEngineLib)

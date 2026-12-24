cmake_minimum_required(VERSION 3.22)

file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/build" op_tracked)
file(REAL_PATH "${CMAKE_CURRENT_BINARY_DIR}" op_binary)
if(op_binary STREQUAL op_tracked)
  message(FATAL_ERROR "build/ holds the tracked build/MODEL.BIN. Use another directory: cmake -S . -B out\n"
                      "(and delete build/CMakeCache.txt and build/CMakeFiles)")
endif()

project(openphoria VERSION 1.0.0 LANGUAGES C CXX DESCRIPTION "Euphoria-like active ragdoll runtime")

option(OPENPHORIA_TRAIN "Build op_train and op_eval" ${PROJECT_IS_TOP_LEVEL})
option(OPENPHORIA_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(OPENPHORIA_INSTALL "Add install rules" ${PROJECT_IS_TOP_LEVEL})
option(OPENPHORIA_NATIVE_ARCH "Tune the trainer for this CPU, else for x86-64-v3" ON)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

# --- floating point: native and JS must agree bit for bit ---------------------------------------
# Target options come after CMAKE_CXX_FLAGS on the command line, so these win over a parent's flags.
if(MSVC)
  set(op_exact_flags /fp:precise)
else()
  set(op_exact_flags -fno-fast-math -ffp-contract=off)
endif()
string(JOIN " " CMAKE_REQUIRED_FLAGS ${op_exact_flags})
check_cxx_source_compiles("
  #include <cfloat>
  #if defined(__FAST_MATH__) || defined(_M_FP_FAST) || (!defined(_MSC_VER) && FLT_EVAL_METHOD != 0)
  #error inexact
  #endif
  int main() {}" OPENPHORIA_EXACT_MATH)
unset(CMAKE_REQUIRED_FLAGS)
if(NOT OPENPHORIA_EXACT_MATH)
  message(FATAL_ERROR "This compiler setup does not give plain IEEE double arithmetic, so the native runtime "
                      "would not match the JS one. Remove fast-math flags; on 32-bit x86 use -msse2 -mfpmath=sse.")
endif()

function(op_exact target)
  target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${op_exact_flags}>")
  if(NOT MSVC)  # linking with -ffast-math would make the whole process flush denormals to zero
    target_link_options(${target} PRIVATE -fno-fast-math)
  endif()
endfunction()

# --- runtime ------------------------------------------------------------------------------------
set(op_native src/runtime/native)
set(op_runtime_sources ${op_native}/world.cpp ${op_native}/ragdoll.cpp ${op_native}/rig.cpp ${op_native}/capi.cpp)
add_library(openphoria SHARED ${op_runtime_sources})
add_library(openphoria_static STATIC ${op_runtime_sources})
add_library(openphoria::openphoria ALIAS openphoria)
add_library(openphoria::static ALIAS openphoria_static)
target_compile_definitions(openphoria_static PUBLIC OPENPHORIA_STATIC)
foreach(lib openphoria openphoria_static)
  op_exact(${lib})
  target_compile_definitions(${lib} PRIVATE OPENPHORIA_BUILD)
  target_include_directories(${lib} PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/${op_native}>")
  set_target_properties(${lib} PROPERTIES
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endforeach()
set_target_properties(openphoria PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
if(NOT WIN32)  # there, openphoria.lib is the import library of the DLL
  set_target_properties(openphoria_static PROPERTIES OUTPUT_NAME openphoria)
endif()
if(OPENPHORIA_INSTALL)
  include(cmake/install.cmake)
endif()

# --- trainer ------------------------------------------------------------------------------------
# Fast math, for ppo.cpp only. That file must not call inline runtime functions (math.hpp,
# Net::forward): the linker could then pick the fast-math copy for the whole trainer.
function(op_fast target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /O2 /fp:fast /arch:AVX2)
    return()
  endif()
  if(OPENPHORIA_NATIVE_ARCH)
    set(arch -march=native)
  else()
    set(arch -march=x86-64-v3)  # not accepted, so not used, on other architectures
  endif()
  string(MAKE_C_IDENTIFIER "OPENPHORIA_HAS${arch}" has_arch)
  check_cxx_compiler_flag(${arch} ${has_arch})
  target_compile_options(${target} PRIVATE -O3 -ffast-math $<$<BOOL:${${has_arch}}>:${arch}>)
endfunction()

# ppo.cpp uses the vector types of GCC and Clang, which clang-cl has too (cmake -T ClangCL)
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  set(OP_CAN_TRAIN OFF)
else()
  set(OP_CAN_TRAIN ON)
endif()
if(OPENPHORIA_TRAIN AND NOT OP_CAN_TRAIN)
  message(STATUS "Leaving out the trainer, which this compiler cannot build. The runtime does not need it.")
endif()

if(OPENPHORIA_TRAIN OR OPENPHORIA_TESTS)
  find_package(Threads REQUIRED)
endif()
if(OPENPHORIA_TRAIN AND OP_CAN_TRAIN)
  add_library(op_ppo OBJECT src/train/ppo.cpp)
  op_fast(op_ppo)
  add_executable(op_train src/train/train.cpp)
  add_executable(op_eval src/train/eval.cpp)
  target_link_libraries(op_train PRIVATE op_ppo)
  foreach(exe op_train op_eval)
    op_exact(${exe})
    target_link_libraries(${exe} PRIVATE openphoria_static Threads::Threads)
  endforeach()
endif()

if(OPENPHORIA_TESTS)
  enable_testing()
  include(cmake/tests.cmake)
endif()

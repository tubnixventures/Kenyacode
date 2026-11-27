cmake_minimum_required(VERSION 3.16)
project(kenyacode VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KENYACODE_ENABLE_SSE41 "Compile optional SSE4.1 kernels (safe for Intel Core i3-2120; no AVX2)" ON)

set(KENYACODE_WARN_FLAGS -Wall -Wextra -Wpedantic)

set(KENYACODE_LIB_SOURCES
  src/core/config.cpp
  src/core/tensor.cpp
  src/core/math_ops.cpp
  src/core/thread_pool.cpp
  src/tokenizer/bpe_tokenizer.cpp
  src/dataset/dataset_pipeline.cpp
  src/model/rasm_model.cpp
  src/training/adamw.cpp
  src/training/trainer.cpp
  src/training/grad_check.cpp
  src/checkpoint/checkpoint.cpp
  src/inference/generator.cpp
  src/inference/evaluator.cpp
)

add_library(kenyacode_lib STATIC ${KENYACODE_LIB_SOURCES})
target_include_directories(kenyacode_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(kenyacode_lib PRIVATE ${KENYACODE_WARN_FLAGS} -O2)

if(KENYACODE_ENABLE_SSE41)
  add_library(kenyacode_sse41 OBJECT src/core/simd_sse41.cpp)
  target_include_directories(kenyacode_sse41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(kenyacode_sse41 PRIVATE ${KENYACODE_WARN_FLAGS} -O2 -msse4.1)
  target_compile_definitions(kenyacode_lib PUBLIC KENYACODE_HAS_SSE41_UNIT=1)
  target_sources(kenyacode_lib PRIVATE $<TARGET_OBJECTS:kenyacode_sse41>)
else()
  target_sources(kenyacode_lib PRIVATE src/core/simd_sse41_stub.cpp)
endif()

find_package(Threads REQUIRED)
target_link_libraries(kenyacode_lib PUBLIC Threads::Threads)

add_executable(kenyacode src/cli/main.cpp)
target_link_libraries(kenyacode PRIVATE kenyacode_lib)
target_compile_options(kenyacode PRIVATE ${KENYACODE_WARN_FLAGS} -O2)

enable_testing()

function(add_kc_test target_name src_file)
  add_executable(${target_name} ${src_file})
  target_link_libraries(${target_name} PRIVATE kenyacode_lib)
  target_compile_options(${target_name} PRIVATE ${KENYACODE_WARN_FLAGS} -O2)
  add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

add_kc_test(test_tokenizer tests/test_tokenizer.cpp)
add_kc_test(test_tensor_math tests/test_tensor_math.cpp)
add_kc_test(test_rasm_gradcheck tests/test_rasm_gradcheck.cpp)
add_kc_test(test_checkpoint tests/test_checkpoint.cpp)
add_kc_test(test_dataset tests/test_dataset.cpp)

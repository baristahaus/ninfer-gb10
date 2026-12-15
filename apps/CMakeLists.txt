add_executable(load-probe load-probe/main.cpp)
ninfer_internal_includes(load-probe)
target_include_directories(load-probe PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/src/models/qwen4_35b_a3b/export
  ${PROJECT_SOURCE_DIR}/src/models/qwen3_8_flash_next/export
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(load-probe PRIVATE ninfer_engine)

add_executable(ninfer cli/main.cpp)
ninfer_internal_includes(ninfer)
target_link_libraries(ninfer PRIVATE
  ninfer_engine
  ninfer_product_config
  ninfer_product_logging
  ninfer_product_prompt_input)

if(NINFER_ENABLE_DISTRIBUTED)
  add_executable(ninfer-worker worker/main.cpp)
  ninfer_internal_includes(ninfer-worker)
  target_link_libraries(ninfer-worker PRIVATE ninfer_engine ninfer_runtime_distributed)
endif()

add_executable(ninfer-serve serve/main.cpp)
ninfer_internal_includes(ninfer-serve)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve ninfer_product_logging)

add_executable(ninfer-perplexity
  perplexity/main.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer-perplexity)
target_link_libraries(ninfer-perplexity PRIVATE
  ninfer_engine ninfer_product_logging ninfer::json)

add_library(ninfer_linear_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/support.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/weights.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/linear_shape_runner.cpp")
ninfer_test_includes(ninfer_linear_test_support)
ninfer_op_oracle_options(ninfer_linear_test_support)
target_link_libraries(ninfer_linear_test_support PUBLIC ninfer_ops ninfer_op_test_support)

function(ninfer_linear_suite family)
  set(target "ninfer_linear_${family}_test")
  set(sources)
  foreach(source IN LISTS ARGN)
    list(APPEND sources "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/${family}/${source}")
  endforeach()
  add_executable(${target} ${sources})
  ninfer_test_includes(${target})
  ninfer_op_oracle_options(${target})
  target_link_libraries(${target} PRIVATE ninfer_linear_test_support)
endfunction()

function(ninfer_linear_format_tests family)
  foreach(format IN LISTS ARGN)
    set(name "ninfer_linear_${family}_${format}_test")
    add_test(NAME ${name} COMMAND ninfer_linear_${family}_test --format ${format})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 LABELS "ops")
  endforeach()
endfunction()

ninfer_linear_suite(projection
  test.cpp runner.cpp cases_bf16.cpp cases_q4.cpp cases_q5.cpp cases_q6.cpp cases_q8.cpp
  cases_fp8.cpp cases_nvfp4.cpp cases_bank.cpp)
ninfer_linear_format_tests(projection bf16 q4 q5 q6 q8 fp8 nvfp4)

ninfer_linear_suite(split
  test.cpp runner.cpp cases_segmented.cpp cases_two_output.cpp cases_multi_output.cpp cases_bank.cpp)
ninfer_linear_format_tests(split bf16 q4_q5 q8 fp8 nvfp4)

ninfer_linear_suite(add
  test.cpp runner.cpp cases_bf16.cpp cases_q4.cpp cases_q5.cpp cases_q8.cpp cases_fp8.cpp
  cases_nvfp4.cpp cases_bank.cpp)
ninfer_linear_format_tests(add bf16 q4 q5 q8 fp8 nvfp4)

ninfer_linear_suite(swiglu
  test.cpp runner.cpp cases_bf16.cpp cases_q4.cpp cases_q8.cpp cases_nvfp4.cpp cases_fp8.cpp cases_bank.cpp)
ninfer_linear_format_tests(swiglu q4 q8 fp8 nvfp4)
if(NINFER_TARGET STREQUAL "dgx_spark")
  ninfer_linear_format_tests(swiglu bf16)
endif()

ninfer_linear_suite(pair test.cpp)
ninfer_linear_format_tests(pair q8)

ninfer_linear_suite(topk test.cpp)
ninfer_linear_format_tests(topk q4 q8 fp8)

ninfer_add_op_test(ninfer_linear_exl3_dense_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_exl3_dense_a16.cpp"
  LIBRARIES ninfer_linear_test_support ninfer_artifact)
ninfer_add_op_test(ninfer_linear_mxfp8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

add_executable(ninfer_linear_selector_exhaustiveness_test
  "${CMAKE_CURRENT_LIST_DIR}/test_selector_exhaustiveness.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/runner.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_bf16.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_q4.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_q5.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_q6.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_q8.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_fp8.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_nvfp4.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/projection/cases_bank.cpp")
ninfer_test_includes(ninfer_linear_selector_exhaustiveness_test)
ninfer_op_oracle_options(ninfer_linear_selector_exhaustiveness_test)
target_link_libraries(ninfer_linear_selector_exhaustiveness_test PRIVATE ninfer_linear_test_support ninfer_op_test_support)
add_test(NAME ninfer_linear_selector_exhaustiveness_test COMMAND ninfer_linear_selector_exhaustiveness_test)
set_tests_properties(ninfer_linear_selector_exhaustiveness_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "ops")

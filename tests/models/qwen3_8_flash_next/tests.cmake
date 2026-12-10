# Flash-Next mathematical and complete Engine qualification.
ninfer_add_op_test(ninfer_hyperconnection_test SOURCES ops/test_hyperconnection.cpp LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_flash_next_ple_test SOURCES ops/test_flash_next_ple.cpp LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_flash_next_ple_stage_test SOURCES ops/test_flash_next_ple_stage.cpp LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_flash_next_moe_test
  SOURCES ops/test_flash_next_moe.cpp ops/poison_device_state.cu LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_tier_swap_test SOURCES ops/test_tier_swap.cpp LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_flash_next_qsa_test SOURCES ops/test_flash_next_qsa.cpp LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_flash_next_gdn_test SOURCES ops/test_flash_next_gdn.cpp LIBRARIES ninfer_ops)
# The complete Engine qualification binaries register with the Flash-Next engine route
# (FlashNextInstance port, engine-side statistics surfaces, fault-injection seam).

ninfer_add_test(ninfer_qwen3_8_flash_next_engine_real_test
  SOURCES models/qwen3_8_flash_next_125b_a6b/test_engine_real.cpp
  LIBRARIES ninfer_engine ninfer_artifact)
# Each exercise loads the ~70 GiB artifact; the tests need the GPU to themselves.
set_tests_properties(ninfer_qwen3_8_flash_next_engine_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

ninfer_add_test(ninfer_qwen3_8_flash_next_engine_fault_test
  SOURCES models/qwen3_8_flash_next_125b_a6b/test_engine_fault.cpp
  LIBRARIES ninfer_engine ninfer_artifact)
target_compile_definitions(ninfer_qwen3_8_flash_next_engine_fault_test PRIVATE
  NINFER_ENGINE_FAULT_INJECTION=1)
set_tests_properties(ninfer_qwen3_8_flash_next_engine_fault_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

# Grammar A->B->unconstrained under graph capture, plus the tier_prefetch on/off interaction
# (the same binary, one mode per process: NINFER_TEST_TIER_POLICY latches before engine start).
# Loads a full Flash-Next artifact; needs the GPU to itself and NINFER_QWEN38_FLASH_NEXT_WEIGHTS.
ninfer_add_test(ninfer_qwen3_8_flash_next_grammar_graph_test
  SOURCES models/qwen3_8_flash_next_125b_a6b/test_grammar_graph.cpp
  LIBRARIES ninfer_engine ninfer_artifact)
set_tests_properties(ninfer_qwen3_8_flash_next_grammar_graph_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE ENVIRONMENT "NINFER_TEST_TIER_POLICY=1")
add_test(NAME ninfer_qwen3_8_flash_next_grammar_graph_tier_off_test
  COMMAND ninfer_qwen3_8_flash_next_grammar_graph_test)
set_tests_properties(ninfer_qwen3_8_flash_next_grammar_graph_tier_off_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE ENVIRONMENT "NINFER_TEST_TIER_POLICY=0")

add_test(NAME ninfer_flash_next_performance_report_test
  COMMAND ${Python3_EXECUTABLE} -m unittest tests/test_flash_next_performance.py)
set_tests_properties(ninfer_flash_next_performance_report_test PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

# Per-rank decoder geometry: pure, so it runs without a GPU.
ninfer_add_test(ninfer_qwen3_8_flash_next_decoder_geometry_test
  SOURCES models/qwen3_8_flash_next/test_decoder_state_geometry.cpp
  LIBRARIES ninfer_model_execution)

ninfer_add_test(ninfer_state_image_geometry_test
  SOURCES models/qwen3_8_flash_next/test_state_image_geometry.cpp
  LIBRARIES ninfer_model_execution)

ninfer_add_test(ninfer_state_image_mirror_test
  SOURCES models/qwen3_8_flash_next/test_state_image_mirror.cpp
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_state_image_mirror_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_kv_operations_test
  SOURCES models/qwen3_8_flash_next/test_kv_operations.cpp
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_kv_operations_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_8_flash_next_ple_table_test
  SOURCES models/qwen3_8_flash_next/test_ple_table.cpp LIBRARIES ninfer_model_loading ninfer_model_control ninfer_model_execution)

ninfer_add_test(ninfer_qwen3_8_flash_next_ple_nvfp4_test
  SOURCES models/qwen3_8_flash_next/test_ple_nvfp4.cpp LIBRARIES ninfer_model_execution)
# The load-path qualification test reads the master MaterializationPlan surface; it registers
# with the engine-port item that adopts that plan.

if(NINFER_PERFORMANCE_TRACE)
  ninfer_add_test(ninfer_performance_trace_fixture
    SOURCES performance_trace_fixture.cu LIBRARIES ninfer_ops)
endif()
ninfer_add_test(ninfer_qwen3_8_flash_next_tool_call_parser_test
  SOURCES models/qwen3_8_flash_next/test_tool_call_parser.cpp LIBRARIES ninfer_model_loading ninfer_model_control ninfer_model_execution)
ninfer_add_test(ninfer_qwen3_8_flash_next_chat_template_test
  SOURCES models/qwen3_8_flash_next/test_chat_template.cpp NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_control ninfer_core)
ninfer_add_test(ninfer_qwen3_8_flash_next_qwen4_oracle_test
  SOURCES models/qwen3_8_flash_next/test_qwen4_oracle.cpp NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_control ninfer_core)
ninfer_add_test(ninfer_qwen3_8_flash_next_frontend_test
  SOURCES models/qwen3_8_flash_next/test_frontend.cpp LIBRARIES ninfer_model_loading ninfer_model_control ninfer_model_execution)
set_tests_properties(ninfer_qwen3_8_flash_next_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_op_test(s5b_l3_debug SOURCES models/qwen3_8_flash_next/s5b_l3_debug.cu LIBRARIES ninfer_ops)
ninfer_add_op_test(s5b_l4_race SOURCES models/qwen3_8_flash_next/s5b_l4_race.cu LIBRARIES ninfer_ops)

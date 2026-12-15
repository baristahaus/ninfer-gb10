ninfer_add_op_test(ninfer_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/sliding_window_attention.cpp"
  LIBRARIES ninfer_ops)

# The causal (16,2) draft-block profile: the same cyclic context with causal visibility.
ninfer_add_op_test(ninfer_causal_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/causal_sliding_window_attention.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_softmax_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/device_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/oracle.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/runner.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/causal/cases.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/context.cpp"
  LIBRARIES ninfer_ops
  FORMATS bf16 int8 fp8 nvfp4 k8v4)

include("${CMAKE_CURRENT_LIST_DIR}/qsa/tests.cmake")

# Host-only: the causal decode key-span bound at both visible-keys ceilings. Calls the real plan
# selectors, so it pins the planning arithmetic rather than re-deriving it.
ninfer_add_op_test(ninfer_causal_key_span_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_causal_key_span.cpp"
  LIBRARIES ninfer_ops)

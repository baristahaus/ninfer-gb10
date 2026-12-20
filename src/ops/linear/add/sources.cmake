target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fp8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/linear_add.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fp8/shapes_table.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/shapes_table.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q5/shapes_table.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q8/shapes_table.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/bf16/shapes/n5120_k6144.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/shapes/n5120_k8704_tma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q4/shapes/n5120_k6144.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q5/instances.cu"
  "${CMAKE_CURRENT_LIST_DIR}/q8/instances.cu"
)

target_sources(ninfer_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/shapes/n5120_k17408_tma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/shapes/n5120_k6144_tma.cu"
)

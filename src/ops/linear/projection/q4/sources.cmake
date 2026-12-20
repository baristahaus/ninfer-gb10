target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/q4_dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4_shapes_table.cu"
)

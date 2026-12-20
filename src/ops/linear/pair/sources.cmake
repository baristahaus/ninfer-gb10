target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/linear_pair.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q8/shapes_table.cu"
)

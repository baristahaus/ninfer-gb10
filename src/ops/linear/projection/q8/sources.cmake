target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/q8_dispatch.cpp")
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q8_shapes_table.cu"
)
include("${CMAKE_CURRENT_LIST_DIR}/${NINFER_TARGET}/sources.cmake")

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shared.cu")
include("${CMAKE_CURRENT_LIST_DIR}/nvfp4/${NINFER_TARGET}/sources.cmake")

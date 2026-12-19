# Shared code of the command-line tools.
add_library(psv_tools_common STATIC
  common/src/params.cpp
  common/src/scan_source.cpp
)
target_include_directories(psv_tools_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/common/include
                                                   ${PCL_INCLUDE_DIRS})
target_link_libraries(psv_tools_common PUBLIC opencv_core ${PCL_LIBRARIES} Eigen3::Eigen)
target_compile_definitions(psv_tools_common PUBLIC ${PCL_DEFINITIONS})
if(NOT MSVC)
  target_compile_options(psv_tools_common PRIVATE -Wall -Wextra)
endif()

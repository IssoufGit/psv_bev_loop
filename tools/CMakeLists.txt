# Shared code of the command-line tools.
add_library(psv_tools_common STATIC
  common/src/params.cpp
)
target_include_directories(psv_tools_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/common/include)
target_link_libraries(psv_tools_common PUBLIC opencv_core)
if(NOT MSVC)
  target_compile_options(psv_tools_common PRIVATE -Wall -Wextra)
endif()

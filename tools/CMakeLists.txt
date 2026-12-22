# Version string recorded in every output folder (git commit at configure time).
execute_process(COMMAND git describe --always --dirty --tags
                WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                OUTPUT_VARIABLE PSV_GIT_DESCRIBE OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT PSV_GIT_DESCRIBE)
  set(PSV_GIT_DESCRIBE "unknown")
endif()

# Shared code of the command-line tools.
add_library(psv_tools_common STATIC
  common/src/cli.cpp
  common/src/params.cpp
  common/src/scan_source.cpp
  common/src/keyframe_builder.cpp
  common/src/feature_io.cpp
  common/src/detector.cpp   # the only file that includes psv_bev_loop.hpp
  common/src/detection.cpp
  common/src/scoring.cpp
  common/src/pipeline.cpp   # the four steps, called by the tools and the Python module
)
target_include_directories(psv_tools_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/common/include
                                                   ${PCL_INCLUDE_DIRS})
target_link_libraries(psv_tools_common
  PUBLIC opencv_core opencv_imgcodecs ${PCL_LIBRARIES} Eigen3::Eigen
  PRIVATE psv_bev_loop::psv_bev_loop OpenMP::OpenMP_CXX)
target_compile_definitions(psv_tools_common PUBLIC ${PCL_DEFINITIONS}
  PRIVATE PSV_TOOLS_VERSION="${PROJECT_VERSION}-${PSV_GIT_DESCRIBE}")
if(NOT MSVC)
  target_compile_options(psv_tools_common PRIVATE -Wall -Wextra)
endif()

# Optional: read MulRan ROS 2 bags directly (--dataset mulran-bag). Without ROS 2, convert
# bags with scripts/mulran_bag_to_folder.py and use --dataset generic instead.
option(PSV_WITH_ROS2 "Build the mulran-bag dataset loader when ROS 2 is found" ON)
set(PSV_ROS2_FOUND OFF)
if(PSV_WITH_ROS2)
  find_package(rclcpp QUIET)
  find_package(rosbag2_cpp QUIET)
  find_package(rosbag2_storage QUIET)
  find_package(sensor_msgs QUIET)
  find_package(geometry_msgs QUIET)
  find_package(pcl_conversions QUIET)
  if(rclcpp_FOUND AND rosbag2_cpp_FOUND AND rosbag2_storage_FOUND AND sensor_msgs_FOUND
     AND geometry_msgs_FOUND AND pcl_conversions_FOUND)
    set(PSV_ROS2_FOUND ON)
    target_sources(psv_tools_common PRIVATE common/src/scan_source_mulran_bag.cpp)
    target_compile_definitions(psv_tools_common PRIVATE PSV_WITH_ROS2)
    target_link_libraries(psv_tools_common PRIVATE
      rclcpp::rclcpp rosbag2_cpp::rosbag2_cpp rosbag2_storage::rosbag2_storage)
    # Link only the C++ message libraries (the *_TARGETS lists also contain Python bindings).
    foreach(msg_pkg sensor_msgs geometry_msgs)
      if(TARGET ${msg_pkg}::${msg_pkg}__rosidl_typesupport_cpp)
        target_link_libraries(psv_tools_common PRIVATE
          ${msg_pkg}::${msg_pkg}__rosidl_generator_cpp ${msg_pkg}::${msg_pkg}__rosidl_typesupport_cpp)
      else()
        target_link_libraries(psv_tools_common PRIVATE ${${msg_pkg}_TARGETS})
      endif()
    endforeach()
    if(TARGET pcl_conversions::pcl_conversions)
      target_link_libraries(psv_tools_common PRIVATE pcl_conversions::pcl_conversions)
    else()
      target_include_directories(psv_tools_common PRIVATE ${pcl_conversions_INCLUDE_DIRS})
    endif()
  endif()
endif()
message(STATUS "psv_bev_loop: mulran-bag loader (ROS 2) = ${PSV_ROS2_FOUND}")

# ---------------------------------------------------------------------------
# Command-line tools
# ---------------------------------------------------------------------------
function(psv_add_tool name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE psv_tools_common)
  if(NOT MSVC)
    target_compile_options(${name} PRIVATE -Wall -Wextra)
  endif()
  install(TARGETS ${name} RUNTIME DESTINATION bin)
endfunction()

psv_add_tool(psv_extract extract/psv_extract.cpp)
psv_add_tool(psv_train_vocab vocab/psv_train_vocab.cpp)
target_link_libraries(psv_train_vocab PRIVATE psv_dbow3)
psv_add_tool(psv_eval eval/psv_eval.cpp)
psv_add_tool(psv_score eval/psv_score.cpp)

cmake_minimum_required(VERSION 3.16)
project(psv_bev_loop VERSION 0.1.0 LANGUAGES C CXX)

if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)  # find Boost through its own BoostConfig.cmake
endif()

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
# Tools and checks are built by default only when this is the top-level project, not when a
# SLAM system adds it with add_subdirectory() to use the detector.
set(_psv_top_level OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(_psv_top_level ON)
endif()
option(PSV_BUILD_TOOLS "Build the command-line tools (extract, train, evaluate)" ${_psv_top_level})
option(PSV_BUILD_TESTS "Build small compile/unit checks" ${_psv_top_level})
option(PSV_BUILD_PYTHON "Build the Python module (set by pip/uv through pyproject.toml)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)          # the header uses structured bindings
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # needed later for the Python module

# ---------------------------------------------------------------------------
# Dependencies of the header-only loop closure (include/psv_bev_loop.hpp)
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED COMPONENTS core imgproc features2d imgcodecs)
find_package(PCL REQUIRED COMPONENTS common io)
find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED)        # header-only use (boost::optional)
find_package(OpenMP REQUIRED)       # the header runs its loops in parallel

# ---------------------------------------------------------------------------
# Vendored third-party code (see thirdparty/README.md)
# ---------------------------------------------------------------------------
file(GLOB PSV_DBOW3_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/DBoW3/src/*.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/DBoW3/src/*.c)
add_library(psv_dbow3 STATIC ${PSV_DBOW3_SOURCES})
target_include_directories(psv_dbow3 SYSTEM PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/DBoW3/src>)
target_link_libraries(psv_dbow3 PUBLIC opencv_core opencv_features2d)
if(NOT MSVC)
  target_compile_options(psv_dbow3 PRIVATE -w)   # third-party code: silence warnings
endif()

add_library(psv_hbst INTERFACE)
target_include_directories(psv_hbst SYSTEM INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/srrg_hbst>)
target_compile_definitions(psv_hbst INTERFACE SRRG_HBST_HAS_EIGEN SRRG_HBST_HAS_OPENCV SRRG_MERGE_DESCRIPTORS)

# ---------------------------------------------------------------------------
# psv_bev_loop::psv_bev_loop  — everything needed to include psv_bev_loop.hpp
# ---------------------------------------------------------------------------
add_library(psv_bev_loop INTERFACE)
add_library(psv_bev_loop::psv_bev_loop ALIAS psv_bev_loop)
target_include_directories(psv_bev_loop SYSTEM INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${PCL_INCLUDE_DIRS})
target_link_libraries(psv_bev_loop INTERFACE
  psv_dbow3 psv_hbst
  ${OpenCV_LIBS} ${PCL_LIBRARIES}
  Eigen3::Eigen Boost::boost OpenMP::OpenMP_CXX)
target_compile_definitions(psv_bev_loop INTERFACE ${PCL_DEFINITIONS})

# ---------------------------------------------------------------------------
# Tools and checks
# ---------------------------------------------------------------------------
if(PSV_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(PSV_BUILD_PYTHON)
  if(NOT PSV_BUILD_TOOLS)
    message(FATAL_ERROR "PSV_BUILD_PYTHON needs PSV_BUILD_TOOLS=ON (the module uses the tools' library)")
  endif()
  add_subdirectory(python)
endif()

if(PSV_BUILD_TESTS)
  enable_testing()
  add_executable(psv_header_check tests/header_check.cpp tests/header_second_tu.cpp)
  target_link_libraries(psv_header_check PRIVATE psv_bev_loop::psv_bev_loop)
  add_test(NAME header_check COMMAND psv_header_check)
  # The same program without OpenMP: the header must build and run on one thread.
  # (Only PCL common is linked: PCL io brings OpenMP with it.)
  add_executable(psv_header_check_serial tests/header_check.cpp tests/header_second_tu.cpp)
  target_include_directories(psv_header_check_serial SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${PCL_INCLUDE_DIRS})
  target_link_libraries(psv_header_check_serial PRIVATE
    psv_dbow3 psv_hbst ${OpenCV_LIBS} ${PCL_COMMON_LIBRARIES} Eigen3::Eigen Boost::boost)
  target_compile_definitions(psv_header_check_serial PRIVATE ${PCL_DEFINITIONS})
  add_test(NAME header_check_serial COMMAND psv_header_check_serial)
  add_executable(psv_verification_check tests/verification_check.cpp)
  target_link_libraries(psv_verification_check PRIVATE psv_bev_loop::psv_bev_loop)
  add_test(NAME verification_check COMMAND psv_verification_check)
  add_executable(psv_submap_check tests/submap_check.cpp)
  target_link_libraries(psv_submap_check PRIVATE psv_bev_loop::psv_bev_loop)
  add_test(NAME submap_check COMMAND psv_submap_check ${CMAKE_CURRENT_SOURCE_DIR}/vocab/sv_vocab.dbow)

  if(PSV_BUILD_TOOLS)
    add_executable(psv_params_check tests/params_check.cpp)
    target_link_libraries(psv_params_check PRIVATE psv_tools_common)
    add_test(NAME params_check
             COMMAND psv_params_check ${CMAKE_CURRENT_SOURCE_DIR}/config/psv_config.yaml)
    add_executable(psv_scan_source_check tests/scan_source_check.cpp)
    target_link_libraries(psv_scan_source_check PRIVATE psv_tools_common)
    add_test(NAME scan_source_check COMMAND psv_scan_source_check)
    add_executable(psv_keyframe_check tests/keyframe_check.cpp)
    target_link_libraries(psv_keyframe_check PRIVATE psv_tools_common)
    add_test(NAME keyframe_check COMMAND psv_keyframe_check)
  endif()
endif()

message(STATUS "psv_bev_loop: tools=${PSV_BUILD_TOOLS} tests=${PSV_BUILD_TESTS} python=${PSV_BUILD_PYTHON}")

# Python module psv_bev_loop._core (nanobind). Built by pip or uv through pyproject.toml
# (scikit-build-core), which sets PSV_BUILD_PYTHON=ON.
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core STABLE_ABI NB_STATIC
  src/module.cpp
  src/bind_pipeline.cpp
  src/bind_core.cpp
)
target_link_libraries(_core PRIVATE psv_tools_common psv_bev_loop::psv_bev_loop)

# Find the C++ libraries (OpenCV, PCL, ... from apt or conda) where they were at build time,
# without setting LD_LIBRARY_PATH / DYLD_LIBRARY_PATH.
set_target_properties(_core PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS _core LIBRARY DESTINATION psv_bev_loop)

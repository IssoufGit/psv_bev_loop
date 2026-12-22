// Python module psv_bev_loop._core. The Python package psv_bev_loop re-exports it.
#include "psv/cli.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

namespace psv_py {
void bindPipeline(nb::module_& m); // bind_pipeline.cpp: (A) the pipeline
void bindCore(nb::module_& m);     // bind_core.cpp: (B) the algorithm class PSV_BEV_LOOP
} // namespace psv_py

NB_MODULE(_core, m) {
    m.doc() = "PSV-LCD loop closure detection (C++ core of the psv_bev_loop package)";
    m.def("tools_version", &psv::toolsVersion, "Version of the C++ build (git commit at configure time).");
    psv_py::bindPipeline(m);
    psv_py::bindCore(m); // after bindPipeline: PsvBevLoop.compute_features returns KeyframeFeatures
}

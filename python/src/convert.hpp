// Conversions between the C++ types and numpy arrays. Every conversion copies the data, so a
// numpy array never points into C++ memory that could be freed.
//
//   cv::Mat image             (H, W) uint8 or float32, (H, W, C) for C channels
//   ORB descriptors           (K, 32) uint8, one row per keypoint
//   std::vector<cv::KeyPoint> (K, 7) float32: x, y, size, angle, response, octave, class_id
//   point cloud               (N, 3) float32: x, y, z
#pragma once

#include "psv/log.hpp"
#include "psv/scan_source.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <opencv2/core.hpp>

#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace psv_py {

namespace nb = nanobind;

constexpr int kKeypointColumns = 7;

template <typename T>
using Array = nb::ndarray<nb::numpy, T>;

// A numpy array of the given shape that owns a new buffer.
template <typename T>
Array<T> newArray(std::initializer_list<size_t> shape) {
    size_t n = 1;
    for (size_t s : shape)
        n *= s;
    T* data = new T[n > 0 ? n : 1]();
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return Array<T>(data, shape, owner);
}

// cv::Mat -> numpy. An empty image is None.
inline nb::object matToNumpy(const cv::Mat& mat) {
    if (mat.empty())
        return nb::none();
    const cv::Mat m = mat.isContinuous() ? mat : mat.clone();
    const size_t rows = static_cast<size_t>(m.rows), cols = static_cast<size_t>(m.cols);
    const size_t ch = static_cast<size_t>(m.channels());
    auto copy = [&](auto arr) {
        std::memcpy(arr.data(), m.data, m.total() * m.elemSize());
        return nb::cast(arr);
    };
    switch (m.depth()) {
    case CV_8U:
        return ch == 1 ? copy(newArray<uint8_t>({rows, cols})) : copy(newArray<uint8_t>({rows, cols, ch}));
    case CV_32F:
        return ch == 1 ? copy(newArray<float>({rows, cols})) : copy(newArray<float>({rows, cols, ch}));
    case CV_64F:
        return ch == 1 ? copy(newArray<double>({rows, cols})) : copy(newArray<double>({rows, cols, ch}));
    default:
        throw std::invalid_argument("matToNumpy: unsupported image type");
    }
}

// numpy (H, W) or (H, W, C), uint8 / float32 / float64 -> cv::Mat (a copy). None -> empty Mat.
inline cv::Mat numpyToMat(const nb::object& obj) {
    if (obj.is_none())
        return cv::Mat();
    const auto a = nb::cast<nb::ndarray<nb::c_contig, nb::device::cpu>>(obj);
    if (a.ndim() != 2 && a.ndim() != 3)
        throw std::invalid_argument("expected an image of shape (H, W) or (H, W, C)");
    const int ch = a.ndim() == 3 ? static_cast<int>(a.shape(2)) : 1;
    int depth = -1;
    if (a.dtype() == nb::dtype<uint8_t>())
        depth = CV_8U;
    else if (a.dtype() == nb::dtype<float>())
        depth = CV_32F;
    else if (a.dtype() == nb::dtype<double>())
        depth = CV_64F;
    else
        throw std::invalid_argument("expected an image of dtype uint8, float32 or float64");
    const cv::Mat header(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_MAKETYPE(depth, ch),
                         const_cast<void*>(a.data()));
    return header.clone();
}

// ORB descriptors -> (K, 32) uint8 (an empty layer gives (0, 32)).
inline nb::object descriptorsToNumpy(const cv::Mat& d) {
    if (d.empty())
        return nb::cast(newArray<uint8_t>({0, 32}));
    return matToNumpy(d);
}

inline cv::Mat numpyToDescriptors(const nb::object& obj) {
    if (obj.is_none())
        return cv::Mat();
    const auto a = nb::cast<nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(obj);
    if (a.shape(0) == 0)
        return cv::Mat();
    return cv::Mat(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8U,
                   const_cast<uint8_t*>(a.data()))
        .clone();
}

inline nb::object keypointsToNumpy(const std::vector<cv::KeyPoint>& kps) {
    auto arr = newArray<float>({kps.size(), static_cast<size_t>(kKeypointColumns)});
    float* p = arr.data();
    for (const auto& k : kps) {
        *p++ = k.pt.x;
        *p++ = k.pt.y;
        *p++ = k.size;
        *p++ = k.angle;
        *p++ = k.response;
        *p++ = static_cast<float>(k.octave);
        *p++ = static_cast<float>(k.class_id);
    }
    return nb::cast(arr);
}

// (K, 2) (x, y only) or (K, 7) float32 -> keypoints.
inline std::vector<cv::KeyPoint> numpyToKeypoints(const nb::object& obj) {
    std::vector<cv::KeyPoint> kps;
    if (obj.is_none())
        return kps;
    const auto a = nb::cast<nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(obj);
    const size_t cols = a.shape(1);
    if (cols != 2 && cols != static_cast<size_t>(kKeypointColumns))
        throw std::invalid_argument("expected keypoints of shape (K, 2) or (K, 7)");
    kps.resize(a.shape(0));
    for (size_t i = 0; i < kps.size(); ++i) {
        const float* r = a.data() + i * cols;
        cv::KeyPoint& k = kps[i];
        k.pt = cv::Point2f(r[0], r[1]);
        if (cols == static_cast<size_t>(kKeypointColumns)) {
            k.size = r[2];
            k.angle = r[3];
            k.response = r[4];
            k.octave = static_cast<int>(r[5]);
            k.class_id = static_cast<int>(r[6]);
        }
    }
    return kps;
}

inline nb::object cloudToNumpy(const psv::Cloud::Ptr& cloud) {
    const size_t n = cloud ? cloud->size() : 0;
    auto arr = newArray<float>({n, 3});
    float* p = arr.data();
    for (size_t i = 0; i < n; ++i) {
        const auto& q = (*cloud)[i];
        *p++ = q.x;
        *p++ = q.y;
        *p++ = q.z;
    }
    return nb::cast(arr);
}

using CloudArray = nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

inline psv::Cloud::Ptr numpyToCloud(const CloudArray& a) {
    psv::Cloud::Ptr cloud(new psv::Cloud);
    cloud->resize(a.shape(0));
    const float* p = a.data();
    for (size_t i = 0; i < a.shape(0); ++i, p += 3)
        (*cloud)[i] = psv::Point(p[0], p[1], p[2]);
    return cloud;
}

// A list of three items, one per layer.
template <typename T, typename F>
nb::list layersToList(const std::array<T, 3>& layers, F convert) {
    nb::list out;
    for (const auto& l : layers)
        out.append(convert(l));
    return out;
}

template <typename T, typename F>
std::array<T, 3> listToLayers(const nb::sequence& seq, F convert) {
    if (nb::len(seq) != 3)
        throw std::invalid_argument("expected a list of 3 layers");
    std::array<T, 3> out;
    for (size_t i = 0; i < 3; ++i) {
        const nb::object item = seq[i];
        out[i] = convert(item);
    }
    return out;
}

// The library's messages, forwarded to Python: info lines are printed (so they appear in a
// Jupyter cell), warnings are issued with warnings.warn. Safe to call from any C++ thread.
inline psv::Log pythonLog(bool verbose) {
    psv::Log log;
    if (verbose)
        log.info = [](const std::string& line) {
            nb::gil_scoped_acquire gil;
            try {
                nb::print(line.c_str());
            } catch (nb::python_error& e) {
                e.discard_as_unraisable("psv_bev_loop log");
            }
        };
    log.warning = [](const std::string& line) {
        nb::gil_scoped_acquire gil;
        try {
            nb::module_::import_("warnings").attr("warn")(line, nb::handle(PyExc_RuntimeWarning));
        } catch (nb::python_error& e) {
            e.discard_as_unraisable("psv_bev_loop warning");
        }
    };
    return log;
}

} // namespace psv_py

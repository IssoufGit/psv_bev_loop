// Data describing one keyframe: a local map built from consecutive scans, and the features
// extracted from its bird's-eye-view (BEV) images.
#pragma once

#include "psv/params.hpp"

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <array>
#include <cstddef>
#include <vector>

namespace psv {

/// One keyframe (a local map) of an extracted sequence.
struct KeyframeInfo {
    int id = -1;            ///< 0, 1, 2, ... in creation order
    double timestamp = 0.0; ///< [s] timestamp of the reference (median) scan
    /// Pose T_world_sensor of the reference scan. The local map is centred on its position.
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    std::size_t first_scan = 0;  ///< index of the first scan merged into the local map
    std::size_t median_scan = 0; ///< index of the reference scan
    std::size_t last_scan = 0;   ///< index of the last scan merged into the local map
};

/// Per-layer BEV image, ORB keypoints (pixel coordinates in the BEV image) and descriptors
/// (one 32-byte row per keypoint, CV_8U).
struct KeyframeFeatures {
    std::array<cv::Mat, kNumLayers> bev;                         ///< empty if not loaded
    std::array<std::vector<cv::KeyPoint>, kNumLayers> keypoints;
    std::array<cv::Mat, kNumLayers> descriptors;
};

} // namespace psv

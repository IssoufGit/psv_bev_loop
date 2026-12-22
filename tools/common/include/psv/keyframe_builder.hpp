// Turns a stream of scans into keyframes (local maps). The same builder is used by
// psv_extract for training and for evaluation, so both see identical BEV inputs.
//
// The rule, with the default KeyframeParams (spacing s = 1 m, N = 25 scans, overlap K = 12):
//  1. A scan is "used" if the sensor moved at least s metres since the last used scan (the
//     first scan is always used). This makes keyframes independent of the driving speed.
//  2. Used scans are collected in a window. When the window holds N scans, a local map is
//     built from them and the window keeps only its last K scans. So consecutive keyframes
//     share K scans, and a new keyframe appears every N - K = 13 used scans (about 13 m).
//  3. The local map is every point of the N scans, transformed to the world frame and then
//     shifted so that the reference scan (the median one, index N/2 in the window) is at
//     the origin. Only translation is removed: the axes stay aligned with the world frame.
// Points at exactly (0, 0, 0) in the sensor frame (no return) and non-finite points are
// dropped.
#pragma once

#include "psv/keyframe.hpp"
#include "psv/params.hpp"
#include "psv/scan_source.hpp"

#include <deque>

namespace psv {

/// A keyframe's local map: its info and points.
struct LocalMap {
    KeyframeInfo info;
    Cloud::Ptr cloud; ///< points relative to the reference scan position (world-aligned axes)
};

/// Merges consecutive scans into keyframes (local maps); see KeyframeParams.
class KeyframeBuilder {
public:
    explicit KeyframeBuilder(const KeyframeParams& params);

    /// Feed the next scan (in recording order). Returns true if a new local map is ready;
    /// get it with takeLocalMap() before adding more scans.
    bool addScan(const Scan& scan);

    /// The local map announced by addScan.
    LocalMap takeLocalMap();

    /// Number of scans used so far (see KeyframeParams::scan_spacing).
    std::size_t usedScans() const {
        return used_scans_;
    }

private:
    struct WindowEntry {
        std::size_t index;
        double timestamp;
        Eigen::Isometry3d pose;
        Cloud::Ptr world_cloud;
    };

    KeyframeParams params_;
    std::deque<WindowEntry> window_;
    bool have_last_ = false;
    Eigen::Vector3d last_position_ = Eigen::Vector3d::Zero();
    std::size_t used_scans_ = 0;
    int next_id_ = 0;
    bool ready_ = false;
    LocalMap ready_map_;
};

/// p_world = pose * p_sensor for every valid point (drops (0,0,0) and non-finite points).
Cloud::Ptr transformToWorld(const Cloud& sensor_cloud, const Eigen::Isometry3d& pose);

} // namespace psv

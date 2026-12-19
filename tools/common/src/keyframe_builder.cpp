#include "psv/keyframe_builder.hpp"

#include <cmath>
#include <stdexcept>

namespace psv {

Cloud::Ptr transformToWorld(const Cloud& in, const Eigen::Isometry3d& pose) {
    // Computed in double precision, stored as float.
    const Eigen::Matrix4d T = pose.matrix();
    Cloud::Ptr out(new Cloud);
    out->reserve(in.size());
    for (const auto& p : in.points) {
        if (p.x == 0.0f && p.y == 0.0f && p.z == 0.0f)
            continue; // no return
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            continue;
        Point q;
        q.x = static_cast<float>(T(0, 0) * p.x + T(0, 1) * p.y + T(0, 2) * p.z + T(0, 3));
        q.y = static_cast<float>(T(1, 0) * p.x + T(1, 1) * p.y + T(1, 2) * p.z + T(1, 3));
        q.z = static_cast<float>(T(2, 0) * p.x + T(2, 1) * p.y + T(2, 2) * p.z + T(2, 3));
        out->push_back(q);
    }
    return out;
}

KeyframeBuilder::KeyframeBuilder(const KeyframeParams& params)
    : params_(params) {
    if (params_.scans_per_keyframe < 1 || params_.overlap_scans < 0 ||
        params_.overlap_scans >= params_.scans_per_keyframe)
        throw std::invalid_argument("KeyframeBuilder: need 0 <= overlap_scans < scans_per_keyframe");
}

bool KeyframeBuilder::addScan(const Scan& scan) {
    if (ready_)
        throw std::logic_error("KeyframeBuilder: call takeLocalMap() before adding more scans");
    if (!scan.cloud)
        throw std::invalid_argument("KeyframeBuilder: scan without cloud");

    // 1. Use the scan only if we moved far enough since the last used scan.
    const Eigen::Vector3d position = scan.pose.translation();
    if (have_last_ && (last_position_ - position).norm() < params_.scan_spacing)
        return false;
    have_last_ = true;
    last_position_ = position;
    ++used_scans_;

    window_.push_back({scan.index, scan.timestamp, scan.pose, transformToWorld(*scan.cloud, scan.pose)});
    if (static_cast<int>(window_.size()) < params_.scans_per_keyframe)
        return false;

    // 2.-3. Build the local map around the median scan, removing only its translation.
    const WindowEntry& ref = window_[window_.size() / 2];
    const Eigen::Vector3d t = ref.pose.translation();
    Cloud::Ptr local(new Cloud);
    std::size_t total = 0;
    for (const auto& e : window_)
        total += e.world_cloud->size();
    local->reserve(total);
    for (const auto& e : window_) {
        for (const auto& p : e.world_cloud->points) {
            Point q;
            q.x = static_cast<float>(static_cast<double>(p.x) - t.x());
            q.y = static_cast<float>(static_cast<double>(p.y) - t.y());
            q.z = static_cast<float>(static_cast<double>(p.z) - t.z());
            local->push_back(q);
        }
    }

    ready_map_.info.id = next_id_++;
    ready_map_.info.timestamp = ref.timestamp;
    ready_map_.info.pose = ref.pose;
    ready_map_.info.first_scan = window_.front().index;
    ready_map_.info.median_scan = ref.index;
    ready_map_.info.last_scan = window_.back().index;
    ready_map_.cloud = local;
    ready_ = true;

    const std::size_t drop = window_.size() - static_cast<std::size_t>(params_.overlap_scans);
    window_.erase(window_.begin(), window_.begin() + static_cast<std::ptrdiff_t>(drop));
    return true;
}

LocalMap KeyframeBuilder::takeLocalMap() {
    if (!ready_)
        throw std::logic_error("KeyframeBuilder: no local map ready");
    ready_ = false;
    LocalMap out = std::move(ready_map_);
    ready_map_ = LocalMap();
    return out;
}

} // namespace psv

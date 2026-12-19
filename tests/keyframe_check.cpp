// Checks the keyframe builder rule, the Detector wrapper (features + geometric verification)
// and the feature file round trip.
#include "psv/detector.hpp"
#include "psv/feature_io.hpp"
#include "psv/keyframe_builder.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>

namespace fs = std::filesystem;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

// A synthetic forest patch: ground, tree trunks and foliage blobs at several heights.
psv::Cloud::Ptr syntheticForest(unsigned seed, float half_size) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-half_size, half_size);
    std::normal_distribution<float> n(0.0f, 1.0f);
    psv::Cloud::Ptr c(new psv::Cloud);
    for (int i = 0; i < 150000; ++i)
        c->push_back(psv::Point(u(rng), u(rng), 0.03f * n(rng)));
    for (int t = 0; t < 150; ++t) {
        const float cx = u(rng), cy = u(rng), r = 0.15f + 0.05f * std::abs(n(rng));
        for (int k = 0; k < 600; ++k) {
            const float a = 6.2832f * static_cast<float>(k % 30) / 30.0f;
            c->push_back(psv::Point(cx + r * std::cos(a), cy + r * std::sin(a), 3.0f * (k / 30) / 20.0f));
        }
        for (int b = 0; b < 3; ++b) { // foliage blobs at different heights
            const float bz = 0.8f + 0.7f * b, bx = cx + 0.8f * n(rng), by = cy + 0.8f * n(rng);
            for (int k = 0; k < 300; ++k)
                c->push_back(psv::Point(bx + 0.35f * n(rng), by + 0.35f * n(rng), bz + 0.2f * n(rng)));
        }
    }
    return c;
}

psv::Cloud::Ptr shifted(const psv::Cloud& in, float dx, float dy) {
    psv::Cloud::Ptr out(new psv::Cloud(in));
    for (auto& p : out->points) {
        p.x += dx;
        p.y += dy;
    }
    return out;
}

void testBuilder() {
    psv::KeyframeParams kp; // 1 m spacing, 25 scans, overlap 12
    psv::KeyframeBuilder builder(kp);
    std::vector<psv::LocalMap> maps;
    for (std::size_t i = 0; i < 200; ++i) {
        psv::Scan s;
        s.index = i;
        s.timestamp = 0.1 * static_cast<double>(i);
        s.pose.translation() = Eigen::Vector3d(0.5 * static_cast<double>(i), 0, 0); // 0.5 m per scan
        s.cloud.reset(new psv::Cloud);
        s.cloud->push_back(psv::Point(1, 0, 0)); // one real point 1 m ahead
        s.cloud->push_back(psv::Point(0, 0, 0)); // "no return", must be dropped
        if (builder.addScan(s))
            maps.push_back(builder.takeLocalMap());
    }
    // Used scans: 0, 2, 4, ... (every 1 m). First keyframe after 25 used scans.
    check(builder.usedScans() == 100, "used every other scan");
    check(maps.size() >= 2, "at least two keyframes");
    if (maps.size() < 2)
        return;
    const auto& k0 = maps[0].info;
    check(k0.id == 0 && k0.first_scan == 0 && k0.median_scan == 24 && k0.last_scan == 48,
          "keyframe 0 covers scans 0..48, median 24");
    check(maps[0].cloud->size() == 25, "zero points dropped, one point per used scan");
    // Points relative to the median scan (x = 12 m): scan 0's point is at world x = 1 -> -11.
    check(std::abs(maps[0].cloud->points[0].x - (-11.0f)) < 1e-5f, "local map centred on median scan");
    const auto& k1 = maps[1].info;
    check(k1.first_scan == 26 && k1.median_scan == 50 && k1.last_scan == 74,
          "keyframe 1 starts 13 used scans later (overlap 12)");
}

void testDetectorAndIo() {
    psv::Params p;
    p.bev.max_range = 30.0f; // small images keep the test fast
    psv::Detector detector(p);

    const auto forest = syntheticForest(7, 28.0f);
    const auto f0 = detector.computeFeatures(forest);
    for (int l = 0; l < psv::kNumLayers; ++l) {
        std::cout << "  layer " << l << ": " << f0.keypoints[l].size() << " keypoints, BEV " << f0.bev[l].cols
                  << "x" << f0.bev[l].rows << "\n";
        check(f0.bev[l].cols == 200 && f0.bev[l].rows == 200, "BEV size = 2*max_range/grid_step");
        check(f0.keypoints[l].size() > 50, "layer has keypoints");
        check(static_cast<int>(f0.keypoints[l].size()) == f0.descriptors[l].rows, "one descriptor per keypoint");
    }

    // Same place seen from a map centred 3 m further along x: query points are shifted by -3 m.
    const auto f1 = detector.computeFeatures(shifted(*forest, -3.0f, 0.0f));
    const auto v = detector.verify(f1, f0);
    check(v.has_value(), "verification accepts the same place");
    if (v) {
        std::cout << "  verify: inliers=" << v->inliers << " dx=" << v->dx << " dy=" << v->dy
                  << " yaw=" << v->yaw_deg << "\n";
        // p_candidate = p_query + (3, 0): expect dx ~ +3, dy ~ 0, yaw ~ 0
        check(std::abs(v->dx - 3.0f) < 0.6f && std::abs(v->dy) < 0.6f && std::abs(v->yaw_deg) < 2.0f,
              "estimated transform matches the 3 m shift");
    }
    const auto other = detector.computeFeatures(syntheticForest(99, 28.0f));
    check(!detector.verify(other, f0).has_value(), "verification rejects a different place");

    // Feature file round trip
    const fs::path dir = fs::temp_directory_path() / "psv_keyframe_check";
    fs::remove_all(dir);
    fs::create_directories(dir);
    psv::saveFeatures((dir / psv::featureFileName(0)).string(), f0);
    const auto loaded = psv::loadFeatures((dir / psv::featureFileName(0)).string());
    for (int l = 0; l < psv::kNumLayers; ++l) {
        check(loaded.keypoints[l].size() == f0.keypoints[l].size(), "keypoints round trip");
        check(cv::norm(loaded.descriptors[l], f0.descriptors[l], cv::NORM_HAMMING) == 0, "descriptors round trip");
        check(loaded.keypoints[l][0].pt == f0.keypoints[l][0].pt, "keypoint position round trip");
    }
    psv::KeyframeInfo k;
    k.id = 0;
    k.timestamp = 1564718964.123456789;
    k.pose.translation() = Eigen::Vector3d(1.5, -2.25, 0.125);
    k.pose.linear() = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    k.first_scan = 3;
    k.median_scan = 15;
    k.last_scan = 27;
    psv::writeKeyframesCsv((dir / "keyframes.csv").string(), {k});
    const auto ks = psv::readKeyframesCsv((dir / "keyframes.csv").string());
    check(ks.size() == 1 && ks[0].median_scan == 15 && (ks[0].pose.translation() - k.pose.translation()).norm() < 1e-6 &&
              (ks[0].pose.linear() - k.pose.linear()).norm() < 1e-6,
          "keyframes.csv round trip");
    fs::remove_all(dir);
}

} // namespace

int main() {
    testBuilder();
    testDetectorAndIo();
    std::cout << (failures == 0 ? "keyframe_check: OK\n" : "keyframe_check: FAILED\n");
    return failures == 0 ? 0 : 1;
}

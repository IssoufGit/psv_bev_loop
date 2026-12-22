#include "psv/params.hpp"

#include <opencv2/core.hpp>

#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace psv {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("config: " + msg);
}

// Reject keys we do not know, so that a typo does not silently fall back to a default.
void checkKeys(const cv::FileNode& section, const std::string& section_name,
               const std::set<std::string>& known) {
    if (section.empty())
        return;
    if (!section.isMap())
        fail("'" + section_name + "' must be a map of key: value");
    for (auto it = section.begin(); it != section.end(); ++it) {
        const std::string key = (*it).name();
        if (!known.count(key))
            fail("unknown key '" + section_name + "." + key + "'");
    }
}

template <typename T>
void read(const cv::FileNode& section, const char* key, T& value) {
    const cv::FileNode node = section[key];
    if (node.empty() || node.isNone())
        return; // keep the default
    if (!node.isReal() && !node.isInt())
        fail(std::string("'") + key + "' must be a number");
    if constexpr (std::is_integral_v<T>)
        value = static_cast<T>(static_cast<int>(node));
    else
        value = static_cast<T>(static_cast<double>(node));
}

// YAML booleans: true/false (cv::FileStorage returns them as strings) or 1/0.
void readBool(const cv::FileNode& section, const char* key, bool& value) {
    const cv::FileNode node = section[key];
    if (node.empty() || node.isNone())
        return; // keep the default
    if (node.isInt()) {
        const int v = static_cast<int>(node);
        if (v == 0 || v == 1) {
            value = v == 1;
            return;
        }
    } else if (node.isString()) {
        const std::string v = static_cast<std::string>(node);
        if (v == "true" || v == "false") {
            value = v == "true";
            return;
        }
    }
    fail(std::string("'") + key + "' must be true or false");
}

} // namespace

void validateParams(const Params& p) {
    const auto positive = [](double v, const char* name) {
        if (!(v > 0.0))
            fail(std::string(name) + " must be > 0");
    };
    positive(p.bev.grid_step, "bev.grid_step");
    positive(p.bev.max_range, "bev.max_range");
    positive(p.bev.layer_coarse_step, "bev.layer_coarse_step");
    if (p.bev.orb_features < 1)
        fail("bev.orb_features must be >= 1");
    for (float h : p.bev.layer_heights)
        positive(h, "bev.layer_heights[i]");
    positive(p.verification.ransac_inlier_dist, "verification.ransac_inlier_dist");
    positive(p.verification.layer_angle_tol_deg, "verification.layer_angle_tol_deg");
    positive(p.verification.layer_dist_tol, "verification.layer_dist_tol");
    if (p.verification.ransac_min_inliers < 0)
        fail("verification.ransac_min_inliers must be >= 0");
    if (p.verification.hbst_hamming_threshold < 0 || p.verification.hbst_hamming_threshold > 256)
        fail("verification.hbst_hamming_threshold must be in [0, 256]");
    if (p.verification.ransac_iterations < 1 || p.verification.ransac_iterations > 100000)
        fail("verification.ransac_iterations must be in [1, 100000]");
    if (p.keyframes.scan_spacing < 0.0)
        fail("keyframes.scan_spacing must be >= 0");
    if (p.keyframes.scans_per_keyframe < 1)
        fail("keyframes.scans_per_keyframe must be >= 1");
    if (p.keyframes.overlap_scans < 0 || p.keyframes.overlap_scans >= p.keyframes.scans_per_keyframe)
        fail("keyframes.overlap_scans must be in [0, scans_per_keyframe)");
    if (p.evaluation.exclusion_window < 0)
        fail("evaluation.exclusion_window must be >= 0");
    positive(p.evaluation.distance_threshold, "evaluation.distance_threshold");
    if (p.evaluation.inlier_threshold_count < 1)
        fail("evaluation.inlier_threshold_count must be >= 1");
    if (p.evaluation.inlier_threshold_max < p.evaluation.inlier_threshold_min)
        fail("evaluation.inlier_threshold_max must be >= inlier_threshold_min");
}

Params loadParams(const std::string& path) {
    cv::FileStorage fs;
    try {
        fs.open(path, cv::FileStorage::READ);
    } catch (const cv::Exception& e) {
        fail("cannot parse '" + path + "' (the file must start with '%YAML 1.0' and '---'): " + e.what());
    }
    if (!fs.isOpened())
        fail("cannot open '" + path + "'");

    checkKeys(fs.root(), "<top level>", {"bev", "verification", "keyframes", "evaluation"});

    Params p;
    const cv::FileNode bev = fs["bev"];
    checkKeys(bev, "bev", {"grid_step", "max_range", "layer_heights", "layer_coarse_step", "orb_features"});
    read(bev, "grid_step", p.bev.grid_step);
    read(bev, "max_range", p.bev.max_range);
    read(bev, "layer_coarse_step", p.bev.layer_coarse_step);
    read(bev, "orb_features", p.bev.orb_features);
    const cv::FileNode heights = bev["layer_heights"];
    if (!heights.empty()) {
        if (!heights.isSeq() || heights.size() != static_cast<size_t>(kNumLayers))
            fail("bev.layer_heights must be a list of " + std::to_string(kNumLayers) + " numbers");
        for (int i = 0; i < kNumLayers; ++i)
            p.bev.layer_heights[i] = static_cast<float>(static_cast<double>(heights[i]));
    }

    const cv::FileNode ver = fs["verification"];
    checkKeys(ver, "verification",
              {"ransac_min_inliers", "ransac_inlier_dist", "layer_angle_tol_deg", "layer_dist_tol",
               "hbst_hamming_threshold", "prune_matches", "cross_check_matches", "ransac_iterations"});
    read(ver, "ransac_min_inliers", p.verification.ransac_min_inliers);
    read(ver, "ransac_inlier_dist", p.verification.ransac_inlier_dist);
    read(ver, "layer_angle_tol_deg", p.verification.layer_angle_tol_deg);
    read(ver, "layer_dist_tol", p.verification.layer_dist_tol);
    read(ver, "hbst_hamming_threshold", p.verification.hbst_hamming_threshold);
    read(ver, "ransac_iterations", p.verification.ransac_iterations);
    readBool(ver, "prune_matches", p.verification.prune_matches);
    readBool(ver, "cross_check_matches", p.verification.cross_check_matches);

    const cv::FileNode kf = fs["keyframes"];
    checkKeys(kf, "keyframes", {"scan_spacing", "scans_per_keyframe", "overlap_scans"});
    read(kf, "scan_spacing", p.keyframes.scan_spacing);
    read(kf, "scans_per_keyframe", p.keyframes.scans_per_keyframe);
    read(kf, "overlap_scans", p.keyframes.overlap_scans);

    const cv::FileNode ev = fs["evaluation"];
    checkKeys(ev, "evaluation",
              {"exclusion_window", "distance_threshold", "inlier_threshold_min", "inlier_threshold_max",
               "inlier_threshold_count"});
    read(ev, "exclusion_window", p.evaluation.exclusion_window);
    read(ev, "distance_threshold", p.evaluation.distance_threshold);
    read(ev, "inlier_threshold_min", p.evaluation.inlier_threshold_min);
    read(ev, "inlier_threshold_max", p.evaluation.inlier_threshold_max);
    read(ev, "inlier_threshold_count", p.evaluation.inlier_threshold_count);

    validateParams(p);
    return p;
}

void saveParams(const Params& p, const std::string& path) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write '" + path + "'");
    out << std::setprecision(9);
    out << "%YAML 1.0\n---\n";
    out << "bev:\n";
    out << "  grid_step: " << p.bev.grid_step << "\n";
    out << "  max_range: " << p.bev.max_range << "\n";
    out << "  layer_heights: [" << p.bev.layer_heights[0] << ", " << p.bev.layer_heights[1] << ", "
        << p.bev.layer_heights[2] << "]\n";
    out << "  layer_coarse_step: " << p.bev.layer_coarse_step << "\n";
    out << "  orb_features: " << p.bev.orb_features << "\n";
    out << "verification:\n";
    out << "  ransac_min_inliers: " << p.verification.ransac_min_inliers << "\n";
    out << "  ransac_inlier_dist: " << p.verification.ransac_inlier_dist << "\n";
    out << "  layer_angle_tol_deg: " << p.verification.layer_angle_tol_deg << "\n";
    out << "  layer_dist_tol: " << p.verification.layer_dist_tol << "\n";
    out << "  hbst_hamming_threshold: " << p.verification.hbst_hamming_threshold << "\n";
    out << "  ransac_iterations: " << p.verification.ransac_iterations << "\n";
    out << "  prune_matches: " << (p.verification.prune_matches ? "true" : "false") << "\n";
    out << "  cross_check_matches: " << (p.verification.cross_check_matches ? "true" : "false") << "\n";
    out << "keyframes:\n";
    out << "  scan_spacing: " << p.keyframes.scan_spacing << "\n";
    out << "  scans_per_keyframe: " << p.keyframes.scans_per_keyframe << "\n";
    out << "  overlap_scans: " << p.keyframes.overlap_scans << "\n";
    out << "evaluation:\n";
    out << "  exclusion_window: " << p.evaluation.exclusion_window << "\n";
    out << "  distance_threshold: " << p.evaluation.distance_threshold << "\n";
    out << "  inlier_threshold_min: " << p.evaluation.inlier_threshold_min << "\n";
    out << "  inlier_threshold_max: " << p.evaluation.inlier_threshold_max << "\n";
    out << "  inlier_threshold_count: " << p.evaluation.inlier_threshold_count << "\n";
}

} // namespace psv

// Parameters shared by all psv_bev_loop tools, loaded from one YAML file
// (config/psv_config.yaml). Every output folder gets a copy of the parameters that
// produced it, so results can always be traced back to their settings.
#pragma once

#include <array>
#include <string>

namespace psv {

constexpr int kNumLayers = 3; ///< Number of layers; must equal NUM_LAYERS in psv_bev_loop.hpp

/// BEV image construction (section bev of the config file). Mirrors the image-related fields
/// of `Config` in include/psv_bev_loop.hpp (same defaults).
struct BevParams {
    float grid_step = 0.30f;  ///< [m] pixel size; image side = 2 * max_range / grid_step pixels
    float max_range = 100.0f; ///< [m] points with |x| or |y| larger than this are ignored
    /// [m] thickness of each layer (Config::hRef). Layers are stacked upward from the
    /// lowest point of each coarse cell: layer 0 = [zmin, zmin + h0), layer 1 = [.., + h1), ...
    std::array<float, kNumLayers> layer_heights = {0.5f, 1.0f, 1.0f};
    float layer_coarse_step = 1.5f; ///< [m] cell size used to find the local ground height (zmin)
    int orb_features = 500;         ///< max ORB keypoints per layer image (Config::num_orb_features)
};

/// Geometric verification of a loop candidate (section verification). Mirrors the remaining
/// fields of `Config`.
struct VerificationParams {
    int ransac_min_inliers = 2;      ///< a layer needs more inliers than this (Config::ransacNumInliers)
    float ransac_inlier_dist = 1.5f; ///< [m] RANSAC inlier distance (Config::inlierDistThSq = d^2)
    float layer_angle_tol_deg = 9.74f; ///< [deg] max yaw difference between layer poses (Config::angleTh)
    float layer_dist_tol = 1.25f;     ///< [m] max translation difference between layer poses (Config::distTh)
    int hbst_hamming_threshold = 50; ///< max Hamming distance for HBST matches
    /// keep only matches with distance <= (d_min+d_max)/2 (Config::prune_matches)
    bool prune_matches = false;
    bool cross_check_matches = false; ///< mutual nearest-neighbour matches only (Config::cross_check_matches)
    int ransac_iterations = 210;      ///< RANSAC iterations per layer (Config::ransac_iterations)
};

/// How consecutive scans are merged into one keyframe (section keyframes).
struct KeyframeParams {
    double scan_spacing = 1.0;  ///< [m] a scan is used only if it is this far from the last used scan
    int scans_per_keyframe = 25; ///< number of used scans merged into one local map
    int overlap_scans = 12;      ///< used scans shared by two consecutive keyframes
};

/// Ground truth and precision-recall settings (section evaluation).
struct EvalParams {
    /// A candidate j for query q is only considered if q - j > exclusion_window
    /// (keyframe indices). Avoids "detecting" the keyframes just before q.
    int exclusion_window = 5;
    double distance_threshold = 25.0; ///< [m] a detection is correct if the keyframes are closer than this
    // Sweep of the minimum number of inliers used to draw the precision-recall curve.
    int inlier_threshold_min = 6;    ///< first summed-inlier threshold of the sweep
    int inlier_threshold_max = 300;  ///< last threshold of the sweep
    int inlier_threshold_count = 50; ///< number of thresholds
};

/// All parameters (config/psv_config.yaml).
struct Params {
    BevParams bev;                   ///< section bev
    VerificationParams verification; ///< section verification
    KeyframeParams keyframes;        ///< section keyframes
    EvalParams evaluation;           ///< section evaluation
};

/// Load parameters from a YAML file. Keys that are missing keep their default value;
/// unknown keys are an error (to catch typos). Throws std::runtime_error.
Params loadParams(const std::string& path);

/// Write all parameters as YAML (readable by loadParams, OpenCV and PyYAML).
void saveParams(const Params& params, const std::string& path);

/// Throws std::runtime_error with a readable message if a value is out of range.
void validateParams(const Params& params);

} // namespace psv

// Checks that config/psv_config.yaml matches the built-in defaults, that a file with only
// some keys keeps the defaults for the others, that saveParams / loadParams round-trip, and
// that typos and bad values are rejected.
#include "psv/params.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

bool same(const psv::Params& a, const psv::Params& b) {
    return a.bev.grid_step == b.bev.grid_step && a.bev.max_range == b.bev.max_range &&
           a.bev.layer_heights == b.bev.layer_heights && a.bev.layer_coarse_step == b.bev.layer_coarse_step &&
           a.verification.ransac_min_inliers == b.verification.ransac_min_inliers &&
           a.verification.ransac_inlier_dist == b.verification.ransac_inlier_dist &&
           a.verification.layer_angle_tol_deg == b.verification.layer_angle_tol_deg &&
           a.verification.layer_dist_tol == b.verification.layer_dist_tol &&
           a.verification.hbst_hamming_threshold == b.verification.hbst_hamming_threshold &&
           a.verification.prune_matches == b.verification.prune_matches &&
           a.verification.cross_check_matches == b.verification.cross_check_matches &&
           a.verification.ransac_iterations == b.verification.ransac_iterations &&
           a.bev.orb_features == b.bev.orb_features &&
           a.keyframes.scan_spacing == b.keyframes.scan_spacing &&
           a.keyframes.scans_per_keyframe == b.keyframes.scans_per_keyframe &&
           a.keyframes.overlap_scans == b.keyframes.overlap_scans &&
           a.evaluation.exclusion_window == b.evaluation.exclusion_window &&
           a.evaluation.distance_threshold == b.evaluation.distance_threshold &&
           a.evaluation.inlier_threshold_min == b.evaluation.inlier_threshold_min &&
           a.evaluation.inlier_threshold_max == b.evaluation.inlier_threshold_max &&
           a.evaluation.inlier_threshold_count == b.evaluation.inlier_threshold_count;
}

bool throws(const std::string& yaml) {
    const std::string path = "params_check_tmp.yaml";
    std::ofstream(path) << "%YAML 1.0\n---\n" << yaml;
    try {
        psv::loadParams(path);
    } catch (const std::runtime_error& e) {
        std::cout << "  rejected as expected: " << e.what() << "\n";
        std::remove(path.c_str());
        return true;
    }
    std::remove(path.c_str());
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <config/psv_config.yaml>\n";
        return 2;
    }
    const psv::Params defaults;
    const psv::Params from_file = psv::loadParams(argv[1]);
    check(same(defaults, from_file), "config/psv_config.yaml differs from the built-in defaults");

    { // a file with one key: everything else keeps its default
        std::ofstream("params_check_partial.yaml") << "%YAML 1.0\n---\nverification:\n  ransac_min_inliers: 20\n";
        psv::Params expected = defaults;
        expected.verification.ransac_min_inliers = 20;
        check(same(expected, psv::loadParams("params_check_partial.yaml")), "partial file keeps the other defaults");
        std::remove("params_check_partial.yaml");
    }

    psv::Params modified;
    modified.bev.max_range = 50.0f;
    modified.bev.layer_heights = {0.5f, 1.5f, 2.5f};
    modified.keyframes.scans_per_keyframe = 10;
    modified.keyframes.overlap_scans = 4;
    modified.evaluation.distance_threshold = 20.0;
    modified.verification.prune_matches = true;
    modified.verification.cross_check_matches = true;
    modified.bev.orb_features = 1000;
    modified.verification.ransac_iterations = 49;
    psv::saveParams(modified, "params_check_roundtrip.yaml");
    check(same(modified, psv::loadParams("params_check_roundtrip.yaml")), "save/load round trip");
    std::remove("params_check_roundtrip.yaml");

    check(throws("bev:\n  grid_stp: 0.3\n"), "typo in key is rejected");
    check(throws("bev:\n  layer_heights: [0.5, 1.0]\n"), "wrong number of layers is rejected");
    check(throws("keyframes:\n  scans_per_keyframe: 10\n  overlap_scans: 10\n"), "bad overlap is rejected");
    check(throws("bev:\n  grid_step: abc\n"), "non-numeric value is rejected");
    check(throws("verification:\n  prune_matches: maybe\n"), "non-boolean prune_matches is rejected");
    check(throws("bev:\n  orb_features: 0\n"), "orb_features < 1 is rejected");
    check(throws("verification:\n  ransac_iterations: 0\n"), "ransac_iterations < 1 is rejected");

    std::cout << (failures == 0 ? "params_check: OK\n" : "params_check: FAILED\n");
    return failures == 0 ? 0 : 1;
}

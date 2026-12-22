// The header's Config (include/psv_bev_loop.hpp) built from Params: how the values of the
// config file reach the algorithm. Used by detector.cpp and by the Python module.
#pragma once

#include "psv_bev_loop.hpp"

#include "psv/params.hpp"

static_assert(NUM_LAYERS == psv::kNumLayers, "psv::kNumLayers must match NUM_LAYERS in psv_bev_loop.hpp");

namespace psv {

/// The header's Config built from Params, as the tools and the Python pipeline use it.
inline Config toHeaderConfig(const Params& p) {
    Config c; // keeps the header defaults for fields we do not expose (e.g. trainframes_min)
    c.grid_step = p.bev.grid_step;
    c.max_range = p.bev.max_range;
    for (int i = 0; i < kNumLayers; ++i)
        c.hRef[i] = p.bev.layer_heights[i];
    c.layer_coarse_step = p.bev.layer_coarse_step;
    c.num_orb_features = p.bev.orb_features;
    c.ransacNumInliers = static_cast<size_t>(p.verification.ransac_min_inliers);
    c.inlierDistThSq = p.verification.ransac_inlier_dist * p.verification.ransac_inlier_dist;
    c.angleTh = p.verification.layer_angle_tol_deg;
    c.distTh = p.verification.layer_dist_tol;
    c.hamming_distance_threshold = p.verification.hbst_hamming_threshold;
    c.prune_matches = p.verification.prune_matches;
    c.cross_check_matches = p.verification.cross_check_matches;
    c.ransac_iterations = p.verification.ransac_iterations;
    return c;
}

} // namespace psv

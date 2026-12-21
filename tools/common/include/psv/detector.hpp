// Thin wrapper around PSV_BEV_LOOP (include/psv_bev_loop.hpp) for the tools.
//
// Only detector.cpp includes psv_bev_loop.hpp (through psv/header_config.hpp), which keeps the
// tools' build fast; everything else uses this interface. No algorithm is re-implemented here: every call forwards to the
// header.
#pragma once

#include "psv/keyframe.hpp"
#include "psv/params.hpp"
#include "psv/scan_source.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace psv {

// Result of the geometric verification between a query and a candidate keyframe.
struct Verification {
    int inliers = 0;    // total RANSAC inliers of the (at least two) consistent layers
    float dx = 0.0f;    // [m] 2D rigid transform estimated from the BEV keypoints
    float dy = 0.0f;    // [m]
    float yaw_deg = 0.0f; // [deg]
};

class Detector {
public:
    explicit Detector(const Params& params);
    ~Detector();
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    // BEV layers (surface variation) and ORB features of a local map.
    // (PSV_BEV_LOOP::buildLayeredClouds, computeSurfaceVariationSingleLayer,
    //  computeOrbFromSurfaceVariation)
    KeyframeFeatures computeFeatures(const Cloud::Ptr& local_map) const;

    // --- DBoW candidate search ------------------------------------------------------------
    void loadVocabulary(const std::string& path);              // PSV_BEV_LOOP::loadVocab
    void addToDatabase(const KeyframeFeatures& features);      // entry id = number of earlier adds
    // Up to 20 database entries most similar to `features`, among ids <= max_id.
    std::vector<int> queryDatabase(const KeyframeFeatures& features, int max_id); // queryLoop

    // --- HBST candidate search ------------------------------------------------------------
    // Matches against all keyframes added before, then adds this one with identifier `id`.
    // Returns up to 20 candidate ids (ids within 5 of `id` are excluded by the header).
    std::vector<int> hbstMatchAndAdd(int id, const KeyframeFeatures& features); // loop_closing_hbst

    // --- Geometric verification (PSV_BEV_LOOP::geometricVerification) -----------------------
    std::optional<Verification> verify(const KeyframeFeatures& query, const KeyframeFeatures& candidate) const;

    // The same verification, and for each layer an image of its RANSAC inlier matches: the query
    // BEV image on the left, the candidate's on the right. An image is left empty if one of the
    // two BEV images is missing. (PSV_BEV_LOOP::geometricVerificationAndDraw)
    std::optional<Verification> verifyAndDraw(const KeyframeFeatures& query, const KeyframeFeatures& candidate,
                                              std::array<cv::Mat, kNumLayers>& match_images) const;

    // Empty the DBoW database and the HBST tree (the vocabulary stays loaded).
    void clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace psv

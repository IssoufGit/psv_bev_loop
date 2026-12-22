// Loop detection over an extracted sequence: every keyframe is used as a query against the
// earlier keyframes. Writes/reads detections.csv.
#pragma once

#include "psv/detector.hpp"
#include "psv/keyframe.hpp"
#include "psv/log.hpp"
#include "psv/params.hpp"

#include <string>
#include <vector>

namespace psv {

enum class Backend { DBoW, HBST };
Backend parseBackend(const std::string& name); ///< "dbow" | "hbst"
std::string backendName(Backend b);

/// The best verified candidate of one query (only queries with an accepted candidate).
struct Detection {
    int query = -1;     ///< query keyframe
    int match = -1;     ///< the earlier keyframe it matched
    int inliers = 0;    ///< summed RANSAC inliers (see Verification)
    float dx = 0;       ///< [m] estimated 2D transform (see Verification)
    float dy = 0;       ///< [m]
    float yaw_deg = 0;  ///< [deg]
};

/// Time spent on one query.
struct QueryTiming {
    int query = -1;
    int candidates = 0;     ///< candidates returned by the search (before verification)
    double search_ms = 0.0; ///< DBoW query or HBST match-and-add
    double verify_ms = 0.0; ///< geometric verification of all candidates
};

/// The output of detectLoops.
struct DetectionResult {
    std::vector<Detection> detections; ///< sorted by query
    std::vector<QueryTiming> timings;  ///< one per keyframe, sorted by query
};

/// Runs the search + verification for every keyframe.
///  - DBoW: all keyframes are added to the database first. Query q is matched against ids
///    <= q - W (W = exclusion_window); up to 20 candidates are verified.
///  - HBST: keyframes are matched and added one by one, in order (the HBST tree only knows
///    earlier keyframes). The header excludes candidates within 5 of q; we also apply W.
/// Among the verified candidates with q - j > W, the one with the most inliers is kept.
/// `vocabulary` is only used by the DBoW backend. Progress ("50/373 queries") goes to `log`.
DetectionResult detectLoops(Backend backend, const Params& params, const std::vector<KeyframeFeatures>& features,
                            const std::string& vocabulary, const Log& log = {});

void writeDetectionsCsv(const std::string& path, const std::vector<Detection>& detections);
std::vector<Detection> readDetectionsCsv(const std::string& path); ///< Read a detections.csv
void writeTimingsCsv(const std::string& path, const std::vector<QueryTiming>& timings);

} // namespace psv

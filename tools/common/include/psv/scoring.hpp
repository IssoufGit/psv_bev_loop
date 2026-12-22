// Ground truth and precision-recall scoring of loop detections (see docs/evaluation.md).
#pragma once

#include "psv/detection.hpp"
#include "psv/keyframe.hpp"
#include "psv/params.hpp"

#include <string>
#include <vector>

namespace psv {

/// Ground truth of one query keyframe q: is there an earlier keyframe j with q - j > W that is
/// closer than the distance threshold d? (A "revisit".)
struct GroundTruth {
    int query = -1;
    bool has_revisit = false;
    int nearest_kf = -1;          ///< earlier keyframe (q - j > W) closest to q, -1 if none
    double nearest_dist = -1.0;   ///< [m]
};

/// Precision and recall at one summed-inlier threshold.
struct PrPoint {
    int inlier_threshold = 0;
    double distance_threshold = 0.0; ///< [m]
    int tp = 0, fp = 0, fn = 0;
    double precision = 0.0, recall = 0.0, f1 = 0.0;
};

/// The scores of a run.
struct ScoreSummary {
    int keyframes = 0;
    int queries_with_revisit = 0;
    int detections = 0;
    double max_f1 = 0.0;
    int max_f1_threshold = 0;              ///< inlier threshold of max_f1
    double recall_at_full_precision = 0.0; ///< best recall among thresholds with FP = 0 (and TP > 0)
    double average_precision = 0.0;        ///< area under the interpolated precision-recall curve
};

/// The output of scoreDetections.
struct ScoreResult {
    std::vector<GroundTruth> ground_truth; ///< one per keyframe
    std::vector<PrPoint> curve; ///< one per inlier threshold, increasing threshold
    ScoreSummary summary;
};

/// The inlier thresholds of the sweep: `count` integers evenly spaced in [min, max]
/// (rounded).
std::vector<int> inlierThresholds(const EvalParams& p);

/// Ground truth, TP/FP/FN at every inlier threshold, and the summary (docs/evaluation.md).
ScoreResult scoreDetections(const std::vector<KeyframeInfo>& keyframes, const std::vector<Detection>& detections,
                            const EvalParams& params);

void writeGroundTruthCsv(const std::string& path, const std::vector<GroundTruth>& gt);
void writePrCurveCsv(const std::string& path, const std::vector<PrPoint>& curve);
/// summary.yaml: the summary, the evaluation parameters and (optional) timing statistics.
void writeSummaryYaml(const std::string& path, const ScoreResult& result, const EvalParams& params,
                      Backend backend, const std::vector<QueryTiming>* timings);
std::vector<QueryTiming> readTimingsCsv(const std::string& path); ///< Read a timings.csv

} // namespace psv

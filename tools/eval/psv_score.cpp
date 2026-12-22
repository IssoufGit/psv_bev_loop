// psv_score — re-score a psv_eval run with other evaluation settings, without re-running the
// detection (which only depends on the features, the vocabulary and the verification parameters).
#include "psv/cli.hpp"
#include "psv/detection.hpp"
#include "psv/feature_io.hpp"
#include "psv/params.hpp"
#include "psv/scoring.hpp"

#include <opencv2/core.hpp>

#include <filesystem>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;

namespace {

int run(int argc, char** argv) {
    psv::ArgParser args("psv_score", "Recompute ground truth and precision-recall for a psv_eval run.");
    args.addOption("run", "psv_eval output folder", "", true);
    args.addOption("out", "where to write ground_truth.csv, pr_curve.csv, summary.yaml (default: --run)");
    args.addOption("distance", "distance threshold d [m] (default: from the run's config.yaml)");
    args.addOption("window", "exclusion window W [keyframes] (default: from the run's config.yaml)");
    args.setEpilog("example:\n"
                   "  psv_score --run results/Riverside02_dbow --distance 10 --out results/Riverside02_dbow/d10");
    int exit_code = 0;
    if (!args.parse(argc, argv, exit_code))
        return exit_code;

    const fs::path run_dir = args.get("run");
    if (!fs::exists(run_dir / "detections.csv") || !fs::exists(run_dir / "eval_info.yaml"))
        throw std::runtime_error(run_dir.string() + " is not a psv_eval output folder");
    psv::Params params = psv::loadParams((run_dir / "config.yaml").string());

    cv::FileStorage info((run_dir / "eval_info.yaml").string(), cv::FileStorage::READ);
    const std::string features = static_cast<std::string>(info["features"]);
    const psv::Backend backend = psv::parseBackend(static_cast<std::string>(info["backend"]));
    const std::vector<psv::KeyframeInfo> keyframes = psv::readKeyframesCsv((fs::path(features) / "keyframes.csv").string());

    const int detection_window = params.evaluation.exclusion_window;
    if (args.has("distance"))
        params.evaluation.distance_threshold = args.getDouble("distance");
    if (args.has("window"))
        params.evaluation.exclusion_window = args.getInt("window");
    psv::validateParams(params);
    if (params.evaluation.exclusion_window < detection_window)
        std::cerr << "warning: --window " << params.evaluation.exclusion_window
                  << " is smaller than the window used for detection (" << detection_window
                  << "); candidates in between were never searched\n";

    const auto detections = psv::readDetectionsCsv((run_dir / "detections.csv").string());
    const auto timings = psv::readTimingsCsv((run_dir / "timings.csv").string());
    const psv::ScoreResult score = psv::scoreDetections(keyframes, detections, params.evaluation);

    const fs::path out = args.has("out") ? fs::path(args.get("out")) : run_dir;
    fs::create_directories(out);
    psv::writeGroundTruthCsv((out / "ground_truth.csv").string(), score.ground_truth);
    psv::writePrCurveCsv((out / "pr_curve.csv").string(), score.curve);
    psv::writeSummaryYaml((out / "summary.yaml").string(), score, params.evaluation, backend, &timings);

    const auto& sm = score.summary;
    std::cout << std::fixed << std::setprecision(3) << "d = " << params.evaluation.distance_threshold
              << " m, W = " << params.evaluation.exclusion_window << ": "
              << sm.queries_with_revisit << " queries with a revisit, max F1 " << sm.max_f1
              << ", recall at 100% precision " << sm.recall_at_full_precision << ", AP " << sm.average_precision
              << "\nwritten to " << out << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "psv_score: error: " << e.what() << "\n";
        return 1;
    }
}

// psv_score — re-score a psv_eval run with other evaluation settings, without re-running the
// detection (which only depends on the features, the vocabulary and the verification parameters).
#include "psv/cli.hpp"
#include "psv/pipeline.hpp"

#include <iostream>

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

    psv::ScoreOptions options;
    options.run = args.get("run");
    if (args.has("out"))
        options.out = args.get("out");
    if (args.has("distance"))
        options.distance = args.getDouble("distance");
    if (args.has("window"))
        options.window = args.getInt("window");
    psv::scoreRun(options, psv::consoleLog());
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

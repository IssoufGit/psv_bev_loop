// psv_eval — step 3 of the pipeline.
//
// Runs loop detection on an extracted sequence (every keyframe queries the earlier ones) and
// writes the raw results to a run folder:
//   <out>/detections.csv   best verified candidate per query (before any threshold)
//   <out>/timings.csv      per-query search / verification time
//   <out>/ground_truth.csv for each query: is there a revisit, and the nearest earlier keyframe
//   <out>/pr_curve.csv     TP/FP/FN/precision/recall for each inlier threshold
//   <out>/summary.yaml     max F1, recall at 100% precision, average precision, timing
//   <out>/config.yaml      parameters used
//   <out>/eval_info.yaml   inputs, backend, vocabulary, version, date
// Use psv_score to re-score a run with other thresholds without re-running the detection.
#include "psv/cli.hpp"
#include "psv/pipeline.hpp"

#include <iostream>

namespace {

int run(int argc, char** argv) {
    psv::ArgParser args("psv_eval", "Detect loops in an extracted sequence and save the raw detections.");
    args.addOption("features", "psv_extract output folder of the sequence to evaluate", "", true);
    args.addOption("out", "output folder for this run", "", true);
    args.addOption("backend", "candidate search: dbow | hbst", "dbow");
    args.addOption("vocab", "DBoW3 vocabulary (backend dbow)", "vocab/sv_vocab.dbow");
    args.addOption("config", "parameter file; its bev/keyframes sections must match the features "
                             "(default: the config.yaml of --features)");
    args.addFlag("overwrite", "replace the results of an earlier run in --out");
    args.addFlag("quiet", "less progress output");
    args.setEpilog("example:\n"
                   "  psv_eval --features work/Riverside02 --backend dbow --vocab vocab/sv_vocab.dbow \\\n"
                   "      --out results/Riverside02_dbow");
    int exit_code = 0;
    if (!args.parse(argc, argv, exit_code))
        return exit_code;

    psv::EvalOptions options;
    options.features = args.get("features");
    options.out = args.get("out");
    options.backend = args.get("backend");
    options.vocabulary = args.get("vocab");
    if (args.has("config"))
        options.params = psv::loadParams(args.get("config"));
    options.overwrite = args.flag("overwrite");
    options.quiet = args.flag("quiet");
    psv::evaluateSequence(options, psv::consoleLog());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "psv_eval: error: " << e.what() << "\n";
        return 1;
    }
}

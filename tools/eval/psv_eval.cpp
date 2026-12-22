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
#include "psv/detection.hpp"
#include "psv/feature_io.hpp"
#include "psv/params.hpp"
#include "psv/scoring.hpp"

#include <opencv2/core.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;

namespace {

// If <vocab>.yaml exists (written by psv_train_vocab), warn when its BEV parameters differ
// from those of the features: the visual words would then describe different images.
void checkVocabularyParams(const fs::path& vocab, const psv::Params& features_params) {
    fs::path info = vocab;
    info.replace_extension(".yaml");
    if (!fs::exists(info))
        return;
    try {
        cv::FileStorage fs(info.string(), cv::FileStorage::READ);
        const cv::FileNode bev = fs["feature_params"]["bev"];
        if (bev.empty() || !bev.isMap())
            return;
        const auto& b = features_params.bev;
        std::ostringstream diff;
        auto cmp = [&](const char* key, double expected) {
            const cv::FileNode n = bev[key];
            // whole numbers (e.g. max_range: 100, orb_features: 500) are read as integers
            if (!n.empty() && (n.isReal() || n.isInt()) && std::abs(static_cast<double>(n) - expected) > 1e-6)
                diff << " " << key << " " << static_cast<double>(n) << " vs " << expected << ";";
        };
        cmp("grid_step", b.grid_step);
        cmp("max_range", b.max_range);
        cmp("layer_coarse_step", b.layer_coarse_step);
        cmp("orb_features", b.orb_features);
        const cv::FileNode h = bev["layer_heights"];
        if (h.isSeq() && h.size() == psv::kNumLayers)
            for (int i = 0; i < psv::kNumLayers; ++i)
                if (std::abs(static_cast<double>(h[i]) - b.layer_heights[i]) > 1e-6)
                    diff << " layer_heights[" << i << "] " << static_cast<double>(h[i]) << " vs "
                         << b.layer_heights[i] << ";";
        if (!diff.str().empty())
            std::cerr << "warning: the vocabulary was trained with different BEV parameters than the features "
                         "(vocabulary vs features):"
                      << diff.str() << "\n";
    } catch (const cv::Exception&) {
        // a description we cannot parse is not an error
    }
}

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

    const psv::ExtractedSequence seq(args.get("features"));
    psv::Params params = seq.params();
    if (args.has("config")) {
        const psv::Params given = psv::loadParams(args.get("config"));
        std::string diff;
        if (!psv::sameFeatureParams(given, seq.params(), &diff))
            throw std::runtime_error("--config has a different " + diff + " than the features in " +
                                     args.get("features") + "; re-run psv_extract with this config");
        params = given;
    }
    const psv::Backend backend = psv::parseBackend(args.get("backend"));
    const fs::path vocab = args.get("vocab");
    if (backend == psv::Backend::DBoW) {
        if (!fs::exists(vocab))
            throw std::runtime_error("vocabulary not found: " + vocab.string());
        checkVocabularyParams(vocab, params);
    }

    const fs::path out = args.get("out");
    if (fs::exists(out / "detections.csv") && !args.flag("overwrite")) {
        std::cerr << "psv_eval: " << out << " already contains results; use --overwrite to replace them\n";
        return 1;
    }
    fs::create_directories(out);
    psv::saveParams(params, (out / "config.yaml").string());

    std::cout << "loading " << seq.size() << " keyframes from " << seq.root() << "\n";
    std::vector<psv::KeyframeFeatures> features;
    features.reserve(seq.size());
    for (std::size_t i = 0; i < seq.size(); ++i)
        features.push_back(seq.loadFeatures(static_cast<int>(i)));

    std::cout << "detecting loops (backend " << psv::backendName(backend) << ")\n";
    const auto t0 = std::chrono::steady_clock::now();
    const psv::DetectionResult result =
        psv::detectLoops(backend, params, features, vocab.string(), !args.flag("quiet"));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    psv::writeDetectionsCsv((out / "detections.csv").string(), result.detections);
    psv::writeTimingsCsv((out / "timings.csv").string(), result.timings);

    const psv::ScoreResult score =
        psv::scoreDetections(seq.keyframes(), result.detections, params.evaluation);
    psv::writeGroundTruthCsv((out / "ground_truth.csv").string(), score.ground_truth);
    psv::writePrCurveCsv((out / "pr_curve.csv").string(), score.curve);
    psv::writeSummaryYaml((out / "summary.yaml").string(), score, params.evaluation, backend, &result.timings);

    std::ofstream info(out / "eval_info.yaml");
    info << "%YAML 1.0\n---\n"
         << "tool: psv_eval\n"
         << "version: \"" << psv::toolsVersion() << "\"\n"
         << "date: \"" << psv::isoTimeNow() << "\"\n"
         << "features: \"" << fs::weakly_canonical(fs::absolute(seq.root())).string() << "\"\n"
         << "backend: " << psv::backendName(backend) << "\n";
    if (backend == psv::Backend::DBoW)
        info << "vocabulary: \"" << fs::weakly_canonical(fs::absolute(vocab)).string() << "\"\n";
    info << "keyframes: " << seq.size() << "\n"
         << "detections: " << result.detections.size() << "\n"
         << "seconds: " << seconds << "\n";

    const auto& sm = score.summary;
    std::cout << result.detections.size() << " detections among " << seq.size() << " keyframes ("
              << sm.queries_with_revisit << " revisit the place of an earlier keyframe) in " << std::fixed
              << std::setprecision(1) << seconds << " s\n"
              << std::setprecision(3) << "max F1 " << sm.max_f1 << " (inliers >= " << sm.max_f1_threshold
              << "), recall at 100% precision " << sm.recall_at_full_precision << ", AP "
              << sm.average_precision << "\n"
              << "results: " << out << "\n";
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

#include "psv/pipeline.hpp"

#include "psv/cli.hpp"
#include "psv/detection.hpp"
#include "psv/detector.hpp"
#include "psv/feature_io.hpp"
#include "psv/keyframe_builder.hpp"

#include <DBoW3.h>
#include <opencv2/core.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace psv {
namespace {

double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Sends a multi-line text to the log, one line at a time.
void sayLines(const Log& log, const std::string& text) {
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line))
        log.say(line);
}

std::string quoted(const fs::path& p) {
    std::ostringstream s;
    s << p;
    return s.str();
}

std::string alreadyThere(const fs::path& out) {
    return quoted(out) + " already contains results; use --overwrite (overwrite=True in Python) to replace them";
}

// If <vocab>.yaml exists (written by psv_train_vocab), warn when its BEV parameters differ
// from those of the features: the visual words would then describe different images.
void checkVocabularyParams(const fs::path& vocab, const Params& features_params, const Log& log) {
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
        if (h.isSeq() && h.size() == kNumLayers)
            for (int i = 0; i < kNumLayers; ++i)
                if (std::abs(static_cast<double>(h[i]) - b.layer_heights[i]) > 1e-6)
                    diff << " layer_heights[" << i << "] " << static_cast<double>(h[i]) << " vs "
                         << b.layer_heights[i] << ";";
        if (!diff.str().empty())
            log.warn("the vocabulary was trained with different BEV parameters than the features "
                     "(vocabulary vs features):" +
                     diff.str());
    } catch (const cv::Exception&) {
        // a description we cannot parse is not an error
    }
}

} // namespace

// -----------------------------------------------------------------------------------------------
ExtractSummary extractSequence(const ExtractOptions& options, const Log& log) {
    const Params& params = options.params;
    const fs::path out = options.out;

    if (fs::exists(out / "keyframes.csv") || fs::exists(out / "features")) {
        if (!options.overwrite)
            throw std::runtime_error(alreadyThere(out));
        for (const char* name : {"keyframes.csv", "config.yaml", "extract_info.yaml"})
            fs::remove(out / name);
        fs::remove_all(out / "features");
        fs::remove_all(out / "bev");
    }
    fs::create_directories(out / "features");
    saveParams(params, (out / "config.yaml").string());

    auto source = openScanSource(options.dataset, options.input, options.source);
    log.say("reading " + source->description());

    KeyframeBuilder builder(params.keyframes);
    Detector detector(params);
    std::vector<KeyframeInfo> keyframes;
    ExtractSummary summary;
    std::size_t total_keypoints[kNumLayers] = {0, 0, 0};
    const auto t_start = std::chrono::steady_clock::now();

    Scan scan;
    while ((options.max_scans <= 0 || static_cast<int>(summary.scans_read) < options.max_scans) &&
           source->next(scan)) {
        ++summary.scans_read;
        if (!builder.addScan(scan))
            continue;
        LocalMap map = builder.takeLocalMap();
        const KeyframeFeatures features = detector.computeFeatures(map.cloud);
        saveFeatures((out / "features" / featureFileName(map.info.id)).string(), features);
        if (options.save_bev)
            saveBevImages(out / "bev", map.info.id, features);
        for (int l = 0; l < kNumLayers; ++l)
            total_keypoints[l] += features.keypoints[l].size();
        keyframes.push_back(map.info);

        if (keyframes.size() % 25 == 0) {
            std::ostringstream s;
            s << "  keyframe " << keyframes.size() << "  (scan " << summary.scans_read;
            if (source->size() > 0)
                s << "/" << source->size();
            s << ", " << std::fixed << std::setprecision(1) << secondsSince(t_start) << " s)";
            log.say(s.str());
        }
    }
    // keyframes.csv is written last: its presence marks a complete extraction.
    writeKeyframesCsv((out / "keyframes.csv").string(), keyframes);
    summary.seconds = secondsSince(t_start);
    summary.scans_used = builder.usedScans();
    summary.keyframes = keyframes.size();
    for (int l = 0; l < kNumLayers; ++l)
        summary.mean_keypoints_per_layer[l] =
            keyframes.empty() ? 0.0 : static_cast<double>(total_keypoints[l]) / keyframes.size();

    std::ofstream info(out / "extract_info.yaml");
    info << "%YAML 1.0\n---\n"
         << "tool: psv_extract\n"
         << "version: \"" << toolsVersion() << "\"\n"
         << "date: \"" << isoTimeNow() << "\"\n"
         << "dataset: " << options.dataset << "\n"
         << "input: \"" << fs::weakly_canonical(fs::absolute(options.input)).string() << "\"\n"
         << "scans_read: " << summary.scans_read << "\n"
         << "scans_used: " << summary.scans_used << "\n"
         << "keyframes: " << summary.keyframes << "\n"
         << "mean_keypoints_per_layer: [";
    for (int l = 0; l < kNumLayers; ++l)
        info << (l ? ", " : "") << summary.mean_keypoints_per_layer[l];
    info << "]\n"
         << "seconds: " << summary.seconds << "\n";

    std::ostringstream done;
    done << "done: " << summary.keyframes << " keyframes from " << summary.scans_read << " scans ("
         << summary.scans_used << " used) in " << std::fixed << std::setprecision(1) << summary.seconds
         << " s -> " << out;
    log.say(done.str());
    if (keyframes.empty()) {
        std::ostringstream w;
        w << "no keyframe was created; the sequence may be too short for " << params.keyframes.scans_per_keyframe
          << " scans spaced " << params.keyframes.scan_spacing << " m apart";
        log.warn(w.str());
    }
    return summary;
}

// -----------------------------------------------------------------------------------------------
TrainVocabSummary trainVocabulary(const TrainVocabOptions& options, const Log& log) {
    const fs::path out = options.out;
    fs::path info_path = out;
    info_path.replace_extension(".yaml");
    if (fs::exists(out) && !options.overwrite)
        throw std::runtime_error(quoted(out) +
                                 " exists; use --overwrite (overwrite=True in Python) to replace it");
    if (out.extension() == ".yml" || out.extension() == ".yaml")
        throw std::runtime_error("use a binary vocabulary name such as my_vocab.dbow");
    const int k = options.k;
    const int L = options.L;
    const int step = options.keyframe_step;
    if (k < 2 || L < 1 || step < 1)
        throw std::runtime_error("need k >= 2, L >= 1, keyframe step >= 1");
    if (options.features.empty())
        throw std::runtime_error("no features folder given");

    // Load all documents (one per layer per keyframe).
    TrainVocabSummary summary;
    std::vector<cv::Mat> documents;
    std::unique_ptr<Params> reference;
    for (const auto& folder : options.features) {
        const ExtractedSequence seq(folder);
        std::string diff;
        if (!reference) {
            reference = std::make_unique<Params>(seq.params());
        } else if (!sameFeatureParams(*reference, seq.params(), &diff)) {
            throw std::runtime_error(folder + " was extracted with a different " + diff +
                                     " than the first folder; extract all training data with the same config");
        }
        std::size_t n = 0;
        for (std::size_t i = 0; i < seq.size(); i += static_cast<std::size_t>(step)) {
            const KeyframeFeatures f = seq.loadFeatures(static_cast<int>(i));
            for (int l = 0; l < kNumLayers; ++l) {
                if (f.descriptors[l].empty())
                    continue;
                documents.push_back(f.descriptors[l]);
                summary.descriptors += static_cast<std::size_t>(f.descriptors[l].rows);
            }
            ++n;
        }
        summary.sequences.emplace_back(fs::weakly_canonical(fs::absolute(folder)).string(), n);
        log.say("  " + folder + ": " + std::to_string(n) + " keyframes");
    }
    if (documents.empty())
        throw std::runtime_error("no descriptors found in the given folders");
    summary.documents = documents.size();
    log.say("training on " + std::to_string(summary.documents) + " documents, " +
            std::to_string(summary.descriptors) + " descriptors (k=" + std::to_string(k) +
            ", L=" + std::to_string(L) + ") ...");

    const auto t0 = std::chrono::steady_clock::now();
    DBoW3::Vocabulary vocab(k, L, DBoW3::TF_IDF, DBoW3::L1_NORM); // same settings as PSV_BEV_LOOP
    vocab.create(documents);
    summary.seconds = secondsSince(t0);
    if (vocab.empty())
        throw std::runtime_error("DBoW3 produced an empty vocabulary");
    if (out.has_parent_path())
        fs::create_directories(out.parent_path());
    vocab.save(out.string());
    summary.words = vocab.size();
    summary.description_file = info_path.string();

    std::ofstream info(info_path);
    info << "%YAML 1.0\n---\n"
         << "tool: psv_train_vocab\n"
         << "version: \"" << toolsVersion() << "\"\n"
         << "date: \"" << isoTimeNow() << "\"\n"
         << "vocabulary_file: \"" << out.filename().string() << "\"\n"
         << "k: " << k << "\nL: " << L << "\nweighting: TF_IDF\nscoring: L1_NORM\n"
         << "words: " << summary.words << "\n"
         << "documents: " << summary.documents << "  # one per BEV layer per keyframe\n"
         << "descriptors: " << summary.descriptors << "\n"
         << "keyframe_step: " << step << "\n"
         << "training_sequences:\n";
    for (const auto& [folder, n] : summary.sequences)
        info << "  - {folder: \"" << folder << "\", keyframes: " << n << "}\n";
    // The parameters that shape the features: a vocabulary should be used with the same ones.
    info << "feature_params:\n"
         << "  bev: {grid_step: " << reference->bev.grid_step << ", max_range: " << reference->bev.max_range
         << ", layer_heights: [" << reference->bev.layer_heights[0] << ", " << reference->bev.layer_heights[1]
         << ", " << reference->bev.layer_heights[2] << "], layer_coarse_step: " << reference->bev.layer_coarse_step
         << ", orb_features: " << reference->bev.orb_features << "}\n"
         << "  keyframes: {scan_spacing: " << reference->keyframes.scan_spacing
         << ", scans_per_keyframe: " << reference->keyframes.scans_per_keyframe
         << ", overlap_scans: " << reference->keyframes.overlap_scans << "}\n"
         << "seconds: " << summary.seconds << "\n";

    std::ostringstream done;
    done << "vocabulary with " << summary.words << " words saved to " << out << " (" << std::fixed
         << std::setprecision(1) << summary.seconds << " s)\n"
         << "description: " << info_path;
    sayLines(log, done.str());
    return summary;
}

// -----------------------------------------------------------------------------------------------
EvalSummary evaluateSequence(const EvalOptions& options, const Log& log) {
    const ExtractedSequence seq(options.features);
    Params params = seq.params();
    if (options.params) {
        std::string diff;
        if (!sameFeatureParams(*options.params, seq.params(), &diff))
            throw std::runtime_error("the given parameters have a different " + diff + " than the features in " +
                                     options.features + "; extract the features again with these parameters");
        params = *options.params;
    }
    const Backend backend = parseBackend(options.backend);
    const fs::path vocab = options.vocabulary;
    if (backend == Backend::DBoW) {
        if (!fs::exists(vocab))
            throw std::runtime_error("vocabulary not found: " + vocab.string());
        checkVocabularyParams(vocab, params, log);
    }

    const fs::path out = options.out;
    if (fs::exists(out / "detections.csv") && !options.overwrite)
        throw std::runtime_error(alreadyThere(out));
    fs::create_directories(out);
    saveParams(params, (out / "config.yaml").string());

    {
        std::ostringstream s;
        s << "loading " << seq.size() << " keyframes from " << seq.root();
        log.say(s.str());
    }
    std::vector<KeyframeFeatures> features;
    features.reserve(seq.size());
    for (std::size_t i = 0; i < seq.size(); ++i)
        features.push_back(seq.loadFeatures(static_cast<int>(i)));

    log.say("detecting loops (backend " + backendName(backend) + ")");
    const auto t0 = std::chrono::steady_clock::now();
    const DetectionResult result =
        detectLoops(backend, params, features, vocab.string(), options.quiet ? Log() : log);
    const double seconds = secondsSince(t0);

    writeDetectionsCsv((out / "detections.csv").string(), result.detections);
    writeTimingsCsv((out / "timings.csv").string(), result.timings);

    const ScoreResult score = scoreDetections(seq.keyframes(), result.detections, params.evaluation);
    writeGroundTruthCsv((out / "ground_truth.csv").string(), score.ground_truth);
    writePrCurveCsv((out / "pr_curve.csv").string(), score.curve);
    writeSummaryYaml((out / "summary.yaml").string(), score, params.evaluation, backend, &result.timings);

    std::ofstream info(out / "eval_info.yaml");
    info << "%YAML 1.0\n---\n"
         << "tool: psv_eval\n"
         << "version: \"" << toolsVersion() << "\"\n"
         << "date: \"" << isoTimeNow() << "\"\n"
         << "features: \"" << fs::weakly_canonical(fs::absolute(seq.root())).string() << "\"\n"
         << "backend: " << backendName(backend) << "\n";
    if (backend == Backend::DBoW)
        info << "vocabulary: \"" << fs::weakly_canonical(fs::absolute(vocab)).string() << "\"\n";
    info << "keyframes: " << seq.size() << "\n"
         << "detections: " << result.detections.size() << "\n"
         << "seconds: " << seconds << "\n";

    const auto& sm = score.summary;
    std::ostringstream done;
    done << result.detections.size() << " detections among " << seq.size() << " keyframes ("
         << sm.queries_with_revisit << " revisit the place of an earlier keyframe) in " << std::fixed
         << std::setprecision(1) << seconds << " s\n"
         << std::setprecision(3) << "max F1 " << sm.max_f1 << " (inliers >= " << sm.max_f1_threshold
         << "), recall at 100% precision " << sm.recall_at_full_precision << ", AP " << sm.average_precision
         << "\n"
         << "results: " << out;
    sayLines(log, done.str());

    EvalSummary summary;
    summary.keyframes = seq.size();
    summary.detections = result.detections.size();
    summary.seconds = seconds;
    summary.score = sm;
    return summary;
}

// -----------------------------------------------------------------------------------------------
ScoreSummary scoreRun(const ScoreOptions& options, const Log& log) {
    const fs::path run_dir = options.run;
    if (!fs::exists(run_dir / "detections.csv") || !fs::exists(run_dir / "eval_info.yaml"))
        throw std::runtime_error(run_dir.string() + " is not a psv_eval output folder");
    Params params = loadParams((run_dir / "config.yaml").string());

    cv::FileStorage info((run_dir / "eval_info.yaml").string(), cv::FileStorage::READ);
    const std::string features = static_cast<std::string>(info["features"]);
    const Backend backend = parseBackend(static_cast<std::string>(info["backend"]));
    const std::vector<KeyframeInfo> keyframes = readKeyframesCsv((fs::path(features) / "keyframes.csv").string());

    const int detection_window = params.evaluation.exclusion_window;
    if (options.distance)
        params.evaluation.distance_threshold = *options.distance;
    if (options.window)
        params.evaluation.exclusion_window = *options.window;
    validateParams(params);
    if (params.evaluation.exclusion_window < detection_window)
        log.warn("window " + std::to_string(params.evaluation.exclusion_window) +
                 " is smaller than the window used for detection (" + std::to_string(detection_window) +
                 "); candidates in between were never searched");

    const auto detections = readDetectionsCsv((run_dir / "detections.csv").string());
    const auto timings = readTimingsCsv((run_dir / "timings.csv").string());
    const ScoreResult score = scoreDetections(keyframes, detections, params.evaluation);

    const fs::path out = options.out.empty() ? run_dir : fs::path(options.out);
    fs::create_directories(out);
    writeGroundTruthCsv((out / "ground_truth.csv").string(), score.ground_truth);
    writePrCurveCsv((out / "pr_curve.csv").string(), score.curve);
    writeSummaryYaml((out / "summary.yaml").string(), score, params.evaluation, backend, &timings);

    const auto& sm = score.summary;
    std::ostringstream done;
    done << std::fixed << std::setprecision(3) << "d = " << params.evaluation.distance_threshold
         << " m, W = " << params.evaluation.exclusion_window << ": " << sm.queries_with_revisit
         << " queries with a revisit, max F1 " << sm.max_f1 << ", recall at 100% precision "
         << sm.recall_at_full_precision << ", AP " << sm.average_precision << "\nwritten to " << out;
    sayLines(log, done.str());
    return sm;
}

} // namespace psv

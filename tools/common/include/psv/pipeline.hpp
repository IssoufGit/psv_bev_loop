// The four steps of the pipeline as library functions: the command-line tools (psv_extract,
// psv_train_vocab, psv_eval, psv_score) and the Python module call these, so both write the
// same files. The output formats are described in docs/file_formats.md.
#pragma once

#include "psv/log.hpp"
#include "psv/params.hpp"
#include "psv/scan_source.hpp"
#include "psv/scoring.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace psv {

// --- Step 1: extract keyframes and their BEV features (psv_extract) ---------------------------
/// Options of extractSequence (psv_extract).
struct ExtractOptions {
    std::string dataset;          ///< dataset type, see availableSourceTypes()
    std::string input;            ///< dataset folder (or bag folder for mulran-bag)
    std::string out;              ///< output folder
    Params params;                ///< parameters (built-in defaults if not set)
    bool save_bev = false;        ///< also save the BEV images as PNG
    int max_scans = 0;            ///< stop after reading this many scans (0 = all)
    bool overwrite = false;       ///< replace the results of an earlier run in `out`
    SourceOptions source;         ///< mulran-bag topics and storage
};

/// What extractSequence did.
struct ExtractSummary {
    std::size_t scans_read = 0;
    std::size_t scans_used = 0; ///< scans kept (see KeyframeParams::scan_spacing)
    std::size_t keyframes = 0;
    std::array<double, kNumLayers> mean_keypoints_per_layer{};
    double seconds = 0.0;
};

/// Step 1: build the keyframes of a dataset and save their features.
ExtractSummary extractSequence(const ExtractOptions& options, const Log& log = {});

// --- Step 2: train a DBoW3 vocabulary (psv_train_vocab) ---------------------------------------
/// Options of trainVocabulary (psv_train_vocab).
struct TrainVocabOptions {
    std::vector<std::string> features; ///< psv_extract output folders, one training input each
    std::string out;                   ///< vocabulary file to write, e.g. vocab/my_vocab.dbow
    int k = 10;                        ///< branching factor of the vocabulary tree
    int L = 3;                         ///< depth of the tree (number of words <= k^L)
    int keyframe_step = 1;             ///< use every n-th keyframe of each sequence
    bool overwrite = false;            ///< replace an existing vocabulary file
};

/// What trainVocabulary did.
struct TrainVocabSummary {
    std::size_t words = 0;
    std::size_t documents = 0; ///< one per BEV layer per keyframe
    std::size_t descriptors = 0;
    std::vector<std::pair<std::string, std::size_t>> sequences; ///< folder, keyframes used
    std::string description_file; ///< `<out>.yaml`
    double seconds = 0.0;
};

/// Step 2: train a DBoW3 vocabulary from extracted sequences.
TrainVocabSummary trainVocabulary(const TrainVocabOptions& options, const Log& log = {});

// --- Step 3: detect loops and score them (psv_eval) -------------------------------------------
/// Options of evaluateSequence (psv_eval).
struct EvalOptions {
    std::string features;                     ///< psv_extract output folder
    std::string out;                          ///< output folder of this run
    std::string backend = "dbow";             ///< candidate search: dbow | hbst
    std::string vocabulary = "vocab/sv_vocab.dbow"; ///< DBoW3 vocabulary (backend dbow)
    /// Its bev/keyframes sections must match the features (default: the config.yaml of `features`).
    std::optional<Params> params;
    bool overwrite = false;       ///< replace the results of an earlier run in `out`
    bool quiet = false;           ///< no per-query progress
};

/// What evaluateSequence did.
struct EvalSummary {
    std::size_t keyframes = 0;
    std::size_t detections = 0;
    double seconds = 0.0;
    ScoreSummary score;
};

/// Step 3: detect loops in an extracted sequence and score them.
EvalSummary evaluateSequence(const EvalOptions& options, const Log& log = {});

// --- Step 4: score a run again with other thresholds (psv_score) -----------------------------
/// Options of scoreRun (psv_score).
struct ScoreOptions {
    std::string run;                ///< psv_eval output folder
    std::string out;                ///< where to write the scores (default: `run`)
    std::optional<double> distance; ///< distance threshold d [m] (default: the run's config.yaml)
    std::optional<int> window;      ///< exclusion window W [keyframes] (default: the run's config.yaml)
};

/// Step 4: score a run again with other thresholds.
ScoreSummary scoreRun(const ScoreOptions& options, const Log& log = {});

} // namespace psv

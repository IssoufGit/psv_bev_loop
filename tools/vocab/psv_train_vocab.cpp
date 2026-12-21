// psv_train_vocab — step 2 of the pipeline (optional: a trained vocabulary is shipped in vocab/).
//
// Trains a DBoW3 vocabulary from the ORB descriptors saved by psv_extract.
//
// How the vocabulary is built (DBoW3, k-means tree):
//  - Each BEV layer of each keyframe is one training "document" (its ORB descriptors). This is
//    how PSV_BEV_LOOP::addFrameToTrainingVecBow builds training data.
//  - The descriptors are clustered hierarchically: k clusters at the first level, each split
//    again into k, down to L levels. The leaves are the "visual words": up to k^L of them
//    (1000 with the defaults k = 10, L = 3).
//  - Words are weighted with TF-IDF: a word that occurs in many documents gets a small inverse
//    document frequency, idf = log(N_documents / N_documents_containing_word), so common
//    patterns count less when comparing keyframes. Similarity uses the L1 score.
//
// Train on sequences that are NOT used for evaluation, or the evaluation becomes optimistic.
#include "psv/cli.hpp"
#include "psv/feature_io.hpp"
#include "psv/params.hpp"

#include <DBoW3.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;

namespace {

int run(int argc, char** argv) {
    psv::ArgParser args("psv_train_vocab",
                        "Train a DBoW3 vocabulary from the features of one or more psv_extract folders.");
    args.addOption("features", "psv_extract output folder(s)", "", true, true);
    args.addOption("out", "vocabulary file to write (e.g. vocab/my_vocab.dbow)", "", true);
    args.addOption("k", "branching factor of the vocabulary tree", "10");
    args.addOption("L", "depth of the vocabulary tree (number of words <= k^L)", "3");
    args.addOption("keyframe-step", "use every n-th keyframe of each sequence", "1");
    args.addFlag("overwrite", "replace an existing vocabulary file");
    args.setEpilog("example:\n"
                   "  psv_train_vocab --features work/KAIST03 work/Sejong01 --out vocab/my_vocab.dbow\n"
                   "  (two training inputs: the output folders of two psv_extract runs)\n\n"
                   "Writes <out> and a description <out without extension>.yaml (training data, sizes and\n"
                   "the BEV parameters it was trained with). All input folders must have been\n"
                   "extracted with the same BEV and keyframe parameters.");
    int exit_code = 0;
    if (!args.parse(argc, argv, exit_code))
        return exit_code;

    const fs::path out = args.get("out");
    fs::path info_path = out;
    info_path.replace_extension(".yaml");
    if (fs::exists(out) && !args.flag("overwrite")) {
        std::cerr << "psv_train_vocab: " << out << " exists; use --overwrite to replace it\n";
        return 1;
    }
    if (out.extension() == ".yml" || out.extension() == ".yaml") {
        std::cerr << "psv_train_vocab: use a binary vocabulary name such as my_vocab.dbow\n";
        return 1;
    }
    const int k = args.getInt("k");
    const int L = args.getInt("L");
    const int step = args.getInt("keyframe-step");
    if (k < 2 || L < 1 || step < 1)
        throw std::runtime_error("need --k >= 2, --L >= 1, --keyframe-step >= 1");

    // Load all documents (one per layer per keyframe).
    std::vector<cv::Mat> documents;
    std::size_t descriptors = 0;
    std::vector<std::pair<std::string, std::size_t>> used; // folder, keyframes used
    std::unique_ptr<psv::Params> reference;
    for (const auto& folder : args.getList("features")) {
        const psv::ExtractedSequence seq(folder);
        std::string diff;
        if (!reference) {
            reference = std::make_unique<psv::Params>(seq.params());
        } else if (!psv::sameFeatureParams(*reference, seq.params(), &diff)) {
            throw std::runtime_error(folder + " was extracted with a different " + diff +
                                     " than the first folder; extract all training data with the same config");
        }
        std::size_t n = 0;
        for (std::size_t i = 0; i < seq.size(); i += static_cast<std::size_t>(step)) {
            const psv::KeyframeFeatures f = seq.loadFeatures(static_cast<int>(i));
            for (int l = 0; l < psv::kNumLayers; ++l) {
                if (f.descriptors[l].empty())
                    continue;
                documents.push_back(f.descriptors[l]);
                descriptors += static_cast<std::size_t>(f.descriptors[l].rows);
            }
            ++n;
        }
        used.emplace_back(fs::weakly_canonical(fs::absolute(folder)).string(), n);
        std::cout << "  " << folder << ": " << n << " keyframes\n";
    }
    if (documents.empty())
        throw std::runtime_error("no descriptors found in the given folders");
    std::cout << "training on " << documents.size() << " documents, " << descriptors << " descriptors (k=" << k
              << ", L=" << L << ") ...\n";

    const auto t0 = std::chrono::steady_clock::now();
    DBoW3::Vocabulary vocab(k, L, DBoW3::TF_IDF, DBoW3::L1_NORM); // same settings as PSV_BEV_LOOP
    vocab.create(documents);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (vocab.empty())
        throw std::runtime_error("DBoW3 produced an empty vocabulary");
    if (out.has_parent_path())
        fs::create_directories(out.parent_path());
    vocab.save(out.string());

    std::ofstream info(info_path);
    info << "%YAML 1.0\n---\n"
         << "tool: psv_train_vocab\n"
         << "version: \"" << psv::toolsVersion() << "\"\n"
         << "date: \"" << psv::isoTimeNow() << "\"\n"
         << "vocabulary_file: \"" << out.filename().string() << "\"\n"
         << "k: " << k << "\nL: " << L << "\nweighting: TF_IDF\nscoring: L1_NORM\n"
         << "words: " << vocab.size() << "\n"
         << "documents: " << documents.size() << "  # one per BEV layer per keyframe\n"
         << "descriptors: " << descriptors << "\n"
         << "keyframe_step: " << step << "\n"
         << "training_sequences:\n";
    for (const auto& [folder, n] : used)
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
         << "seconds: " << seconds << "\n";

    std::cout << "vocabulary with " << vocab.size() << " words saved to " << out << " (" << std::fixed
              << std::setprecision(1) << seconds << " s)\n"
              << "description: " << info_path << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "psv_train_vocab: error: " << e.what() << "\n";
        return 1;
    }
}

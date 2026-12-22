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
#include "psv/pipeline.hpp"

#include <iostream>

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

    psv::TrainVocabOptions options;
    options.features = args.getList("features");
    options.out = args.get("out");
    options.k = args.getInt("k");
    options.L = args.getInt("L");
    options.keyframe_step = args.getInt("keyframe-step");
    options.overwrite = args.flag("overwrite");
    psv::trainVocabulary(options, psv::consoleLog());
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

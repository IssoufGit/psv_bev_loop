// psv_extract — step 1 of the pipeline.
//
// Reads a sequence of scans + poses, builds keyframes (local maps) and saves their BEV
// features. The output folder is the input of psv_train_vocab and psv_eval:
//   <out>/keyframes.csv, <out>/features/kf_*.yml.gz, [<out>/bev/*.png],
//   <out>/config.yaml, <out>/extract_info.yaml
#include "psv/cli.hpp"
#include "psv/pipeline.hpp"

#include <iostream>

namespace {

std::string joinTypes() {
    std::string s;
    for (const auto& t : psv::availableSourceTypes())
        s += (s.empty() ? "" : " | ") + t;
    return s;
}

int run(int argc, char** argv) {
    psv::ArgParser args("psv_extract",
                        "Build keyframes (local maps) from a LiDAR sequence and save their BEV features.\n"
                        "The output folder is the input of psv_train_vocab and psv_eval.");
    args.addOption("dataset", "dataset type: " + joinTypes(), "", true);
    args.addOption("input", "dataset folder (or bag folder for mulran-bag)", "", true);
    args.addOption("out", "output folder", "", true);
    args.addOption("config", "parameter file (YAML); built-in defaults if not given");
    args.addFlag("save-bev", "also save the BEV images as PNG (bev/kf_<id>_l<layer>.png)");
    args.addOption("max-scans", "stop after reading this many scans (0 = all)", "0");
    args.addFlag("overwrite", "replace the results of an earlier run in --out");
    args.addOption("cloud-topic", "mulran-bag: point cloud topic", "/os1_points");
    args.addOption("pose-topic", "mulran-bag: ground-truth pose topic", "/gt");
    args.addOption("storage-id", "mulran-bag: rosbag2 storage plugin", "sqlite3");
    args.setEpilog("example:\n"
                   "  psv_extract --dataset generic --input data/Riverside02 --out work/Riverside02 \\\n"
                   "      --config config/psv_config.yaml\n"
                   "\nSee docs/file_formats.md for the input and output formats.");
    int exit_code = 0;
    if (!args.parse(argc, argv, exit_code))
        return exit_code;

    psv::ExtractOptions options;
    options.dataset = args.get("dataset");
    options.input = args.get("input");
    options.out = args.get("out");
    if (args.has("config"))
        options.params = psv::loadParams(args.get("config"));
    options.save_bev = args.flag("save-bev");
    options.max_scans = args.getInt("max-scans");
    options.overwrite = args.flag("overwrite");
    options.source.cloud_topic = args.get("cloud-topic");
    options.source.pose_topic = args.get("pose-topic");
    options.source.storage_id = args.get("storage-id");
    psv::extractSequence(options, psv::consoleLog());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "psv_extract: error: " << e.what() << "\n";
        return 1;
    }
}

// psv_extract — step 1 of the pipeline.
//
// Reads a sequence of scans + poses, builds keyframes (local maps) and saves their BEV
// features. The output folder is the input of psv_train_vocab and psv_eval:
//   <out>/keyframes.csv, <out>/features/kf_*.yml.gz, [<out>/bev/*.png],
//   <out>/config.yaml, <out>/extract_info.yaml
#include "psv/cli.hpp"
#include "psv/detector.hpp"
#include "psv/feature_io.hpp"
#include "psv/keyframe_builder.hpp"
#include "psv/params.hpp"
#include "psv/scan_source.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;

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

    const psv::Params params = args.has("config") ? psv::loadParams(args.get("config")) : psv::Params();
    const fs::path out = args.get("out");
    const int max_scans = args.getInt("max-scans");

    if (fs::exists(out / "keyframes.csv") || fs::exists(out / "features")) {
        if (!args.flag("overwrite")) {
            std::cerr << "psv_extract: " << out << " already contains results; use --overwrite to replace them\n";
            return 1;
        }
        for (const char* name : {"keyframes.csv", "config.yaml", "extract_info.yaml"})
            fs::remove(out / name);
        fs::remove_all(out / "features");
        fs::remove_all(out / "bev");
    }
    fs::create_directories(out / "features");
    psv::saveParams(params, (out / "config.yaml").string());

    psv::SourceOptions source_options;
    source_options.cloud_topic = args.get("cloud-topic");
    source_options.pose_topic = args.get("pose-topic");
    source_options.storage_id = args.get("storage-id");
    auto source = psv::openScanSource(args.get("dataset"), args.get("input"), source_options);
    std::cout << "reading " << source->description() << "\n";

    psv::KeyframeBuilder builder(params.keyframes);
    psv::Detector detector(params);
    std::vector<psv::KeyframeInfo> keyframes;
    std::size_t scans_read = 0;
    std::size_t total_keypoints[psv::kNumLayers] = {0, 0, 0};
    const auto t_start = std::chrono::steady_clock::now();

    psv::Scan scan;
    while ((max_scans <= 0 || static_cast<int>(scans_read) < max_scans) && source->next(scan)) {
        ++scans_read;
        if (!builder.addScan(scan))
            continue;
        psv::LocalMap map = builder.takeLocalMap();
        const psv::KeyframeFeatures features = detector.computeFeatures(map.cloud);
        psv::saveFeatures((out / "features" / psv::featureFileName(map.info.id)).string(), features);
        if (args.flag("save-bev"))
            psv::saveBevImages(out / "bev", map.info.id, features);
        for (int l = 0; l < psv::kNumLayers; ++l)
            total_keypoints[l] += features.keypoints[l].size();
        keyframes.push_back(map.info);

        if (keyframes.size() % 25 == 0) {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::cout << "  keyframe " << keyframes.size() << "  (scan " << scans_read;
            if (source->size() > 0)
                std::cout << "/" << source->size();
            std::cout << ", " << std::fixed << std::setprecision(1) << s << " s)\n" << std::defaultfloat;
        }
    }
    // keyframes.csv is written last: its presence marks a complete extraction.
    psv::writeKeyframesCsv((out / "keyframes.csv").string(), keyframes);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    std::ofstream info(out / "extract_info.yaml");
    info << "%YAML 1.0\n---\n"
         << "tool: psv_extract\n"
         << "version: \"" << psv::toolsVersion() << "\"\n"
         << "date: \"" << psv::isoTimeNow() << "\"\n"
         << "dataset: " << args.get("dataset") << "\n"
         << "input: \"" << fs::weakly_canonical(fs::absolute(args.get("input"))).string() << "\"\n"
         << "scans_read: " << scans_read << "\n"
         << "scans_used: " << builder.usedScans() << "\n"
         << "keyframes: " << keyframes.size() << "\n"
         << "mean_keypoints_per_layer: [";
    for (int l = 0; l < psv::kNumLayers; ++l)
        info << (l ? ", " : "")
             << (keyframes.empty() ? 0.0 : static_cast<double>(total_keypoints[l]) / keyframes.size());
    info << "]\n"
         << "seconds: " << seconds << "\n";

    std::cout << "done: " << keyframes.size() << " keyframes from " << scans_read << " scans ("
              << builder.usedScans() << " used) in " << std::fixed << std::setprecision(1) << seconds
              << " s -> " << out << "\n";
    if (keyframes.empty())
        std::cerr << "warning: no keyframe was created; the sequence may be too short for "
                  << params.keyframes.scans_per_keyframe << " scans spaced " << params.keyframes.scan_spacing
                  << " m apart\n";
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

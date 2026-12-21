#include "psv/feature_io.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace psv {

std::string featureFileName(int keyframe_id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "kf_%06d.yml.gz", keyframe_id);
    return buf;
}

void writeKeyframesCsv(const std::string& path, const std::vector<KeyframeInfo>& keyframes) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    out << "kf_id,timestamp,x,y,z,qx,qy,qz,qw,first_scan,median_scan,last_scan\n";
    for (const auto& k : keyframes) {
        const Eigen::Vector3d t = k.pose.translation();
        const Eigen::Quaterniond q(k.pose.linear());
        out << k.id << "," << std::fixed << std::setprecision(9) << k.timestamp << "," << std::setprecision(6)
            << t.x() << "," << t.y() << "," << t.z() << "," << std::setprecision(9) << q.x() << "," << q.y()
            << "," << q.z() << "," << q.w() << "," << k.first_scan << "," << k.median_scan << ","
            << k.last_scan << "\n";
    }
}

std::vector<KeyframeInfo> readKeyframesCsv(const std::string& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::vector<KeyframeInfo> out;
    std::string line;
    std::getline(in, line); // header
    std::size_t line_no = 1;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line == "\r")
            continue;
        std::stringstream ss(line);
        std::string field;
        std::vector<std::string> f;
        while (std::getline(ss, field, ','))
            f.push_back(field);
        if (f.size() != 12)
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": expected 12 columns");
        KeyframeInfo k;
        try {
            k.id = std::stoi(f[0]);
            k.timestamp = std::stod(f[1]);
            Eigen::Quaterniond q(std::stod(f[8]), std::stod(f[5]), std::stod(f[6]), std::stod(f[7]));
            q.normalize();
            k.pose.linear() = q.toRotationMatrix();
            k.pose.translation() = Eigen::Vector3d(std::stod(f[2]), std::stod(f[3]), std::stod(f[4]));
            k.first_scan = std::stoull(f[9]);
            k.median_scan = std::stoull(f[10]);
            k.last_scan = std::stoull(f[11]);
        } catch (const std::exception&) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": invalid number");
        }
        if (k.id != static_cast<int>(out.size()))
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": keyframe ids must be 0, 1, 2, ...");
        out.push_back(k);
    }
    return out;
}

void saveFeatures(const std::string& path, const KeyframeFeatures& features) {
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened())
        throw std::runtime_error("cannot write " + path);
    for (int l = 0; l < kNumLayers; ++l) {
        cv::write(fs, "keypoints_l" + std::to_string(l), features.keypoints[l]);
        cv::write(fs, "descriptors_l" + std::to_string(l), features.descriptors[l]);
    }
}

KeyframeFeatures loadFeatures(const std::string& path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
        throw std::runtime_error("cannot read " + path);
    KeyframeFeatures f;
    for (int l = 0; l < kNumLayers; ++l) {
        cv::read(fs["keypoints_l" + std::to_string(l)], f.keypoints[l]);
        fs["descriptors_l" + std::to_string(l)] >> f.descriptors[l];
        if (static_cast<int>(f.keypoints[l].size()) != f.descriptors[l].rows)
            throw std::runtime_error(path + ": keypoints and descriptors differ in count (layer " +
                                     std::to_string(l) + ")");
    }
    return f;
}

void saveBevImages(const fs::path& dir, int keyframe_id, const KeyframeFeatures& features) {
    fs::create_directories(dir);
    for (int l = 0; l < kNumLayers; ++l) {
        if (features.bev[l].empty())
            continue;
        char name[48];
        std::snprintf(name, sizeof(name), "kf_%06d_l%d.png", keyframe_id, l);
        if (!cv::imwrite((dir / name).string(), features.bev[l]))
            throw std::runtime_error("cannot write " + (dir / name).string());
    }
}

bool loadBevImages(const fs::path& dir, int keyframe_id, KeyframeFeatures& features) {
    std::array<cv::Mat, kNumLayers> bev;
    for (int l = 0; l < kNumLayers; ++l) {
        char name[48];
        std::snprintf(name, sizeof(name), "kf_%06d_l%d.png", keyframe_id, l);
        bev[l] = cv::imread((dir / name).string(), cv::IMREAD_UNCHANGED);
        if (bev[l].empty())
            return false;
    }
    features.bev = bev;
    return true;
}

ExtractedSequence::ExtractedSequence(const fs::path& root)
    : root_(root) {
    const fs::path csv = root / "keyframes.csv";
    const fs::path cfg = root / "config.yaml";
    if (!fs::exists(csv) || !fs::exists(cfg) || !fs::is_directory(root / "features"))
        throw std::runtime_error(root.string() +
                                 " is not a psv_extract output folder (needs keyframes.csv, config.yaml, features/)");
    params_ = loadParams(cfg.string());
    keyframes_ = readKeyframesCsv(csv.string());
}

KeyframeFeatures ExtractedSequence::loadFeatures(int keyframe_id) const {
    return psv::loadFeatures((root_ / "features" / featureFileName(keyframe_id)).string());
}

bool sameFeatureParams(const Params& a, const Params& b, std::string* difference) {
    auto differ = [&](bool same, const char* key) {
        if (!same && difference)
            *difference = key;
        return !same;
    };
    if (differ(a.bev.grid_step == b.bev.grid_step, "bev.grid_step") ||
        differ(a.bev.max_range == b.bev.max_range, "bev.max_range") ||
        differ(a.bev.layer_heights == b.bev.layer_heights, "bev.layer_heights") ||
        differ(a.bev.layer_coarse_step == b.bev.layer_coarse_step, "bev.layer_coarse_step") ||
        differ(a.bev.orb_features == b.bev.orb_features, "bev.orb_features") ||
        differ(a.keyframes.scan_spacing == b.keyframes.scan_spacing, "keyframes.scan_spacing") ||
        differ(a.keyframes.scans_per_keyframe == b.keyframes.scans_per_keyframe, "keyframes.scans_per_keyframe") ||
        differ(a.keyframes.overlap_scans == b.keyframes.overlap_scans, "keyframes.overlap_scans"))
        return false;
    return true;
}

} // namespace psv

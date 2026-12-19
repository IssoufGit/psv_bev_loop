#include "psv/scan_source.hpp"

#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace psv {

#ifdef PSV_WITH_ROS2
// Defined in scan_source_mulran_bag.cpp (only compiled when ROS 2 is found).
std::unique_ptr<ScanSource> openMulranBag(const std::string& path, const SourceOptions& options);
#endif

namespace {

bool parseDouble(const std::string& s, double& out) {
    try {
        std::size_t used = 0;
        out = std::stod(s, &used);
        return used > 0;
    } catch (...) {
        return false;
    }
}

std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, ',')) {
        // trim spaces and a trailing '\r' (files written on Windows)
        const auto b = field.find_first_not_of(" \t\r");
        const auto e = field.find_last_not_of(" \t\r");
        fields.push_back(b == std::string::npos ? std::string() : field.substr(b, e - b + 1));
    }
    return fields;
}

// Scans listed in a poses CSV, clouds stored as one file per scan in a folder.
class CsvFolderSource : public ScanSource {
public:
    CsvFolderSource(std::string kind, const fs::path& poses_csv, fs::path clouds_dir)
        : kind_(std::move(kind))
        , root_(poses_csv.parent_path())
        , clouds_dir_(std::move(clouds_dir))
        , rows_(readPosesCsv(poses_csv.string())) {
        if (!fs::is_directory(clouds_dir_))
            throw std::runtime_error(kind_ + ": cloud folder not found: " + clouds_dir_.string());
        if (rows_.empty())
            throw std::runtime_error(kind_ + ": no poses in " + poses_csv.string());
    }

    bool next(Scan& scan) override {
        if (next_ >= rows_.size())
            return false;
        const PoseRow& row = rows_[next_];
        scan.index = next_;
        scan.timestamp = row.timestamp;
        scan.name = row.scan;
        scan.pose = row.pose;
        scan.cloud = loadCloudFile(findCloudFile(row.scan).string());
        ++next_;
        return true;
    }

    std::size_t size() const override {
        return rows_.size();
    }

    std::string description() const override {
        return kind_ + " folder " + root_.string() + " (" + std::to_string(rows_.size()) + " scans)";
    }

private:
    fs::path findCloudFile(const std::string& scan) const {
        const fs::path direct = clouds_dir_ / scan;
        if (direct.has_extension() && fs::exists(direct))
            return direct;
        for (const char* ext : {".pcd", ".bin", ".ply"}) {
            fs::path candidate = clouds_dir_ / (scan + ext);
            if (fs::exists(candidate))
                return candidate;
        }
        throw std::runtime_error(kind_ + ": no cloud file for scan '" + scan + "' in " +
                                 clouds_dir_.string() + " (tried .pcd, .bin, .ply)");
    }

    std::string kind_;
    fs::path root_;
    fs::path clouds_dir_;
    std::vector<PoseRow> rows_;
    std::size_t next_ = 0;
};

} // namespace

std::vector<PoseRow> readPosesCsv(const std::string& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open poses file: " + path);

    std::vector<PoseRow> rows;
    std::string line;
    std::size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#')
            continue;
        const auto f = splitCsvLine(line);
        double v[8];
        bool numeric = f.size() >= 9;
        for (int i = 0; numeric && i < 8; ++i)
            numeric = parseDouble(f[i + 1], v[i]);
        if (!numeric) {
            if (rows.empty() && line_no == 1)
                continue; // header line
            throw std::runtime_error(path + ":" + std::to_string(line_no) +
                                     ": expected 'scan,timestamp,x,y,z,qx,qy,qz,qw'");
        }
        PoseRow row;
        row.scan = f[0];
        row.timestamp = v[0];
        // Eigen's quaternion constructor takes (w, x, y, z).
        Eigen::Quaterniond q(v[7], v[4], v[5], v[6]);
        if (q.norm() < 1e-9)
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": zero quaternion");
        q.normalize();
        row.pose = Eigen::Isometry3d::Identity();
        row.pose.linear() = q.toRotationMatrix();
        row.pose.translation() = Eigen::Vector3d(v[1], v[2], v[3]);
        rows.push_back(std::move(row));
    }
    return rows;
}

Cloud::Ptr loadCloudFile(const std::string& path) {
    Cloud::Ptr cloud(new Cloud);
    const std::string ext = fs::path(path).extension().string();
    if (ext == ".pcd") {
        if (pcl::io::loadPCDFile<Point>(path, *cloud) < 0)
            throw std::runtime_error("cannot read PCD file: " + path);
    } else if (ext == ".ply") {
        if (pcl::io::loadPLYFile<Point>(path, *cloud) < 0)
            throw std::runtime_error("cannot read PLY file: " + path);
    } else if (ext == ".bin") {
        // KITTI / MulRan layout: consecutive float32 records (x, y, z, intensity).
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("cannot read BIN file: " + path);
        const std::streamsize bytes = in.tellg();
        if (bytes % (4 * sizeof(float)) != 0)
            throw std::runtime_error("BIN file size is not a multiple of 16 bytes (x,y,z,i float32): " + path);
        std::vector<float> data(static_cast<std::size_t>(bytes) / sizeof(float));
        in.seekg(0);
        in.read(reinterpret_cast<char*>(data.data()), bytes);
        cloud->reserve(data.size() / 4);
        for (std::size_t i = 0; i + 3 < data.size(); i += 4)
            cloud->push_back(Point(data[i], data[i + 1], data[i + 2]));
    } else {
        throw std::runtime_error("unsupported cloud file type '" + ext + "': " + path);
    }
    return cloud;
}

std::unique_ptr<ScanSource> openScanSource(const std::string& type, const std::string& path,
                                           const SourceOptions& options) {
    const fs::path root(path);
    if (type == "generic")
        return std::make_unique<CsvFolderSource>("generic", root / "poses.csv", root / "clouds");
    if (type == "oxford-forest")
        return std::make_unique<CsvFolderSource>("oxford-forest", root / "slam_poses.csv",
                                                 root / "individual_clouds");
    if (type == "mulran-bag") {
#ifdef PSV_WITH_ROS2
        return openMulranBag(path, options);
#else
        (void)options;
        throw std::runtime_error("dataset type 'mulran-bag' needs ROS 2 (rosbag2_cpp), which was not found "
                                 "when building. Convert the bag instead: "
                                 "scripts/mulran_bag_to_folder.py <bag> <out>, then use --dataset generic.");
#endif
    }
    std::string known;
    for (const auto& t : availableSourceTypes())
        known += " " + t;
    throw std::runtime_error("unknown dataset type '" + type + "' (available:" + known + ")");
}

std::vector<std::string> availableSourceTypes() {
    std::vector<std::string> types = {"generic", "oxford-forest"};
#ifdef PSV_WITH_ROS2
    types.push_back("mulran-bag");
#endif
    return types;
}

} // namespace psv

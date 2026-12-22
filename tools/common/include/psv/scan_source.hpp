// Reading a sequence of LiDAR scans with their poses.
//
// Every dataset is read through the same interface: a ScanSource returns the scans one at a
// time, in recording order. Each scan carries its point cloud in the SENSOR frame and the
// pose of the sensor in the world frame (T_world_sensor, a rigid transform), so that
//     p_world = pose * p_sensor.
// Streaming keeps memory low: a long sequence is never held in RAM at once.
#pragma once

#include <Eigen/Geometry>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace psv {

using Point = pcl::PointXYZ;
using Cloud = pcl::PointCloud<Point>;

/// One LiDAR scan: points in the sensor frame and the sensor pose.
struct Scan {
    std::size_t index = 0;          ///< position in the sequence (0, 1, 2, ...)
    double timestamp = 0.0;         ///< [s]
    std::string name;               ///< file name or message id, for messages and logs
    Cloud::Ptr cloud;               ///< points in the sensor frame
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity(); ///< T_world_sensor
};

/// The scans of a dataset, in recording order.
class ScanSource {
public:
    virtual ~ScanSource() = default;
    /// Fill `scan` with the next scan. Returns false at the end of the sequence.
    virtual bool next(Scan& scan) = 0;
    /// Number of scans in the sequence, or 0 if unknown.
    virtual std::size_t size() const = 0;
    /// One-line description for logs, e.g. "generic folder /data/seq (5542 scans)".
    virtual std::string description() const = 0;
};

/// Options that only some sources use.
struct SourceOptions {
    // mulran-bag: topics and rosbag2 storage plugin ("sqlite3" or "mcap").
    std::string cloud_topic = "/os1_points";
    std::string pose_topic = "/gt";
    std::string storage_id = "sqlite3";
};

/// Open the dataset at `path`. Dataset types:
///   "generic"        `<path>/poses.csv` + `<path>/clouds/<scan>.{pcd,bin,ply}`
///   "oxford-forest"  `<path>/slam_poses.csv` + `<path>/individual_clouds/<scan>.pcd`
///   "mulran-bag"     a ROS 2 bag of a MulRan sequence (only if built with ROS 2)
/// See docs/file_formats.md. Throws std::runtime_error on bad input.
std::unique_ptr<ScanSource> openScanSource(const std::string& type, const std::string& path,
                                           const SourceOptions& options = SourceOptions());

/// The dataset types this build supports.
std::vector<std::string> availableSourceTypes();

// ---------------------------------------------------------------------------------------
// Building blocks, exposed for tests and for writing your own source.

/// One row of a poses CSV: "scan,timestamp,x,y,z,qx,qy,qz,qw".
struct PoseRow {
    std::string scan;
    double timestamp = 0.0;
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
};

/// Parse a poses CSV. The first line is skipped if it is a header (non-numeric timestamp).
std::vector<PoseRow> readPosesCsv(const std::string& path);

/// Load a point cloud from .pcd, .ply or .bin (KITTI/MulRan layout: float32 x, y, z, intensity).
Cloud::Ptr loadCloudFile(const std::string& path);

} // namespace psv

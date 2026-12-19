// "mulran-bag" scan source: reads a ROS 2 bag of a MulRan sequence directly.
// Compiled only when ROS 2 (rosbag2_cpp) is found.
#include "psv/scan_source.hpp"

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/converter_options.hpp>
#include <rosbag2_cpp/readers/sequential_reader.hpp>
#include <rosbag2_storage/storage_options.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace psv {
namespace {

double stampToSeconds(const builtin_interfaces::msg::Time& stamp) {
    return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1.0e-9;
}

// MulRan extrinsic calibration: pose of the Ouster LiDAR in the vehicle base frame.
Eigen::Isometry3d mulranLidarToBase() {
    const double deg = M_PI / 180.0;
    const Eigen::Matrix3d Rx = Eigen::AngleAxisd(0.0001 * deg, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const Eigen::Matrix3d Ry = Eigen::AngleAxisd(0.0003 * deg, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Matrix3d Rz = Eigen::AngleAxisd(179.6654 * deg, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = Rz * Ry * Rx;
    T.translation() = Eigen::Vector3d(1.7042, -0.021, 1.8047);
    return T;
}

class MulranBagSource : public ScanSource {
public:
    MulranBagSource(const std::string& path, const SourceOptions& options)
        : path_(path)
        , options_(options) {
        readGroundTruth();
        openReader(reader_, {options_.cloud_topic});
    }

    bool next(Scan& scan) override {
        while (reader_.has_next()) {
            auto message = reader_.read_next();
            if (message->topic_name != options_.cloud_topic)
                continue;
            sensor_msgs::msg::PointCloud2 msg;
            rclcpp::Serialization<sensor_msgs::msg::PointCloud2> serialization;
            rclcpp::SerializedMessage serialized(*message->serialized_data);
            serialization.deserialize_message(&serialized, &msg);

            scan.index = next_index_++;
            scan.timestamp = stampToSeconds(msg.header.stamp);
            scan.name = std::to_string(scan.index);
            scan.cloud.reset(new Cloud);
            pcl::fromROSMsg(msg, *scan.cloud);
            scan.pose = closestPose(scan.timestamp);
            return true;
        }
        return false;
    }

    std::size_t size() const override {
        return 0; // unknown without reading the bag
    }

    std::string description() const override {
        return "mulran-bag " + path_ + " (" + std::to_string(gt_times_.size()) + " ground-truth poses)";
    }

private:
    void openReader(rosbag2_cpp::readers::SequentialReader& reader, const std::vector<std::string>& topics) {
        rosbag2_storage::StorageOptions storage_options;
        storage_options.uri = path_;
        storage_options.storage_id = options_.storage_id;
        rosbag2_cpp::ConverterOptions converter_options;
        converter_options.input_serialization_format = "cdr";
        converter_options.output_serialization_format = "cdr";
        reader.open(storage_options, converter_options);
        rosbag2_storage::StorageFilter filter;
        filter.topics = topics;
        reader.set_filter(filter);
    }

    // First pass: all ground-truth poses, expressed relative to the first LiDAR pose:
    //   T_i = (T_gt_0 * T_base_lidar)^-1 * (T_gt_i * T_base_lidar)
    void readGroundTruth() {
        rosbag2_cpp::readers::SequentialReader reader;
        openReader(reader, {options_.pose_topic});
        const Eigen::Isometry3d lidar_to_base = mulranLidarToBase();
        bool have_init = false;
        Eigen::Isometry3d init_inv = Eigen::Isometry3d::Identity();
        while (reader.has_next()) {
            auto message = reader.read_next();
            if (message->topic_name != options_.pose_topic)
                continue;
            geometry_msgs::msg::PoseStamped msg;
            rclcpp::Serialization<geometry_msgs::msg::PoseStamped> serialization;
            rclcpp::SerializedMessage serialized(*message->serialized_data);
            serialization.deserialize_message(&serialized, &msg);

            const auto& p = msg.pose.position;
            const auto& o = msg.pose.orientation;
            Eigen::Isometry3d gt = Eigen::Isometry3d::Identity();
            gt.linear() = Eigen::Quaterniond(o.w, o.x, o.y, o.z).toRotationMatrix();
            gt.translation() = Eigen::Vector3d(p.x, p.y, p.z);
            const Eigen::Isometry3d lidar_world = gt * lidar_to_base;
            if (!have_init) {
                init_inv = lidar_world.inverse();
                have_init = true;
            }
            gt_times_.push_back(stampToSeconds(msg.header.stamp));
            gt_poses_.push_back(init_inv * lidar_world);
        }
        reader.close();
        if (gt_times_.empty())
            throw std::runtime_error("mulran-bag: no messages on pose topic '" + options_.pose_topic + "' in " +
                                     path_);
        if (!std::is_sorted(gt_times_.begin(), gt_times_.end()))
            throw std::runtime_error("mulran-bag: ground-truth timestamps are not increasing in " + path_);
    }

    // Ground-truth pose with the closest timestamp (the earlier one on a tie, like the old code).
    Eigen::Isometry3d closestPose(double t) const {
        const auto it = std::lower_bound(gt_times_.begin(), gt_times_.end(), t);
        std::size_t best = static_cast<std::size_t>(it - gt_times_.begin());
        if (best == gt_times_.size())
            best = gt_times_.size() - 1;
        else if (best > 0 && std::abs(t - gt_times_[best - 1]) <= std::abs(gt_times_[best] - t))
            best -= 1;
        return gt_poses_[best];
    }

    std::string path_;
    SourceOptions options_;
    rosbag2_cpp::readers::SequentialReader reader_;
    std::vector<double> gt_times_;
    std::vector<Eigen::Isometry3d> gt_poses_;
    std::size_t next_index_ = 0;
};

} // namespace

std::unique_ptr<ScanSource> openMulranBag(const std::string& path, const SourceOptions& options) {
    return std::make_unique<MulranBagSource>(path, options);
}

} // namespace psv

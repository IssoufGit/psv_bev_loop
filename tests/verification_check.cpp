// geometricVerification and geometricVerificationAndDraw on a synthetic loop: the same scene seen
// twice, sampled with different noise and moved by a known 2D rigid motion. Both must accept the
// pair with the same kind of result, and the draw version must return one match image per layer.
#include "psv_bev_loop.hpp"

namespace {

struct Blob {
    float x, y, z, radius;
};

// Ground, tree trunks and bushes (point clusters) between 0 and 3 m, sampled with `seed`.
pcl::PointCloud<pcl::PointXYZ>::Ptr makeScene(const std::vector<Blob>& blobs, unsigned seed) {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-20.0f, 20.0f);
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (int i = 0; i < 150000; ++i)
        cloud->push_back(pcl::PointXYZ(u(rng), u(rng), 0.02f * n(rng)));
    for (const Blob& b : blobs)
        for (int k = 0; k < 1500; ++k)
            cloud->push_back(pcl::PointXYZ(b.x + b.radius * n(rng), b.y + b.radius * n(rng),
                                           std::max(0.0f, b.z + b.radius * n(rng))));
    return cloud;
}

// Rotation by yaw_deg about z, then translation (tx, ty).
void moveCloud(pcl::PointCloud<pcl::PointXYZ>& cloud, float yaw_deg, float tx, float ty) {
    const float c = std::cos(yaw_deg * static_cast<float>(CV_PI) / 180.0f);
    const float s = std::sin(yaw_deg * static_cast<float>(CV_PI) / 180.0f);
    for (auto& p : cloud.points) {
        const float x = c * p.x - s * p.y + tx, y = s * p.x + c * p.y + ty;
        p.x = x;
        p.y = y;
    }
}

struct Features {
    std::array<cv::Mat, NUM_LAYERS> bev, descriptors;
    std::array<std::vector<cv::KeyPoint>, NUM_LAYERS> keypoints;
};

Features computeFeatures(const PSV_BEV_LOOP& lcd, const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud) {
    Features f;
    const auto layers = lcd.buildLayeredClouds<pcl::PointXYZ>(cloud);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        lcd.computeSurfaceVariationSingleLayer<pcl::PointXYZ>(layers[l], f.bev[l]);
        lcd.computeOrbFromSurfaceVariation(f.bev[l], f.keypoints[l], f.descriptors[l]);
    }
    return f;
}

} // namespace

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-15.0f, 15.0f), z(0.2f, 2.4f), r(0.15f, 0.6f);
    std::vector<Blob> blobs;
    for (int i = 0; i < 150; ++i)
        blobs.push_back({u(rng), u(rng), z(rng), r(rng)});

    Config config;
    config.max_range = 30.0f;
    config.ransacNumInliers = 2;
    const PSV_BEV_LOOP lcd(config);

    const auto query_cloud = makeScene(blobs, 1);
    const auto loop_cloud = makeScene(blobs, 2);
    moveCloud(*loop_cloud, 5.0f, 1.0f, -0.5f);
    const Features query = computeFeatures(lcd, query_cloud);
    const Features loop = computeFeatures(lcd, loop_cloud);

    const auto plain =
        lcd.geometricVerification(query.descriptors, loop.descriptors, query.keypoints, loop.keypoints);
    std::array<cv::Mat, NUM_LAYERS> images;
    const auto drawn = lcd.geometricVerificationAndDraw(query.descriptors, loop.descriptors, query.keypoints,
                                                        loop.keypoints, query.bev, loop.bev, images);

    for (int l = 0; l < NUM_LAYERS; ++l)
        std::cout << "layer " << l << ": " << query.keypoints[l].size() << " / " << loop.keypoints[l].size()
                  << " keypoints, match image " << images[l].cols << "x" << images[l].rows << "\n";
    if (!plain || !drawn) {
        std::cout << "not accepted: geometricVerification " << bool(plain) << ", AndDraw " << bool(drawn)
                  << "\n";
        return 1;
    }
    const auto yaw = [](const Eigen::Affine2f& T) {
        return std::atan2(T(1, 0), T(0, 0)) * 180.0f / static_cast<float>(CV_PI);
    };
    std::cout << "geometricVerification: " << plain->second << " inliers, yaw " << yaw(plain->first)
              << " deg, t " << plain->first.translation().transpose() << "\n"
              << "geometricVerificationAndDraw: " << drawn->second << " inliers, yaw " << yaw(drawn->first)
              << " deg, t " << drawn->first.translation().transpose() << "\n";

    // RANSAC is randomly seeded, so the two calls agree within the layer tolerances, not exactly.
    const bool same_pose = std::fabs(yaw(plain->first) - yaw(drawn->first)) < config.angleTh &&
                           (plain->first.translation() - drawn->first.translation()).norm() < config.distTh;
    // The loop was moved by 5 deg and (1, -0.5) m.
    const bool true_pose = std::fabs(yaw(plain->first) - 5.0f) < 1.0f &&
                           (plain->first.translation() - Eigen::Vector2f(1.0f, -0.5f)).norm() < 0.3f;
    bool images_ok = true;
    for (int l = 0; l < NUM_LAYERS; ++l)
        images_ok = images_ok && images[l].cols == query.bev[l].cols + loop.bev[l].cols;
    return same_pose && true_pose && images_ok ? 0 : 1;
}

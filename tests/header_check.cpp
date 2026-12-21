// Compile-and-run check: includes the header-only loop closure, builds BEV images for a
// synthetic cloud and runs ORB on them. If this builds, the dependencies are set up
// correctly for using psv_bev_loop.hpp in your own project.
// The program has a second source file that includes the header too (header_second_tu.cpp).
//
// psv_bev_loop.hpp uses a few standard headers and OpenMP without including them itself,
// so they must come first.
#include <omp.h>

#include <chrono>
#include <iostream>
#include <mutex>
#include <random>
#include <set>

#include "psv_bev_loop.hpp"

int secondTranslationUnitOrbFeatures(); // tests/header_second_tu.cpp

int main() {
    if (secondTranslationUnitOrbFeatures() != NUM_ORB_FEATURES)
        return 1;

    // A 40 m x 40 m ground plane with a few "trees" (vertical cylinders).
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-20.0f, 20.0f);
    std::normal_distribution<float> noise(0.0f, 0.02f);
    for (int i = 0; i < 200000; ++i)
        cloud->push_back(pcl::PointXYZ(u(rng), u(rng), noise(rng)));
    for (int t = 0; t < 60; ++t) {
        const float cx = u(rng), cy = u(rng);
        for (int k = 0; k < 2000; ++k) {
            const float a = 6.2832f * static_cast<float>(k % 50) / 50.0f;
            const float z = 3.0f * static_cast<float>(k / 50) / 40.0f;
            cloud->push_back(pcl::PointXYZ(cx + 0.3f * std::cos(a), cy + 0.3f * std::sin(a), z));
        }
    }

    Config config;
    config.max_range = 30.0f;
    PSV_BEV_LOOP lcd(config);

    const auto layers = lcd.buildLayeredClouds<pcl::PointXYZ>(cloud);
    size_t total_keypoints = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        cv::Mat bev, descriptors;
        std::vector<cv::KeyPoint> keypoints;
        lcd.computeSurfaceVariationSingleLayer<pcl::PointXYZ>(layers[l], bev);
        lcd.computeOrbFromSurfaceVariation(bev, keypoints, descriptors);
        std::cout << "layer " << l << ": " << layers[l].size() << " points, BEV " << bev.cols << "x"
                  << bev.rows << ", " << keypoints.size() << " ORB keypoints\n";
        total_keypoints += keypoints.size();
    }
    return total_keypoints > 0 ? 0 : 1;
}

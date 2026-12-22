// Writes a tiny "generic" dataset (poses.csv + clouds in .pcd/.bin) to a temporary folder and
// reads it back through openScanSource.
#include "psv/scan_source.hpp"

#include <pcl/io/pcd_io.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

int main() {
    const fs::path root = fs::temp_directory_path() / "psv_scan_source_check";
    fs::remove_all(root);
    fs::create_directories(root / "clouds");

    // scan 000: PCD with 3 points; scan 001: KITTI-style .bin with 2 points
    psv::Cloud c0;
    c0.push_back(psv::Point(1, 2, 3));
    c0.push_back(psv::Point(4, 5, 6));
    c0.push_back(psv::Point(7, 8, 9));
    pcl::io::savePCDFileBinary((root / "clouds" / "000.pcd").string(), c0);
    {
        const float bin[] = {1, 0, 0, 0.5f, 0, 1, 0, 0.7f};
        std::ofstream(root / "clouds" / "001.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(bin), sizeof(bin));
    }
    // 90 deg yaw: q = (w, x, y, z) = (cos 45, 0, 0, sin 45)
    std::ofstream(root / "poses.csv") << "scan,timestamp,x,y,z,qx,qy,qz,qw\n"
                                      << "000,10.0,0,0,0,0,0,0,1\n"
                                      << "001,10.1,1.5,0,0,0,0,0.7071068,0.7071068\n";

    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::cerr << "FAIL: " << what << "\n";
            ++failures;
        }
    };

    auto source = psv::openScanSource("generic", root.string());
    std::cout << source->description() << "\n";
    check(source->size() == 2, "size");

    psv::Scan s;
    check(source->next(s), "first scan");
    check(s.index == 0 && s.name == "000" && s.cloud->size() == 3, "first scan content");
    check(source->next(s), "second scan");
    check(s.index == 1 && s.cloud->size() == 2 && std::abs(s.timestamp - 10.1) < 1e-9, "second scan content");
    const Eigen::Vector3d p = s.pose * Eigen::Vector3d(1, 0, 0); // x axis rotated to y, then shifted
    check((p - Eigen::Vector3d(1.5, 1, 0)).norm() < 1e-6, "pose applied as T_world_sensor");
    check(!source->next(s), "end of sequence");

    bool threw = false;
    try {
        psv::openScanSource("no-such-type", root.string());
    } catch (const std::runtime_error& e) {
        threw = true;
        std::cout << "  rejected as expected: " << e.what() << "\n";
    }
    check(threw, "unknown dataset type is rejected");

    fs::remove_all(root);
    std::cout << (failures == 0 ? "scan_source_check: OK\n" : "scan_source_check: FAILED\n");
    return failures == 0 ? 0 : 1;
}

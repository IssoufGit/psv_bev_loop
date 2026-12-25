// The submap store of PSV_BEV_LOOP: add, get, update and clear; verification, HBST and DBoW by
// submap id; and the warning when the settings differ from the vocabulary's record.
// Argument: the path of vocab/sv_vocab.dbow (its record vocab/sv_vocab.yaml is next to it).
#include "psv_bev_loop.hpp"

#include <functional>
#include <sstream>

namespace {

struct Blob {
    float x, y, z, radius;
};

// Ground and point clusters between 0 and 3 m: the layout comes from layout_seed, the sampling
// noise from seed (the same layout with two seeds is the same place seen twice).
pcl::PointCloud<pcl::PointXYZ>::Ptr makeScene(unsigned layout_seed, unsigned seed) {
    std::mt19937 layout(layout_seed);
    std::uniform_real_distribution<float> u(-15.0f, 15.0f), z(0.2f, 2.4f), r(0.15f, 0.6f);
    std::vector<Blob> blobs;
    for (int i = 0; i < 150; ++i)
        blobs.push_back({u(layout), u(layout), z(layout), r(layout)});

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> g(-20.0f, 20.0f);
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (int i = 0; i < 150000; ++i)
        cloud->push_back(pcl::PointXYZ(g(rng), g(rng), 0.02f * n(rng)));
    for (const Blob& b : blobs)
        for (int k = 0; k < 1500; ++k)
            cloud->push_back(pcl::PointXYZ(b.x + b.radius * n(rng), b.y + b.radius * n(rng),
                                           std::max(0.0f, b.z + b.radius * n(rng))));
    return cloud;
}

struct Features {
    std::array<std::vector<cv::KeyPoint>, NUM_LAYERS> keypoints;
    std::array<cv::Mat, NUM_LAYERS> descriptors;
};

Features computeFeatures(const PSV_BEV_LOOP& lcd, const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud) {
    Features f;
    const auto layers = lcd.buildLayeredClouds<pcl::PointXYZ>(cloud);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        cv::Mat bev;
        lcd.computeSurfaceVariationSingleLayer<pcl::PointXYZ>(layers[l], bev);
        lcd.computeOrbFromSurfaceVariation(bev, f.keypoints[l], f.descriptors[l]);
    }
    return f;
}

// What `call` prints on std::cerr.
std::string cerrOf(const std::function<void()>& call) {
    std::ostringstream captured;
    std::streambuf* old = std::cerr.rdbuf(captured.rdbuf());
    call();
    std::cerr.rdbuf(old);
    return captured.str();
}

int failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "ok:   " : "FAIL: ") << what << "\n";
    failures += ok ? 0 : 1;
}

template <typename E>
bool throws(const std::function<void()>& call) {
    try {
        call();
    } catch (const E&) {
        return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: psv_submap_check <vocab/sv_vocab.dbow>\n";
        return 2;
    }
    Config config;
    config.max_range = 30.0f;
    config.ransacNumInliers = 2;
    PSV_BEV_LOOP lcd(config);

    // Submap 0: a place; 1-5: other places; 6: the first place seen again.
    std::vector<Features> features;
    features.push_back(computeFeatures(lcd, makeScene(7, 1)));
    for (unsigned s = 1; s <= 5; ++s)
        features.push_back(computeFeatures(lcd, makeScene(100 + s, s)));
    features.push_back(computeFeatures(lcd, makeScene(7, 2)));

    // Store, without a vocabulary.
    check(lcd.empty() && lcd.size() == 0, "empty at the start");
    bool ids_ok = true;
    for (size_t i = 0; i < features.size(); ++i)
        ids_ok = ids_ok && lcd.addSubmap({10 * i, 10 * i + 1}, features[i].keypoints, features[i].descriptors) ==
                               static_cast<int>(i);
    check(ids_ok && lcd.size() == features.size(), "addSubmap returns 0, 1, 2, ...");
    const LoopSubmap s1 = lcd.getSubmap(1);
    check(s1.frame_indices == std::vector<size_t>({10, 11}) &&
              cv::norm(s1.descriptors[0], features[1].descriptors[0], cv::NORM_HAMMING) == 0,
          "getSubmap returns what was added");
    check(throws<std::out_of_range>([&] { lcd.getSubmap(7); }), "getSubmap of an unknown id throws");
    check(throws<std::invalid_argument>([&] {
              auto keypoints = features[0].keypoints;
              keypoints[1].pop_back();
              lcd.addSubmap({}, keypoints, features[0].descriptors);
          }),
          "addSubmap with fewer keypoints than descriptors throws");
    check(throws<std::runtime_error>([&] {
              std::vector<int> ids;
              lcd.queryLoop(features[6].descriptors, 5, ids);
          }),
          "queryLoop without a vocabulary throws");

    // Verification by id.
    const auto same = lcd.geometricVerification(features[6].keypoints, features[6].descriptors, 0);
    const auto other = lcd.geometricVerification(features[6].keypoints, features[6].descriptors, 3);
    check(same && (!other || other->second < same->second / 4), "verification by id accepts the same place");

    // HBST on the store: each submap in order; submap 6 finds submap 0 first.
    std::vector<int> closures;
    for (int id = 0; id < static_cast<int>(features.size()); ++id)
        lcd.loop_closing_hbst(id, closures);
    check(!closures.empty() && closures.front() == 0, "loop_closing_hbst(6) finds submap 0 first");

    // DBoW: loading a vocabulary adds the submaps already stored; the warning lists the settings
    // that differ from the vocabulary's record (max_range 50, here 30, among others).
    const std::string warning = cerrOf([&] { lcd.loadVocab(argv[1]); });
    check(warning.find("max_range 50, the settings have 30") != std::string::npos,
          "loadVocab warns about a setting that differs from the record");
    std::vector<int> ids;
    lcd.queryLoop(features[6].descriptors, 5, ids);
    std::cout << "queryLoop ids:";
    for (int id : ids)
        std::cout << " " << id;
    std::cout << "\n";
    const bool in_range = std::all_of(ids.begin(), ids.end(), [](int id) { return id >= 0 && id <= 5; });
    check(!ids.empty() && ids.front() == 0 && in_range, "queryLoop on the stored submaps ranks submap 0 first");
    Config trained = config;
    trained.grid_step = 0.25f;
    trained.max_range = 50.0f;
    trained.layer_coarse_step = 2.0f;
    trained.hRef = {0.5f, 1.5f, 2.5f};
    check(cerrOf([&] { lcd.setConfig(trained); }).empty(), "setConfig with the record's settings: no warning");
    cerrOf([&] { lcd.setConfig(config); }); // back to the test settings (warns again)

    // Update: submap 0 gets another place's features; the verification follows them.
    lcd.updateSubmap(0, features[4].keypoints, features[4].descriptors);
    const auto updated = lcd.geometricVerification(features[6].keypoints, features[6].descriptors, 0);
    check(lcd.getSubmap(0).frame_indices == std::vector<size_t>({0, 1}) &&
              (!updated || updated->second < same->second / 4),
          "updateSubmap replaces the features and keeps the frame indices");

    lcd.clearData();
    check(lcd.empty() && throws<std::out_of_range>([&] { lcd.getSubmap(0); }), "clearData empties the store");
    check(lcd.addSubmap({}, features[0].keypoints, features[0].descriptors) == 0, "ids start at 0 again");

    std::cout << (failures ? "FAILED: " + std::to_string(failures) : std::string("all passed")) << "\n";
    return failures ? 1 : 0;
}

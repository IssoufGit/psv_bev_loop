// The only source file of the tools that includes psv_bev_loop.hpp (see detector.hpp).
#include "psv/header_config.hpp"

#include "psv/detector.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace psv {

struct Detector::Impl {
    explicit Impl(const Params& p)
        : params(p)
        , lcd(toHeaderConfig(p)) {}
    Params params;
    PSV_BEV_LOOP lcd;
    bool vocabulary_loaded = false;
};

Detector::Detector(const Params& params)
    : impl_(std::make_unique<Impl>(params)) {}

Detector::~Detector() = default;

KeyframeFeatures Detector::computeFeatures(const Cloud::Ptr& local_map) const {
    if (!local_map)
        throw std::invalid_argument("Detector::computeFeatures: null cloud");
    KeyframeFeatures f;
    const auto layers = impl_->lcd.buildLayeredClouds<Point>(local_map);
    for (int l = 0; l < kNumLayers; ++l) {
        impl_->lcd.computeSurfaceVariationSingleLayer<Point>(layers[l], f.bev[l]);
        impl_->lcd.computeOrbFromSurfaceVariation(f.bev[l], f.keypoints[l], f.descriptors[l]);
    }
    return f;
}

void Detector::loadVocabulary(const std::string& path) {
    std::ifstream probe(path, std::ios::binary);
    if (!probe)
        throw std::runtime_error("cannot open vocabulary file: " + path);
    impl_->lcd.loadVocab(path);
    impl_->vocabulary_loaded = true;
}

void Detector::addToDatabase(const KeyframeFeatures& features) {
    if (!impl_->vocabulary_loaded)
        throw std::logic_error("Detector::addToDatabase: load a vocabulary first");
    impl_->lcd.addSubmap({}, features.keypoints, features.descriptors);
}

std::vector<int> Detector::queryDatabase(const KeyframeFeatures& features, int max_id) {
    if (!impl_->vocabulary_loaded)
        throw std::logic_error("Detector::queryDatabase: load a vocabulary first");
    std::vector<int> ids;
    impl_->lcd.queryLoop(features.descriptors, max_id, ids);
    return ids;
}

std::vector<int> Detector::hbstMatchAndAdd(int id, const KeyframeFeatures& features) {
    const int stored = impl_->lcd.addSubmap({}, features.keypoints, features.descriptors);
    if (stored != id)
        throw std::logic_error("Detector::hbstMatchAndAdd: keyframe " + std::to_string(id) +
                               " added as the header's submap " + std::to_string(stored) +
                               "; add the keyframes in order, from 0");
    std::vector<int> ids;
    impl_->lcd.loop_closing_hbst(id, ids);
    return ids;
}

namespace {

std::optional<Verification> toVerification(const boost::optional<std::pair<Eigen::Affine2f, int>>& result) {
    if (!result)
        return std::nullopt;
    const Eigen::Affine2f& T = result->first;
    Verification v;
    v.inliers = result->second;
    v.dx = T.translation().x();
    v.dy = T.translation().y();
    v.yaw_deg = std::atan2(T.linear()(1, 0), T.linear()(0, 0)) * 180.0f / static_cast<float>(M_PI);
    return v;
}

} // namespace

std::optional<Verification> Detector::verify(const KeyframeFeatures& query,
                                             const KeyframeFeatures& candidate) const {
    return toVerification(impl_->lcd.geometricVerification(query.descriptors, candidate.descriptors,
                                                           query.keypoints, candidate.keypoints));
}

std::optional<Verification> Detector::verifyAndDraw(const KeyframeFeatures& query, const KeyframeFeatures& candidate,
                                                    std::array<cv::Mat, kNumLayers>& match_images) const {
    return toVerification(impl_->lcd.geometricVerificationAndDraw(query.descriptors, candidate.descriptors,
                                                                  query.keypoints, candidate.keypoints, query.bev,
                                                                  candidate.bev, match_images));
}

void Detector::clear() {
    impl_->lcd.clearData(); // with a vocabulary, the database is rebuilt empty
}

} // namespace psv

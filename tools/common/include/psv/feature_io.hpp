// Reading and writing the output of psv_extract (an "extracted sequence" folder):
//
//   <out>/keyframes.csv              one line per keyframe (see writeKeyframesCsv)
//   <out>/features/kf_000123.yml.gz  keypoints + descriptors of the 3 layers (cv::FileStorage)
//   <out>/bev/kf_000123_l0.png ...   BEV images (optional, for inspection)
//   <out>/config.yaml                parameters used
//   <out>/extract_info.yaml          what was extracted, from where, when
//
// The feature files can also be read from Python with cv2.FileStorage.
#pragma once

#include "psv/keyframe.hpp"
#include "psv/params.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace psv {

/// Write keyframes.csv. Columns:
///   kf_id,timestamp,x,y,z,qx,qy,qz,qw,first_scan,median_scan,last_scan
void writeKeyframesCsv(const std::string& path, const std::vector<KeyframeInfo>& keyframes);
/// Read a keyframes.csv.
std::vector<KeyframeInfo> readKeyframesCsv(const std::string& path);

/// Write one keyframe's features. Nodes: keypoints_l0, descriptors_l0, keypoints_l1, ...
void saveFeatures(const std::string& path, const KeyframeFeatures& features);
/// Read one keyframe's features file; the BEV images are left empty.
KeyframeFeatures loadFeatures(const std::string& path);

/// Writes `bev/kf_<id>_l<layer>.png` (lossless 8-bit) for each layer.
void saveBevImages(const std::filesystem::path& dir, int keyframe_id, const KeyframeFeatures& features);

/// Reads the images written by saveBevImages into features.bev. Returns false (and leaves
/// features.bev unchanged) if they are not all there.
bool loadBevImages(const std::filesystem::path& dir, int keyframe_id, KeyframeFeatures& features);

// File names inside an extracted sequence folder.
std::string featureFileName(int keyframe_id); ///< "kf_000123.yml.gz"

/// An extracted sequence (output folder of psv_extract): keyframes and parameters, with features
/// loaded on demand.
class ExtractedSequence {
public:
    /// Throws std::runtime_error if the folder is not a psv_extract output.
    explicit ExtractedSequence(const std::filesystem::path& root);

    const std::filesystem::path& root() const {
        return root_;
    }
    /// The parameters the features were extracted with (its config.yaml).
    const Params& params() const {
        return params_;
    }
    /// Its keyframes.csv.
    const std::vector<KeyframeInfo>& keyframes() const {
        return keyframes_;
    }
    std::size_t size() const {
        return keyframes_.size();
    }
    KeyframeFeatures loadFeatures(int keyframe_id) const;

private:
    std::filesystem::path root_;
    Params params_;
    std::vector<KeyframeInfo> keyframes_;
};

/// True if the BEV / keyframe parameters of two configs are identical (the parameters that
/// change the features). Fills `difference` with the first differing key.
bool sameFeatureParams(const Params& a, const Params& b, std::string* difference = nullptr);

} // namespace psv

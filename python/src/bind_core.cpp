// (B) The algorithm class PSV_BEV_LOOP of include/psv_bev_loop.hpp, method by method, for using
// the method in your own system. Method names are snake_case; each docstring names the C++
// method. Arrays follow convert.hpp; ORB matches are (M, 3) float32: query index, train index,
// Hamming distance. A 2D pose is a 3x3 matrix, a 3D pose 4x4.
#include "convert.hpp"

#include "psv/header_config.hpp"
#include "psv/keyframe.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>

namespace nb = nanobind;
using namespace nb::literals;
namespace fs = std::filesystem;

namespace psv_py {
namespace {

using Descriptors = std::array<cv::Mat, NUM_LAYERS>;
using Keypoints = std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>;
using Pose2 = Eigen::Matrix3f;

// PSV_BEV_LOOP dereferences its DBoW database without checking that a vocabulary exists. The
// wrapper keeps track of it, so Python gets an exception instead of a crash.
struct Loop {
    explicit Loop(const Config& c)
        : lcd(c) {}
    PSV_BEV_LOOP lcd;
    bool has_vocabulary = false;
    int training_frames = 0;

    void needVocabulary(const char* what) const {
        if (!has_vocabulary)
            throw std::runtime_error(std::string(what) + ": load or train a vocabulary first");
    }
};

Descriptors toDescriptors(const nb::sequence& s) {
    return listToLayers<cv::Mat>(s, numpyToDescriptors);
}
Keypoints toKeypoints(const nb::sequence& s) {
    return listToLayers<std::vector<cv::KeyPoint>>(s, numpyToKeypoints);
}
std::array<cv::Mat, NUM_LAYERS> toImages(const nb::sequence& s) {
    return listToLayers<cv::Mat>(s, numpyToMat);
}

nb::object matchesToNumpy(const std::vector<cv::DMatch>& matches) {
    auto arr = newArray<float>({matches.size(), 3});
    float* p = arr.data();
    for (const auto& m : matches) {
        *p++ = static_cast<float>(m.queryIdx);
        *p++ = static_cast<float>(m.trainIdx);
        *p++ = m.distance;
    }
    return nb::cast(arr);
}

std::vector<cv::DMatch> numpyToMatches(const nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>& a) {
    if (a.shape(1) < 2)
        throw std::invalid_argument("expected matches of shape (M, 2) or (M, 3)");
    std::vector<cv::DMatch> matches(a.shape(0));
    for (size_t i = 0; i < matches.size(); ++i) {
        const float* r = a.data() + i * a.shape(1);
        matches[i].queryIdx = static_cast<int>(r[0]);
        matches[i].trainIdx = static_cast<int>(r[1]);
        matches[i].distance = a.shape(1) > 2 ? r[2] : 0.0f;
    }
    return matches;
}

nb::object resultToPython(const boost::optional<std::pair<Eigen::Affine2f, int>>& r) {
    if (!r)
        return nb::none();
    return nb::make_tuple(Pose2(r->first.matrix()), r->second);
}

nb::object cloudLayersToList(const std::vector<pcl::PointCloud<pcl::PointXYZ>>& layers) {
    nb::list out;
    for (const auto& l : layers)
        out.append(cloudToNumpy(pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>(l))));
    return out;
}

} // namespace

void bindCore(nb::module_& m) {
    nb::class_<Config>(m, "Config",
                       "Parameters of PSV_BEV_LOOP (struct Config of include/psv_bev_loop.hpp), with the header's\n"
                       "defaults. Config.from_params(params) gives the values the pipeline uses.")
        .def(nb::init<>())
        .def_static("from_params", &psv::toHeaderConfig, "params"_a,
                    "The Config the pipeline builds from Params (as the tools do).")
        .def_rw("grid_step", &Config::grid_step, "[m] pixel size of the BEV images")
        .def_rw("max_range", &Config::max_range, "[m] points with |x| or |y| larger are ignored")
        .def_rw("trainframes_min", &Config::trainframes_min, "frames needed before train_vocab trains")
        .def_rw("hRef", &Config::hRef, "[m] thickness of each layer; assign a whole list of 3 values")
        .def_rw("layer_coarse_step", &Config::layer_coarse_step, "[m] cell size used to find the ground height")
        .def_rw("ransacNumInliers", &Config::ransacNumInliers, "a layer needs more RANSAC inliers than this")
        .def_rw("inlierDistThSq", &Config::inlierDistThSq, "[m^2] squared RANSAC inlier distance")
        .def_rw("angleTh", &Config::angleTh, "[deg] max yaw difference between layer poses")
        .def_rw("distTh", &Config::distTh, "[m] max translation difference between layer poses")
        .def_rw("hamming_distance_threshold", &Config::hamming_distance_threshold, "HBST max Hamming distance")
        .def_rw("ransac_verbose_flag", &Config::ransac_verbose_flag)
        .def_rw("prune_matches", &Config::prune_matches)
        .def_rw("cross_check_matches", &Config::cross_check_matches)
        .def_rw("num_orb_features", &Config::num_orb_features)
        .def_rw("ransac_iterations", &Config::ransac_iterations)
        .def("__repr__", [](const Config& c) {
            std::ostringstream s;
            s << std::boolalpha << "Config(grid_step=" << c.grid_step << ", max_range=" << c.max_range
              << ", hRef=[" << c.hRef[0] << ", " << c.hRef[1] << ", " << c.hRef[2]
              << "], layer_coarse_step=" << c.layer_coarse_step << ", ransacNumInliers=" << c.ransacNumInliers
              << ", inlierDistThSq=" << c.inlierDistThSq << ", angleTh=" << c.angleTh << ", distTh=" << c.distTh
              << ", hamming_distance_threshold=" << c.hamming_distance_threshold
              << ", prune_matches=" << c.prune_matches << ", cross_check_matches=" << c.cross_check_matches
              << ", num_orb_features=" << c.num_orb_features << ", ransac_iterations=" << c.ransac_iterations
              << ", trainframes_min=" << c.trainframes_min << ")";
            return s.str();
        });

    nb::class_<ClosureCandidate>(m, "ClosureCandidate", "A loop candidate of loop_closing_hbst_v1.")
        .def_ro("source_id", &ClosureCandidate::source_id)
        .def_ro("target_id", &ClosureCandidate::target_id)
        .def_ro("pose", &ClosureCandidate::pose, "4x4")
        .def_ro("number_of_inliers", &ClosureCandidate::number_of_inliers);

    nb::class_<Loop>(m, "PsvBevLoop",
                     "The loop closure detector of include/psv_bev_loop.hpp (class PSV_BEV_LOOP).\n"
                     "Per-layer data are lists of 3 arrays: BEV images, keypoints (K, 7), descriptors (K, 32).")
        .def(nb::init<const Config&>(), "config"_a = Config())
        .def_prop_rw(
            "config", [](const Loop& l) { return l.lcd.getConfig(); },
            [](Loop& l, const Config& c) { l.lcd.setConfig(c); }, "getConfig / setConfig (a copy)")

        // --- BEV images and features
        .def(
            "build_layered_clouds",
            [](const Loop& l, const CloudArray& cloud) {
                const auto c = numpyToCloud(cloud);
                std::vector<pcl::PointCloud<pcl::PointXYZ>> layers;
                {
                    nb::gil_scoped_release release;
                    layers = l.lcd.buildLayeredClouds<pcl::PointXYZ>(c);
                }
                return cloudLayersToList(layers);
            },
            "cloud"_a, "buildLayeredClouds: split a local map (N, 3) into its three height layers.")
        .def(
            "compute_surface_variation",
            [](const Loop& l, const CloudArray& layer_cloud) {
                const auto c = numpyToCloud(layer_cloud);
                cv::Mat bev;
                {
                    nb::gil_scoped_release release;
                    l.lcd.computeSurfaceVariationSingleLayer<pcl::PointXYZ>(*c, bev);
                }
                return matToNumpy(bev);
            },
            "layer_cloud"_a, "computeSurfaceVariationSingleLayer: the BEV image (uint8) of one layer.")
        .def(
            "compute_orb",
            [](const Loop& l, const nb::object& bev) {
                const cv::Mat img = numpyToMat(bev);
                std::vector<cv::KeyPoint> kps;
                cv::Mat desc;
                {
                    nb::gil_scoped_release release;
                    l.lcd.computeOrbFromSurfaceVariation(img, kps, desc);
                }
                return nb::make_tuple(keypointsToNumpy(kps), descriptorsToNumpy(desc));
            },
            "bev"_a, "computeOrbFromSurfaceVariation: (keypoints (K, 7), descriptors (K, 32)) of a BEV image.")
        .def(
            "compute_features",
            [](const Loop& l, const CloudArray& cloud) {
                const auto c = numpyToCloud(cloud);
                nb::gil_scoped_release release;
                psv::KeyframeFeatures f;
                const auto layers = l.lcd.buildLayeredClouds<pcl::PointXYZ>(c);
                for (int i = 0; i < NUM_LAYERS; ++i) {
                    l.lcd.computeSurfaceVariationSingleLayer<pcl::PointXYZ>(layers[i], f.bev[i]);
                    l.lcd.computeOrbFromSurfaceVariation(f.bev[i], f.keypoints[i], f.descriptors[i]);
                }
                return f;
            },
            "cloud"_a, "The three steps above for all layers, as a KeyframeFeatures.")

        // --- Vocabulary and DBoW database
        .def(
            "load_vocab",
            [](Loop& l, const fs::path& path) {
                if (!std::ifstream(path, std::ios::binary))
                    throw std::runtime_error("cannot open vocabulary file: " + path.string());
                nb::gil_scoped_release release;
                l.lcd.loadVocab(path.string());
                l.has_vocabulary = true;
            },
            "path"_a, "loadVocab: load a DBoW3 vocabulary and start an empty database.")
        .def(
            "add_frame_to_training",
            [](Loop& l, const nb::sequence& descriptors) {
                l.lcd.addFrameToTrainingVecBow(toDescriptors(descriptors));
                ++l.training_frames;
            },
            "descriptors"_a, "addFrameToTrainingVecBow: add a keyframe's descriptors to the training data.")
        .def(
            "train_vocab",
            [](Loop& l) {
                if (l.training_frames < l.lcd.getConfig().trainframes_min)
                    throw std::runtime_error("train_vocab needs config.trainframes_min = " +
                                             std::to_string(l.lcd.getConfig().trainframes_min) +
                                             " training frames, got " + std::to_string(l.training_frames));
                nb::gil_scoped_release release;
                l.lcd.trainVocab();
                l.has_vocabulary = true;
            },
            "trainVocab: train a vocabulary from the training frames; they become the database.")
        .def(
            "add_frame_to_database",
            [](Loop& l, const nb::sequence& descriptors) {
                l.needVocabulary("add_frame_to_database");
                const auto d = toDescriptors(descriptors);
                nb::gil_scoped_release release;
                l.lcd.addFrameToDatabase(d);
            },
            "descriptors"_a, "addFrameToDatabase: add one keyframe; its id is the number of frames added before.")
        .def(
            "add_frame_to_database",
            [](Loop& l, const std::vector<size_t>& frame_indices, const nb::sequence& descriptors) {
                l.needVocabulary("add_frame_to_database");
                const auto d = toDescriptors(descriptors);
                nb::gil_scoped_release release;
                l.lcd.addFrameToDatabase(frame_indices, d);
            },
            "frame_indices"_a, "descriptors"_a,
            "addFrameToDatabase: add a local map made of these frames (do not mix with the other form).")
        .def(
            "get_local_map_frame_indices",
            [](const Loop& l, int id) { return l.lcd.getLocalMapFrameIndices(id); }, "local_map_id"_a,
            "getLocalMapFrameIndices: the frames of a local map added with frame indices.")
        .def(
            "query_loop",
            [](Loop& l, const nb::sequence& descriptors, int max_id) {
                l.needVocabulary("query_loop");
                const auto d = toDescriptors(descriptors);
                std::vector<int> ids;
                nb::gil_scoped_release release;
                l.lcd.queryLoop(d, max_id, ids);
                return ids;
            },
            "descriptors"_a, "max_id"_a, "queryLoop: up to 20 most similar database ids among ids <= max_id.")
        .def("empty", [](const Loop& l) { return l.lcd.empty(); }, "empty: True if the database has no frame.")
        .def("__len__", [](const Loop& l) { return l.has_vocabulary ? l.lcd.size() : size_t(0); },
             "size: number of frames in the database.")
        .def(
            "clear_data",
            [](Loop& l) {
                l.needVocabulary("clear_data");
                l.lcd.clearData();
            },
            "clearData: empty the database (the vocabulary stays).")

        // --- HBST
        .def(
            "loop_closing_hbst",
            [](Loop& l, int id, const nb::sequence& keypoints, const nb::sequence& descriptors) {
                const auto k = toKeypoints(keypoints);
                auto d = toDescriptors(descriptors);
                std::vector<int> ids;
                nb::gil_scoped_release release;
                l.lcd.loop_closing_hbst(id, k, d, ids);
                return ids;
            },
            "id"_a, "keypoints"_a, "descriptors"_a,
            "loop_closing_hbst: candidates among the keyframes added before, then add this one.")
        .def(
            "loop_closing_hbst_v1",
            [](Loop& l, int id, const nb::object& keypoints, const nb::object& descriptors) {
                const auto k = numpyToKeypoints(keypoints);
                const auto d = numpyToDescriptors(descriptors);
                nb::gil_scoped_release release;
                return l.lcd.loop_closing_hbst_v1(id, k, d);
            },
            "id"_a, "keypoints"_a, "descriptors"_a, "loop_closing_hbst_v1: the single-image HBST variant.")

        // --- Matching, pose estimation and verification
        .def(
            "match_orb_descriptors",
            [](const Loop& l, const nb::object& desc1, const nb::object& desc2) {
                const cv::Mat d1 = numpyToDescriptors(desc1), d2 = numpyToDescriptors(desc2);
                std::vector<cv::DMatch> matches;
                {
                    nb::gil_scoped_release release;
                    l.lcd.matchOrbDescriptors(d1, d2, matches);
                }
                return matchesToNumpy(matches);
            },
            "desc1"_a, "desc2"_a, "matchOrbDescriptors: (M, 3) matches (query index, train index, distance).")
        .def(
            "compute_rigid_transformation",
            [](const Loop& l, const nb::ndarray<const float, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>& src,
               const nb::ndarray<const float, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>& dst) {
                std::vector<Eigen::Vector2f> s(src.shape(0)), d(dst.shape(0));
                for (size_t i = 0; i < s.size(); ++i)
                    s[i] = Eigen::Vector2f(src(i, 0), src(i, 1));
                for (size_t i = 0; i < d.size(); ++i)
                    d[i] = Eigen::Vector2f(dst(i, 0), dst(i, 1));
                return Pose2(l.lcd.computeRigidTransformation(s, d).matrix());
            },
            "src"_a, "dst"_a, "computeRigidTransformation: 3x3 rigid transform mapping src (N, 2) onto dst.")
        .def(
            "compute_rigid_transformation_3d",
            [](const Loop& l, const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>& src,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>& dst) {
                std::vector<Eigen::Vector3f> s(src.shape(0)), d(dst.shape(0));
                for (size_t i = 0; i < s.size(); ++i)
                    s[i] = Eigen::Vector3f(src(i, 0), src(i, 1), src(i, 2));
                for (size_t i = 0; i < d.size(); ++i)
                    d[i] = Eigen::Vector3f(dst(i, 0), dst(i, 1), dst(i, 2));
                return Eigen::Matrix4f(l.lcd.computeRigidTransformation3D(s, d).matrix());
            },
            "src"_a, "dst"_a, "computeRigidTransformation3D: 4x4 rigid transform mapping src (N, 3) onto dst.")
        .def(
            "ransac_kabsch_umeyama_world",
            [](const Loop& l, const nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>& matches,
               const nb::object& keypoints1, const nb::object& keypoints2, bool verbose) {
                const auto m = numpyToMatches(matches);
                const auto k1 = numpyToKeypoints(keypoints1), k2 = numpyToKeypoints(keypoints2);
                std::pair<Eigen::Affine2f, std::vector<size_t>> r;
                {
                    nb::gil_scoped_release release;
                    r = l.lcd.ransacKabschUmeyamaWorld(m, k1, k2, verbose);
                }
                return nb::make_tuple(Pose2(r.first.matrix()), r.second);
            },
            "matches"_a, "keypoints1"_a, "keypoints2"_a, "verbose"_a = false,
            "ransacKabschUmeyamaWorld: (3x3 pose in metres, inlier indices into matches) of one layer.")
        .def(
            "ransac_kabsch_umeyama_world",
            [](const Loop& l, const nb::object& keypoints1, const nb::object& keypoints2, bool verbose) {
                const auto k1 = numpyToKeypoints(keypoints1), k2 = numpyToKeypoints(keypoints2);
                std::pair<Eigen::Affine2f, std::vector<size_t>> r;
                {
                    nb::gil_scoped_release release;
                    r = l.lcd.ransacKabschUmeyamaWorld(k1, k2, verbose);
                }
                return nb::make_tuple(Pose2(r.first.matrix()), r.second);
            },
            "keypoints1"_a, "keypoints2"_a, "verbose"_a = false,
            "ransacKabschUmeyamaWorld for keypoints already paired by index (keypoints1[i] with keypoints2[i]).")
        .def(
            "geometric_verification",
            [](const Loop& l, const nb::sequence& qd, const nb::sequence& ld, const nb::sequence& qk,
               const nb::sequence& lk) {
                const auto a = toDescriptors(qd), b = toDescriptors(ld);
                const auto c = toKeypoints(qk), d = toKeypoints(lk);
                boost::optional<std::pair<Eigen::Affine2f, int>> r;
                {
                    nb::gil_scoped_release release;
                    r = l.lcd.geometricVerification(a, b, c, d);
                }
                return resultToPython(r);
            },
            "query_descriptors"_a, "loop_descriptors"_a, "query_keypoints"_a, "loop_keypoints"_a,
            "geometricVerification: (3x3 pose, summed inliers), or None if the candidate is rejected.")
        .def(
            "geometric_verification_and_draw",
            [](const Loop& l, const nb::sequence& qd, const nb::sequence& ld, const nb::sequence& qk,
               const nb::sequence& lk, const nb::sequence& qbev, const nb::sequence& lbev) {
                const auto a = toDescriptors(qd), b = toDescriptors(ld);
                const auto c = toKeypoints(qk), d = toKeypoints(lk);
                const auto e = toImages(qbev), f = toImages(lbev);
                std::array<cv::Mat, NUM_LAYERS> images;
                boost::optional<std::pair<Eigen::Affine2f, int>> r;
                {
                    nb::gil_scoped_release release;
                    r = l.lcd.geometricVerificationAndDraw(a, b, c, d, e, f, images);
                }
                return nb::make_tuple(resultToPython(r), layersToList(images, matToNumpy));
            },
            "query_descriptors"_a, "loop_descriptors"_a, "query_keypoints"_a, "loop_keypoints"_a, "query_bev"_a,
            "loop_bev"_a,
            "geometricVerificationAndDraw: (result of geometric_verification, [match image per layer]).")
        .def(
            "compute_ransac_iterations",
            [](const Loop& l, float inlier_ratio, float probability, int sample_size) {
                return l.lcd.computeRansacIterations(inlier_ratio, probability, sample_size);
            },
            "inlier_ratio"_a, "probability"_a, "sample_size"_a, "computeRansacIterations");
}

} // namespace psv_py

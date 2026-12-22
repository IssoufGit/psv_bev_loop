// (A) The pipeline: parameters, the four steps, extracted sequences, the detector, detection and
// scoring. These are the functions of the tools' library (tools/common), so Python and the
// command-line tools run the same code and write the same files.
#include "convert.hpp"

#include "psv/detection.hpp"
#include "psv/detector.hpp"
#include "psv/feature_io.hpp"
#include "psv/keyframe_builder.hpp"
#include "psv/params.hpp"
#include "psv/pipeline.hpp"
#include "psv/scan_source.hpp"
#include "psv/scoring.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <filesystem>
#include <sstream>

namespace nb = nanobind;
using namespace nb::literals;
namespace fs = std::filesystem;

namespace psv_py {
namespace {

using Release = nb::call_guard<nb::gil_scoped_release>;

template <typename T>
std::string join(const std::array<T, 3>& a) {
    std::ostringstream s;
    s << "[" << a[0] << ", " << a[1] << ", " << a[2] << "]";
    return s.str();
}

std::string repr(const psv::BevParams& p) {
    std::ostringstream s;
    s << "BevParams(grid_step=" << p.grid_step << ", max_range=" << p.max_range
      << ", layer_heights=" << join(p.layer_heights) << ", layer_coarse_step=" << p.layer_coarse_step
      << ", orb_features=" << p.orb_features << ")";
    return s.str();
}

std::string repr(const psv::VerificationParams& p) {
    std::ostringstream s;
    s << std::boolalpha << "VerificationParams(ransac_min_inliers=" << p.ransac_min_inliers
      << ", ransac_inlier_dist=" << p.ransac_inlier_dist << ", layer_angle_tol_deg=" << p.layer_angle_tol_deg
      << ", layer_dist_tol=" << p.layer_dist_tol << ", hbst_hamming_threshold=" << p.hbst_hamming_threshold
      << ", prune_matches=" << p.prune_matches << ", cross_check_matches=" << p.cross_check_matches
      << ", ransac_iterations=" << p.ransac_iterations << ")";
    return s.str();
}

std::string repr(const psv::KeyframeParams& p) {
    std::ostringstream s;
    s << "KeyframeParams(scan_spacing=" << p.scan_spacing << ", scans_per_keyframe=" << p.scans_per_keyframe
      << ", overlap_scans=" << p.overlap_scans << ")";
    return s.str();
}

std::string repr(const psv::EvalParams& p) {
    std::ostringstream s;
    s << "EvalParams(exclusion_window=" << p.exclusion_window << ", distance_threshold=" << p.distance_threshold
      << ", inlier_threshold_min=" << p.inlier_threshold_min << ", inlier_threshold_max=" << p.inlier_threshold_max
      << ", inlier_threshold_count=" << p.inlier_threshold_count << ")";
    return s.str();
}

std::string repr(const psv::ScoreSummary& s) {
    std::ostringstream o;
    o << "ScoreSummary(keyframes=" << s.keyframes << ", queries_with_revisit=" << s.queries_with_revisit
      << ", detections=" << s.detections << ", max_f1=" << s.max_f1 << ", max_f1_threshold=" << s.max_f1_threshold
      << ", recall_at_full_precision=" << s.recall_at_full_precision
      << ", average_precision=" << s.average_precision << ")";
    return o.str();
}

std::vector<std::string> toStrings(const std::vector<fs::path>& paths) {
    std::vector<std::string> out;
    for (const auto& p : paths)
        out.push_back(p.string());
    return out;
}

psv::KeyframeFeatures loadFeatures(const psv::ExtractedSequence& seq, int id, bool bev) {
    psv::KeyframeFeatures f = seq.loadFeatures(id);
    if (bev && !psv::loadBevImages(seq.root() / "bev", id, f))
        throw std::runtime_error("no BEV images for keyframe " + std::to_string(id) + " in " +
                                 (seq.root() / "bev").string() + " (extract with save_bev=True)");
    return f;
}

nb::tuple verifyAndDraw(const psv::Detector& d, const psv::KeyframeFeatures& q, const psv::KeyframeFeatures& c) {
    std::array<cv::Mat, psv::kNumLayers> images;
    std::optional<psv::Verification> v;
    {
        nb::gil_scoped_release release;
        v = d.verifyAndDraw(q, c, images);
    }
    return nb::make_tuple(v, layersToList(images, matToNumpy));
}

} // namespace

void bindPipeline(nb::module_& m) {
    m.attr("NUM_LAYERS") = psv::kNumLayers;
    m.attr("KEYPOINT_COLUMNS") =
        nb::make_tuple("x", "y", "size", "angle", "response", "octave", "class_id");

    // --- Parameters --------------------------------------------------------------------------
    nb::class_<psv::BevParams>(m, "BevParams", "BEV image construction (section bev of the config file).")
        .def(nb::init<>())
        .def_rw("grid_step", &psv::BevParams::grid_step, "[m] pixel size")
        .def_rw("max_range", &psv::BevParams::max_range, "[m] points with |x| or |y| larger are ignored")
        .def_rw("layer_heights", &psv::BevParams::layer_heights,
                "[m] thickness of each layer; assign a whole list of 3 values")
        .def_rw("layer_coarse_step", &psv::BevParams::layer_coarse_step,
                "[m] cell size used to find the local ground height")
        .def_rw("orb_features", &psv::BevParams::orb_features, "max ORB keypoints per layer image")
        .def("__repr__", [](const psv::BevParams& p) { return repr(p); });

    nb::class_<psv::VerificationParams>(m, "VerificationParams",
                                        "Geometric verification (section verification of the config file).")
        .def(nb::init<>())
        .def_rw("ransac_min_inliers", &psv::VerificationParams::ransac_min_inliers,
                "a layer needs more RANSAC inliers than this")
        .def_rw("ransac_inlier_dist", &psv::VerificationParams::ransac_inlier_dist, "[m] RANSAC inlier distance")
        .def_rw("layer_angle_tol_deg", &psv::VerificationParams::layer_angle_tol_deg,
                "[deg] max yaw difference between layer poses")
        .def_rw("layer_dist_tol", &psv::VerificationParams::layer_dist_tol,
                "[m] max translation difference between layer poses")
        .def_rw("hbst_hamming_threshold", &psv::VerificationParams::hbst_hamming_threshold,
                "max Hamming distance of HBST matches")
        .def_rw("prune_matches", &psv::VerificationParams::prune_matches,
                "keep only matches with distance <= (d_min + d_max) / 2")
        .def_rw("cross_check_matches", &psv::VerificationParams::cross_check_matches,
                "mutual nearest-neighbour matches only")
        .def_rw("ransac_iterations", &psv::VerificationParams::ransac_iterations, "RANSAC iterations per layer")
        .def("__repr__", [](const psv::VerificationParams& p) { return repr(p); });

    nb::class_<psv::KeyframeParams>(m, "KeyframeParams", "How scans are merged into keyframes (section keyframes).")
        .def(nb::init<>())
        .def_rw("scan_spacing", &psv::KeyframeParams::scan_spacing, "[m] min distance between used scans")
        .def_rw("scans_per_keyframe", &psv::KeyframeParams::scans_per_keyframe, "used scans per local map")
        .def_rw("overlap_scans", &psv::KeyframeParams::overlap_scans, "used scans shared by consecutive keyframes")
        .def("__repr__", [](const psv::KeyframeParams& p) { return repr(p); });

    nb::class_<psv::EvalParams>(m, "EvalParams", "Ground truth and precision-recall (section evaluation).")
        .def(nb::init<>())
        .def_rw("exclusion_window", &psv::EvalParams::exclusion_window,
                "candidate j of query q is considered only if q - j > exclusion_window")
        .def_rw("distance_threshold", &psv::EvalParams::distance_threshold,
                "[m] a detection is correct if the keyframes are closer than this")
        .def_rw("inlier_threshold_min", &psv::EvalParams::inlier_threshold_min, "sweep of the summed-inlier threshold")
        .def_rw("inlier_threshold_max", &psv::EvalParams::inlier_threshold_max)
        .def_rw("inlier_threshold_count", &psv::EvalParams::inlier_threshold_count)
        .def("__repr__", [](const psv::EvalParams& p) { return repr(p); });

    nb::class_<psv::Params>(m, "Params", "All parameters (config/psv_config.yaml). Params() has the defaults.")
        .def(nb::init<>())
        .def("__init__", [](psv::Params* p, const fs::path& path) { new (p) psv::Params(psv::loadParams(path.string())); },
             "path"_a, "Load a parameter file.")
        .def_rw("bev", &psv::Params::bev)
        .def_rw("verification", &psv::Params::verification)
        .def_rw("keyframes", &psv::Params::keyframes)
        .def_rw("evaluation", &psv::Params::evaluation)
        .def("save", [](const psv::Params& p, const fs::path& path) { psv::saveParams(p, path.string()); }, "path"_a,
             "Write the parameters as YAML.")
        .def("validate", &psv::validateParams, "Raise RuntimeError if a value is out of range.")
        .def("__copy__", [](const psv::Params& p) { return psv::Params(p); })
        .def("__deepcopy__", [](const psv::Params& p, nb::handle) { return psv::Params(p); }, "memo"_a)
        .def("__repr__", [](const psv::Params& p) {
            return "Params(\n  bev=" + repr(p.bev) + ",\n  verification=" + repr(p.verification) +
                   ",\n  keyframes=" + repr(p.keyframes) + ",\n  evaluation=" + repr(p.evaluation) + ")";
        });

    m.def("load_params", [](const fs::path& path) { return psv::loadParams(path.string()); }, "path"_a,
          "Load a parameter file. Missing keys keep their default; unknown keys are an error.");
    m.def("save_params", [](const psv::Params& p, const fs::path& path) { psv::saveParams(p, path.string()); },
          "params"_a, "path"_a);
    m.def(
        "same_feature_params",
        [](const psv::Params& a, const psv::Params& b) {
            std::string diff;
            const bool same = psv::sameFeatureParams(a, b, &diff);
            return std::make_pair(same, diff);
        },
        "a"_a, "b"_a,
        "(same, first_difference): whether two parameter sets give the same features (bev, keyframes).");

    // --- Keyframes and features --------------------------------------------------------------
    nb::class_<psv::KeyframeInfo>(m, "KeyframeInfo", "One keyframe (a local map) of an extracted sequence.")
        .def(nb::init<>())
        .def_rw("id", &psv::KeyframeInfo::id)
        .def_rw("timestamp", &psv::KeyframeInfo::timestamp, "[s] timestamp of the reference (median) scan")
        .def_prop_rw(
            "pose", [](const psv::KeyframeInfo& k) -> Eigen::Matrix4d { return k.pose.matrix(); },
            [](psv::KeyframeInfo& k, const Eigen::Matrix4d& T) { k.pose.matrix() = T; },
            "4x4 pose T_world_sensor of the reference scan")
        .def_rw("first_scan", &psv::KeyframeInfo::first_scan)
        .def_rw("median_scan", &psv::KeyframeInfo::median_scan)
        .def_rw("last_scan", &psv::KeyframeInfo::last_scan)
        .def("__repr__", [](const psv::KeyframeInfo& k) {
            std::ostringstream s;
            const Eigen::Vector3d t = k.pose.translation();
            s << "KeyframeInfo(id=" << k.id << ", timestamp=" << std::fixed << k.timestamp << ", position=["
              << t.x() << ", " << t.y() << ", " << t.z() << "], scans=" << k.first_scan << ".." << k.last_scan << ")";
            return s.str();
        });

    nb::class_<psv::KeyframeFeatures>(
        m, "KeyframeFeatures",
        "BEV images, ORB keypoints and descriptors of the three layers of a keyframe. Each property is a\n"
        "list of 3 arrays (one per layer): bev (H, W) uint8 or None, keypoints (K, 7) float32 with the\n"
        "columns KEYPOINT_COLUMNS, descriptors (K, 32) uint8. Assign whole lists.")
        .def(nb::init<>())
        .def_prop_rw(
            "bev", [](const psv::KeyframeFeatures& f) { return layersToList(f.bev, matToNumpy); },
            [](psv::KeyframeFeatures& f, const nb::sequence& s) { f.bev = listToLayers<cv::Mat>(s, numpyToMat); })
        .def_prop_rw(
            "keypoints", [](const psv::KeyframeFeatures& f) { return layersToList(f.keypoints, keypointsToNumpy); },
            [](psv::KeyframeFeatures& f, const nb::sequence& s) {
                f.keypoints = listToLayers<std::vector<cv::KeyPoint>>(s, numpyToKeypoints);
            })
        .def_prop_rw(
            "descriptors",
            [](const psv::KeyframeFeatures& f) { return layersToList(f.descriptors, descriptorsToNumpy); },
            [](psv::KeyframeFeatures& f, const nb::sequence& s) {
                f.descriptors = listToLayers<cv::Mat>(s, numpyToDescriptors);
            })
        .def("__repr__", [](const psv::KeyframeFeatures& f) {
            std::ostringstream s;
            s << "KeyframeFeatures(keypoints=[" << f.keypoints[0].size() << ", " << f.keypoints[1].size() << ", "
              << f.keypoints[2].size() << "], bev=" << (f.bev[0].empty() ? "None" : "loaded") << ")";
            return s.str();
        });

    m.def("load_features", [](const fs::path& path) { return psv::loadFeatures(path.string()); }, "path"_a,
          "Read one features/kf_*.yml.gz file (without BEV images).");
    m.def("save_features", [](const fs::path& path, const psv::KeyframeFeatures& f) { psv::saveFeatures(path.string(), f); },
          "path"_a, "features"_a);
    m.def("read_keyframes_csv", [](const fs::path& path) { return psv::readKeyframesCsv(path.string()); }, "path"_a);

    nb::class_<psv::ExtractedSequence>(m, "ExtractedSequence", "An output folder of psv_extract / extract_sequence.")
        .def(nb::init<const fs::path&>(), "root"_a)
        .def_prop_ro("root", [](const psv::ExtractedSequence& s) { return s.root(); })
        .def_prop_ro("params", [](const psv::ExtractedSequence& s) { return s.params(); },
                     "the parameters the features were extracted with (a copy)")
        .def_prop_ro("keyframes", [](const psv::ExtractedSequence& s) { return s.keyframes(); })
        .def("__len__", &psv::ExtractedSequence::size)
        .def("load_features", &loadFeatures, "keyframe_id"_a, "bev"_a = false,
             "Features of one keyframe; with bev=True also its BEV images (extracted with save_bev=True).")
        .def("__repr__", [](const psv::ExtractedSequence& s) {
            return "ExtractedSequence('" + s.root().string() + "', " + std::to_string(s.size()) + " keyframes)";
        });

    // --- Scans and keyframe building -----------------------------------------------------------
    nb::class_<psv::Scan>(m, "Scan", "One LiDAR scan: points in the sensor frame and the sensor pose.")
        .def(nb::init<>())
        .def_rw("index", &psv::Scan::index)
        .def_rw("timestamp", &psv::Scan::timestamp)
        .def_rw("name", &psv::Scan::name)
        .def_prop_rw(
            "cloud", [](const psv::Scan& s) { return cloudToNumpy(s.cloud); },
            [](psv::Scan& s, const CloudArray& a) { s.cloud = numpyToCloud(a); }, "(N, 3) float32, sensor frame")
        .def_prop_rw(
            "pose", [](const psv::Scan& s) -> Eigen::Matrix4d { return s.pose.matrix(); },
            [](psv::Scan& s, const Eigen::Matrix4d& T) { s.pose.matrix() = T; }, "4x4 T_world_sensor");

    nb::class_<psv::ScanSource>(m, "ScanSource", "Scans of a dataset, in recording order. Iterate over it.")
        .def("__len__", &psv::ScanSource::size)
        .def_prop_ro("description", &psv::ScanSource::description)
        .def("__iter__", [](nb::handle self) { return self; })
        .def("__next__", [](psv::ScanSource& s) {
            psv::Scan scan;
            bool ok;
            {
                nb::gil_scoped_release release;
                ok = s.next(scan);
            }
            if (!ok)
                throw nb::stop_iteration();
            return scan;
        });

    m.def(
        "open_scan_source",
        [](const fs::path& path, const std::string& dataset, const std::string& cloud_topic,
           const std::string& pose_topic, const std::string& storage_id) {
            psv::SourceOptions o;
            o.cloud_topic = cloud_topic;
            o.pose_topic = pose_topic;
            o.storage_id = storage_id;
            return psv::openScanSource(dataset, path.string(), o);
        },
        "path"_a, nb::kw_only(), "dataset"_a = "generic", "cloud_topic"_a = "/os1_points", "pose_topic"_a = "/gt",
        "storage_id"_a = "sqlite3",
        "The scans of the dataset at `path`; `dataset` is its format, one of available_source_types().");
    m.def("available_source_types", &psv::availableSourceTypes);
    m.def("load_cloud_file", [](const fs::path& path) { return cloudToNumpy(psv::loadCloudFile(path.string())); },
          "path"_a, "Load a .pcd, .ply or .bin (KITTI/MulRan) cloud as an (N, 3) float32 array.");

    nb::class_<psv::LocalMap>(m, "LocalMap", "A keyframe's local map: info and points.")
        .def_rw("info", &psv::LocalMap::info)
        .def_prop_ro("cloud", [](const psv::LocalMap& l) { return cloudToNumpy(l.cloud); },
                     "(N, 3) float32, relative to the reference scan position (world-aligned axes)");

    nb::class_<psv::KeyframeBuilder>(m, "KeyframeBuilder", "Merges consecutive scans into local maps.")
        .def(nb::init<const psv::KeyframeParams&>(), "params"_a)
        .def("add_scan", &psv::KeyframeBuilder::addScan, "scan"_a, Release(),
             "Feed the next scan; True when a local map is ready (get it with take_local_map).")
        .def("take_local_map", &psv::KeyframeBuilder::takeLocalMap)
        .def_prop_ro("used_scans", &psv::KeyframeBuilder::usedScans);

    // --- Detector -----------------------------------------------------------------------------
    nb::class_<psv::Verification>(m, "Verification", "An accepted loop candidate: summed inliers and 2D pose.")
        .def_ro("inliers", &psv::Verification::inliers, "RANSAC inliers of the consistent layers, summed")
        .def_ro("dx", &psv::Verification::dx, "[m]")
        .def_ro("dy", &psv::Verification::dy, "[m]")
        .def_ro("yaw_deg", &psv::Verification::yaw_deg, "[deg]")
        .def("__repr__", [](const psv::Verification& v) {
            std::ostringstream s;
            s << "Verification(inliers=" << v.inliers << ", dx=" << v.dx << ", dy=" << v.dy << ", yaw_deg=" << v.yaw_deg
              << ")";
            return s.str();
        });

    nb::class_<psv::Detector>(m, "Detector", "Features, candidate search (DBoW or HBST) and verification.")
        .def(nb::init<const psv::Params&>(), "params"_a)
        .def(
            "compute_features",
            [](const psv::Detector& d, const CloudArray& cloud) {
                const psv::Cloud::Ptr c = numpyToCloud(cloud);
                nb::gil_scoped_release release;
                return d.computeFeatures(c);
            },
            "cloud"_a, "BEV images and ORB features of a local map given as an (N, 3) float32 array.")
        .def(
            "compute_features",
            [](const psv::Detector& d, const psv::LocalMap& map) {
                nb::gil_scoped_release release;
                return d.computeFeatures(map.cloud);
            },
            "local_map"_a)
        .def("load_vocabulary", [](psv::Detector& d, const fs::path& p) { d.loadVocabulary(p.string()); },
             "path"_a, Release())
        .def("add_to_database", &psv::Detector::addToDatabase, "features"_a, Release(),
             "Add a keyframe to the DBoW database; its id is the number of keyframes added before.")
        .def("query_database", &psv::Detector::queryDatabase, "features"_a, "max_id"_a, Release(),
             "Up to 20 database ids most similar to `features`, among ids <= max_id.")
        .def("hbst_match_and_add", &psv::Detector::hbstMatchAndAdd, "id"_a, "features"_a, Release(),
             "HBST: candidates among the keyframes added before, then add this one.")
        .def("verify", &psv::Detector::verify, "query"_a, "candidate"_a, Release(),
             "Geometric verification: a Verification, or None if the candidate is rejected.")
        .def("verify_and_draw", &verifyAndDraw, "query"_a, "candidate"_a,
             "(verification or None, [image per layer]): the same verification, and each layer's RANSAC\n"
             "inlier matches drawn between the two BEV images (needs features with BEV images).")
        .def("clear", &psv::Detector::clear, "Empty the DBoW database and the HBST tree.");

    // --- Detection and scoring -----------------------------------------------------------------
    nb::class_<psv::Detection>(m, "Detection", "The best verified candidate of one query.")
        .def_ro("query", &psv::Detection::query)
        .def_ro("match", &psv::Detection::match)
        .def_ro("inliers", &psv::Detection::inliers)
        .def_ro("dx", &psv::Detection::dx)
        .def_ro("dy", &psv::Detection::dy)
        .def_ro("yaw_deg", &psv::Detection::yaw_deg)
        .def("__repr__", [](const psv::Detection& d) {
            std::ostringstream s;
            s << "Detection(query=" << d.query << ", match=" << d.match << ", inliers=" << d.inliers << ")";
            return s.str();
        });
    nb::class_<psv::QueryTiming>(m, "QueryTiming")
        .def_ro("query", &psv::QueryTiming::query)
        .def_ro("candidates", &psv::QueryTiming::candidates)
        .def_ro("search_ms", &psv::QueryTiming::search_ms)
        .def_ro("verify_ms", &psv::QueryTiming::verify_ms);
    nb::class_<psv::DetectionResult>(m, "DetectionResult")
        .def_ro("detections", &psv::DetectionResult::detections)
        .def_ro("timings", &psv::DetectionResult::timings);

    m.def(
        "detect_loops",
        [](const std::string& backend, const psv::Params& params, const std::vector<psv::KeyframeFeatures>& features,
           const fs::path& vocabulary, bool verbose) {
            const psv::Log log = pythonLog(verbose);
            nb::gil_scoped_release release;
            return psv::detectLoops(psv::parseBackend(backend), params, features, vocabulary.string(), log);
        },
        "backend"_a, "params"_a, "features"_a, "vocabulary"_a = "", "verbose"_a = true,
        "Every keyframe queries the earlier ones (backend 'dbow' or 'hbst'); vocabulary is used by dbow.");
    m.def("read_detections_csv", [](const fs::path& p) { return psv::readDetectionsCsv(p.string()); }, "path"_a);
    m.def("read_timings_csv", [](const fs::path& p) { return psv::readTimingsCsv(p.string()); }, "path"_a);

    nb::class_<psv::GroundTruth>(m, "GroundTruth")
        .def_ro("query", &psv::GroundTruth::query)
        .def_ro("has_revisit", &psv::GroundTruth::has_revisit)
        .def_ro("nearest_kf", &psv::GroundTruth::nearest_kf)
        .def_ro("nearest_dist", &psv::GroundTruth::nearest_dist);
    nb::class_<psv::PrPoint>(m, "PrPoint", "Precision and recall at one summed-inlier threshold.")
        .def_ro("inlier_threshold", &psv::PrPoint::inlier_threshold)
        .def_ro("distance_threshold", &psv::PrPoint::distance_threshold)
        .def_ro("tp", &psv::PrPoint::tp)
        .def_ro("fp", &psv::PrPoint::fp)
        .def_ro("fn", &psv::PrPoint::fn)
        .def_ro("precision", &psv::PrPoint::precision)
        .def_ro("recall", &psv::PrPoint::recall)
        .def_ro("f1", &psv::PrPoint::f1);
    nb::class_<psv::ScoreSummary>(m, "ScoreSummary")
        .def_ro("keyframes", &psv::ScoreSummary::keyframes)
        .def_ro("queries_with_revisit", &psv::ScoreSummary::queries_with_revisit)
        .def_ro("detections", &psv::ScoreSummary::detections)
        .def_ro("max_f1", &psv::ScoreSummary::max_f1)
        .def_ro("max_f1_threshold", &psv::ScoreSummary::max_f1_threshold)
        .def_ro("recall_at_full_precision", &psv::ScoreSummary::recall_at_full_precision)
        .def_ro("average_precision", &psv::ScoreSummary::average_precision)
        .def("__repr__", [](const psv::ScoreSummary& s) { return repr(s); });
    nb::class_<psv::ScoreResult>(m, "ScoreResult")
        .def_ro("ground_truth", &psv::ScoreResult::ground_truth)
        .def_ro("curve", &psv::ScoreResult::curve, "one PrPoint per inlier threshold, increasing")
        .def_ro("summary", &psv::ScoreResult::summary);

    m.def("inlier_thresholds", &psv::inlierThresholds, "params"_a, "The summed-inlier thresholds of the sweep.");
    m.def("score_detections", &psv::scoreDetections, "keyframes"_a, "detections"_a, "params"_a, Release(),
          "Ground truth and precision-recall of detections (params: EvalParams).");

    // --- The four steps ------------------------------------------------------------------------
    nb::class_<psv::ExtractSummary>(m, "ExtractSummary")
        .def_ro("scans_read", &psv::ExtractSummary::scans_read)
        .def_ro("scans_used", &psv::ExtractSummary::scans_used)
        .def_ro("keyframes", &psv::ExtractSummary::keyframes)
        .def_ro("mean_keypoints_per_layer", &psv::ExtractSummary::mean_keypoints_per_layer)
        .def_ro("seconds", &psv::ExtractSummary::seconds);
    nb::class_<psv::TrainVocabSummary>(m, "TrainVocabSummary")
        .def_ro("words", &psv::TrainVocabSummary::words)
        .def_ro("documents", &psv::TrainVocabSummary::documents)
        .def_ro("descriptors", &psv::TrainVocabSummary::descriptors)
        .def_ro("sequences", &psv::TrainVocabSummary::sequences)
        .def_ro("description_file", &psv::TrainVocabSummary::description_file)
        .def_ro("seconds", &psv::TrainVocabSummary::seconds);
    nb::class_<psv::EvalSummary>(m, "EvalSummary")
        .def_ro("keyframes", &psv::EvalSummary::keyframes)
        .def_ro("detections", &psv::EvalSummary::detections)
        .def_ro("seconds", &psv::EvalSummary::seconds)
        .def_ro("score", &psv::EvalSummary::score);

    m.def(
        "extract_sequence",
        [](const fs::path& input, const fs::path& out, const std::string& dataset,
           const std::optional<psv::Params>& params, bool save_bev, int max_scans, bool overwrite,
           const std::string& cloud_topic, const std::string& pose_topic, const std::string& storage_id,
           bool verbose) {
            psv::ExtractOptions o;
            o.dataset = dataset;
            o.input = input.string();
            o.out = out.string();
            if (params)
                o.params = *params;
            o.save_bev = save_bev;
            o.max_scans = max_scans;
            o.overwrite = overwrite;
            o.source.cloud_topic = cloud_topic;
            o.source.pose_topic = pose_topic;
            o.source.storage_id = storage_id;
            const psv::Log log = pythonLog(verbose);
            nb::gil_scoped_release release;
            return psv::extractSequence(o, log);
        },
        "input"_a, "out"_a, nb::kw_only(), "dataset"_a = "generic", "params"_a = nb::none(), "save_bev"_a = false,
        "max_scans"_a = 0, "overwrite"_a = false, "cloud_topic"_a = "/os1_points", "pose_topic"_a = "/gt",
        "storage_id"_a = "sqlite3", "verbose"_a = true,
        "Step 1 (psv_extract): build the keyframes of the dataset at `input` and save their features in `out`.\n"
        "`dataset` is its format, one of available_source_types().");

    const auto train = [](const std::vector<fs::path>& features, const fs::path& out, int k, int L,
                          int keyframe_step, bool overwrite, bool verbose) {
        psv::TrainVocabOptions o;
        o.features = toStrings(features);
        o.out = out.string();
        o.k = k;
        o.L = L;
        o.keyframe_step = keyframe_step;
        o.overwrite = overwrite;
        const psv::Log log = pythonLog(verbose);
        nb::gil_scoped_release release;
        return psv::trainVocabulary(o, log);
    };
    m.def(
        "train_vocabulary",
        [train](const fs::path& features, const fs::path& out, int k, int L, int keyframe_step, bool overwrite,
                bool verbose) { return train({features}, out, k, L, keyframe_step, overwrite, verbose); },
        "features"_a, "out"_a, nb::kw_only(), "k"_a = 10, "L"_a = 3, "keyframe_step"_a = 1, "overwrite"_a = false,
        "verbose"_a = true,
        "Step 2 (psv_train_vocab): train a DBoW3 vocabulary from one extracted sequence, or a list of them\n"
        "(each folder is one training input).");
    m.def(
        "train_vocabulary", train,
        "features"_a, "out"_a, nb::kw_only(), "k"_a = 10, "L"_a = 3, "keyframe_step"_a = 1, "overwrite"_a = false,
        "verbose"_a = true);
    m.def(
        "evaluate_sequence",
        [](const fs::path& features, const fs::path& out, const std::string& backend, const fs::path& vocabulary,
           const std::optional<psv::Params>& params, bool overwrite, bool query_progress, bool verbose) {
            psv::EvalOptions o;
            o.features = features.string();
            o.out = out.string();
            o.backend = backend;
            o.vocabulary = vocabulary.string();
            o.params = params;
            o.overwrite = overwrite;
            o.quiet = !query_progress;
            const psv::Log log = pythonLog(verbose);
            nb::gil_scoped_release release;
            return psv::evaluateSequence(o, log);
        },
        "features"_a, "out"_a, nb::kw_only(), "backend"_a = "dbow", "vocabulary"_a = "vocab/sv_vocab.dbow",
        "params"_a = nb::none(), "overwrite"_a = false, "query_progress"_a = true, "verbose"_a = true,
        "Step 3 (psv_eval): detect loops in an extracted sequence and score them; results in `out`.");

    m.def(
        "score_run",
        [](const fs::path& run, const std::optional<fs::path>& out, std::optional<double> distance,
           std::optional<int> window, bool verbose) {
            psv::ScoreOptions o;
            o.run = run.string();
            if (out)
                o.out = out->string();
            o.distance = distance;
            o.window = window;
            const psv::Log log = pythonLog(verbose);
            nb::gil_scoped_release release;
            return psv::scoreRun(o, log);
        },
        "run"_a, "out"_a = nb::none(), nb::kw_only(), "distance"_a = nb::none(), "window"_a = nb::none(),
        "verbose"_a = true,
        "Step 4 (psv_score): score a run again with another distance threshold or exclusion window.");
}

} // namespace psv_py

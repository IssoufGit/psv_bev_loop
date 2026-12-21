// MIT License
//
// Copyright (c) 2025 Issouf Ouattara, and Arto Visala.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef _PSV_BEV_LOOP_H_
#define _PSV_BEV_LOOP_H_

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Built without OpenMP, the "#pragma omp" lines are ignored and the code runs on one thread.
#ifdef _OPENMP
#include <omp.h>
#endif

#include <pcl/pcl_base.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <boost/optional.hpp>

#include <opencv2/core/base.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/core/fast_math.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "srrg_hbst/types/binary_tree.hpp"
#include <DBoW3.h>

constexpr int NUM_LAYERS = 3;

// Index of the calling thread in an OpenMP parallel loop (0 without OpenMP).
inline int psvThreadNum() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
constexpr int NUM_ORB_FEATURES = 500;

static constexpr int descriptor_size_bits_ = 256;
using Matchable = srrg_hbst::BinaryMatchable<cv::KeyPoint, descriptor_size_bits_>;
using Node = srrg_hbst::BinaryNode<Matchable>;
using Tree = srrg_hbst::BinaryTree<Node>;

struct Config {
    float grid_step = 0.30f;  // Pixel size in BEV projection
    float max_range = 100.0f; //  points beyond this range are ignored
    // Use the first trainframes_min frames to train the BOW (not used for now, for online vocabulary
    // training)
    int trainframes_min = 400;
    std::array<float, NUM_LAYERS> hRef = {0.5f, 1.0f, 1.0f}; // layers local heights
    float layer_coarse_step = 1.5f;                          // Grid size used for layers separation
    size_t ransacNumInliers = 20;

    // Ransac inlier distance threshold
    float inlierDistThSq = 1.5f * 1.5f; // Inlier distance threshold in the RANSAC (squared to avoid sqrt)

    // Pose consistency check threshold (between poses computed from different layers)
    float angleTh = 10.0f; // [degree]
    float distTh = 1.5f;   // [meter]

    int hamming_distance_threshold = 50; // If using SRRG_HBST
    bool ransac_verbose_flag = false;

    // Before RANSAC, keep only the ORB matches whose Hamming distance is at most the midpoint
    // (d_min + d_max) / 2 of the layer's match distances. Off by default.
    bool prune_matches = false;

    // Keep a match only if the two descriptors are each other's nearest neighbour (mutual match,
    // cv::BFMatcher crossCheck). Off by default. On MulRan Riverside02 it raised max F1 by ~0.04
    // and recall at 100% precision by ~0.10, at twice the matching cost.
    bool cross_check_matches = false;

    // Maximum number of ORB keypoints per layer image.
    int num_orb_features = NUM_ORB_FEATURES;

    // RANSAC iterations per layer. Each iteration fits a transform to 2 random matches. If a
    // fraction w of the matches is correct, N iterations find an all-correct pair with
    // probability P = 1 - (1 - w^2)^N; with N = 210, P >= 0.99 for w >= 0.15.
    int ransac_iterations = 210;
};

template <typename PointT>
struct LoopLocalMapType {
    unsigned int index; // Unique identifier
    std::array<cv::Mat, 3> surfVarMaps;
    std::array<std::vector<cv::KeyPoint>, 3> keypoints;
    std::array<cv::Mat, 3> descriptors;
    int num_inliers;
    Eigen::Vector3d mean_position;
    pcl::PointCloud<PointT> firstLayerCloud;
};

struct ClosureCandidate {
    int source_id = -1;
    int target_id = -1;
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    size_t number_of_inliers = 0;
};

class PSV_BEV_LOOP {
public:
    explicit PSV_BEV_LOOP();
    explicit PSV_BEV_LOOP(const Config& config);

    // Cleanup the database during destruction (We only use smart pointers, they will be automatically
    // managed)
    ~PSV_BEV_LOOP() {}

    // Convert cv::Mat descriptor to std::vector of vector bag of word
    // Each image has NUM_LAYERS desciptors.
    inline void combineDescriptors(const std::array<cv::Mat, NUM_LAYERS>& descriptors, cv::Mat& vecBow) const;

    // Add orb descriptor from frame to the training BoW vector
    void addFrameToTrainingVecBow(const std::array<cv::Mat, NUM_LAYERS>& descriptors);

    // Training the vocabulary from scratch. If used, it will also initialize the database.
    void trainVocab();

    // Load an existing vocabulary from file
    void loadVocab(const std::string& voc_file);

    // Add a new local map to LCD database.
    void addFrameToDatabase(const std::vector<size_t>& frame_indices,
                            const std::array<cv::Mat, NUM_LAYERS>& descriptors);

    // Add single frame (You cannot use the above and this one in the same session.)
    void addFrameToDatabase(const std::array<cv::Mat, NUM_LAYERS>& descriptors);

    // Get the indices of frames in a given local map that exist in the database.
    std::vector<size_t> getLocalMapFrameIndices(const int localMap_id) const;

    // Query loop closure candidates for the current local map with the given descriptors.
    void queryLoop(const std::array<cv::Mat, NUM_LAYERS>& descriptors, const int max_id,
                   std::vector<int>& loo_indices);

    // Matching ORB descriptors using Brute-Force matcher (mutual matches only if
    // config_.cross_check_matches, pruned if config_.prune_matches).
    void matchOrbDescriptors(const cv::Mat& desc1, const cv::Mat& desc2,
                             std::vector<cv::DMatch>& matches) const;

    //--- For HBST
    void loop_closing_hbst(const int id, const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& keypointsIn,
                           std::array<cv::Mat, NUM_LAYERS>& descIn, std::vector<int>& closures_indices);

    std::vector<ClosureCandidate>
    loop_closing_hbst_v1(const int id, const std::vector<cv::KeyPoint>& keypoints, const cv::Mat& desc);

    std::vector<ClosureCandidate> FindTopNClosures(const Tree::MatchVectorMap& descriptor_matches_,
                                                   const int id, const size_t N) const;

    //--- 2D Pose Estimation and geometry verification
    Eigen::Affine2f computeRigidTransformation(const std::vector<Eigen::Vector2f>& srcPoints,
                                               const std::vector<Eigen::Vector2f>& dstPoints) const;

    Eigen::Affine3f computeRigidTransformation3D(const std::vector<Eigen::Vector3f>& srcPoints,
                                                 const std::vector<Eigen::Vector3f>& dstPoints) const;

    std::pair<Eigen::Affine2f, std::vector<size_t>>
    ransacKabschUmeyamaWorld(const std::vector<cv::DMatch>& matches,
                             const std::vector<cv::KeyPoint>& keypoints1,
                             const std::vector<cv::KeyPoint>& keypoints2, const bool verbose = false) const;

    std::pair<Eigen::Affine2f, std::vector<size_t>>
    ransacKabschUmeyamaWorld(const std::vector<cv::KeyPoint>& keypoints1,
                             const std::vector<cv::KeyPoint>& keypoints2, const bool verbose = false) const;

    std::pair<Eigen::Affine2f, std::vector<size_t>>
    ransacKabschUmeyamaPixel(const std::vector<cv::DMatch>& matches,
                             const std::vector<cv::KeyPoint>& keypoints1,
                             const std::vector<cv::KeyPoint>& keypoints2, const bool verbose = false) const;

    bool
    geometricVerificationAndDraw(const std::array<cv::Mat, NUM_LAYERS>& query_descriptors,
                                 const std::array<cv::Mat, NUM_LAYERS>& loop_descriptors,
                                 const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& query_keypoints,
                                 const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& loop_keypoints,
                                 const std::array<cv::Mat, NUM_LAYERS>& query_surfVarMaps,
                                 const std::array<cv::Mat, NUM_LAYERS>& loop_surfVarMaps) const;

    boost::optional<std::pair<Eigen::Affine2f, int>>
    geometricVerification(const std::array<cv::Mat, NUM_LAYERS>& query_descriptors,
                          const std::array<cv::Mat, NUM_LAYERS>& loop_descriptors,
                          const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& query_keypoints,
                          const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& loop_keypoints) const;

    // Compute maximum ransac iteration based on parameters
    inline int computeRansacIterations(const float inlierRatio, const float desiredProbability,
                                       const int sampleSize) const;

    template <typename PointT>
    std::vector<pcl::PointCloud<PointT>>
    buildLayeredClouds(const typename pcl::PointCloud<PointT>::Ptr inCloud) const;

    void computeOrbFromSurfaceVariation(const cv::Mat& surfVarMap, std::vector<cv::KeyPoint>& keypoints,
                                        cv::Mat& descriptors) const;

    template <typename PointT>
    void computeSurfaceVariationSingleLayer(const pcl::PointCloud<PointT>& cloud, cv::Mat& output) const;

    inline bool empty() const;
    inline Config getConfig() const;
    inline void setConfig(Config config);
    inline size_t size() const; // return the size of the database
    inline void clearData();

private:
    std::unique_ptr<DBoW3::Vocabulary> vocab_ = nullptr;
    std::unique_ptr<DBoW3::Database> dataBase_ = nullptr;
    cv::Ptr<cv::DescriptorExtractor> orb_extractor_;

    // BoW descriptors used to train a new vocabulary
    std::vector<cv::Mat> trainingVecBow_;

    // This will contain the descriptors of the local maps used to train the vocabulary
    // They will be added to the database when the vocabulary is trained
    std::vector<std::array<cv::Mat, NUM_LAYERS>> rawDescriptorsUsedInTraining_;

    Config config_;
    int countAddedTrainingFrames_;

    const int k_ = 10; // This parameter along with L determine the number of words as k^L
    const int L_ = 3;
    const DBoW3::WeightingType weight_ = DBoW3::TF_IDF;
    const DBoW3::ScoringType scoring_ = DBoW3::L1_NORM;

    // We will save the indices of the frames that make up a local map
    std::vector<std::vector<size_t>> localMapFrameIndices_;

    // HBST
    Tree::MatchVectorMap descriptor_matches_;
    std::unique_ptr<Tree> hbst_binary_tree_ = std::make_unique<Tree>();

    mutable std::mutex mtx_; // Mutex to protect the shared ressources particularly the dataBase.
};

// Member functions definitions

//----------------------------------------------------
/**
 *   @brief Default Constructor. No parameters.
 */
inline PSV_BEV_LOOP::PSV_BEV_LOOP() {
    countAddedTrainingFrames_ = 0;

    // Initialize ORB extractor. All images are from metric scale point cloud. No scale difference.
    orb_extractor_ = cv::ORB::create(config_.num_orb_features, // nfeatures
                                     1.00f,            // scaleFactor (irrelevant if nlevels=1)
                                     1,                // nlevels = 1  => single-level pyramid
                                     31,               // edgeThreshold (default = 31)
                                     0, // firstLevel (default 0, usually ignored with nlevels=1)
                                     2, // WTA_K
                                     cv::ORB::HARRIS_SCORE,
                                     31, // patchSize (default = 31)
                                     35  // fastThreshold
    );
}

//----------------------------------------------------
/**
 *   @brief Constructor
 *   @param configIn Configuration parameters
 */
inline PSV_BEV_LOOP::PSV_BEV_LOOP(const Config& configIn)
    : config_(configIn) {
    countAddedTrainingFrames_ = 0;

    // ORB extractor
    orb_extractor_ = cv::ORB::create(config_.num_orb_features, // nfeatures
                                     1.00f,            // scaleFactor (irrelevant if nlevels=1)
                                     1,                // nlevels = 1  => single-level pyramid
                                     31,               // edgeThreshold (default = 31)
                                     0,                // firstLevel (default 0, ignored with nlevels=1)
                                     2,                // WTA_K
                                     cv::ORB::HARRIS_SCORE,
                                     31, // patchSize (default = 31)
                                     35  // fastThreshold
    );
}

//----------------------------------------------------
/**
 *   @brief Check if the database is empty.
 */
inline bool PSV_BEV_LOOP::empty() const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!dataBase_ || dataBase_->size() == 0)
        return true;

    return false;
}

//----------------------------------------------------
/**
 *   @brief Get the configuration parameters for the loop closure detection.
 */
inline Config PSV_BEV_LOOP::getConfig() const {
    return config_;
}

//----------------------------------------------------
/**
 *   @brief Set the configuration parameters for the loop closure detection.
 */
inline void PSV_BEV_LOOP::setConfig(Config config) {
    config_ = config;
    // The extractor is built in the constructor: apply a changed keypoint budget to it.
    if (auto orb = orb_extractor_.dynamicCast<cv::ORB>())
        orb->setMaxFeatures(config_.num_orb_features);
}

//----------------------------------------------------
/**
 *   @brief Get the number of frames stored in the loop closure database.
 */
inline size_t PSV_BEV_LOOP::size() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return dataBase_->size();
}

//----------------------------------------------------
/**
 *   @brief Clear all data stored in the loop closure system.
 *   This function must be called only when the loop closure system is not in use.
 */
inline void PSV_BEV_LOOP::clearData() {
    std::lock_guard<std::mutex> lock(mtx_);
    dataBase_.reset();
    dataBase_ = std::make_unique<DBoW3::Database>(*vocab_, true, 0); // true = use direct index

    localMapFrameIndices_.clear();
    localMapFrameIndices_ = std::vector<std::vector<size_t>>();

    trainingVecBow_.clear();
    trainingVecBow_ = std::vector<cv::Mat>();

    rawDescriptorsUsedInTraining_.clear();
    rawDescriptorsUsedInTraining_ = std::vector<std::array<cv::Mat, NUM_LAYERS>>();

    // Clear HBST
    descriptor_matches_.clear();
    descriptor_matches_ = Tree::MatchVectorMap();

    hbst_binary_tree_.reset();
    hbst_binary_tree_ = std::make_unique<Tree>();
}

//----------------------------------------------------
/**
 * @brief Concatenate three layers of descriptors into a single descriptor matrix.
 * @param descriptors Array of descriptors for the layers in the local map.
 * @param desc_combined Combined descriptor matrix.
 */
inline void PSV_BEV_LOOP::combineDescriptors(const std::array<cv::Mat, NUM_LAYERS>& descriptors,
                                             cv::Mat& desc_combined) const {

    std::vector<cv::Mat> descVec(descriptors.begin(), descriptors.end());
    cv::vconcat(descVec, desc_combined);
}

//----------------------------------------------------
/**
 * @brief Add descriptors from local map to training data for the vocabulary.
 * @param descriptors Array of descriptors for the layers in the local map.
 */
inline void PSV_BEV_LOOP::addFrameToTrainingVecBow(const std::array<cv::Mat, NUM_LAYERS>& descriptors) {
    std::lock_guard<std::mutex> lock(mtx_);
    // We will add each layer here as an a different image
    for (int layer = 0; layer < NUM_LAYERS; layer++) {
        trainingVecBow_.push_back(descriptors[layer]);
    }
    rawDescriptorsUsedInTraining_.push_back(descriptors);
    countAddedTrainingFrames_ += 1;
}

//----------------------------------------------------
/**
 * @brief Train DBOW3 vocabulary from scratch
 * This can be used to train a new vocabulary after navigating for a while.
 */
inline void PSV_BEV_LOOP::trainVocab() {
    std::lock_guard<std::mutex> lock(mtx_);

    if (countAddedTrainingFrames_ < config_.trainframes_min)
        return;
    std::cout << "trainingVecBow_.size(): " << trainingVecBow_.size() << std::endl;
    vocab_ = std::make_unique<DBoW3::Vocabulary>(k_, L_, weight_, scoring_);
    vocab_->create(trainingVecBow_);

    // Populate the database with the frames used for training
    // dataBase_ = new DBoW3::Database(*vocab_, false, 0); // false = do not use direct index
    dataBase_ = std::make_unique<DBoW3::Database>(*vocab_, true, 0); // true = use direct index
    for (size_t i = 0; i < rawDescriptorsUsedInTraining_.size(); i++) {
        cv::Mat desc;
        combineDescriptors(rawDescriptorsUsedInTraining_[i], desc);
        dataBase_->add(desc);

        // TODO: handle localMapFrameIndices_
    }

    std::cout << "Vocabulary information: " << std::endl << *vocab_ << std::endl << std::endl;
}

//----------------------------------------------------
/**
 * @brief Load DBOW3 vocabulary from file
 * @param voc_file       full vocabulary file path.
 */
inline void PSV_BEV_LOOP::loadVocab(const std::string& voc_file) {
    std::lock_guard<std::mutex> lock(mtx_);
    const std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
    // vocab_->loadFromTextFile(voc_file);
    std::cout << "Loading vocabulary ...." << std::endl;
    vocab_ = std::make_unique<DBoW3::Vocabulary>(k_, L_, weight_, scoring_);
    vocab_->load(voc_file);

    // Initialize the database
    // dataBase_ = new DBoW3::Database(*vocab_, false, 0); // false = do not use direct index
    dataBase_ = std::make_unique<DBoW3::Database>(*vocab_, true, 0); // true = use direct index

    const std::chrono::steady_clock::time_point end_time = std::chrono::steady_clock::now();
    const std::chrono::duration<double> time_used =
        std::chrono::duration_cast<std::chrono::duration<double>>(end_time - start_time);
    std::cout << "Vocabulary information: " << std::endl << *vocab_ << std::endl << std::endl;
    std::cout << "Vocabulary loaded and database constructed in " << time_used.count() << " seconds. "
              << std::endl;
}

//----------------------------------------------------
/**
 * @brief Add a local map to database. Add also the indices of the individual scans which were used to create
 * the local map.
 * @param descriptors the descriptors of the ORB features extracted from the local map
 * @param frame_indices the indices of the individual scans which were used to create the local map
 */
inline void PSV_BEV_LOOP::addFrameToDatabase(const std::vector<size_t>& frame_indices,
                                      const std::array<cv::Mat, NUM_LAYERS>& descriptors) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!dataBase_) {
        throw std::runtime_error(
            "Not adding data; the database is not initialized! Make sure the vocabulary is trained.");
    }
    cv::Mat desc;
    combineDescriptors(descriptors, desc);

    dataBase_->add(desc);
    localMapFrameIndices_.push_back(frame_indices);
}

//----------------------------------------------------
/**
 * @brief Add a local map to database
 * @param descriptors the descriptors of the ORB features extracted from the local map
 */
inline void PSV_BEV_LOOP::addFrameToDatabase(const std::array<cv::Mat, NUM_LAYERS>& descriptors) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!dataBase_) {
        throw std::runtime_error(
            "Not adding data; the database is not initialized! Make sure the vocabulary is trained.");
    }
    cv::Mat desc;
    combineDescriptors(descriptors, desc);
    dataBase_->add(desc);
}

//----------------------------------------------------
/**
 * @brief Get the indices of the individual scans which were used to create a given local map. This was saved
 * when adding the local map to the database
 * @param localMap_id the id of the local map in the database
 */
inline std::vector<size_t> PSV_BEV_LOOP::getLocalMapFrameIndices(const int localMap_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    return localMapFrameIndices_.at(localMap_id);
}

//----------------------------------------------------
/**
 * @brief Query loop closure candidates from the database
 * @param descriptors the descriptors of the query local map
 * @param max_id the maximum id of the potential loops to avoid finding frames which are too close to the
 * query frame in time (avoid adjacent frames in time)
 * @param loop_indices the indices of the loop closure candidates
 */
inline void PSV_BEV_LOOP::queryLoop(const std::array<cv::Mat, NUM_LAYERS>& descriptors, const int max_id,
                             std::vector<int>& loop_indices) {

    cv::Mat desc;
    combineDescriptors(descriptors, desc);

    mtx_.lock();
    DBoW3::QueryResults ret_indices;
    dataBase_->query(desc, ret_indices, 20, max_id);
    mtx_.unlock();

    loop_indices.clear();
    loop_indices.reserve(ret_indices.size());
    for (auto& ret : ret_indices) {
        loop_indices.push_back(ret.Id);
    }
}

//----------------------------------------------------
/**
 * @brief Compute 2D rigid transformation from two corresponding points sets
 *
 * @param srcPoints the source points
 * @param dstPoints the destination points
 * @return Eigen::Affine2f the computed transformation
 */
inline Eigen::Affine2f
PSV_BEV_LOOP::computeRigidTransformation(const std::vector<Eigen::Vector2f>& srcPoints,
                                         const std::vector<Eigen::Vector2f>& dstPoints) const {
    // Check input validity
    if (srcPoints.size() != dstPoints.size() || srcPoints.empty()) {
        throw std::runtime_error("Point sets must have the same non-zero size.");
    }

    // Compute centroids
    Eigen::Vector2f srcCentroid = Eigen::Vector2f::Zero();
    Eigen::Vector2f dstCentroid = Eigen::Vector2f::Zero();

    for (size_t i = 0; i < srcPoints.size(); ++i) {
        srcCentroid += srcPoints[i];
        dstCentroid += dstPoints[i];
    }

    srcCentroid /= static_cast<float>(srcPoints.size());
    dstCentroid /= static_cast<float>(dstPoints.size());

    // Compute the covariance matrix
    // We'll sum up (src_i - srcCentroid)*(dst_i - dstCentroid)^T for i in [0..N-1].
    Eigen::Matrix2f covariance = Eigen::Matrix2f::Zero();
    for (size_t i = 0; i < srcPoints.size(); ++i) {
        Eigen::Vector2f s = srcPoints[i] - srcCentroid;
        Eigen::Vector2f d = dstPoints[i] - dstCentroid;
        covariance += s * d.transpose(); // Outer product (2x1)(1x2) -> 2x2
    }
    covariance /= static_cast<float>(srcPoints.size());

    // Perform SVD on the 2x2 covariance matrix
    Eigen::JacobiSVD<Eigen::Matrix2f> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix2f U = svd.matrixU();
    Eigen::Matrix2f V = svd.matrixV();

    // Compute the rotation matrix R = V * U^T
    Eigen::Matrix2f R = V * U.transpose();

    // If the determinant is negative, we need to fix the reflection.
    if (R.determinant() < 0.0f) {
        V.col(1) *= -1.0f; // flip second column
        R = V * U.transpose();
    }

    // Compute translation: T = dstCentroid - R * srcCentroid
    Eigen::Vector2f T = dstCentroid - R * srcCentroid;

    // Construct the Affine transform
    Eigen::Affine2f transform = Eigen::Affine2f::Identity();
    transform.linear() = R;
    transform.translation() = T;

    return transform;
}

//----------------------------------------------------
/**
 * @brief Compute 3D rigid transformation from two corresponding points sets
 *
 * @param srcPoints the source points
 * @param dstPoints the destination points
 * @return Eigen::Affine3f the computed transformation
 */
inline Eigen::Affine3f
PSV_BEV_LOOP::computeRigidTransformation3D(const std::vector<Eigen::Vector3f>& srcPoints,
                                           const std::vector<Eigen::Vector3f>& dstPoints) const {
    // Check input validity
    if (srcPoints.size() != dstPoints.size() || srcPoints.empty()) {
        throw std::runtime_error("Point sets must have the same non-zero size.");
    }

    // Compute centroids
    Eigen::Vector3f srcCentroid = Eigen::Vector3f::Zero();
    Eigen::Vector3f dstCentroid = Eigen::Vector3f::Zero();

    for (size_t i = 0; i < srcPoints.size(); ++i) {
        srcCentroid += srcPoints[i];
        dstCentroid += dstPoints[i];
    }

    srcCentroid /= static_cast<float>(srcPoints.size());
    dstCentroid /= static_cast<float>(dstPoints.size());

    // Compute the covariance matrix
    // We'll sum up (src_i - srcCentroid)*(dst_i - dstCentroid)^T for i in [0..N-1].
    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
    for (size_t i = 0; i < srcPoints.size(); ++i) {
        Eigen::Vector3f s = srcPoints[i] - srcCentroid;
        Eigen::Vector3f d = dstPoints[i] - dstCentroid;
        covariance += s * d.transpose(); // Outer product (3x1)(1x3) -> 3x3
    }
    covariance /= static_cast<float>(srcPoints.size());

    // Perform SVD on the 3x3 covariance matrix
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);

    Eigen::Matrix3f U = svd.matrixU();
    Eigen::Matrix3f V = svd.matrixV();

    // Compute the rotation matrix R = V * U^T
    Eigen::Matrix3f R = V * U.transpose();

    // If the determinant is negative, we need to fix the reflection.
    if (R.determinant() < 0.0f) {
        V.col(1) *= -1.0f; // flip second column
        R = V * U.transpose();
    }

    // Compute translation: T = dstCentroid - R * srcCentroid
    Eigen::Vector3f T = dstCentroid - R * srcCentroid;

    // Construct the Affine transform
    Eigen::Affine3f transform = Eigen::Affine3f::Identity();
    transform.linear() = R;
    transform.translation() = T;

    return transform;
}

//----------------------------------------------------
/**
 * @brief Performs RANSAC to find the best rigid transformation in pixels coordinates and inlier set.
 *
 * @param matches            All matched keypoints between two images.
 * @param keypoints1         Keypoints from the first image.
 * @param keypoints2         Keypoints from the second image.
 * @return std::pair<Eigen::Affine2f, std::vector<int>> Pair containing the transformation matrix and inlier
 * indices.
 */
inline std::pair<Eigen::Affine2f, std::vector<size_t>> PSV_BEV_LOOP::ransacKabschUmeyamaPixel(
    const std::vector<cv::DMatch>& matches, const std::vector<cv::KeyPoint>& keypoints1,
    const std::vector<cv::KeyPoint>& keypoints2, const bool verbose) const {

    // Extract all corresponding points and convert to world coordinates
    std::vector<Eigen::Vector2f> allSrcPoints, allDstPoints;
    allSrcPoints.reserve(keypoints1.size());
    allDstPoints.reserve(keypoints2.size());
    for (const auto& match : matches) {
        allSrcPoints.emplace_back(keypoints1[match.queryIdx].pt.x, keypoints1[match.queryIdx].pt.y);
        allDstPoints.emplace_back(keypoints2[match.trainIdx].pt.x, keypoints2[match.trainIdx].pt.y);
    }

    // Number of iterations (see Config::ransac_iterations)
    const int sampleSize = 2; // Minimal sample size for 2D rigid transformation
    const float pixelDistanceThresholdSq = 5.0f * 5.0f;
    const int maxIterations = config_.ransac_iterations;

    // Variables to store the best transformation and inliers
    Eigen::Affine2f bestTransform;
    std::vector<size_t> bestInliers;
    size_t bestInlierCount = 0;

    // Initialize random number generator
    std::mt19937 rng(
        static_cast<unsigned int>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_int_distribution<size_t> dist(0, matches.size() - 1);

    // RANSAC starts here
    for (int iter = 0; iter < maxIterations; ++iter) {
        // Randomly select sampleSize unique indices
        std::vector<size_t> indices;
        while (indices.size() < static_cast<size_t>(sampleSize)) {
            const auto idx = dist(rng);
            if (std::find(indices.begin(), indices.end(), idx) == indices.end()) {
                indices.push_back(idx);
            }
        }

        // Extract the sampled points
        std::vector<Eigen::Vector2f> sampleSrc, sampleDst;
        sampleSrc.reserve(indices.size());
        sampleDst.reserve(indices.size());
        for (const int idx : indices) {
            sampleSrc.push_back(allSrcPoints[idx]);
            sampleDst.push_back(allDstPoints[idx]);
        }

        // Compute the transformation using the sampled points
        Eigen::Affine2f transform = Eigen::Affine2f::Identity();
        try {
            transform = computeRigidTransformation(sampleSrc, sampleDst);
        } catch (...) {
            continue; // Skip this iteration if transformation fails
        }

        // Apply the transformation to all source points
        const auto num_points = allSrcPoints.size();
        std::vector<size_t> currentInliers;
        const float r00 = transform(0, 0);
        const float r01 = transform(0, 1);
        const float r10 = transform(1, 0);
        const float r11 = transform(1, 1);
        const float tx = transform(0, 2);
        const float ty = transform(1, 2);
        for (size_t i = 0; i < num_points; ++i) {
            const Eigen::Vector2f& src_point = allSrcPoints[i];
            Eigen::Vector2f src_trans_point;
            src_trans_point[0] = r00 * src_point[0] + r01 * src_point[1] + tx;
            src_trans_point[1] = r10 * src_point[0] + r11 * src_point[1] + ty;

            // Check if inlier
            const auto& dst_point = allDstPoints[i];
            const float dx = src_trans_point[0] - dst_point[0];
            const float dy = src_trans_point[1] - dst_point[1];
            const float distanceSq = dx * dx + dy * dy;
            if (distanceSq < pixelDistanceThresholdSq) { // pixel
                currentInliers.push_back(i);
            }
        }

        // Update the best transformation if current one has more inliers
        if (currentInliers.size() > bestInlierCount) {
            bestInlierCount = currentInliers.size();
            bestInliers = currentInliers;
            bestTransform = transform;
        }
    }

    if (verbose) {
        std::cout << "RANSAC Completed.\n";
        std::cout << "Best Inlier Count: " << bestInlierCount << " / " << matches.size() << "\n";
    }

    if (bestInlierCount < sampleSize) {
        const Eigen::Affine2f transform_ = Eigen::Affine2f::Identity();
        return std::make_pair(transform_, std::vector<size_t>()); // return zero inliers
    }

    // Extract inlier correspondences
    std::vector<Eigen::Vector2f> inlierSrc, inlierDst;
    inlierSrc.reserve(bestInliers.size());
    inlierDst.reserve(bestInliers.size());
    for (const auto idx : bestInliers) {
        inlierSrc.push_back(std::move(allSrcPoints[idx]));
        inlierDst.push_back(std::move(allDstPoints[idx]));
    }

    // Recompute the transformation using all inliers for better accuracy
    auto finalTransform = computeRigidTransformation(inlierSrc, inlierDst);

    return std::make_pair(finalTransform, bestInliers);
}

//----------------------------------------------------
/**
 * @brief Performs RANSAC to find the best rigid transformation in world coordinates and inlier set.
 *
 * @param matches            All matched keypoints between two images. The pixels are expressed in world
 * coordinate first.
 * @param keypoints1         Keypoints from the first image.
 * @param keypoints2         Keypoints from the second image.
 * @return std::pair<Eigen::Affine2f, std::vector<int>> Pair containing the transformation matrix and inlier
 * indices.
 */
inline std::pair<Eigen::Affine2f, std::vector<size_t>> PSV_BEV_LOOP::ransacKabschUmeyamaWorld(
    const std::vector<cv::DMatch>& matches, const std::vector<cv::KeyPoint>& keypoints1,
    const std::vector<cv::KeyPoint>& keypoints2, const bool verbose) const {

    // Extract all corresponding points and convert to world coordinates
    std::vector<Eigen::Vector2f> allSrcPoints, allDstPoints;
    allSrcPoints.reserve(keypoints1.size());
    allDstPoints.reserve(keypoints2.size());
    for (const auto& match : matches) {

        const float r1 = static_cast<float>(keypoints1[match.queryIdx].pt.x);
        const float c1 = static_cast<float>(keypoints1[match.queryIdx].pt.y);
        const float x1 = r1 * config_.grid_step - config_.max_range + (config_.grid_step / 2.0f);
        const float y1 = -c1 * config_.grid_step + config_.max_range - (config_.grid_step / 2.0f);

        const float r2 = static_cast<float>(keypoints2[match.trainIdx].pt.x);
        const float c2 = static_cast<float>(keypoints2[match.trainIdx].pt.y);
        const float x2 = r2 * config_.grid_step - config_.max_range + (config_.grid_step / 2.0f);
        const float y2 = -c2 * config_.grid_step + config_.max_range - (config_.grid_step / 2.0f);

        allSrcPoints.emplace_back(x1, y1);
        allDstPoints.emplace_back(x2, y2);
    }

    // Number of iterations (see Config::ransac_iterations)
    const int sampleSize = 2; // Minimal sample size for 2D rigid transformation
    const int maxIterations = config_.ransac_iterations;

    // Variables to store the best transformation and inliers
    Eigen::Affine2f bestTransform;
    std::vector<size_t> bestInliers;
    size_t bestInlierCount = 0;

    if (matches.size() <= sampleSize) {
        Eigen::Affine2f transform_ = Eigen::Affine2f::Identity();
        return std::make_pair(transform_, std::vector<size_t>()); // return zero inliers
    }

    // Initialize random number generator
    std::mt19937 rng(
        static_cast<unsigned int>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_int_distribution<size_t> dist(0, matches.size() - 1);

    // Start RANSAC iterations
    for (int iter = 0; iter < maxIterations; ++iter) {
        // Randomly select sampleSize unique indices
        std::vector<size_t> indices;
        while (indices.size() < static_cast<size_t>(sampleSize)) {
            const auto idx = dist(rng);
            if (std::find(indices.begin(), indices.end(), idx) == indices.end()) {
                indices.push_back(idx);
            }
        }

        // Extract the sampled points
        std::vector<Eigen::Vector2f> sampleSrc, sampleDst;
        sampleSrc.reserve(indices.size());
        sampleDst.reserve(indices.size());
        for (const auto idx : indices) {
            sampleSrc.push_back(allSrcPoints[idx]);
            sampleDst.push_back(allDstPoints[idx]);
        }

        // Compute the transformation using the sampled points
        Eigen::Affine2f transform = Eigen::Affine2f::Identity();
        try {
            transform = computeRigidTransformation(sampleSrc, sampleDst);
        } catch (...) {
            continue; // Skip this iteration if transformation fails
        }

        // Apply the transformation to all source points
        const auto num_points = allSrcPoints.size();
        // std::vector<Eigen::Vector2f> transformedSrc(num_points);
        std::vector<size_t> currentInliers;
        const float r00 = transform(0, 0);
        const float r01 = transform(0, 1);
        const float r10 = transform(1, 0);
        const float r11 = transform(1, 1);

        const float tx = transform(0, 2);
        const float ty = transform(1, 2);
        for (size_t i = 0; i < num_points; ++i) {
            const auto src_point = allSrcPoints[i];
            const auto dst_point = allDstPoints[i];

            Eigen::Vector2f src_transformed;
            src_transformed[0] = r00 * src_point[0] + r01 * src_point[1] + tx;
            src_transformed[1] = r10 * src_point[0] + r11 * src_point[1] + ty;

            // Check if inlier
            const float dx = src_transformed[0] - dst_point[0];
            const float dy = src_transformed[1] - dst_point[1];
            const float distanceSq = dx * dx + dy * dy;
            if (distanceSq < config_.inlierDistThSq) {
                currentInliers.push_back(i);
            }
        }

        // Update the best transformation if current one has more inliers
        if (currentInliers.size() > bestInlierCount) {
            bestInlierCount = currentInliers.size();
            bestInliers = currentInliers;
            bestTransform = transform;
        }
    }

    if (verbose) {
        std::cout << "RANSAC Completed.\n";
        std::cout << "Best Inlier Count: " << bestInlierCount << " / " << matches.size() << "\n";
    }

    if (bestInlierCount < sampleSize) {
        const Eigen::Affine2f transform_ = Eigen::Affine2f::Identity();
        return std::make_pair(transform_, std::vector<size_t>()); // return zero inliers
    }

    // Extract inlier correspondences
    std::vector<Eigen::Vector2f> inlierSrc, inlierDst;
    inlierSrc.reserve(bestInliers.size());
    inlierDst.reserve(bestInliers.size());
    for (const auto idx : bestInliers) {
        inlierSrc.push_back(allSrcPoints[idx]);
        inlierDst.push_back(allDstPoints[idx]);
    }

    // Recompute the transformation using all inliers for better accuracy
    const auto finalTransform = computeRigidTransformation(inlierSrc, inlierDst);

    return std::make_pair(finalTransform, bestInliers);
}

/**
 * @brief Performs RANSAC to find the best rigid transformation in world coordinates and inlier set.
 * Assuming keypoints1 and 2 matches by indices
 *
 * @param matches            All matched keypoints between two images.
 * @param keypoints1         Keypoints from the first image.
 * @param keypoints2         Keypoints from the second image.
 * @return std::pair<Eigen::Affine2f, std::vector<int>> Pair containing the transformation matrix and inlier
 * indices.
 */
inline std::pair<Eigen::Affine2f, std::vector<size_t>>
PSV_BEV_LOOP::ransacKabschUmeyamaWorld(const std::vector<cv::KeyPoint>& keypoints1,
                                       const std::vector<cv::KeyPoint>& keypoints2,
                                       const bool verbose) const {

    // Extract all corresponding points and convert to world coordinates
    std::vector<Eigen::Vector2f> allSrcPoints, allDstPoints;
    allSrcPoints.reserve(keypoints1.size());
    allDstPoints.reserve(keypoints2.size());
    for (size_t i = 0; i < keypoints1.size(); i++) {

        const float r1 = static_cast<float>(keypoints1[i].pt.x);
        const float c1 = static_cast<float>(keypoints1[i].pt.y);
        const float x1 = r1 * config_.grid_step - config_.max_range + (config_.grid_step / 2.0f);
        const float y1 = -c1 * config_.grid_step + config_.max_range - (config_.grid_step / 2.0f);

        const float r2 = static_cast<float>(keypoints2[i].pt.x);
        const float c2 = static_cast<float>(keypoints2[i].pt.y);
        const float x2 = r2 * config_.grid_step - config_.max_range + (config_.grid_step / 2.0f);
        const float y2 = -c2 * config_.grid_step + config_.max_range - (config_.grid_step / 2.0f);
        allSrcPoints.emplace_back(x1, y1);
        allDstPoints.emplace_back(x2, y2);
    }

    // Number of iterations (see Config::ransac_iterations)
    const int sampleSize = 2; // Minimal sample size for 2D rigid transformation
    const int maxIterations = config_.ransac_iterations;

    // Variables to store the best transformation and inliers
    Eigen::Affine2f bestTransform;
    std::vector<size_t> bestInliers;
    size_t bestInlierCount = 0;

    // Initialize random number generator
    std::mt19937 rng(
        static_cast<unsigned int>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::uniform_int_distribution<size_t> dist(0, keypoints1.size() - 1);

    // Start RANSAC iterations
    for (int iter = 0; iter < maxIterations; ++iter) {
        // Randomly select sampleSize unique indices
        std::vector<size_t> indices;
        while (indices.size() < static_cast<size_t>(sampleSize)) {
            const auto idx = dist(rng);
            if (std::find(indices.begin(), indices.end(), idx) == indices.end()) {
                indices.push_back(idx);
            }
        }

        // Extract the sampled points
        std::vector<Eigen::Vector2f> sampleSrc, sampleDst;
        sampleSrc.reserve(indices.size());
        sampleDst.reserve(indices.size());
        for (const auto idx : indices) {
            sampleSrc.push_back(allSrcPoints[idx]);
            sampleDst.push_back(allDstPoints[idx]);
        }

        // Compute the transformation using the sampled points
        Eigen::Affine2f transform = Eigen::Affine2f::Identity();
        try {
            transform = computeRigidTransformation(sampleSrc, sampleDst);
        } catch (...) {
            continue; // Skip this iteration if transformation fails
        }

        // Apply the transformation to all source points
        const size_t num_points = allSrcPoints.size();
        std::vector<size_t> currentInliers;
        const float r00 = transform(0, 0);
        const float r01 = transform(0, 1);
        const float r10 = transform(1, 0);
        const float r11 = transform(1, 1);

        const float tx = transform(0, 2);
        const float ty = transform(1, 2);
        for (size_t i = 0; i < num_points; ++i) {
            const auto src_point = allSrcPoints[i];
            const auto dst_point = allDstPoints[i];

            Eigen::Vector2f src_transformed;
            src_transformed[0] = r00 * src_point[0] + r01 * src_point[1] + tx;
            src_transformed[1] = r10 * src_point[0] + r11 * src_point[1] + ty;

            // Check if inlier
            const float dx = src_transformed[0] - dst_point[0];
            const float dy = src_transformed[1] - dst_point[1];
            const float distanceSq = dx * dx + dy * dy;
            if (distanceSq < config_.inlierDistThSq) {
                currentInliers.push_back(i);
            }
        }

        // Update the best transformation if current one has more inliers
        if (currentInliers.size() > bestInlierCount) {
            bestInlierCount = currentInliers.size();
            bestInliers = currentInliers;
            bestTransform = transform;
        }
    }

    if (verbose) {
        std::cout << "RANSAC Completed.\n";
        std::cout << "Best Inlier Count: " << bestInlierCount << " / " << keypoints1.size() << "\n";
    }

    if (bestInlierCount < sampleSize) {
        const Eigen::Affine2f transform_ = Eigen::Affine2f::Identity();
        return std::make_pair(transform_, std::vector<size_t>()); // return zero inliers
    }

    // Extract inlier correspondences
    std::vector<Eigen::Vector2f> inlierSrc, inlierDst;
    inlierSrc.reserve(bestInliers.size());
    inlierDst.reserve(bestInliers.size());
    for (const auto idx : bestInliers) {
        inlierSrc.push_back(allSrcPoints[idx]);
        inlierDst.push_back(allDstPoints[idx]);
    }

    // Recompute the transformation using all inliers for better accuracy
    const auto finalTransform = computeRigidTransformation(inlierSrc, inlierDst);

    return std::make_pair(finalTransform, bestInliers);
}

//----------------------------------------------------
/**
 * @brief Computes the maximum number of RANSAC iterations based on the inlier ratio and desired probability.
 *
 * @param inlierRatio          Estimated ratio of inliers in the data.
 * @param desiredProbability   Desired probability of obtaining at least one valid sample.
 * @param sampleSize           Number of points in each random sample.
 * @return int                 Maximum number of iterations.
 */
int inline PSV_BEV_LOOP::computeRansacIterations(const float inlierRatio, const float desiredProbability,
                                                 const int sampleSize) const {
    if (inlierRatio <= 0.0f || inlierRatio >= 1.0f) {
        throw std::runtime_error("Inlier ratio must be between 0 and 1 (exclusive).");
    }
    if (desiredProbability <= 0.0f || desiredProbability >= 1.0f) {
        throw std::runtime_error("Desired probability must be between 0 and 1 (exclusive).");
    }
    if (sampleSize <= 0) {
        throw std::runtime_error("Sample size must be positive.");
    }

    // Compute the number of iterations using the formula:
    // N = log(1 - p) / log(1 - w^n)
    float logProb = std::log(1.0f - desiredProbability);
    float logTerm = std::log(1.0f - std::pow(inlierRatio, sampleSize));
    int maxIterations = static_cast<int>(std::ceil(logProb / logTerm));

    // Clamp to a reasonable maximum to prevent infinite loops in edge cases
    int maxAllowedIterations = 10000;
    if (maxIterations > maxAllowedIterations) {
        maxIterations = maxAllowedIterations;
    }

    return maxIterations;
}

//----------------------------------------------------
/**
 * @brief use ransac to do geometric verification (for debugging and visualization only)
 *
 * @param query_descriptors the descriptors of the query images (local map)
 * @param loop_descriptors the descriptors of the loop images (global map)
 * @param query_keypoints the keypoints of the query images (local map)
 * @param loop_keypoints the keypoints of the loop images (global map)
 * @return boost::optional<std::pair<Eigen::Affine2f, int>> the transformation matrix and the number of
 * inliers
 */
inline bool PSV_BEV_LOOP::geometricVerificationAndDraw(
    const std::array<cv::Mat, NUM_LAYERS>& query_descriptors,
    const std::array<cv::Mat, NUM_LAYERS>& loop_descriptors,
    const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& query_keypoints,
    const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& loop_keypoints,
    const std::array<cv::Mat, NUM_LAYERS>& query_surfVarMaps,
    const std::array<cv::Mat, NUM_LAYERS>& loop_surfVarMaps) const {
    std::array<std::vector<cv::DMatch>, NUM_LAYERS> matches;
    for (int i = 0; i < NUM_LAYERS; ++i) {
        if (!query_descriptors[i].empty() && !loop_descriptors[i].empty()) {
            matchOrbDescriptors(query_descriptors[i], loop_descriptors[i], matches[i]);
        }
    }

    std::array<float, NUM_LAYERS> estimatedAngles;
    std::array<Eigen::Vector2f, NUM_LAYERS> estimatedTranslations;
    std::array<std::vector<cv::DMatch>, NUM_LAYERS> inlierMatches;
    int layersWithEnoughMatches = 0;
    for (size_t layer_id = 0; layer_id < NUM_LAYERS; ++layer_id) {
        Eigen::Affine2f optimalTransform;
        std::vector<size_t> inlierIndices;
        try {
            const auto ransacResult = PSV_BEV_LOOP::ransacKabschUmeyamaPixel(
                matches[layer_id], query_keypoints[layer_id], loop_keypoints[layer_id], true);
            optimalTransform = ransacResult.first;
            inlierIndices = ransacResult.second;
        } catch (const std::exception& e) {
            // std::cerr << "RANSAC Error: " << e.what() << "\n";
            return -1;
        }

        std::cout << "Optimal Transformation Matrix (2x3):\n" << optimalTransform.matrix() << "\n";

        for (const auto idx : inlierIndices) {
            inlierMatches[layer_id].push_back(matches[layer_id][idx]);
        }

        estimatedAngles[layer_id] =
            std::atan2(optimalTransform(1, 0), optimalTransform(0, 0)) * 180.0f / CV_PI;
        estimatedTranslations[layer_id] = optimalTransform.translation();

        if (inlierMatches[layer_id].size() > 20)
            layersWithEnoughMatches += 1;
    } // END FOR

    if (layersWithEnoughMatches < 2)
        return false; // At least two layers have enough matches

    // Iterate through all unique pairs of computed pose
    std::set<int> consistentLayers;
    for (size_t i = 0; i < NUM_LAYERS - 1; ++i) {
        for (size_t j = i + 1; j < NUM_LAYERS; ++j) {
            float angle_diff_ij = std::fabs(estimatedAngles[i] - estimatedAngles[j]); // Angles difference

            Eigen::Vector2f point_diff =
                estimatedTranslations[i] - estimatedTranslations[j]; // Points diffrence
            float trans_diff_ij = std::sqrt(point_diff[0] * point_diff[0] +
                                            point_diff[1] * point_diff[1]); // Points difference norm
            if (angle_diff_ij < 10.0f && trans_diff_ij < 5.0f) {
                consistentLayers.insert(i);
                consistentLayers.insert(j);
            }
        }
    }

    if (consistentLayers.size() < 1)
        return false;

    // Visualization for debugging
    for (const auto& layer_id : consistentLayers) {

        cv::Mat imgInlierMatches;
        cv::drawMatches(query_surfVarMaps[layer_id], query_keypoints[layer_id], loop_surfVarMaps[layer_id],
                        loop_keypoints[layer_id], inlierMatches[layer_id], imgInlierMatches,
                        cv::Scalar::all(-1), cv::Scalar::all(-1), std::vector<char>(),
                        cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

        std::string winName = "Layer " + std::to_string(layer_id + 1) + " Matches ";
        cv::imshow(winName, imgInlierMatches);
    }

    cv::waitKey(0);
    return false;
}

//----------------------------------------------------
/**
 * @brief use ransac and pose consistency between layers matches to do geometric verification
 *
 * @param query_descriptors the descriptors of the query images (local map)
 * @param loop_descriptors the descriptors of the loop images (global map)
 * @param query_keypoints the keypoints of the query images (local map)
 * @param loop_keypoints the keypoints of the loop images (global map)
 * @return boost::optional<std::pair<Eigen::Affine2f, int>> the transformation matrix and the number of
 * inliers
 */
inline boost::optional<std::pair<Eigen::Affine2f, int>> PSV_BEV_LOOP::geometricVerification(
    const std::array<cv::Mat, NUM_LAYERS>& query_descriptors,
    const std::array<cv::Mat, NUM_LAYERS>& loop_descriptors,
    const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& query_keypoints,
    const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& loop_keypoints) const {

    std::array<std::vector<cv::DMatch>, NUM_LAYERS> matches;
#pragma omp parallel for num_threads(NUM_LAYERS)
    for (int i = 0; i < NUM_LAYERS; ++i) {
        if (!query_descriptors[i].empty() && !loop_descriptors[i].empty()) {
            matchOrbDescriptors(query_descriptors[i], loop_descriptors[i], matches[i]);
        }
    }

    std::array<float, NUM_LAYERS> estimatedAngles;
    std::array<Eigen::Vector2f, NUM_LAYERS> estimatedTranslations;
    std::array<std::vector<size_t>, NUM_LAYERS> inlierMatches;
    std::array<Eigen::Affine2f, NUM_LAYERS> layersOptimalTransform;
    int layersWithEnoughMatches = 0;

    std::vector<std::exception_ptr> exceptions(NUM_LAYERS);
#pragma omp parallel for num_threads(NUM_LAYERS)
    for (size_t layer_id = 0; layer_id < NUM_LAYERS; ++layer_id) {
        Eigen::Affine2f optimalTransform;
        std::vector<size_t> inlierIndices;
        try {
            const auto ransacResult =
                PSV_BEV_LOOP::ransacKabschUmeyamaWorld(matches[layer_id], query_keypoints[layer_id],
                                                       loop_keypoints[layer_id], config_.ransac_verbose_flag);
            optimalTransform = ransacResult.first;
            inlierIndices = ransacResult.second;
        } catch (...) {
            exceptions[psvThreadNum()] = std::current_exception();
        }

        inlierMatches[layer_id] = inlierIndices;

        estimatedAngles[layer_id] = std::atan2(optimalTransform(1, 0), optimalTransform(0, 0));
        estimatedTranslations[layer_id] = optimalTransform.translation();

        layersOptimalTransform[layer_id] = optimalTransform;
        if (inlierIndices.size() > config_.ransacNumInliers)
#pragma omp atomic
            layersWithEnoughMatches++;

    } // END FOR

    // Check for exceptions after the parallel region
    for (const auto& ex : exceptions) {
        if (ex) {
            return boost::none;
        }
    }

    // We want at least two layers to have enough matches
    if (layersWithEnoughMatches < 2)
        return boost::none;

    // Iterate through all unique pairs of computed poses
    std::set<int> consistentLayers;
    for (size_t i = 0; i < NUM_LAYERS - 1; ++i) {
        for (size_t j = i + 1; j < NUM_LAYERS; ++j) {
            const float angle_diff_ij = std::fabs(estimatedAngles[i] - estimatedAngles[j]) * 180.0f /
                                        CV_PI; // Angles difference [degree]

            const Eigen::Vector2f point_diff =
                estimatedTranslations[i] - estimatedTranslations[j]; // Points difference
            const float trans_diff_ij = std::sqrt(point_diff[0] * point_diff[0] +
                                                  point_diff[1] * point_diff[1]); // Points difference norm

            if (angle_diff_ij < config_.angleTh && trans_diff_ij < config_.distTh) {
                consistentLayers.insert(i);
                consistentLayers.insert(j);
            }
        }
    }

    // The poses of at least two different layer levels should agree.
    if (consistentLayers.size() < 2)
        return boost::none;

    auto it = consistentLayers.begin();
    const Eigen::Affine2f pose = layersOptimalTransform[*it];
    int num_inliers = inlierMatches[*it].size();
    ++it;
    num_inliers += inlierMatches[*it].size();
    ++it;
    if (it != consistentLayers.end())
        num_inliers += inlierMatches[*it].size();
    return std::make_pair(pose, num_inliers);
}

//----------------------------------------------------
/**
 * @brief build the layers from the input point cloud
 *
 * @param inCloud the input point cloud (local map)
 * @return std::vector<pcl::PointCloud<PointT>> the layered cloud (one for each layer)
 * TODO: We should be able to only return the indices of the points in each layer, which is more efficient for
 * large point clouds.
 */
template <typename PointT>
std::vector<pcl::PointCloud<PointT>>
PSV_BEV_LOOP::buildLayeredClouds(const typename pcl::PointCloud<PointT>::Ptr inCloud) const {

    const int wCoarse = static_cast<int>(std::ceil((2.0 * config_.max_range) / config_.layer_coarse_step));
    const int hCoarse = static_cast<int>(std::ceil((2.0 * config_.max_range) / config_.layer_coarse_step));

    std::vector<std::vector<PointT>> coarseCells(hCoarse * wCoarse);

    // Bucket points into coarse grid
    std::vector<float> minZValues(hCoarse * wCoarse, std::numeric_limits<float>::max());
    std::vector<float> maxZValues(hCoarse * wCoarse, std::numeric_limits<float>::min());
    for (const auto& p : inCloud->points) {
        if (std::abs(p.x) > config_.max_range || std::abs(p.y) > config_.max_range) {
            continue;
        }
        const int col = static_cast<int>((p.x + config_.max_range) / config_.layer_coarse_step);
        const int row = static_cast<int>((p.y + config_.max_range) / config_.layer_coarse_step);

        if (col < 0 || col >= wCoarse || row < 0 || row >= hCoarse) {
            continue;
        }
        coarseCells[row * wCoarse + col].push_back(p);
        if (p.z < minZValues[row * wCoarse + col])
            minZValues[row * wCoarse + col] = p.z;
        if (p.z > maxZValues[row * wCoarse + col])
            maxZValues[row * wCoarse + col] = p.z;
    }

    // We'll build numLayers new clouds, one for each layer
    std::vector<pcl::PointCloud<PointT>> layerClouds(NUM_LAYERS);
    for (size_t i = 0; i < coarseCells.size(); i++) {
        const float baseZ = minZValues[i];
        if (baseZ == std::numeric_limits<float>::max()) { // empty cell
            continue;
        }
        auto& cellPts = coarseCells[i];
        for (const auto& p : cellPts) {
            float zMin = baseZ;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                float zMax = zMin + config_.hRef[l];
                if (p.z >= zMin && p.z < zMax) {
                    layerClouds[l].points.push_back(p); // not thread safe
                    break;                              // a point belongs to exactly only one layer
                }
                zMin = zMax;
            }
        }
    }

    return layerClouds;
}

inline void PSV_BEV_LOOP::matchOrbDescriptors(const cv::Mat& desc1, const cv::Mat& desc2,
                                       std::vector<cv::DMatch>& matches) const {

    // BFMatcher with Hamming norm for binary descriptors
    std::vector<cv::DMatch> matches_;
    cv::BFMatcher matcher(cv::NORM_HAMMING, /* crossCheck= */ config_.cross_check_matches);
    matcher.match(desc1, desc2, matches_);

    // Without pruning (default), every nearest-neighbour match goes to RANSAC.
    if (!config_.prune_matches || matches_.empty()) {
        matches = std::move(matches_);
        return;
    }

    // (optional) Prune the matches
    auto min_max =
        std::minmax_element(matches_.begin(), matches_.end(), [](const cv::DMatch& m1, const cv::DMatch& m2) {
            return m1.distance < m2.distance;
        });
    double min_dist = min_max.first->distance;
    double max_dist = min_max.second->distance;
    matches.clear(); // make sure that the container is empty.
    // Iterate over the matches, not desc1.rows: with cross-check there are fewer matches than rows.
    for (const cv::DMatch& m : matches_) {
        // if(m.distance <= std::max(2*min_dist, 35.0)){ // prune too much
        if (m.distance <= (min_dist + max_dist) / 2) {
            matches.push_back(m);
        }
    }
}

//----------------------------------------------------
/**
 * @brief compute ORB keypoints + descriptors from a surface variation BEV image.
 *
 * @param surfVarMap   The surface variation BEV image (CV_32F).
 * @param keypoints    (output) detected ORB keypoints
 * @param descriptors  (output) ORB descriptors
 */
inline void PSV_BEV_LOOP::computeOrbFromSurfaceVariation(const cv::Mat& surfVarMap,
                                                  std::vector<cv::KeyPoint>& keypoints,
                                                  cv::Mat& descriptors) const {
    // Detect + compute descriptors
    orb_extractor_->detectAndCompute(surfVarMap, cv::noArray(), keypoints, descriptors);
}

//----------------------------------------------------
/**
 * @brief Compute a surface variation BEV image from a single cloud (already filtered).
 *        We do a fine grid of stepFine, covering [-d,d], same bounding as before.
 *
 * @param cloud     The filtered cloud (e.g., layer 1).
 * @param output    CV_32F output (heightFine x widthFine)
 */
template <typename PointT>
void PSV_BEV_LOOP::computeSurfaceVariationSingleLayer(const pcl::PointCloud<PointT>& cloud,
                                                      cv::Mat& output) const {
    const int wFine = static_cast<int>(std::ceil((2.0 * config_.max_range) / config_.grid_step));
    const int hFine = static_cast<int>(std::ceil((2.0 * config_.max_range) / config_.grid_step));

    cv::Mat output_tmp = cv::Mat(hFine, wFine, CV_32F, cv::Scalar(0.0f));

    // Bucket points into fine grid cells
    std::vector<std::vector<PointT>> fineCells(hFine * wFine);
    std::vector<PointT> fineCells_mean(hFine * wFine);

    for (const auto& p : cloud.points) {
        const int col = static_cast<int>((p.x + config_.max_range) / config_.grid_step);
        const int row = static_cast<int>((config_.max_range - p.y) / config_.grid_step);

        if (col < 0 || col >= wFine || row < 0 || row >= hFine)
            continue;

        fineCells[row * wFine + col].push_back(p);
        auto& cell_mean = fineCells_mean[row * wFine + col];
        cell_mean.x += p.x;
        cell_mean.y += p.y;
        cell_mean.z += p.z;
    }

    // Compute covariance -> surface variation
    const int n_threads = 4;
    std::vector<float> min_sv(n_threads, 1.0f);
    std::vector<float> max_sv(n_threads, -1.0f);

#pragma omp parallel for collapse(2) num_threads(n_threads)
    for (int row = 0; row < hFine; ++row) {
        for (int col = 0; col < wFine; ++col) {
            const auto& pts = fineCells[row * wFine + col];
            if (pts.size() < 3) { // too few points
                output_tmp.at<float>(row, col) = 0.0f;
                continue;
            }

            // Mean
            float mx = 0, my = 0, mz = 0;
            float denom = static_cast<float>(pts.size());
            const auto mean_p = fineCells_mean[row * wFine + col];
            mx = mean_p.x / denom;
            my = mean_p.y / denom;
            mz = mean_p.z / denom;

            // Covariance
            float xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
            for (const auto& p : pts) {
                float dx = p.x - mx;
                float dy = p.y - my;
                float dz = p.z - mz;
                xx += dx * dx;
                xy += dx * dy;
                xz += dx * dz;
                yy += dy * dy;
                yz += dy * dz;
                zz += dz * dz;
            }
            xx /= denom;
            xy /= denom;
            xz /= denom;
            yy /= denom;
            yz /= denom;
            zz /= denom;

            Eigen::Matrix3f cov;
            cov << xx, xy, xz, xy, yy, yz, xz, yz, zz;

            // Compute eigenvalues using Eigen library
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov);

            // If the eigen decomposition fails, set zero
            if (solver.info() != Eigen::Success) {
                output_tmp.at<float>(row, col) = 0.0f;
                continue;
            }

            // Eigen values in ascending order for SelfAdjointEigenSolver
            Eigen::Vector3f eigen_values = solver.eigenvalues();
            float lambda3 = eigen_values(0); // smallest
            float lambda2 = eigen_values(1);
            float lambda1 = eigen_values(2); // largest

            float sum_vals = lambda1 + lambda2 + lambda3;
            float sv = 0.0f;
            if (sum_vals > 1e-12) {
                sv = lambda3 / sum_vals;
            }
            int n = psvThreadNum();
            min_sv[n] = std::min(min_sv[n], sv);
            max_sv[n] = std::max(max_sv[n], sv);
            output_tmp.at<float>(row, col) = sv;
        }
    }

    // Get the minimum and maximum surface variation values
    float min_sv_val = min_sv[0];
    float max_sv_val = max_sv[0];
    for (int i = 1; i < n_threads; i++) {
        min_sv_val = std::min(min_sv_val, min_sv[i]);
        max_sv_val = std::max(max_sv_val, max_sv[i]);
    }

    // Use the minimum and maximum surface variation values to normalize the output image
    const float delta_val = max_sv_val - min_sv_val;
    output = cv::Mat(hFine, wFine, CV_8U, cv::Scalar(0));
#pragma omp parallel for collapse(2) num_threads(n_threads)
    for (int row = 0; row < hFine; ++row) {
        for (int col = 0; col < wFine; ++col) {

            const float scaled_sv = (output_tmp.at<float>(row, col) - min_sv_val) / delta_val;
            output.at<uint8_t>(row, col) = static_cast<uint8_t>(255 * scaled_sv);
        }
    }
}

//----------------------------------------------------
// Use the HBST method to find the loop candidates. The descriptors are still from our surface variation BEV
// projections. After finding the loop candidates using the HBST method, we still need to refine the loop
// candidates using our geometric verification approach.
//
// IMPORTANT NOTICE: The use of HBST was inspired from
// the implementation done by the authors of the article "Effectively Detecting Loop Closures using Point
// Cloud Density Maps." by Gupta et al. All credits go to the authors.
inline void PSV_BEV_LOOP::loop_closing_hbst(const int id,
                                     const std::array<std::vector<cv::KeyPoint>, NUM_LAYERS>& keypointsIn,
                                     std::array<cv::Mat, NUM_LAYERS>& descIn,
                                     std::vector<int>& closures_indices) {
    std::lock_guard<std::mutex> lock(mtx_);

    cv::Mat desc;
    combineDescriptors(descIn, desc);

    std::vector<cv::KeyPoint> keypoints; // = keypointsIn[1];
    keypoints.reserve(keypointsIn[0].size() + keypointsIn[1].size() + keypointsIn[2].size());
    keypoints.insert(keypoints.end(), keypointsIn[0].begin(), keypointsIn[0].end());
    keypoints.insert(keypoints.end(), keypointsIn[1].begin(), keypointsIn[1].end());
    keypoints.insert(keypoints.end(), keypointsIn[2].begin(), keypointsIn[2].end());

    // Self Match to remove some descriptors
    auto matcher = cv::BFMatcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> bf_matches;
    matcher.knnMatch(desc, desc, bf_matches, 2);

    double self_similarity_threshold = 35.0;
    std::vector<Matchable*> hbst_matchable;
    hbst_matchable.reserve(desc.rows);
    std::for_each(bf_matches.cbegin(), bf_matches.cend(), [&](const auto& bf_match) {
        // if a descriptor is similar to existing descriptor in the same image, it is not added.
        if (bf_match[1].distance > self_similarity_threshold) {
            auto index_descriptor = bf_match[0].queryIdx;
            auto keypoint = keypoints[index_descriptor];
            hbst_matchable.push_back(new Matchable(keypoint, desc.row(index_descriptor), id));
        }
    });

    hbst_matchable.shrink_to_fit();

    hbst_binary_tree_->matchAndAdd(hbst_matchable, descriptor_matches_, config_.hamming_distance_threshold,
                                   srrg_hbst::SplittingStrategy::SplitEven);

    auto compare_closure_candidates = [](const ClosureCandidate& a, const ClosureCandidate& b) {
        return a.number_of_inliers > b.number_of_inliers;
    };

    ClosureCandidate closure;
    std::vector<ClosureCandidate> closures;

    // Loop through all indices sequentially
    for (const auto& [ref_id, matches] : descriptor_matches_) {
        if (id - static_cast<int>(ref_id) <= 5)
            continue;

        if (matches.size() <= 2)
            continue;

        // Get the reference points and the current points. Important because not all descriptors have been
        // added
        std::vector<cv::KeyPoint> query_points;
        std::vector<cv::KeyPoint> target_points;
        query_points.resize(matches.size());
        target_points.resize(matches.size());

        for (size_t i = 0; i < matches.size(); i++) {
            auto match = matches[i];

            query_points[i].pt.x = match.object_query.pt.y;
            query_points[i].pt.y = match.object_query.pt.x;

            target_points[i].pt.x = match.object_references[0].pt.y;
            target_points[i].pt.y = match.object_references[0].pt.x;
        }

        // Do Ransac
        const auto ransacResult = ransacKabschUmeyamaWorld(query_points, target_points, false);
        if (ransacResult.second.size() <= config_.ransacNumInliers)
            continue;

        ClosureCandidate local_candidate;
        local_candidate.source_id = ref_id;
        local_candidate.target_id = id;
        local_candidate.number_of_inliers = ransacResult.second.size();
        closures.push_back(local_candidate);
    }

    if (closures.empty())
        return;
    std::vector<ClosureCandidate> top_k_closures;
    const int k = 20;
    top_k_closures.reserve(std::min(k, static_cast<int>(closures.size())));

    std::sort(closures.begin(), closures.end(), compare_closure_candidates);
    std::copy_n(closures.cbegin(), std::min(k, static_cast<int>(closures.size())),
                std::back_inserter(top_k_closures));

    closures_indices.reserve(top_k_closures.size());
    for (const auto& closure : top_k_closures) {
        closures_indices.push_back(closure.source_id);
    }
}

//----------------------------------------------------
// From all the loop closure found by the HBST method, get the top N loop closure.
inline std::vector<ClosureCandidate> PSV_BEV_LOOP::FindTopNClosures(const Tree::MatchVectorMap& descriptor_matches_,
                                                             const int id, const size_t N) const {
    // Collect closure candidates in a single vector
    std::vector<ClosureCandidate> candidates;
    candidates.reserve(descriptor_matches_.size());

    for (const auto& [ref_id, matches] : descriptor_matches_) {
        // Skip if not "far enough"
        if (std::abs(static_cast<int>(ref_id) - id) <= 5)
            continue;

        ClosureCandidate local_candidate;
        local_candidate.source_id = ref_id;
        local_candidate.target_id = id;
        local_candidate.number_of_inliers = static_cast<int>(matches.size());

        candidates.push_back(local_candidate);
    }

    // Edge case: if we collected fewer than or equal to N candidates,
    // just sort them all (descending by inliers) and return.
    if (candidates.size() <= N) {
        std::sort(candidates.begin(), candidates.end(), [](auto const& lhs, auto const& rhs) {
            return lhs.number_of_inliers > rhs.number_of_inliers;
        });
        return candidates;
    }

    // Use std::nth_element for efficiency (linear time on average),
    // to partition the vector so that the "top N" are at the front.
    // Then we can (optionally) sort just those top N for a clean ordering.
    auto nth = candidates.begin() + N; // Iterator to the Nth element
    std::nth_element(candidates.begin(), nth, candidates.end(), [](auto const& lhs, auto const& rhs) {
        return lhs.number_of_inliers > rhs.number_of_inliers;
    });

    // Sort (descending by number_of_inliers).
    std::sort(candidates.begin(), nth, [](auto const& lhs, auto const& rhs) {
        return lhs.number_of_inliers > rhs.number_of_inliers;
    });

    // Return the top N
    return std::vector<ClosureCandidate>(candidates.begin(), nth);
}

//----------------------------------------------------
// Loop closure using the HBST method
inline std::vector<ClosureCandidate> PSV_BEV_LOOP::loop_closing_hbst_v1(const int id,
                                                                 const std::vector<cv::KeyPoint>& keypoints,
                                                                 const cv::Mat& desc) {

    std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
    auto hbst_matchable = Tree::getMatchables(desc, keypoints, id);
    hbst_binary_tree_->matchAndAdd(hbst_matchable, descriptor_matches_, config_.hamming_distance_threshold,
                                   srrg_hbst::SplittingStrategy::SplitEven);

    std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
    std::chrono::duration<double> time_used =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "HBST loop time: " << time_used.count() << " seconds. "
              << "| " << descriptor_matches_.size() << std::endl;

    const auto closure_candidates = FindTopNClosures(descriptor_matches_, id, 100);
    return closure_candidates; // These loop closure candidates now can be pruned using our geometric
                               // verification method.
}

#endif

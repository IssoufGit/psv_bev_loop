#include "psv/detection.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace psv {
namespace {

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Verify the candidates of query q and keep the one with the most inliers.
// Candidates with q - j <= W are skipped; ties keep the first.
bool bestCandidate(const Detector& detector, const std::vector<KeyframeFeatures>& features, int q,
                   const std::vector<int>& candidates, int window, Detection& out) {
    int best_inliers = -1;
    bool found = false;
    for (const int j : candidates) {
        if (q - j <= window)
            continue;
        const auto v = detector.verify(features[q], features[j]);
        if (!v)
            continue;
        if (v->inliers > best_inliers) {
            best_inliers = v->inliers;
            out = Detection{q, j, v->inliers, v->dx, v->dy, v->yaw_deg};
            found = true;
        }
    }
    return found;
}

} // namespace

Backend parseBackend(const std::string& name) {
    if (name == "dbow")
        return Backend::DBoW;
    if (name == "hbst")
        return Backend::HBST;
    throw std::runtime_error("unknown backend '" + name + "' (use dbow or hbst)");
}

std::string backendName(Backend b) {
    return b == Backend::DBoW ? "dbow" : "hbst";
}

DetectionResult detectLoops(Backend backend, const Params& params, const std::vector<KeyframeFeatures>& features,
                            const std::string& vocabulary, const Log& log) {
    const int n = static_cast<int>(features.size());
    const int W = params.evaluation.exclusion_window;
    DetectionResult result;
    result.timings.resize(static_cast<std::size_t>(n));
    std::vector<Detection> per_query(static_cast<std::size_t>(n));
    std::vector<char> has(static_cast<std::size_t>(n), 0);
    Detector detector(params);

    if (backend == Backend::DBoW) {
        detector.loadVocabulary(vocabulary);
        for (const auto& f : features)
            detector.addToDatabase(f);
        int done = 0;
#pragma omp parallel for schedule(dynamic)
        for (int q = 0; q < n; ++q) {
            QueryTiming& t = result.timings[static_cast<std::size_t>(q)];
            t.query = q;
            const int max_id = q - W;
            if (max_id < 0)
                continue;
            auto t0 = std::chrono::steady_clock::now();
            const std::vector<int> candidates = detector.queryDatabase(features[q], max_id);
            t.search_ms = msSince(t0);
            t.candidates = static_cast<int>(candidates.size());
            t0 = std::chrono::steady_clock::now();
            Detection d;
            if (bestCandidate(detector, features, q, candidates, W, d)) {
                per_query[static_cast<std::size_t>(q)] = d;
                has[static_cast<std::size_t>(q)] = 1;
            }
            t.verify_ms = msSince(t0);
            if (log.info) {
#pragma omp critical
                {
                    if (++done % 50 == 0)
                        log.say("  " + std::to_string(done) + "/" + std::to_string(n) + " queries");
                }
            }
        }
    } else {
        // HBST grows incrementally: keyframe q only sees keyframes 0..q-1.
        for (int q = 0; q < n; ++q) {
            QueryTiming& t = result.timings[static_cast<std::size_t>(q)];
            t.query = q;
            auto t0 = std::chrono::steady_clock::now();
            const std::vector<int> candidates = detector.hbstMatchAndAdd(q, features[q]);
            t.search_ms = msSince(t0);
            t.candidates = static_cast<int>(candidates.size());
            t0 = std::chrono::steady_clock::now();
            Detection d;
            if (bestCandidate(detector, features, q, candidates, W, d)) {
                per_query[static_cast<std::size_t>(q)] = d;
                has[static_cast<std::size_t>(q)] = 1;
            }
            t.verify_ms = msSince(t0);
            if ((q + 1) % 50 == 0)
                log.say("  " + std::to_string(q + 1) + "/" + std::to_string(n) + " queries");
        }
    }
    for (int q = 0; q < n; ++q)
        if (has[static_cast<std::size_t>(q)])
            result.detections.push_back(per_query[static_cast<std::size_t>(q)]);
    return result;
}

void writeDetectionsCsv(const std::string& path, const std::vector<Detection>& detections) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    out << "query_kf,match_kf,inliers,dx,dy,yaw_deg\n" << std::fixed;
    for (const auto& d : detections)
        out << d.query << "," << d.match << "," << d.inliers << "," << std::setprecision(3) << d.dx << ","
            << d.dy << "," << std::setprecision(2) << d.yaw_deg << "\n";
}

std::vector<Detection> readDetectionsCsv(const std::string& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::vector<Detection> out;
    std::string line;
    std::getline(in, line); // header
    std::size_t line_no = 1;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line == "\r")
            continue;
        std::stringstream ss(line);
        std::string f[6];
        for (auto& field : f)
            std::getline(ss, field, ',');
        try {
            out.push_back(Detection{std::stoi(f[0]), std::stoi(f[1]), std::stoi(f[2]), std::stof(f[3]),
                                    std::stof(f[4]), std::stof(f[5])});
        } catch (const std::exception&) {
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": invalid line");
        }
    }
    return out;
}

void writeTimingsCsv(const std::string& path, const std::vector<QueryTiming>& timings) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    out << "query_kf,candidates,search_ms,verify_ms\n" << std::fixed << std::setprecision(3);
    for (const auto& t : timings)
        out << t.query << "," << t.candidates << "," << t.search_ms << "," << t.verify_ms << "\n";
}

} // namespace psv

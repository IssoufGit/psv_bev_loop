#include "psv/scoring.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace psv {

std::vector<int> inlierThresholds(const EvalParams& p) {
    std::vector<int> v;
    const int n = p.inlier_threshold_count;
    if (n <= 0)
        return v;
    if (n == 1)
        return {p.inlier_threshold_min};
    const double step = static_cast<double>(p.inlier_threshold_max - p.inlier_threshold_min) / (n - 1);
    for (int i = 0; i < n; ++i)
        v.push_back(static_cast<int>(std::round(p.inlier_threshold_min + i * step)));
    return v;
}

ScoreResult scoreDetections(const std::vector<KeyframeInfo>& keyframes, const std::vector<Detection>& detections,
                            const EvalParams& params) {
    const int n = static_cast<int>(keyframes.size());
    const int W = params.exclusion_window;
    const double d = params.distance_threshold;
    auto dist = [&](int a, int b) {
        return (keyframes[static_cast<std::size_t>(a)].pose.translation() -
                keyframes[static_cast<std::size_t>(b)].pose.translation())
            .norm();
    };

    ScoreResult r;
    r.ground_truth.resize(static_cast<std::size_t>(n));
    for (int q = 0; q < n; ++q) {
        GroundTruth& g = r.ground_truth[static_cast<std::size_t>(q)];
        g.query = q;
        for (int j = 0; j < q - W; ++j) { // j with q - j > W
            const double dj = dist(q, j);
            if (g.nearest_kf < 0 || dj < g.nearest_dist) {
                g.nearest_kf = j;
                g.nearest_dist = dj;
            }
        }
        g.has_revisit = g.nearest_kf >= 0 && g.nearest_dist < d;
        if (g.has_revisit)
            ++r.summary.queries_with_revisit;
    }

    std::vector<const Detection*> by_query(static_cast<std::size_t>(n), nullptr);
    for (const auto& det : detections) {
        if (det.query < 0 || det.query >= n || det.match < 0 || det.match >= n)
            throw std::runtime_error("detection refers to a keyframe that does not exist (query " +
                                     std::to_string(det.query) + ", match " + std::to_string(det.match) + ")");
        by_query[static_cast<std::size_t>(det.query)] = &det;
        ++r.summary.detections;
    }

    for (const int t : inlierThresholds(params)) {
        PrPoint p;
        p.inlier_threshold = t;
        p.distance_threshold = d;
        for (int q = 0; q < n; ++q) {
            const Detection* det = by_query[static_cast<std::size_t>(q)];
            const bool accepted = det && det->inliers >= t;
            if (accepted) {
                if (dist(q, det->match) < d)
                    ++p.tp;
                else
                    ++p.fp;
            } else if (r.ground_truth[static_cast<std::size_t>(q)].has_revisit) {
                ++p.fn;
            }
        }
        p.precision = (p.tp + p.fp) > 0 ? static_cast<double>(p.tp) / (p.tp + p.fp) : 0.0;
        p.recall = (p.tp + p.fn) > 0 ? static_cast<double>(p.tp) / (p.tp + p.fn) : 0.0;
        p.f1 = (p.precision + p.recall) > 0 ? 2 * p.precision * p.recall / (p.precision + p.recall) : 0.0;
        r.curve.push_back(p);
    }

    // Summary numbers.
    r.summary.keyframes = n;
    for (const auto& p : r.curve) {
        if (p.f1 > r.summary.max_f1) {
            r.summary.max_f1 = p.f1;
            r.summary.max_f1_threshold = p.inlier_threshold;
        }
        if (p.fp == 0 && p.tp > 0)
            r.summary.recall_at_full_precision = std::max(r.summary.recall_at_full_precision, p.recall);
    }
    // Average precision: sort the operating points by recall, make precision non-increasing
    // in recall (interpolated precision P(r) = max precision at recall >= r), and sum the
    // rectangles (r_i - r_{i-1}) * P(r_i), starting from r_0 = 0.
    std::vector<std::pair<double, double>> pr; // (recall, precision)
    for (const auto& p : r.curve)
        if (p.tp + p.fp > 0)
            pr.emplace_back(p.recall, p.precision);
    std::sort(pr.begin(), pr.end());
    for (int i = static_cast<int>(pr.size()) - 2; i >= 0; --i)
        pr[static_cast<std::size_t>(i)].second =
            std::max(pr[static_cast<std::size_t>(i)].second, pr[static_cast<std::size_t>(i) + 1].second);
    double prev_recall = 0.0;
    for (const auto& [rec, prec] : pr) {
        r.summary.average_precision += (rec - prev_recall) * prec;
        prev_recall = rec;
    }
    return r;
}

void writeGroundTruthCsv(const std::string& path, const std::vector<GroundTruth>& gt) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    out << "query_kf,has_revisit,nearest_kf,nearest_dist_m\n" << std::fixed << std::setprecision(3);
    for (const auto& g : gt)
        out << g.query << "," << (g.has_revisit ? 1 : 0) << "," << g.nearest_kf << "," << g.nearest_dist << "\n";
}

void writePrCurveCsv(const std::string& path, const std::vector<PrPoint>& curve) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    out << "inlier_threshold,distance_threshold_m,TP,FP,FN,precision,recall,f1\n";
    for (const auto& p : curve)
        out << p.inlier_threshold << "," << p.distance_threshold << "," << p.tp << "," << p.fp << "," << p.fn << ","
            << std::setprecision(6) << p.precision << "," << p.recall << "," << p.f1 << "\n";
}

namespace {
struct Stats {
    double mean = 0, p50 = 0, p95 = 0, max = 0;
};
Stats stats(std::vector<double> v) {
    Stats s;
    if (v.empty())
        return s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v)
        sum += x;
    s.mean = sum / static_cast<double>(v.size());
    auto pct = [&](double q) {
        return v[static_cast<std::size_t>(std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5)))];
    };
    s.p50 = pct(0.5);
    s.p95 = pct(0.95);
    s.max = v.back();
    return s;
}
} // namespace

void writeSummaryYaml(const std::string& path, const ScoreResult& r, const EvalParams& p, Backend backend,
                      const std::vector<QueryTiming>* timings) {
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot write " + path);
    const ScoreSummary& s = r.summary;
    out << std::setprecision(6);
    out << "%YAML 1.0\n---\n"
        << "backend: " << backendName(backend) << "\n"
        << "keyframes: " << s.keyframes << "\n"
        << "queries_with_revisit: " << s.queries_with_revisit << "   # ground-truth positives\n"
        << "detections: " << s.detections << "   # queries with a verified candidate (before thresholds)\n"
        << "max_f1: " << s.max_f1 << "\n"
        << "max_f1_inlier_threshold: " << s.max_f1_threshold << "\n"
        << "recall_at_100_precision: " << s.recall_at_full_precision << "\n"
        << "average_precision: " << s.average_precision << "\n"
        << "scoring:\n"
        << "  distance_threshold_m: " << p.distance_threshold << "\n"
        << "  exclusion_window: " << p.exclusion_window << "\n"
        << "  inlier_thresholds: {min: " << p.inlier_threshold_min << ", max: " << p.inlier_threshold_max
        << ", count: " << p.inlier_threshold_count << "}\n";
    if (timings && !timings->empty()) {
        std::vector<double> search, verify, total;
        for (const auto& t : *timings) {
            search.push_back(t.search_ms);
            verify.push_back(t.verify_ms);
            total.push_back(t.search_ms + t.verify_ms);
        }
        auto line = [&](const char* name, const Stats& st) {
            out << "  " << name << ": {mean: " << st.mean << ", median: " << st.p50 << ", p95: " << st.p95
                << ", max: " << st.max << "}\n";
        };
        out << "timing_ms:   # per query keyframe\n";
        line("search", stats(search));
        line("verification", stats(verify));
        line("total", stats(total));
    }
}

std::vector<QueryTiming> readTimingsCsv(const std::string& path) {
    std::ifstream in(path);
    std::vector<QueryTiming> out;
    if (!in)
        return out;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty())
            continue;
        std::stringstream ss(line);
        std::string f[4];
        for (auto& x : f)
            std::getline(ss, x, ',');
        try {
            out.push_back(QueryTiming{std::stoi(f[0]), std::stoi(f[1]), std::stod(f[2]), std::stod(f[3])});
        } catch (...) {
            throw std::runtime_error(path + ": invalid line '" + line + "'");
        }
    }
    return out;
}

} // namespace psv

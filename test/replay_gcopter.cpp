// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

// Replay GCOPTER problems dumped by TrajOptimizer::reportBadOptimization.
//
//   replay_gcopter <file.json | dir> [key=value ...]
//
// Re-runs setup + optimize with the dumped inputs; any params key (for
// example rel_cost_tol=1e-5, time_weight=20, jerk_weight=1, or
// penalty_pos=1e4 for penalty_weights[0]) can be overridden. Prints, per
// problem: cost, optimize time, max speed and acceleration, and the largest
// corridor violation of each piece against its own polytope.
//
// Dumps that carry "initial_head" (an inherited plan's knots and times) are
// replayed from that head; head=0 replays from the shortest-path guess
// instead. "init" says which start was used and, when the dump recorded the
// initial guess, the largest difference from it (0 = faithful replay).
#include "traj_optimizer/gcopter.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace
{

// Minimal JSON reader for the dump format (objects, arrays, numbers, strings).
struct J
{
    enum T { NUM, STR, ARR, OBJ, NUL } t = NUL;
    double n = 0.0;
    std::string s;
    std::vector<J> a;
    std::map<std::string, J> o;
    const J &operator[](const std::string &k) const { return o.at(k); }
    const J &operator[](size_t i) const { return a.at(i); }
    bool has(const std::string &k) const { return o.count(k) != 0; }
};

struct Parser
{
    const std::string &src;
    size_t i = 0;
    void ws() { while (i < src.size() && std::isspace(static_cast<unsigned char>(src[i]))) ++i; }
    J value()
    {
        ws();
        J v;
        if (src[i] == '{')
        {
            v.t = J::OBJ;
            ++i;
            ws();
            if (src[i] == '}') { ++i; return v; }
            while (true)
            {
                ws();
                J key = value();
                ws();
                ++i;  // ':'
                v.o[key.s] = value();
                ws();
                if (src[i++] == '}') break;
            }
        }
        else if (src[i] == '[')
        {
            v.t = J::ARR;
            ++i;
            ws();
            if (src[i] == ']') { ++i; return v; }
            while (true)
            {
                v.a.push_back(value());
                ws();
                if (src[i++] == ']') break;
            }
        }
        else if (src[i] == '"')
        {
            v.t = J::STR;
            const size_t e = src.find('"', i + 1);
            v.s = src.substr(i + 1, e - i - 1);
            i = e + 1;
        }
        else
        {
            v.t = J::NUM;
            size_t used = 0;
            v.n = std::stod(src.substr(i, 40), &used);
            i += used;
        }
        return v;
    }
};

Eigen::VectorXd vec(const J &j)
{
    Eigen::VectorXd v(j.a.size());
    for (size_t k = 0; k < j.a.size(); ++k) v(k) = j[k].n;
    return v;
}

Eigen::Matrix3d mat3(const J &j)  // columns pos, vel, acc
{
    Eigen::Matrix3d m;
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r) m(r, c) = j[c][r].n;
    return m;
}

Eigen::Matrix3Xd pts3(const J &j)
{
    Eigen::Matrix3Xd m(3, j.a.size());
    for (size_t c = 0; c < j.a.size(); ++c)
        for (int r = 0; r < 3; ++r) m(r, c) = j[c][r].n;
    return m;
}

struct Result
{
    bool ok = false;
    bool head_given = false, head_used = false;
    double init_diff = -1.0;  // vs the dumped initial guess; < 0 if not comparable
    // The head's last knot is the junction knot into the first fresh
    // polytope, so it must lie in both: its distance outside the overlap.
    double head_join_excess = -1.0;
    double min_overlap_r = 1e9;  // thinnest adjacent-polytope overlap
    double cost = 0, ms = 0, vmax = 0, amax = 0, corr = 0;
    int pieces = 0;
    // Where the largest corridor violation happens.
    int corr_piece = -1, corr_poly = -1, corr_poly_type = -1, polys = 0;
    double corr_t = 0, corr_frac = 0, total_t = 0;
};

Result replay(const J &d, const std::map<std::string, double> &ovr)
{
    const J &P = d["params"];
    auto par = [&](const std::string &k) { return ovr.count(k) ? ovr.at(k) : P[k].n; };
    Eigen::VectorXd mag = vec(P["magnitude_bounds"]);
    Eigen::VectorXd pen = vec(P["penalty_weights"]);
    const Eigen::VectorXd phy = vec(P["physical_params"]);
    const char *pen_keys[5] = {"penalty_pos", "penalty_vel", "penalty_omg", "penalty_tilt", "penalty_thrust"};
    for (int k = 0; k < 5; ++k)
        if (ovr.count(pen_keys[k])) pen(k) = ovr.at(pen_keys[k]);
    if (ovr.count("max_vel")) mag(0) = ovr.at("max_vel");

    gcopter::GCOPTER_PolytopeSFC::PolyhedraH corridor;
    for (const J &poly : d["corridor"].a)
    {
        Eigen::MatrixX4d h(poly.a.size(), 4);
        for (size_t r = 0; r < poly.a.size(); ++r)
            for (int c = 0; c < 4; ++c) h(r, c) = poly[r][c].n;
        corridor.push_back(h);
    }
    gcopter::SetupOptions opts;
    for (const J &m : d["cell_meta"].a)
    {
        gcopter::CorridorCellMeta cm;
        cm.type = static_cast<gcopter::CellType>(static_cast<int>(m["type"].n));
        cm.locked = m["locked"].n != 0.0;
        cm.minPieces = static_cast<int>(m["min_pieces"].n);
        opts.cellMeta.push_back(cm);
    }
    opts.observationCellIndex = static_cast<int>(d["observation"]["cell_index"].n);
    opts.observationYaw = d["observation"]["yaw"].n;
    opts.observationYawWeight = d["observation"]["weight"].n;
    const J &s = d["seam"];
    opts.seamAnchor.enabled = s["enabled"].n != 0.0;
    opts.seamAnchor.splitPolyIndex = static_cast<int>(s["split_poly_index"].n);
    opts.seamAnchor.position = Eigen::Vector3d(s["position"][0].n, s["position"][1].n, s["position"][2].n);
    opts.seamAnchor.yaw = s["yaw"].n;
    opts.seamAnchor.positionWeight = s["position_weight"].n;
    opts.seamAnchor.yawWeight = s["yaw_weight"].n;
    Result res;
    if (d.has("initial_head") && !(ovr.count("head") && ovr.at("head") == 0.0))
    {
        const J &h = d["initial_head"];
        opts.initialHead.pieces = vec(h["pieces"]).cast<int>();
        opts.initialHead.points = pts3(h["points"]);
        opts.initialHead.times = vec(h["times"]);
        res.head_given = opts.initialHead.pieces.size() > 0;
        const int m = static_cast<int>(opts.initialHead.pieces.size());
        if (res.head_given && m < static_cast<int>(corridor.size()) && opts.initialHead.points.cols() > 0)
        {
            const Eigen::Vector3d x = opts.initialHead.points.rightCols<1>();
            double e = 0.0;
            for (const Eigen::MatrixX4d *h : {&corridor[m - 1], &corridor[m]})
                for (int r = 0; r < h->rows(); ++r)
                    e = std::max(e, (h->row(r).head<3>().dot(x) + (*h)(r, 3)) / h->row(r).head<3>().norm());
            res.head_join_excess = e;
        }
    }

    // Penalty margin: override, else the dumped value, else 0.
    opts.positionMargin = ovr.count("position_margin") ? ovr.at("position_margin")
                          : (P.has("position_margin") ? P["position_margin"].n : 0.0);
    // Thinnest adjacent overlap (Chebyshev radius of corridor[i] ∩ corridor[i+1]).
    for (size_t i = 0; i + 1 < corridor.size(); ++i)
    {
        Eigen::MatrixX4d h(corridor[i].rows() + corridor[i + 1].rows(), 4);
        h << corridor[i], corridor[i + 1];
        const Eigen::ArrayXd nrm = h.leftCols<3>().rowwise().norm();
        Eigen::MatrixX4d A(h.rows(), 4);
        A.leftCols<3>() = h.leftCols<3>().array().colwise() / nrm;
        A.rightCols<1>().setConstant(1.0);
        const Eigen::VectorXd b = -h.rightCols<1>().array() / nrm;
        Eigen::Vector4d c = Eigen::Vector4d::Zero(), x;
        c(3) = -1.0;
        const double v = sdlp::linprog<4>(c, A, b, x);
        const double r = std::isfinite(v) ? x(3) : -1.0;
        res.min_overlap_r = std::min(res.min_overlap_r, r);
    }

    gcopter::GCOPTER_PolytopeSFC opt;
    if (!opt.setup(par("time_weight"), par("jerk_weight"), mat3(d["initial_pva"]), mat3(d["terminal_pva"]), corridor,
                   par("length_per_piece"), par("smoothing_eps"), static_cast<int>(par("integral_resolution")), mag,
                   pen, phy, par("init_alloc_speed_ratio"), par("init_max_acc"), par("init_time_margin"),
                   d["start_yaw"].n, d["goal_yaw"].n, par("yaw_smooth_weight"), par("max_yaw_rate"),
                   par("penalty_yaw_rate"), opts))
    {
        return res;
    }
    Trajectory<5> traj;
    Eigen::VectorXd yaw;
    const auto t0 = std::chrono::steady_clock::now();
    res.cost = opt.optimize(traj, yaw, par("rel_cost_tol"));
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
        const gcopter::DebugSnapshot snap = opt.getDebugSnapshot();
        res.head_used = snap.hasInitialHead;
        if (d.has("initial_guess"))
        {
            const Eigen::Matrix3Xd p0 = pts3(d["initial_guess"]["points"]);
            const Eigen::VectorXd t0v = vec(d["initial_guess"]["times"]);
            if (p0.cols() == snap.initialPoints.cols() && t0v.size() == snap.initialTimes.size())
            {
                res.init_diff = 0.0;
                if (p0.cols() > 0) res.init_diff = (p0 - snap.initialPoints).cwiseAbs().maxCoeff();
                if (t0v.size() > 0)
                    res.init_diff = std::max(res.init_diff, (t0v - snap.initialTimes).cwiseAbs().maxCoeff());
            }
            else
            {
                res.init_diff = 1e9;  // different piece layout
            }
        }
        if (ovr.count("verbose") && ovr.at("verbose") != 0.0)
        {
            std::printf("    pieces/poly:");
            for (int k = 0; k < snap.pieceIdx.size(); ++k) std::printf(" %d", snap.pieceIdx(k));
            std::printf("\n    init  T:");
            for (int k = 0; k < snap.initialTimes.size(); ++k) std::printf(" %.3f", snap.initialTimes(k));
            std::printf("\n    final T:");
            for (int k = 0; k < snap.finalTimes.size(); ++k) std::printf(" %.3f", snap.finalTimes(k));
            std::printf("\n");
        }
    }
    if (!std::isfinite(res.cost) || traj.getPieceNum() <= 0) return res;
    res.ok = true;
    res.pieces = traj.getPieceNum();
    const Eigen::VectorXi hidx = opt.getDebugSnapshot().hPolyIdx;
    double t_base = 0.0;
    for (int p = 0; p < traj.getPieceNum(); ++p)
    {
        const double T = traj[p].getDuration();
        const Eigen::MatrixX4d &h = corridor[hidx.size() == traj.getPieceNum() ? hidx(p) : 0];
        const int ns = 1024;  // dense: the optimizer samples only integral_resolution points per piece
        for (int k = 0; k <= ns; ++k)
        {
            const double t = t_base + T * k / static_cast<double>(ns);
            res.vmax = std::max(res.vmax, traj.getVel(t).norm());
            res.amax = std::max(res.amax, traj.getAcc(t).norm());
            const Eigen::Vector3d x = traj.getPos(t);
            double worst = -1e9;
            for (int r = 0; r < h.rows(); ++r)
                worst = std::max(worst, (h.row(r).head<3>().dot(x) + h(r, 3)) / h.row(r).head<3>().norm());
            if (worst > res.corr)
            {
                res.corr = worst;
                res.corr_piece = p;
                res.corr_frac = k / static_cast<double>(ns);
                res.corr_t = t;
                res.corr_poly = hidx.size() == traj.getPieceNum() ? hidx(p) : 0;
            }
        }
        t_base += T;
    }
    res.total_t = t_base;
    res.polys = static_cast<int>(corridor.size());
    if (res.corr_poly >= 0 && res.corr_poly < static_cast<int>(opts.cellMeta.size()))
    {
        res.corr_poly_type = static_cast<int>(opts.cellMeta[res.corr_poly].type);
    }
    return res;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::printf("usage: %s <file.json|dir> [key=value ...]\n", argv[0]);
        return 2;
    }
    std::map<std::string, double> ovr;
    for (int k = 2; k < argc; ++k)
    {
        const std::string a = argv[k];
        const size_t e = a.find('=');
        if (e != std::string::npos) ovr[a.substr(0, e)] = std::stod(a.substr(e + 1));
    }
    std::vector<std::string> files;
    if (std::filesystem::is_directory(argv[1]))
    {
        for (const auto &f : std::filesystem::directory_iterator(argv[1]))
            if (f.path().extension() == ".json") files.push_back(f.path().string());
        std::sort(files.begin(), files.end());
    }
    else
    {
        files.push_back(argv[1]);
    }
    int bad = 0, fail = 0, thin = 0;
    double total_ms = 0.0;
    std::vector<double> corrs;
    const double margin = ovr.count("position_margin") ? ovr.at("position_margin") : 0.0;
    const bool quiet = ovr.count("quiet") && ovr.at("quiet") != 0.0;
    std::printf("%-28s %10s %8s %6s %7s %8s  %-26s %s\n", "problem", "cost", "ms", "vmax", "amax", "corr", "init",
                "dumped");
    for (const std::string &f : files)
    {
        std::ifstream in(f);
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();
        Parser p{text};
        const J d = p.value();
        const Result r = replay(d, ovr);
        total_ms += r.ms;
        const double vbound = ovr.count("max_vel") ? ovr.at("max_vel") : d["params"]["magnitude_bounds"][0].n;
        const bool is_bad = !r.ok || r.corr > 0.01 || r.vmax > 1.1 * vbound;
        bad += is_bad;
        fail += !r.ok;
        if (r.ok) corrs.push_back(r.corr);
        thin += r.min_overlap_r < margin;
        // Machine-readable: file ok cost ms total_t corr vmax min_overlap_r
        std::printf("ROW %s %d %.9g %.3f %.6f %.6f %.4f %.6f\n", std::filesystem::path(f).filename().string().c_str(),
                    r.ok ? 1 : 0, r.cost, r.ms, r.total_t, r.corr, r.vmax, r.min_overlap_r);
        if (quiet) continue;
        char init[48];
        const char *start = r.head_used ? "head" : (r.head_given ? "head-REJECTED" : "shortest");
        if (r.init_diff < 0.0)
            std::snprintf(init, sizeof(init), "%s", start);
        else if (r.init_diff >= 1e9)
            std::snprintf(init, sizeof(init), "%s/layout!", start);
        else
            std::snprintf(init, sizeof(init), "%s/%.0e", start, r.init_diff);
        if (r.head_join_excess > 1e-3)
        {
            const size_t n = std::strlen(init);
            std::snprintf(init + n, sizeof(init) - n, " knot+%.2fm", r.head_join_excess);
        }
        std::string dumped = d["reasons"].s;
        if (d.has("result"))
        {
            char b[96];
            std::snprintf(b, sizeof(b), " (cost %.3g, %.1f ms, v %.2f, corr %.4f)", d["result"]["cost"].n,
                          d["result"]["optimize_ms"].n, d["result"]["max_vel"].n, d["result"]["corridor_violation"].n);
            dumped += b;
        }
        std::printf("%-28s %10.3g %8.1f %6.2f %7.2f %8.4f  %-26s %s%s\n",
                    std::filesystem::path(f).filename().string().c_str(), r.cost, r.ms, r.vmax, r.amax, r.corr, init,
                    dumped.c_str(), r.ok ? (is_bad ? "  <- BAD" : "") : "  <- FAILED");
        if (r.ok && r.corr > 0.01)
        {
            std::printf("    max violation: piece %d/%d at %.0f%% (t=%.2f/%.2fs), polytope %d/%d type %d\n",
                        r.corr_piece, r.pieces, 100.0 * r.corr_frac, r.corr_t, r.total_t, r.corr_poly, r.polys,
                        r.corr_poly_type);
        }
    }
    std::sort(corrs.begin(), corrs.end());
    auto pct = [&](double q) { return corrs.empty() ? 0.0 : corrs[std::min(corrs.size() - 1, static_cast<size_t>(q * corrs.size()))]; };
    auto above = [&](double x) { return static_cast<int>(std::count_if(corrs.begin(), corrs.end(), [&](double c) { return c > x; })); };
    std::printf("violation vs original polytopes (dense): p50 %.4f p90 %.4f p99 %.4f max %.4f m | >1mm %d >5mm %d >1cm %d of %zu\n",
                pct(0.5), pct(0.9), pct(0.99), corrs.empty() ? 0.0 : corrs.back(), above(1e-3), above(5e-3), above(1e-2),
                corrs.size());
    std::printf("overlaps thinner than the margin %.3f m: %d problems\n", margin, thin);
    std::printf("summary: %zu problems, %d still bad (%d failed), mean optimize %.1f ms\n", files.size(), bad, fail,
                files.empty() ? 0.0 : total_ms / files.size());
    return 0;
}

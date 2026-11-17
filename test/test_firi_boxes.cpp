// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

// Unit tests for firi::sdmn and firi::firiBoxes.
//  1. sdmn matches a brute-force active-set enumeration on random problems.
//  2. firiBoxes polytopes contain the seed and no box interior: dense
//     samples inside each box are never strictly inside the polytope.
//  3. Contrast: point-sampled firi::firi with the 26 cube surface samples
//     the planner used lets polytopes cut into boxes.
#include "traj_optimizer/firi_boxes.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace
{

int failures = 0;
#define CHECK(cond, ...)                      \
    do                                        \
    {                                         \
        if (!(cond))                          \
        {                                     \
            ++failures;                       \
            std::printf("FAIL: " __VA_ARGS__); \
            std::printf("\n");                \
        }                                     \
    } while (0)

// Brute force: the optimum is the min-norm point of the affine set of some
// active subset of at most 3 constraints that is feasible.
bool bruteMinNorm(const Eigen::MatrixXd &E, const Eigen::VectorXd &f, Eigen::Vector3d &best)
{
    const int m = static_cast<int>(E.rows());
    double best_n = std::numeric_limits<double>::infinity();
    auto feasible = [&](const Eigen::Vector3d &y) { return ((E * y - f).array() <= 1e-9).all(); };
    auto consider = [&](const Eigen::Vector3d &y) {
        if (feasible(y) && y.squaredNorm() < best_n)
        {
            best_n = y.squaredNorm();
            best = y;
        }
    };
    consider(Eigen::Vector3d::Zero());
    std::vector<int> idx;
    for (int s = 1; s <= 3; ++s)
    {
        std::vector<bool> mask(m, false);
        std::fill(mask.begin(), mask.begin() + s, true);
        do
        {
            idx.clear();
            for (int i = 0; i < m; ++i)
                if (mask[i]) idx.push_back(i);
            Eigen::MatrixXd A(s, 3);
            Eigen::VectorXd c(s);
            for (int k = 0; k < s; ++k)
            {
                A.row(k) = E.row(idx[k]);
                c(k) = f(idx[k]);
            }
            const Eigen::MatrixXd G = A * A.transpose();
            if (std::abs(G.determinant()) < 1e-12) continue;
            const Eigen::Vector3d y = A.transpose() * G.ldlt().solve(c);
            consider(y);
        } while (std::prev_permutation(mask.begin(), mask.end()));
    }
    return std::isfinite(best_n);
}

// Largest depth (m) a box is penetrated: max over dense samples of the
// distance inside the polytope.
double penetration(const Eigen::MatrixX4d &h, const Eigen::Vector3d &c, double half)
{
    double worst = 0.0;
    const int K = 10;
    for (int i = 0; i <= K; ++i)
        for (int j = 0; j <= K; ++j)
            for (int k = 0; k <= K; ++k)
            {
                const Eigen::Vector3d x = c + half * Eigen::Vector3d(-1 + 2.0 * i / K, -1 + 2.0 * j / K, -1 + 2.0 * k / K);
                double inner = std::numeric_limits<double>::infinity();
                for (int r = 0; r < h.rows(); ++r)
                {
                    const double n = h.row(r).head<3>().norm();
                    inner = std::min(inner, -(h.row(r).head<3>().dot(x) + h(r, 3)) / n);
                }
                worst = std::max(worst, inner);
            }
    return worst;
}

}  // namespace

int main()
{
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> U(-1.0, 1.0);

    // 1. sdmn vs brute force.
    int solved = 0;
    for (int t = 0; t < 2000; ++t)
    {
        Eigen::MatrixXd E(10, 3);
        Eigen::VectorXd f(10);
        for (int i = 0; i < 10; ++i)
        {
            E.row(i) = Eigen::Vector3d(U(rng), U(rng), U(rng)).transpose();
            f(i) = U(rng) + 0.3;
        }
        Eigen::VectorXd y;
        Eigen::Vector3d yb;
        const bool ok = firi::sdmn(E, f, y);
        const bool okb = bruteMinNorm(E, f, yb);
        CHECK(ok == okb, "sdmn feasibility mismatch at trial %d (sdmn %d brute %d)", t, ok, okb);
        if (ok && okb)
        {
            ++solved;
            CHECK(std::abs(y.norm() - yb.norm()) < 1e-6, "sdmn norm %.9f vs brute %.9f (trial %d)", y.norm(), yb.norm(), t);
            CHECK(((E * y - f).array() <= 1e-7).all(), "sdmn infeasible result (trial %d)", t);
        }
    }
    std::printf("sdmn: %d feasible random problems checked against brute force\n", solved);

    // 2./3. Random voxel worlds around a seed segment.
    const double vox = 0.1, half = 0.5 * vox;
    std::uniform_int_distribution<int> UI(-12, 12);
    double worst_box = 0.0, worst_pts = 0.0;
    int box_fail = 0, pts_pen = 0, cases = 0;
    for (int t = 0; t < 300; ++t)
    {
        const Eigen::Vector3d a(0, 0, 0);
        const Eigen::Vector3d b(vox * UI(rng) / 3, vox * UI(rng) / 3, vox * UI(rng) / 3);
        std::vector<Eigen::Vector3d> boxes;
        while (boxes.size() < 120)
        {
            const Eigen::Vector3d c(vox * UI(rng), vox * UI(rng), vox * UI(rng));
            // Keep boxes clear of the seed segment by at least half a voxel.
            const Eigen::Vector3d d = b - a;
            const double s = d.squaredNorm() > 0 ? std::clamp((c - a).dot(d) / d.squaredNorm(), 0.0, 1.0) : 0.0;
            if (((a + s * d) - c).cwiseAbs().maxCoeff() < 2.0 * half) continue;
            boxes.push_back(c);
        }
        Eigen::Matrix<double, 6, 4> bd = Eigen::Matrix<double, 6, 4>::Zero();
        for (int k = 0; k < 3; ++k)
        {
            bd(2 * k, k) = 1.0;
            bd(2 * k + 1, k) = -1.0;
            bd(2 * k, 3) = -1.5;
            bd(2 * k + 1, 3) = -1.5;
        }
        Eigen::Matrix3Xd C(3, boxes.size());
        Eigen::Matrix3Xd P(3, boxes.size() * 26);
        int np = 0;
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            C.col(i) = boxes[i];
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz)
                        if (dx || dy || dz) P.col(np++) = boxes[i] + half * Eigen::Vector3d(dx, dy, dz);
        }
        Eigen::MatrixX4d hb, hp;
        if (!firi::firiBoxes(bd, C, half, a, b, hb, 4, 1e-6))
        {
            ++box_fail;
            continue;
        }
        ++cases;
        for (const Eigen::Vector3d &s : {a, b})
        {
            for (int r = 0; r < hb.rows(); ++r)
            {
                const double n = hb.row(r).head<3>().norm();
                CHECK((hb.row(r).head<3>().dot(s) + hb(r, 3)) / n <= 1e-6, "seed outside box polytope (case %d)", t);
            }
        }
        for (const auto &c : boxes)
        {
            const double pen = penetration(hb, c, half);
            worst_box = std::max(worst_box, pen);
            CHECK(pen <= 1e-6, "box polytope penetrates a box by %.4f m (case %d)", pen, t);
        }
        if (firi::firi(bd, P.leftCols(np), a, b, hp, 4, 1e-6))
        {
            for (const auto &c : boxes)
            {
                const double pen = penetration(hp, c, half);
                worst_pts = std::max(worst_pts, pen);
                if (pen > 1e-6) ++pts_pen;
            }
        }
    }
    std::printf("firiBoxes: %d cases, %d seed-separation failures, worst box penetration %.2e m\n", cases, box_fail,
                worst_box);
    std::printf("point firi (26 samples/box): %d penetrated boxes, worst penetration %.4f m\n", pts_pen, worst_pts);
    std::printf(failures ? "FAILED: %d check(s)\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}

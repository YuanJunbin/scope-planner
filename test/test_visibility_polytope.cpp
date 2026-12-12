// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

// Properties of visibility_polytope::build on random visible sets:
//  1. It succeeds whenever the witness voxel is visible.
//  2. Every face is at least the seed half-width from the witness centre.
//  3. It has no interior point in the grown cube of any voxel outside the
//     visible component (checked for every voxel of the padded box, by LP).
//     The padding is the untested layer around the box.
//  4. Hinge: a cone with its apex at the witness centre, however narrow,
//     overlaps it in a set with interior.
//  5. With only the witness visible it stays inside the witness cube.
#include "traj_optimizer/geo_utils.hpp"
#include "traj_optimizer/visibility_polytope.hpp"

#include <algorithm>
#include <chrono>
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

using visibility_polytope::VoxelBox;

// Chebyshev radius of {x : rows [n, d], n.x + d <= 0}, -1 if empty.
double chebRadius(const Eigen::MatrixX4d &h)
{
    const int m = static_cast<int>(h.rows());
    Eigen::MatrixX4d A(m, 4);
    Eigen::VectorXd b(m);
    Eigen::Vector4d c, x;
    const Eigen::ArrayXd norms = h.leftCols<3>().rowwise().norm();
    A.leftCols<3>() = h.leftCols<3>().array().colwise() / norms;
    A.rightCols<1>().setConstant(1.0);
    b = -h.rightCols<1>().array() / norms;
    c.setZero();
    c(3) = -1.0;
    const double v = sdlp::linprog<4>(c, A, b, x);
    if (std::isinf(v))
    {
        return -1.0;
    }
    return x(3);
}

Eigen::MatrixX4d stack(const Eigen::MatrixX4d &a, const Eigen::MatrixX4d &b)
{
    Eigen::MatrixX4d h(a.rows() + b.rows(), 4);
    h.topRows(a.rows()) = a;
    h.bottomRows(b.rows()) = b;
    return h;
}

Eigen::MatrixX4d cubeRows(const Eigen::Vector3d &centre, double half)
{
    Eigen::MatrixX4d h = Eigen::MatrixX4d::Zero(6, 4);
    for (int a = 0; a < 3; ++a)
    {
        h(2 * a, a) = 1.0;
        h(2 * a, 3) = -(centre(a) + half);
        h(2 * a + 1, a) = -1.0;
        h(2 * a + 1, 3) = centre(a) - half;
    }
    return h;
}

// Cone with apex `apex`: {apex + R y : y1, y2 >= 0, y1, y2 <= alpha * y3},
// cut to a cube of half-width 4 around the apex.
Eigen::MatrixX4d coneRows(const Eigen::Vector3d &apex, const Eigen::Matrix3d &R, double alpha)
{
    Eigen::Matrix<double, 4, 3> Y;
    Y << -1, 0, 0,
        0, -1, 0,
        1, 0, -alpha,
        0, 1, -alpha;
    Eigen::MatrixX4d h(4, 4);
    h.leftCols<3>() = Y * R.transpose();
    h.rightCols<1>() = -h.leftCols<3>() * apex;
    return stack(h, cubeRows(apex, 4.0));
}

VoxelBox makeWorld(std::mt19937 &rng, int kind)
{
    VoxelBox w;
    w.lo = Eigen::Vector3i(-10, -10, -6);
    w.hi = Eigen::Vector3i(10, 10, 6);
    w.flag.assign(static_cast<size_t>(w.dims().prod()), 0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    auto ri = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
    Eigen::Vector3i c;
    if (kind == 1)
    {
        // Union of random boxes, some one voxel thick.
        const int nb = ri(1, 5);
        for (int k = 0; k < nb; ++k)
        {
            const Eigen::Vector3i a(ri(-9, 9), ri(-9, 9), ri(-5, 5));
            const Eigen::Vector3i s(ri(0, 7), ri(0, 7), ri(0, 4));
            for (c.z() = a.z(); c.z() <= a.z() + s.z(); ++c.z())
                for (c.y() = a.y(); c.y() <= a.y() + s.y(); ++c.y())
                    for (c.x() = a.x(); c.x() <= a.x() + s.x(); ++c.x())
                        if (w.inside(c)) w.flag[w.index(c)] = 1;
        }
    }
    else if (kind == 2)
    {
        // What an observation predicate yields: a range annulus around a
        // target, a pitch window, and a half-space of occlusion.
        const Eigen::Vector3d t(uni(rng) * 30 - 15, uni(rng) * 30 - 15, uni(rng) * 16 - 8);
        const double r0 = 4.0 + 10.0 * uni(rng), r1 = r0 + 2.0 + 14.0 * uni(rng);
        const double pitch = 0.2 + 0.6 * uni(rng);
        const Eigen::Vector3d on = Eigen::Vector3d::Random().normalized();
        const double od = uni(rng) * 8.0 - 4.0;
        for (c.z() = w.lo.z(); c.z() <= w.hi.z(); ++c.z())
            for (c.y() = w.lo.y(); c.y() <= w.hi.y(); ++c.y())
                for (c.x() = w.lo.x(); c.x() <= w.hi.x(); ++c.x())
                {
                    const Eigen::Vector3d d = t - c.cast<double>();
                    const double dn = d.norm();
                    const double el = std::atan2(d.z(), d.head<2>().norm());
                    if (dn > r0 && dn < r1 && std::abs(el) < pitch && on.dot(c.cast<double>()) < od)
                        w.flag[w.index(c)] = 1;
                }
    }
    if (kind != 0)
    {
        // Salt: knock out random voxels so the sets are not locally convex.
        const double p = 0.25 * uni(rng);
        for (auto &f : w.flag)
            if (f && uni(rng) < p) f = 0;
    }
    return w;
}

} // namespace

int main()
{
    std::mt19937 rng(20261210);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double growth = 0.01;   // 1 mm at a 0.1 m voxel
    const double seed_gap = 0.01;
    const double seed_half = 0.5 - growth - seed_gap;

    int worlds = 0, built = 0, seed_sized = 0;
    long long cubes_checked = 0, cones_checked = 0;
    double min_face_dist = 1e9, max_leak = -1.0, sum_radius = 0.0, max_ms = 0.0, sum_ms = 0.0;
    const double kAlpha[3] = {1.0, 0.2, 0.05}; // cone half-widths: aspect 1, 5, 20
    double min_hinge[3] = {1e9, 1e9, 1e9};
    std::vector<double> radii;

    for (int iter = 0; iter < 600; ++iter)
    {
        const int kind = iter < 20 ? 0 : (iter % 2 ? 1 : 2);
        VoxelBox w = makeWorld(rng, kind);

        // Witness: a visible voxel, preferring one on the boundary of the set.
        std::vector<Eigen::Vector3i> vis, edge;
        Eigen::Vector3i c;
        for (c.z() = w.lo.z(); c.z() <= w.hi.z(); ++c.z())
            for (c.y() = w.lo.y(); c.y() <= w.hi.y(); ++c.y())
                for (c.x() = w.lo.x(); c.x() <= w.hi.x(); ++c.x())
                    if (w.at(c))
                    {
                        vis.push_back(c);
                        bool e = false;
                        for (int a = 0; a < 3 && !e; ++a)
                            for (int s = -1; s <= 1 && !e; s += 2)
                            {
                                Eigen::Vector3i n = c;
                                n(a) += s;
                                e = !w.at(n);
                            }
                        if (e) edge.push_back(c);
                    }
        Eigen::Vector3i witness(0, 0, 0);
        if (kind == 0 || vis.empty())
        {
            w.flag.assign(w.flag.size(), 0);
            witness = Eigen::Vector3i(std::uniform_int_distribution<int>(-10, 10)(rng),
                                      std::uniform_int_distribution<int>(-10, 10)(rng),
                                      std::uniform_int_distribution<int>(-6, 6)(rng));
            w.flag[w.index(witness)] = 1;
        }
        else
        {
            const auto &pool = (!edge.empty() && uni(rng) < 0.7) ? edge : vis;
            witness = pool[std::uniform_int_distribution<size_t>(0, pool.size() - 1)(rng)];
        }
        ++worlds;

        Eigen::MatrixX4d P;
        VoxelBox comp;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = visibility_polytope::build(w, witness, growth, seed_gap, P, &comp);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ok, "iter %d: build failed with a visible witness", iter);
        if (!ok)
        {
            continue;
        }
        ++built;
        sum_ms += ms;
        max_ms = std::max(max_ms, ms);

        // 2. Faces keep their distance from the witness centre.
        const Eigen::Vector3d wc = witness.cast<double>();
        const double face_dist = -(P.leftCols<3>() * wc + P.rightCols<1>()).maxCoeff();
        min_face_dist = std::min(min_face_dist, face_dist);
        CHECK(face_dist >= seed_half - 1e-9, "iter %d: a face is %.6f from the witness centre", iter, face_dist);

        const double radius = chebRadius(P);
        CHECK(radius >= seed_half - 1e-9, "iter %d: polytope radius %.6f", iter, radius);
        radii.push_back(radius);
        sum_radius += radius;
        if (radius < 0.5)
        {
            ++seed_sized;
        }

        // 3. No interior point in the grown cube of any voxel outside the
        //    component, including the untested layer around the box.
        for (c.z() = w.lo.z() - 1; c.z() <= w.hi.z() + 1; ++c.z())
            for (c.y() = w.lo.y() - 1; c.y() <= w.hi.y() + 1; ++c.y())
                for (c.x() = w.lo.x() - 1; c.x() <= w.hi.x() + 1; ++c.x())
                {
                    if (comp.at(c))
                    {
                        continue;
                    }
                    ++cubes_checked;
                    const double r = chebRadius(stack(P, cubeRows(c.cast<double>(), 0.5 + growth)));
                    max_leak = std::max(max_leak, r);
                    CHECK(r <= 1e-9, "iter %d: reaches %.2e into voxel (%d,%d,%d) outside the component",
                          iter, r, c.x(), c.y(), c.z());
                }

        // 4. Hinge: cones with their apex at the witness centre.
        for (int k = 0; k < 12; ++k)
        {
            const Eigen::Matrix3d R = Eigen::Quaterniond::UnitRandom().toRotationMatrix();
            const double alpha = kAlpha[k % 3];
            const double r = chebRadius(stack(P, coneRows(wc, R, alpha)));
            ++cones_checked;
            min_hinge[k % 3] = std::min(min_hinge[k % 3], r);
            CHECK(r > 1e-4, "iter %d: cone alpha %.2f overlaps with radius %.2e", iter, alpha, r);
        }

        // 5. Alone, the witness yields a polytope inside its own cube.
        if (kind == 0)
        {
            const double out = chebRadius(P) - (0.5 - growth);
            Eigen::Matrix3Xd V;
            CHECK(geo_utils::enumerateVs(P, V), "iter %d: no vertices", iter);
            const double reach = (V.colwise() - wc).cwiseAbs().maxCoeff();
            CHECK(reach <= 0.5 - growth + 1e-9 && out <= 1e-9, "iter %d: lone witness polytope reaches %.6f", iter,
                  reach);
        }
    }

    std::sort(radii.begin(), radii.end());
    auto pct = [&](double q) { return radii.empty() ? 0.0 : radii[static_cast<size_t>(q * (radii.size() - 1))]; };
    std::printf("worlds %d, built %d\n", worlds, built);
    std::printf("witness centre to nearest face: min %.4f voxels (seed half-width %.2f)\n", min_face_dist, seed_half);
    std::printf("cubes outside the component checked: %lld, deepest reach %.2e\n", cubes_checked, max_leak);
    std::printf("hinge cones checked: %lld, thinnest overlap radius (voxels) by cone aspect: "
                "1:1 %.4f  5:1 %.4f  20:1 %.4f\n",
                cones_checked, min_hinge[0], min_hinge[1], min_hinge[2]);
    std::printf("polytope radius (voxels): p10 %.2f  p50 %.2f  p90 %.2f  max %.2f  | no larger than the witness cube: %d\n",
                pct(0.1), pct(0.5), pct(0.9), radii.empty() ? 0.0 : radii.back(), seed_sized);
    std::printf("build time: mean %.2f ms, max %.2f ms\n", built ? sum_ms / built : 0.0, max_ms);
    std::printf(failures == 0 ? "PASS\n" : "FAILED (%d)\n", failures);
    return failures == 0 ? 0 : 1;
}

// SPDX-License-Identifier: BSD-3-Clause AND MIT
// Copyright (c) 2026 Carnegie Mellon University
// The iteration skeleton (ellipsoid transforms, greedy halfspace selection)
// is adapted from firi.hpp, Copyright (c) 2021 Zhepei Wang, MIT License;
// see the permission notice at the top of firi.hpp.

#pragma once

// FIRI with solid axis-aligned box obstacles.
//
// firi::firi() takes point obstacles: every point ends up outside the
// polytope, but a polytope face can still pass between the sample points of
// a voxel cube and cut into it. The FIRI paper (Wang et al., Sec. III-IV)
// handles polytope obstacles directly. For each obstacle O_i, the restrictive
// halfspace comes from the minimum-norm problem (15):
//
//     min |b|^2   s.t.  v^T b <= 1 for every seed vertex v,
//                       u^T b >= 1 for every obstacle vertex u,
//
// in the space where the current ellipsoid is the unit ball. Then
// a_i = b / |b|^2 and H(a_i) = {x : a_i^T x <= a_i^T a_i}. Every halfspace
// therefore excludes a whole cube, and the result satisfies
// O ∩ int(P) = ∅ for the cubes themselves, not for samples on them.
//
// The minimum-norm problem is 3-D with (seed vertices) + 8 constraints per
// cube. It is solved by SDMN, the Seidel-style recursion of the paper's
// Algorithm 2.
// The rest of the iteration (greedy halfspace selection, MVIE) follows
// firi::firi(), and MVIE is shared with it.

#include "firi.hpp"

#include <Eigen/Eigen>

#include <array>
#include <cmath>
#include <limits>

namespace firi
{

// min |y|^2 s.t. E y <= f, by randomized-incremental recursion. Constraints
// are taken in the given order, which only affects the running time. Returns
// false if the constraints are infeasible.
inline bool sdmn(const Eigen::MatrixXd &E, const Eigen::VectorXd &f, Eigen::VectorXd &y,
                 const double eps = 1.0e-12)
{
    const int d = static_cast<int>(E.cols());
    const int m = static_cast<int>(E.rows());
    y = Eigen::VectorXd::Zero(d);
    if (d == 1)
    {
        double lo = -std::numeric_limits<double>::infinity();
        double hi = std::numeric_limits<double>::infinity();
        for (int i = 0; i < m; ++i)
        {
            const double e = E(i, 0);
            if (std::abs(e) <= eps)
            {
                if (f(i) < -eps)
                {
                    return false;
                }
                continue;
            }
            if (e > 0.0)
            {
                hi = std::min(hi, f(i) / e);
            }
            else
            {
                lo = std::max(lo, f(i) / e);
            }
        }
        if (lo > hi + eps)
        {
            return false;
        }
        y(0) = std::min(std::max(0.0, lo), hi);
        return true;
    }
    for (int i = 0; i < m; ++i)
    {
        const Eigen::VectorXd e = E.row(i).transpose();
        if (e.dot(y) <= f(i) + eps)
        {
            continue;
        }
        // Violated, so constraint i is active at the optimum over rows 0..i.
        const double en2 = e.squaredNorm();
        if (en2 <= eps)
        {
            return false;  // 0 > f(i)
        }
        const Eigen::VectorXd v = e * (f(i) / en2);  // closest point of the hyperplane to 0
        // Orthonormal basis of the hyperplane directions: a Householder
        // reflection mapping axis k onto the normal, minus column k.
        const Eigen::VectorXd u = e / std::sqrt(en2);
        int k = 0;
        u.cwiseAbs().maxCoeff(&k);
        Eigen::VectorXd w = u;
        w(k) += (u(k) >= 0.0 ? 1.0 : -1.0);
        const Eigen::MatrixXd H =
            Eigen::MatrixXd::Identity(d, d) - 2.0 * (w * w.transpose()) / w.squaredNorm();
        Eigen::MatrixXd M(d, d - 1);
        for (int c = 0, j = 0; c < d; ++c)
        {
            if (c != k)
            {
                M.col(j++) = H.col(c);
            }
        }
        if (i == 0)
        {
            y = v;
            continue;
        }
        // |v + M y'|^2 = |v|^2 + |y'|^2 since M is orthogonal to v.
        const Eigen::MatrixXd Ei = E.topRows(i) * M;
        const Eigen::VectorXd fi = f.head(i) - E.topRows(i) * v;
        Eigen::VectorXd yp;
        if (!sdmn(Ei, fi, yp, eps))
        {
            return false;
        }
        y = v + M * yp;
    }
    return true;
}

// FIRI around the convex hull of the seed vertices (columns of `seeds`) with
// obstacles = axis-aligned cubes of half-width `half` centred at the columns
// of `centers`, inside the region bd (rows [n, d], n.x + d <= 0 inside).
// Output hPoly uses the same H-form and contains every seed vertex. Returns
// false if a cube cannot be separated from the seed hull.
inline bool firiBoxes(const Eigen::MatrixX4d &bd,
                      const Eigen::Matrix3Xd &centers,
                      const double half,
                      const Eigen::Matrix3Xd &seeds,
                      Eigen::MatrixX4d &hPoly,
                      const int iterations = 4,
                      const double epsilon = 1.0e-6)
{
    const int S = static_cast<int>(seeds.cols());
    if (S == 0)
    {
        return false;
    }
    for (int s = 0; s < S; ++s)
    {
        if ((bd.leftCols<3>() * seeds.col(s) + bd.rightCols<1>()).maxCoeff() > 0.0)
        {
            return false;
        }
    }
    static const std::array<Eigen::Vector3d, 8> kCorner = {
        Eigen::Vector3d(-1, -1, -1), Eigen::Vector3d(-1, -1, 1), Eigen::Vector3d(-1, 1, -1),
        Eigen::Vector3d(-1, 1, 1),   Eigen::Vector3d(1, -1, -1), Eigen::Vector3d(1, -1, 1),
        Eigen::Vector3d(1, 1, -1),   Eigen::Vector3d(1, 1, 1)};
    const int M = static_cast<int>(bd.rows());
    const int N = static_cast<int>(centers.cols());
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p = seeds.rowwise().mean();
    Eigen::Vector3d r = Eigen::Vector3d::Ones();
    Eigen::MatrixX4d forwardH(M + N, 4);
    Eigen::Matrix3Xd fwdVerts(3, 8 * N);
    Eigen::MatrixXd E(S + 8, 3);
    Eigen::VectorXd f(S + 8);
    Eigen::VectorXd sol;
    int nH = 0;
    for (int loop = 0; loop < iterations; ++loop)
    {
        const Eigen::Matrix3d forward = r.cwiseInverse().asDiagonal() * R.transpose();
        const Eigen::Matrix3d backward = R * r.asDiagonal();
        const Eigen::MatrixX3d forwardB = bd.leftCols<3>() * backward;
        const Eigen::VectorXd forwardD = bd.rightCols<1>() + bd.leftCols<3>() * p;
        const Eigen::VectorXd distDs = forwardD.cwiseAbs().cwiseQuotient(forwardB.rowwise().norm());

        // Restrictive halfspace per cube: n.x + d <= 0 with |n| = 1 and
        // d = -|a_i| in the transformed space.
        Eigen::MatrixX4d tangents(N, 4);
        Eigen::VectorXd distRs(N);
        for (int s = 0; s < S; ++s)
        {
            E.row(s) = (forward * (seeds.col(s) - p)).transpose();
        }
        f.head(S).setConstant(1.0);
        f.tail<8>().setConstant(-1.0);
        for (int i = 0; i < N; ++i)
        {
            for (int j = 0; j < 8; ++j)
            {
                const Eigen::Vector3d u = forward * (centers.col(i) + half * kCorner[j] - p);
                fwdVerts.col(8 * i + j) = u;
                E.row(S + j) = -u.transpose();
            }
            if (!sdmn(E, f, sol) || sol.squaredNorm() <= 0.0)
            {
                return false;  // cube touches the seed hull
            }
            const Eigen::Vector3d bvec = sol;
            const double bn = bvec.norm();
            distRs(i) = 1.0 / bn;                          // |a_i|
            tangents.block<1, 3>(i, 0) = bvec.transpose() / bn;
            tangents(i, 3) = -distRs(i);
        }

        // Greedy: add the nearest halfspace, drop every cube it excludes.
        Eigen::Matrix<uint8_t, -1, 1> bdFlags = Eigen::Matrix<uint8_t, -1, 1>::Constant(M, 1);
        Eigen::Matrix<uint8_t, -1, 1> pcFlags = Eigen::Matrix<uint8_t, -1, 1>::Constant(N, 1);
        nH = 0;
        bool completed = false;
        int bdMinId = 0, pcMinId = 0;
        double minSqrD = distDs.minCoeff(&bdMinId);
        double minSqrR = INFINITY;
        if (distRs.size() != 0)
        {
            minSqrR = distRs.minCoeff(&pcMinId);
        }
        for (int i = 0; !completed && i < (M + N); ++i)
        {
            if (minSqrD < minSqrR)
            {
                forwardH.block<1, 3>(nH, 0) = forwardB.row(bdMinId);
                forwardH(nH, 3) = forwardD(bdMinId);
                bdFlags(bdMinId) = 0;
            }
            else
            {
                forwardH.row(nH) = tangents.row(pcMinId);
                pcFlags(pcMinId) = 0;
            }
            completed = true;
            minSqrD = INFINITY;
            for (int j = 0; j < M; ++j)
            {
                if (bdFlags(j))
                {
                    completed = false;
                    if (minSqrD > distDs(j))
                    {
                        bdMinId = j;
                        minSqrD = distDs(j);
                    }
                }
            }
            minSqrR = INFINITY;
            const Eigen::RowVector3d n = forwardH.block<1, 3>(nH, 0);
            const double dH = forwardH(nH, 3);
            for (int j = 0; j < N; ++j)
            {
                if (!pcFlags(j))
                {
                    continue;
                }
                // Excluded only if all eight corners are outside.
                const double inner = (n * fwdVerts.middleCols<8>(8 * j)).minCoeff() + dH;
                if (inner > -epsilon)
                {
                    pcFlags(j) = 0;
                }
                else
                {
                    completed = false;
                    if (minSqrR > distRs(j))
                    {
                        pcMinId = j;
                        minSqrR = distRs(j);
                    }
                }
            }
            ++nH;
        }
        hPoly.resize(nH, 4);
        for (int i = 0; i < nH; ++i)
        {
            hPoly.block<1, 3>(i, 0) = forwardH.block<1, 3>(i, 0) * forward;
            hPoly(i, 3) = forwardH(i, 3) - hPoly.block<1, 3>(i, 0).dot(p);
        }
        if (loop == iterations - 1)
        {
            break;
        }
        maxVolInsEllipsoid(hPoly, R, p, r);
    }
    return true;
}

// FIRI around segment [a, b].
inline bool firiBoxes(const Eigen::MatrixX4d &bd,
                      const Eigen::Matrix3Xd &centers,
                      const double half,
                      const Eigen::Vector3d &a,
                      const Eigen::Vector3d &b,
                      Eigen::MatrixX4d &hPoly,
                      const int iterations = 4,
                      const double epsilon = 1.0e-6)
{
    Eigen::Matrix3Xd seeds(3, 2);
    seeds.col(0) = a;
    seeds.col(1) = b;
    return firiBoxes(bd, centers, half, seeds, hPoly, iterations, epsilon);
}

}  // namespace firi

// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// The visibility polytope of an observation witness.
//
// A voxel is "visible" when its centre passes the observation predicate. The
// polytope is grown around the witness voxel inside the visible set, with
// every other voxel a solid cube obstacle, exactly as a motion corridor
// polytope is grown inside the certified set. By construction:
//
//   1. It exists whenever the witness voxel is visible.
//   2. It contains the witness cube shrunk by (growth + seed_gap), so the
//      witness centre is an interior point, at least that far from any face.
//   3. Every voxel it meets is visible: it is disjoint from the grown cube
//      of every voxel outside the visible component of the witness, tested
//      or not.
//
// From 2, any convex body with interior that contains the witness centre
// overlaps the polytope in a set with interior, so a corridor that ends at
// the witness and one that starts there both connect to it.
//
// Index space throughout: voxel centres at integer coordinates, cubes of
// half-width 0.5.

#include "firi_boxes.hpp"

#include <Eigen/Eigen>

#include <array>
#include <cstdint>
#include <queue>
#include <vector>

namespace visibility_polytope
{

// A box of voxels [lo, hi] (inclusive) with one flag per voxel, x fastest.
struct VoxelBox
{
    Eigen::Vector3i lo = Eigen::Vector3i::Zero();
    Eigen::Vector3i hi = Eigen::Vector3i::Zero();
    std::vector<uint8_t> flag;

    Eigen::Vector3i dims() const { return hi - lo + Eigen::Vector3i::Ones(); }
    bool inside(const Eigen::Vector3i &c) const
    {
        return (c.array() >= lo.array()).all() && (c.array() <= hi.array()).all();
    }
    size_t index(const Eigen::Vector3i &c) const
    {
        const Eigen::Vector3i n = dims();
        const Eigen::Vector3i r = c - lo;
        return (static_cast<size_t>(r.z()) * n.y() + r.y()) * n.x() + r.x();
    }
    bool at(const Eigen::Vector3i &c) const { return inside(c) && flag[index(c)] != 0; }
};

// The 6-connected component of flagged voxels that contains `seed`.
inline VoxelBox component6(const VoxelBox &visible, const Eigen::Vector3i &seed)
{
    static const std::array<Eigen::Vector3i, 6> kNbr = {
        Eigen::Vector3i(1, 0, 0), Eigen::Vector3i(-1, 0, 0), Eigen::Vector3i(0, 1, 0),
        Eigen::Vector3i(0, -1, 0), Eigen::Vector3i(0, 0, 1), Eigen::Vector3i(0, 0, -1)};
    VoxelBox comp;
    comp.lo = visible.lo;
    comp.hi = visible.hi;
    comp.flag.assign(visible.flag.size(), 0);
    if (!visible.at(seed))
    {
        return comp;
    }
    std::queue<Eigen::Vector3i> open;
    comp.flag[comp.index(seed)] = 1;
    open.push(seed);
    while (!open.empty())
    {
        const Eigen::Vector3i c = open.front();
        open.pop();
        for (const Eigen::Vector3i &d : kNbr)
        {
            const Eigen::Vector3i n = c + d;
            if (visible.at(n) && !comp.flag[comp.index(n)])
            {
                comp.flag[comp.index(n)] = 1;
                open.push(n);
            }
        }
    }
    return comp;
}

// Grows the polytope around `witness`. Voxels outside the visible component
// are cubes of half-width 0.5 + growth; the seed is the witness cube of
// half-width 0.5 - growth - seed_gap. hpoly rows are [n, d] with |n| = 1 and
// n.x + d <= 0 inside. Returns false when the witness is not visible.
inline bool build(const VoxelBox &visible,
                  const Eigen::Vector3i &witness,
                  const double growth,
                  const double seed_gap,
                  Eigen::MatrixX4d &hpoly,
                  VoxelBox *component_out = nullptr)
{
    const double seed_half = 0.5 - growth - seed_gap;
    if (!visible.at(witness) || !(growth >= 0.0) || !(seed_gap > 0.0) || !(seed_half > 0.0))
    {
        return false;
    }
    const VoxelBox comp = component6(visible, witness);

    // Obstacles: every voxel next to the component (26-neighbourhood) that
    // is not in it. A convex set that contains the witness reaches no voxel
    // beyond this shell without crossing it.
    Eigen::Vector3i cmin = witness, cmax = witness;
    std::vector<Eigen::Vector3i> shell;
    std::vector<uint8_t> marked(comp.flag.size(), 0);
    Eigen::Vector3i c;
    for (c.z() = comp.lo.z(); c.z() <= comp.hi.z(); ++c.z())
    {
        for (c.y() = comp.lo.y(); c.y() <= comp.hi.y(); ++c.y())
        {
            for (c.x() = comp.lo.x(); c.x() <= comp.hi.x(); ++c.x())
            {
                if (!comp.flag[comp.index(c)])
                {
                    continue;
                }
                cmin = cmin.cwiseMin(c);
                cmax = cmax.cwiseMax(c);
                for (int dz = -1; dz <= 1; ++dz)
                {
                    for (int dy = -1; dy <= 1; ++dy)
                    {
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            const Eigen::Vector3i nb = c + Eigen::Vector3i(dx, dy, dz);
                            if (!comp.inside(nb))
                            {
                                continue; // outside the tested box: cut off by bd below
                            }
                            const size_t k = comp.index(nb);
                            if (comp.flag[k] || marked[k])
                            {
                                continue;
                            }
                            marked[k] = 1;
                            shell.push_back(nb);
                        }
                    }
                }
            }
        }
    }

    // Bounded by the component's own bounding box, so the polytope cannot
    // leave the tested box either. The voxels beyond it are untested, hence
    // obstacles like the shell: the bound stops at their grown cubes.
    Eigen::Matrix<double, 6, 4> bd = Eigen::Matrix<double, 6, 4>::Zero();
    for (int a = 0; a < 3; ++a)
    {
        bd(2 * a, a) = 1.0;
        bd(2 * a, 3) = -(cmax(a) + 0.5 - growth);
        bd(2 * a + 1, a) = -1.0;
        bd(2 * a + 1, 3) = cmin(a) - 0.5 + growth;
    }

    Eigen::Matrix3Xd centers(3, static_cast<Eigen::Index>(shell.size()));
    for (size_t i = 0; i < shell.size(); ++i)
    {
        centers.col(static_cast<Eigen::Index>(i)) = shell[i].cast<double>();
    }

    Eigen::Matrix3Xd seeds(3, 8);
    for (int j = 0; j < 8; ++j)
    {
        seeds.col(j) = witness.cast<double>() +
                       seed_half * Eigen::Vector3d((j & 1) ? 1.0 : -1.0, (j & 2) ? 1.0 : -1.0,
                                                   (j & 4) ? 1.0 : -1.0);
    }

    if (!firi::firiBoxes(bd, centers, 0.5 + growth, seeds, hpoly))
    {
        return false;
    }
    const Eigen::ArrayXd norms = hpoly.leftCols<3>().rowwise().norm();
    if ((norms <= 1.0e-12).any())
    {
        return false;
    }
    hpoly.array().colwise() /= norms;

    if (component_out != nullptr)
    {
        *component_out = comp;
    }
    return true;
}

} // namespace visibility_polytope

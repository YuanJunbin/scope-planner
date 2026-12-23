// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// Certified-set diagnostic for published trajectories.
//
// SCOPE's safety claim: a trajectory that stays in the certified set (free
// space minus occupied inflation minus frontier inflation) is safe. Unknown
// space is always behind frontier inflation, so it can never be certified,
// and known voxels never return to unknown, so frontier inflation only
// shrinks. The certified set can therefore lose a voxel only when a voxel
// flips to occupied.
//
// This diagnostic checks every published optimized trajectory against the
// current inflated grid. It also checks against a snapshot taken when the
// corridor obstacles were extracted, and sorts the first uncertified voxel
// into one of three cases:
//   FLIP    certified at corridor time, uncertified now: the map changed
//           during planning (noise, or a map correction)
//   PLANNED already uncertified at corridor time: the trajectory left the
//           certified set the planner had. This is a planner bug.
//   OUTSIDE outside the snapshot box: the trajectory left the corridor
//           domain. This is also a planner bug.
// Voxels before the first certified voxel are counted separately as
// start-margin voxels: the vehicle is already inside a margin, and getting
// out is the startup escape's job.

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

#include <Eigen/Core>
#include <shared_mutex>

#include <openvdb/openvdb.h>
#include <vdb_edt/ray_trace_util.h>
#include <vdb_edt/vdbmap.h>

namespace scope_diag
{

struct CorridorSnapshot
{
    openvdb::CoordBBox bbox;
    openvdb::Int32Grid::Ptr inflated;  // inflated-grid values inside bbox
    // Inflated voxels next to a diagonal guidance step that entered the SFC
    // obstacle set as their centre only, not their cube (traj_optimizer.cpp,
    // findDiagonalSideVoxelKeys).
    std::set<openvdb::Coord> center_only;
    // Corridor polytopes handed to the optimizer, GCOPTER H-form: rows
    // [a, b] with a.x + b <= 0 inside.
    std::vector<Eigen::MatrixX4d> corridor;
    const char *source = "?";  // optimizer entry that took the snapshot
    // Per-polytope kind for corridor sequences: 0 motion (FIRI), 1 visibility
    // cell (visibility_cell_builder). Empty for plain FIRI corridors.
    std::vector<int> cell_types;
};

// Index of the polytope containing p, or of the one p is least outside.
inline int nearestPolytope(const std::vector<Eigen::MatrixX4d> &corridor, const Eigen::Vector3d &p)
{
    int best_i = -1;
    double best = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < corridor.size(); ++i)
    {
        const Eigen::MatrixX4d &h = corridor[i];
        double worst = -std::numeric_limits<double>::infinity();
        for (int r = 0; r < h.rows(); ++r)
        {
            const double n = h.row(r).head<3>().norm();
            if (n > 0.0)
            {
                worst = std::max(worst, (h.row(r).head<3>().dot(p) + h(r, 3)) / n);
            }
        }
        if (worst < best)
        {
            best = worst;
            best_i = static_cast<int>(i);
        }
    }
    return best_i;
}

// Signed distance of p outside the corridor: <= 0 if p lies in some polytope
// (the most interior polytope wins), else the smallest outward violation.
inline double corridorExcess(const std::vector<Eigen::MatrixX4d> &corridor, const Eigen::Vector3d &p)
{
    double best = std::numeric_limits<double>::infinity();
    for (const auto &h : corridor)
    {
        double worst = -std::numeric_limits<double>::infinity();
        for (int r = 0; r < h.rows(); ++r)
        {
            const double n = h.row(r).head<3>().norm();
            if (n > 0.0)
            {
                worst = std::max(worst, (h.row(r).head<3>().dot(p) + h(r, 3)) / n);
            }
        }
        best = std::min(best, worst);
    }
    return best;
}

// Copies the inflated grid inside bbox, holding the map's shared lock.
inline std::shared_ptr<CorridorSnapshot> snapshotInflated(const VDBMap &map,
                                                                const openvdb::CoordBBox &bbox)
{
    auto snap = std::make_shared<CorridorSnapshot>();
    snap->bbox = bbox;
    snap->inflated = openvdb::Int32Grid::create(0);
    openvdb::Int32Grid::Accessor out = snap->inflated->getAccessor();
    std::shared_lock<std::shared_mutex> lk(map.get_map_mutex());
    const openvdb::Int32Grid::ConstAccessor acc = map.get_inflated_accessor();
    for (auto it = bbox.begin(); it; ++it)
    {
        const int v = acc.getValue(*it);
        if (v != 0)
        {
            out.setValue(*it, v);
        }
    }
    return snap;
}

enum class Verdict
{
    CLEAN,
    FLIP,
    PLANNED,
    OUTSIDE,
    TOUCH  // on an uncertified cell's boundary, within touch_tolerance
};

inline const char *verdictName(Verdict v)
{
    switch (v)
    {
    case Verdict::CLEAN: return "CLEAN";
    case Verdict::FLIP: return "FLIP";
    case Verdict::PLANNED: return "PLANNED";
    case Verdict::OUTSIDE: return "OUTSIDE";
    case Verdict::TOUCH: return "TOUCH";
    }
    return "?";
}

struct CertCheck
{
    Verdict verdict = Verdict::CLEAN;
    int start_margin_voxels = 0;   // leading uncertified run (vehicle inside a margin)
    int uncertified_voxels = 0;    // distinct uncertified voxels after the first certified one
    double t_first = -1.0;         // trajectory time of the first such voxel
    openvdb::Coord c_first{0, 0, 0};
    int now_val = 0;               // inflated value now at c_first
    int snap_val = 0;              // inflated value at corridor time (if inside the box)
    bool first_center_only = false;  // c_first was a centre-only SFC obstacle
    double corridor_excess = std::numeric_limits<double>::quiet_NaN();  // at t_first; <= 0 inside
    // How far (m, L-inf) the point at t_first lies inside its uncertified
    // cell. ~0 means it sits on the cell boundary, which the closed-cell
    // semantics of the certified region allows.
    double cell_depth = std::numeric_limits<double>::quiet_NaN();
    // Start-state checks: excess of p(0) outside the corridor, and the
    // largest outward speed (m/s) of v(0) across the faces of the first
    // polytope that p(0) is within 1 cm of.
    double start_excess = std::numeric_limits<double>::quiet_NaN();
    double start_v_out = std::numeric_limits<double>::quiet_NaN();
    bool snap_bbox_has_start = false;
    int poly_index = -1;  // polytope nearest to the point at t_first
    int poly_type = -1;   // its cell type, if known
    int center_only_voxels = 0;      // uncertified voxels that were centre-only obstacles
    int tolerated_voxels = 0;        // uncertified voxels not judged (see checkCertified)
};

// Walks the trajectory with an exact voxel traversal between samples dt
// apart, so every voxel the swept centre line touches is checked.
// `tolerated` voxels entered no later than `tolerated_until` are not judged:
// the head of a trajectory that continues a published one, through voxels
// that turned uncertified after that one was published.
template <typename Traj>
inline CertCheck checkCertified(const VDBMap &map, const Traj &traj, double duration,
                                const CorridorSnapshot *snap, double dt = 0.01,
                                double touch_tolerance = 1.1e-3,
                                const std::vector<openvdb::Coord> *tolerated = nullptr,
                                double tolerated_until = 0.0)
{
    CertCheck r;
    const auto tf = map.get_grid_transform();
    std::shared_lock<std::shared_mutex> lk(map.get_map_mutex());
    const openvdb::Int32Grid::ConstAccessor acc = map.get_inflated_accessor();
    openvdb::Int32Grid::ConstAccessor snap_acc =
        snap ? snap->inflated->getConstAccessor() : acc;

    bool seen_certified = false;
    bool have_last = false;
    openvdb::Coord last{0, 0, 0};
    double t_last_visit = 0.0;
    auto visit_voxel = [&](const openvdb::Coord &c, double t)
    {
        // `t` is when the walk leaves c, so c was entered when the voxel
        // before it was left.
        const double t_enter = t_last_visit;
        t_last_visit = t;
        if (have_last && c == last)
        {
            return;
        }
        have_last = true;
        last = c;
        const int v = acc.getValue(c);
        if (v <= 0)
        {
            seen_certified = true;
            return;
        }
        if (tolerated != nullptr && t_enter <= tolerated_until &&
            std::find(tolerated->begin(), tolerated->end(), c) != tolerated->end())
        {
            ++r.tolerated_voxels;
            return;
        }
        if (!seen_certified)
        {
            ++r.start_margin_voxels;
            return;
        }
        ++r.uncertified_voxels;
        const bool center_only = snap && snap->center_only.count(c) != 0;
        if (center_only)
        {
            ++r.center_only_voxels;
        }
        if (r.verdict != Verdict::CLEAN)
        {
            return;
        }
        r.t_first = t;
        r.c_first = c;
        if (snap && !snap->corridor.empty())
        {
            const auto pt = traj.getPos(t);
            r.poly_index = nearestPolytope(snap->corridor, pt);
            if (r.poly_index >= 0 && r.poly_index < static_cast<int>(snap->cell_types.size()))
            {
                r.poly_type = snap->cell_types[r.poly_index];
            }
            r.corridor_excess = corridorExcess(snap->corridor, pt);
        }
        {
            const auto p = traj.getPos(t);
            const openvdb::Vec3d q = tf->worldToIndex(openvdb::Vec3d(p.x(), p.y(), p.z()));
            const double half = 0.5;
            const double depth_idx = std::min({half - std::abs(q.x() - c.x()), half - std::abs(q.y() - c.y()),
                                               half - std::abs(q.z() - c.z())});
            r.cell_depth = depth_idx * tf->voxelSize()[0];
        }
        r.now_val = v;
        r.first_center_only = center_only;
        if (!snap || !snap->bbox.isInside(c))
        {
            r.verdict = Verdict::OUTSIDE;
            return;
        }
        r.snap_val = snap_acc.getValue(c);
        r.verdict = (r.snap_val <= 0) ? Verdict::FLIP : Verdict::PLANNED;
        if (!snap->corridor.empty())
        {
            r.corridor_excess = corridorExcess(snap->corridor, traj.getPos(t));
        }
    };

    auto to_index = [&](double t)
    {
        const auto p = traj.getPos(t);
        return tf->worldToIndex(openvdb::Vec3d(p.x(), p.y(), p.z()));
    };
    if (snap && !snap->corridor.empty())
    {
        const auto p0 = traj.getPos(0.0);
        const auto v0 = traj.getVel(0.0);
        r.start_excess = corridorExcess(snap->corridor, p0);
        const Eigen::MatrixX4d &h = snap->corridor.front();
        double vout = -std::numeric_limits<double>::infinity();
        for (int row = 0; row < h.rows(); ++row)
        {
            const double n = h.row(row).head<3>().norm();
            if (n <= 0.0)
            {
                continue;
            }
            const double dist = (h.row(row).head<3>().dot(p0) + h(row, 3)) / n;
            if (dist > -0.01)
            {
                vout = std::max(vout, h.row(row).head<3>().dot(v0) / n);
            }
        }
        r.start_v_out = vout;
    }
    if (snap)
    {
        const auto p0 = traj.getPos(0.0);
        const openvdb::Vec3d q0 = tf->worldToIndex(openvdb::Vec3d(p0.x(), p0.y(), p0.z()));
        r.snap_bbox_has_start = snap->bbox.isInside(openvdb::Coord::round(q0));
    }
    openvdb::Vec3d prev = to_index(0.0);
    // Closed cells: a first point within touch_tolerance of the cell
    // boundary is a contact, not an entry (box FIRI shrinks cubes by 1 mm).
    double t_prev = 0.0;
    for (double t = dt;; t += dt)
    {
        const double tc = std::min(t, duration);
        const openvdb::Vec3d cur = to_index(tc);
        ffa::traverseSegment(prev, cur,
                             [&](const openvdb::Coord &c, double s, bool)
                             {
                                 visit_voxel(c, t_prev + std::min(s, 1.0) * (tc - t_prev));
                                 return true;
                             });
        prev = cur;
        t_prev = tc;
        if (tc >= duration)
        {
            break;
        }
    }
    if ((r.verdict == Verdict::PLANNED || r.verdict == Verdict::FLIP) && r.cell_depth <= touch_tolerance)
    {
        r.verdict = Verdict::TOUCH;
    }
    return r;
}

}  // namespace scope_diag

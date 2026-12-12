// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

// Corridor in -> C -> V -> C -> out with the same connector C on both sides
// of a visibility cell V (minPieces 2): the path enters and leaves V through
// the same overlap, so the shortest path through V has (near) zero length.
// V is made 0.1 mm wide to force the near-zero segment that the shortest-path
// solver otherwise only approaches. Checks that GCOPTER's initial
// time allocation stays well conditioned and the optimized trajectory
// respects the speed bound. Before the GCOPTER initial-time floor the two
// visibility pieces started at 1 ms, as in a diverged field plan.
#include "traj_optimizer/gcopter.hpp"

#include <cstdio>

// Overridable for sweeps: observation-yaw weight and start/goal x.
#ifndef OBS_YAW_WEIGHT
#define OBS_YAW_WEIGHT 1.0e4
#endif
#ifndef START_X
#define START_X 1.9
#endif
#ifndef GOAL_X
#define GOAL_X 2.1
#endif

namespace
{

Eigen::MatrixX4d box(const Eigen::Vector3d &lo, const Eigen::Vector3d &hi)
{
    Eigen::MatrixX4d h(6, 4);
    h << 1, 0, 0, -hi.x(), -1, 0, 0, lo.x(), 0, 1, 0, -hi.y(), 0, -1, 0, lo.y(), 0, 0, 1, -hi.z(), 0, 0, -1, lo.z();
    return h;
}

}  // namespace

int main()
{
    // in -> connector -> visibility -> same connector -> out, as built by
    // optimizeThroughVisibilityCell when both overlap checks fail: both
    // connectors are the one motion polytope around the witness viewpoint.
    const Eigen::MatrixX4d C = box({1.5, -0.6, -0.4}, {2.3, 0.6, 0.8});
    gcopter::GCOPTER_PolytopeSFC::PolyhedraH corridor = {
        box({0.0, -0.5, -0.5}, {2.0, 0.5, 0.5}),   // in
        C,                                         // entry connector
        box({2.0, 0.0, 0.5}, {2.0001, 0.0001, 0.5001}),  // visibility cell: 0.1 mm, inside C
        C,                                         // exit connector (identical)
        box({1.6, -0.5, -0.5}, {4.0, 0.5, 0.5}),   // out
    };
    gcopter::SetupOptions opts;
    opts.cellMeta.resize(5);
    opts.cellMeta[2].type = gcopter::CellType::VISIBILITY;
    opts.cellMeta[2].minPieces = 2;

    opts.observationCellIndex = 2;
    opts.observationYaw = 1.2;
    opts.observationYawWeight = OBS_YAW_WEIGHT;
    Eigen::Matrix3d head = Eigen::Matrix3d::Zero(), tail = Eigen::Matrix3d::Zero();
    head.col(0) << START_X, 0.0, 0.0;
    tail.col(0) << GOAL_X, 0.0, 0.0;
    Eigen::VectorXd mag(5), pen(5), phy(6);
    mag << 1.0, 2.1, 1.05, 2.0, 12.0;
    pen << 1.0e6, 1.0e4, 1.0e4, 1.0e4, 1.0e5;
    phy << 0.61, 9.8, 0.70, 0.80, 0.01, 0.0001;

    gcopter::GCOPTER_PolytopeSFC opt;
    if (!opt.setup(100.0, 0.01, head, tail, corridor, 0.5, 1.0e-2, 32, mag, pen, phy, 1.0, 3.0, 1.0, 0.0, 0.0,
                   1.0, 1.0, 1.0e4, opts))
    {
        std::printf("FAIL: setup failed\n");
        return 1;
    }
    Trajectory<5> traj;
    Eigen::VectorXd yaw;
    const double cost = opt.optimize(traj, yaw, 1.0e-3);
    const gcopter::DebugSnapshot snap = opt.getDebugSnapshot();
    std::printf("shortPath segment lengths:");
    for (int i = 0; i + 1 < snap.shortPath.cols(); ++i)
        std::printf(" %.4f", (snap.shortPath.col(i + 1) - snap.shortPath.col(i)).norm());
    std::printf("\npieceIdx:");
    for (int i = 0; i < snap.pieceIdx.size(); ++i) std::printf(" %d", snap.pieceIdx(i));
    std::printf("\ninitial times:");
    for (int i = 0; i < snap.initialTimes.size(); ++i) std::printf(" %.4f", snap.initialTimes(i));
    std::printf("\n");

    double vmax = 0.0;
    const double T = traj.getTotalDuration();
    for (double t = 0.0; t <= T; t += 0.005) vmax = std::max(vmax, traj.getVel(t).norm());
    std::printf("cost %.3g, duration %.3f s, max speed %.3f m/s (bound 1.0)\n", cost, T, vmax);

    int failures = 0;
    if (snap.initialTimes.size() == 0 || snap.initialTimes.minCoeff() < 0.05)
    {
        std::printf("FAIL: initial piece time %.4f s is degenerate\n", snap.initialTimes.minCoeff());
        ++failures;
    }
    if (!std::isfinite(cost) || vmax > 1.5)
    {
        std::printf("FAIL: optimizer diverged\n");
        ++failures;
    }
    std::printf(failures ? "FAILED\n" : "ALL PASSED\n");
    return failures ? 1 : 0;
}

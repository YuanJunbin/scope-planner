// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#ifndef TRAJ_OPTIMIZER_TRAJ_OPTIMIZER_HPP
#define TRAJ_OPTIMIZER_TRAJ_OPTIMIZER_HPP

#include "traj_optimizer/gcopter.hpp"
#include "traj_optimizer/sfc_gen.hpp"

#include <rclcpp/rclcpp.hpp>

#include <vdb_edt/vdbmap.h>

#include <openvdb/openvdb.h>

#include <Eigen/Core>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace scope_diag
{
struct CorridorSnapshot;
}

namespace traj_optimizer
{

enum class CorridorCellType : uint8_t
{
    MOTION = 0,
    VISIBILITY = 1,
};

struct CorridorCell
{
    Eigen::MatrixX4d hpoly;
    CorridorCellType type = CorridorCellType::MOTION;
    bool locked = false;
    int min_pieces = 1;
};

struct CorridorSequence
{
    std::vector<CorridorCell> cells;
};

// The corridor element in which the trajectory observes `target`: a polytope
// of visible voxels around the witness viewpoint (VisibilityCellBuilder). It
// contains the cube of half-width witness_half around `witness`.
struct VisibilityCell
{
    Eigen::MatrixX4d hpoly;
    Eigen::Vector3d witness = Eigen::Vector3d::Zero();
    double witness_half = 0.0;
    Eigen::Vector3d target = Eigen::Vector3d::Zero();
    double certified_yaw = 0.0;  // the yaw the voxels were tested under
    bool valid = false;
};

struct ObservationHint
{
    int cell_index = -1;
    double yaw_ref = 0.0;
    double yaw_weight = 0.0;
};

struct BoundaryState
{
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    // For a replan that starts on the trajectory being executed: positions
    // of that trajectory just after pos, in time order. Diagnostic only
    // (reportBadOptimization).
    std::vector<Eigen::Vector3d> continuation;
};

// Braking time warp of makeBrakingHead: a plan braked from its time t0 over
// the duration T is the curve t -> plan(t0 + T * brakeWarp(t / T)), t in
// [0, T]. It keeps the plan's position, velocity, acceleration and jerk at
// t0 and is at rest (v = a = j = 0) at t = T, after T / 2 of plan time.
// brakeWarpRate is the derivative of brakeWarp (1 at 0, 0 at 1) and
// brakeWarpRateSlope the derivative of that.
double brakeWarp(double u);
double brakeWarpRate(double u);
double brakeWarpRateSlope(double u);

// Corridor head inherited from the plan being executed, for a receding
// replan whose start lies on that plan: its polytopes from the piece holding
// the start to its end. The plan's remainder (start -> end, at rest there)
// then lies in the new corridor, so the new problem has a feasible solution.
struct InheritedCorridor
{
    std::vector<Eigen::MatrixX4d> polytopes;
    BoundaryState start;                         // exact state on that plan
    Eigen::Vector3d end = Eigen::Vector3d::Zero();  // where that plan stops
    // Diagnostics: cell type of each polytope in the plan it came from, the
    // inflated grid when that plan's corridor was built (may be null), and
    // how far that plan's remainder leaves its own polytopes (m).
    std::vector<int> types;
    std::shared_ptr<const scope_diag::CorridorSnapshot> built;
    double witness_excess = 0.0;
    // Initial guess along that plan's remainder: pieces per polytope, the
    // knot at the end of each piece (the last is `end`) and the durations.
    Eigen::VectorXi pieces;
    Eigen::Matrix3Xd knots;
    Eigen::VectorXd times;
    // Time on that plan where it stops (the end).
    double tau_end = 0.0;
    // Times on that plan between which its curve lies in each polytope:
    // polytope i holds [tau_bounds(i), tau_bounds(i + 1)].
    Eigen::VectorXd tau_bounds;
    // What was inherited, for logs (e.g. the braking parameters).
    std::string note;
    // Uncertified voxels left inside the polytopes on purpose: voxels that
    // turned uncertified after the plan was published and that could not be
    // cut away from its curve. A braking segment is kept with them, since
    // the robot cannot stop before its end either way; they do not count
    // against the polytopes or against a trajectory through this segment.
    std::vector<openvdb::Coord> tolerated;
};

// How an inherited corridor head was joined to the new corridor, for the
// [TrajOpt][Join] log and bad-optimization dumps. Diagnostic only.
struct JoinDiag
{
    std::string route;  // "path" or "viscell"
    std::string head_note;
    int head_polys = 0;
    Eigen::Vector3d start = Eigen::Vector3d::Zero();
    // The head's last knot: where its initial guess hands over to the next
    // cell (the plan's end for a remainder, the stop point for a brake).
    Eigen::Vector3d head_knot = Eigen::Vector3d::Zero();
    Eigen::MatrixX4d head_last;
    // The new path and the fresh corridor built along it.
    std::vector<Eigen::Vector3d> path;
    size_t fresh_before_shortcut = 0;
    std::vector<Eigen::MatrixX4d> fresh;
    struct Fresh
    {
        double overlap_r = -1.0;  // Chebyshev radius of head_last ∩ fresh (< 0: none)
        Eigen::Vector3d overlap_c = Eigen::Vector3d::Zero();
        double start_excess = 0.0;  // start outside this fresh polytope (m, < 0 inside)
        double knot_excess = 0.0;   // head_knot outside this fresh polytope
    };
    std::vector<Fresh> per_fresh;
    std::string joined_to = "none";  // e.g. "fresh 1/2", "visibility cell", "entry connector"
    bool has_next = false;
    Eigen::MatrixX4d next;  // the cell after the head
    // head_knot outside head_last ∩ next (m, <= 0 inside); NaN if no next.
    double knot_out_of_joint = std::numeric_limits<double>::quiet_NaN();
};

struct DebugInfo
{
    std::vector<Eigen::Vector3d> input_path;
    openvdb::CoordBBox local_bbox;
    std::vector<Eigen::Vector3d> inflated_points;
    gcopter::GCOPTER_PolytopeSFC::PolyhedraH corridor_hpolys;
    CorridorSequence corridor_seq;
    std::vector<int> piece_idx;
    int observation_cell_index = -1;
    int observation_knot_index = -1;
    // A committed segment was given but could not be used (the caller may
    // retry without it).
    bool witness_rejected = false;
    std::string witness_reason;
};

struct OptimizedPlan
{
    using PositionTrajectory = ::Trajectory<5>;

    PositionTrajectory position_traj;
    std::vector<double> piece_durations;
    std::vector<double> yaw_knots;
    bool valid = false;
    // Time-from-start at which the stitched plan's anchor knot (vp1 seam for
    // seam-stitched plans, or the observation-cell knot for visibility-cell
    // plans) is reached. Negative => no anchor (single-stage plan). Filled by
    // the optimizer / publisher path; callers use it directly to arm stitch
    // monitoring instead of re-projecting a 3D anchor onto the published
    // polyline (which fails on degenerate / zero-length segments).
    double anchor_time = -1.0;
    // Inflated grid inside the corridor box when the corridor obstacles were
    // extracted (diag.certified_check); see certified_diag.hpp.
    std::shared_ptr<scope_diag::CorridorSnapshot> corridor_snapshot;
    // Corridor the plan was optimized in and the corridor index of each
    // position piece, for a later replan to inherit (InheritedCorridor).
    // Empty when the plan has no single corridor (appended plans).
    std::vector<Eigen::MatrixX4d> corridor;
    std::vector<int> piece_poly;
    std::vector<int> cell_types;  // per corridor polytope (CorridorCellType)
    // From an inherited corridor head: the time the plan spends in the
    // committed polytopes, and the voxels tolerated there
    // (InheritedCorridor::tolerated). Zero / empty without such a head.
    double committed_duration = 0.0;
    std::vector<openvdb::Coord> tolerated;

    void clear()
    {
        position_traj.clear();
        piece_durations.clear();
        yaw_knots.clear();
        valid = false;
        anchor_time = -1.0;
        corridor.clear();
        piece_poly.clear();
        cell_types.clear();
        committed_duration = 0.0;
        tolerated.clear();
    }

    double getTotalDuration() const
    {
        double total = 0.0;
        for (double dt : piece_durations)
        {
            total += dt;
        }
        return total;
    }

    double sampleYaw(double t) const
    {
        if (piece_durations.empty() || yaw_knots.size() != piece_durations.size() + 1)
        {
            return 0.0;
        }

        if (t <= 0.0)
        {
            return yaw_knots.front();
        }

        double remaining = t;
        for (size_t i = 0; i < piece_durations.size(); ++i)
        {
            const double dt = piece_durations[i];
            if (remaining <= dt || i + 1 == piece_durations.size())
            {
                const double frac = (dt > 1.0e-9) ? std::clamp(remaining / dt, 0.0, 1.0) : 1.0;
                return yaw_knots[i] + frac * (yaw_knots[i + 1] - yaw_knots[i]);
            }
            remaining -= dt;
        }

        return yaw_knots.back();
    }

    double sampleYawRate(double t) const
    {
        if (piece_durations.empty() || yaw_knots.size() != piece_durations.size() + 1)
        {
            return 0.0;
        }

        if (t <= 0.0)
        {
            const double dt = piece_durations.front();
            return dt > 1.0e-9 ? (yaw_knots[1] - yaw_knots[0]) / dt : 0.0;
        }

        double remaining = t;
        for (size_t i = 0; i < piece_durations.size(); ++i)
        {
            const double dt = piece_durations[i];
            if (remaining <= dt || i + 1 == piece_durations.size())
            {
                return dt > 1.0e-9 ? (yaw_knots[i + 1] - yaw_knots[i]) / dt : 0.0;
            }
            remaining -= dt;
        }

        return 0.0;
    }

    void append(const OptimizedPlan &other)
    {
        if (!other.valid)
        {
            return;
        }

        if (!valid)
        {
            *this = other;
            return;
        }

        // The append() seam itself is treated as an anchor when the first
        // plan has none and the caller does not override anchor_time after
        // the call. Pre-set anchors on either side are preserved on the
        // first plan; an anchor that sat inside `other` is shifted by the
        // current plan's duration to remain meaningful on the stitched
        // timeline.
        if (anchor_time < 0.0)
        {
            if (other.anchor_time >= 0.0)
            {
                anchor_time = getTotalDuration() + other.anchor_time;
            }
            else
            {
                anchor_time = getTotalDuration();
            }
        }

        corridor.clear();
        piece_poly.clear();
        cell_types.clear();
        position_traj.append(other.position_traj);
        piece_durations.insert(piece_durations.end(),
                               other.piece_durations.begin(),
                               other.piece_durations.end());
        if (!other.yaw_knots.empty())
        {
            double prev_yaw = yaw_knots.empty() ? other.yaw_knots.front() : yaw_knots.back();
            for (size_t i = 1; i < other.yaw_knots.size(); ++i)
            {
                const double yaw =
                    prev_yaw + std::remainder(other.yaw_knots[i] - prev_yaw, 2.0 * M_PI);
                yaw_knots.push_back(yaw);
                prev_yaw = yaw;
            }
        }
        valid = true;
    }
};

class TrajOptimizer
{
public:
    TrajOptimizer() = default;

    bool initialize(const rclcpp::Node::SharedPtr &node_handle,
                    const std::shared_ptr<VDBMap> &map_manager);

    bool optimizePath(const std::vector<openvdb::Vec3d> &path_world,
                      const BoundaryState &start_state,
                      const BoundaryState &goal_state,
                      double start_yaw,
                      double goal_yaw,
                      OptimizedPlan &plan_out,
                      DebugInfo *debug_out = nullptr,
                      const InheritedCorridor *inherited = nullptr) const;

    // The braking head of an executing plan, for a replan that leaves it
    // from time t0: the plan's own curve, re-timed by a quintic-smoothstep
    // warp so it stops after T = max(1.875 v / brake_acc, sqrt(5.77 v / J))
    // (J = g * max_body_rate, times brake_time_margin) and T/2 of plan time,
    // with the fewest of the plan's polytopes that hold that stretch. The
    // whole remainder when the plan stops sooner. False with an empty reason
    // when the plan is (nearly) at rest there: nothing to inherit.
    bool makeBrakingHead(const ::Trajectory<5> &traj,
                         const std::vector<Eigen::MatrixX4d> &polytopes,
                         const std::vector<int> &piece_poly,
                         const std::vector<int> &cell_types,
                         double t0,
                         InheritedCorridor &out,
                         std::string &reason) const;

    bool optimizeThroughVisibilityCell(const std::vector<openvdb::Vec3d> &path_in_world,
                                       const VisibilityCell &visibility_cell,
                                       const std::vector<openvdb::Vec3d> &path_out_world,
                                       const BoundaryState &start_state,
                                       const BoundaryState &goal_state,
                                       double start_yaw,
                                       double goal_yaw,
                                       const ObservationHint &observation_hint,
                                       OptimizedPlan &plan_out,
                                       DebugInfo *debug_out = nullptr,
                                       const InheritedCorridor *inherited = nullptr) const;

    // Containment test for a trajectory against its own polytopes. The
    // position penalty acts on polytopes shrunk by traj_opt.position_margin,
    // so a published trajectory lies inside its polytopes; knots sit exactly
    // in the overlaps. Only floating-point rounding is tolerated.
    static constexpr double kContainmentTol = 1.0e-6;
    // Least inradius of the overlap of two consecutive polytopes: the knot
    // between them needs a set with interior for its V-representation.
    static constexpr double kMinOverlap = 1.0e-3;

    // Whether an inherited corridor head (committed segment) is still valid:
    // the start and end lie in its first and last polytopes, and no polytope
    // holds an uncertified voxel (a voxel flipped to occupied, outside
    // SCOPE's assumptions) other than its `tolerated` ones. Sets reason when
    // not.
    // With `offenders`, per polytope, the centre of every uncertified cube
    // that reaches into it (the scan then does not stop at the first).
    bool checkInheritedCorridor(const InheritedCorridor &inherited, std::string &reason,
                                std::vector<std::vector<Eigen::Vector3d>> *offenders = nullptr) const;
    // The map changed under an inherited corridor: rebuilds each polytope
    // that `cubes[i]` reach into, inside itself and around the part of the
    // committed curve it holds (`curve[i]`, points on that curve), with those
    // cubes as obstacles. False when a cube cannot be separated from the
    // curve; the polytopes done before that stay cut.
    // With `best_effort` a polytope that cannot be cut against all of its
    // cubes is cut against those the curve stays out of, or else left as it
    // is, and the call goes on to the next polytope (always true; `reason`
    // then lists what was left).
    bool cutInheritedCorridor(InheritedCorridor &inherited, const std::vector<std::vector<Eigen::Vector3d>> &cubes,
                              const std::vector<Eigen::Matrix3Xd> &curve, std::string &reason,
                              bool best_effort = false) const;

    // Whether a trajectory that fails the certified check on the current map
    // is withheld from publishing (traj_opt.strict_traj).
    bool rejectsUncertified() const { return strict_traj_; }

    // Growth (metres per face) of the obstacle cubes the corridor builder
    // separates the path from. The path shortener's line of sight must use
    // the same value.
    double obstacleCubeGrowth() const;

private:
    // A committed segment followed by a path from its end: the path starts at
    // the end, which lies in the last committed polytope and in the fresh
    // corridor's first polytope, and the two overlap there.
    bool checkCommittedJunction(const InheritedCorridor &inherited,
                                const Eigen::Vector3d &path_front,
                                const Eigen::MatrixX4d &fresh_first,
                                std::string &reason) const;
    bool loadParameters();

    std::vector<Eigen::Vector3d> convertPath(
        const std::vector<openvdb::Vec3d> &path_world) const;

    // Obstacles a corridor build must see: cube centres within
    // corridor_range_ + cube half-extent of the path (see computeLocalBBoxFromPath).
    double obstacleKeepRadius() const;
    bool computeLocalBBoxFromPath(const std::vector<Eigen::Vector3d> &path_world,
                                  openvdb::CoordBBox &bbox_out) const;

    void reportCoverFailure(const std::vector<Eigen::Vector3d> &path_world,
                            const std::vector<Eigen::Vector3d> &inflated_points,
                            const sfc_gen::CoverFailure &failure) const;
    bool buildCorridor(const std::vector<Eigen::Vector3d> &path_world,
                       const openvdb::CoordBBox &bbox,
                       const std::vector<Eigen::Vector3d> &inflated_points,
                       gcopter::GCOPTER_PolytopeSFC::PolyhedraH &corridor_out,
                       size_t *before_shortcut = nullptr) const;
    // JoinDiag: fill the head fields and per-fresh relations, and log it.
    void initJoinDiag(JoinDiag &jd, const char *route, const InheritedCorridor &inherited,
                      const std::vector<Eigen::Vector3d> &path) const;
    void setJoinFresh(JoinDiag &jd, const std::vector<Eigen::MatrixX4d> &fresh, size_t before_shortcut) const;
    void setJoinNext(JoinDiag &jd, const std::string &joined_to, const Eigen::MatrixX4d *next) const;
    void logJoinDiag(const JoinDiag &jd) const;
    // Evaluate an optimized GCOPTER result against its own limits and, if it
    // violates them (or the optimizer failed), log [TrajOpt][Bad] and write
    // every input of the problem as JSON so it can be replayed offline
    // (test/replay_gcopter.cpp). With start_state, also reports where the
    // executing trajectory after the start (its continuation) lies relative
    // to the certified set and to the new corridor.
    void reportBadOptimization(const char *name,
                               const Eigen::Matrix3d &initial_pva,
                               const Eigen::Matrix3d &terminal_pva,
                               const gcopter::GCOPTER_PolytopeSFC::PolyhedraH &corridor,
                               double length_per_piece,
                               double start_yaw,
                               double goal_yaw,
                               const gcopter::SetupOptions &setup_options,
                               const Trajectory<5> &traj,
                               const Eigen::VectorXd &yaw_knots,
                               const gcopter::DebugSnapshot &snapshot,
                               double opt_cost,
                               double optimize_ms,
                               const BoundaryState *start_state = nullptr,
                               const JoinDiag *join = nullptr) const;

    bool buildMotionCorridor(const std::vector<Eigen::Vector3d> &path_world,
                             const openvdb::CoordBBox &bbox,
                             const std::vector<Eigen::Vector3d> &inflated_points,
                             std::vector<CorridorCell> &cells_out,
                             bool do_shortcut = true,
                             size_t *before_shortcut = nullptr) const;

    // Motion polytope around a joint. With seed_half > 0 it contains the
    // cube of that half-width around the joint (solid-cube obstacles only).
    bool buildConnectorCell(const Eigen::Vector3d &joint_world,
                            const openvdb::CoordBBox &bbox,
                            const std::vector<Eigen::Vector3d> &inflated_points,
                            CorridorCell &cell_out,
                            double seed_half = 0.0) const;

    bool optimizeCorridorSequence(const std::vector<Eigen::Vector3d> &full_path_world,
                                  const openvdb::CoordBBox &bbox,
                                  const std::vector<Eigen::Vector3d> &inflated_points,
                                  const CorridorSequence &corridor_seq,
                                  const BoundaryState &start_state,
                                  const BoundaryState &goal_state,
                                  double start_yaw,
                                  double goal_yaw,
                                  const ObservationHint &observation_hint,
                                  OptimizedPlan &plan_out,
                                  DebugInfo *debug_out = nullptr,
                                  const std::vector<Eigen::Vector3d> *inflated_voxel_centers = nullptr,
                                  const std::vector<Eigen::Vector3d> *center_only_voxels = nullptr,
                                  const gcopter::InitialHead *initial_head = nullptr,
                                  const JoinDiag *join = nullptr) const;

    bool computeChebyshevBall(const Eigen::MatrixX4d &hpoly,
                              Eigen::Vector3d &center_out,
                              double &radius_out) const;

    bool checkAdjacentOverlapThickness(const Eigen::MatrixX4d &a,
                                       const Eigen::MatrixX4d &b,
                                       double &radius_out,
                                       double min_radius) const;

    Eigen::Matrix3d makeBoundaryPVA(const BoundaryState &state) const;
    Eigen::VectorXd makeMagnitudeBounds() const;
    Eigen::VectorXd makePenaltyWeights() const;
    Eigen::VectorXd makePhysicalParams() const;

private:
    rclcpp::Node::SharedPtr node_handle_;
    std::shared_ptr<VDBMap> map_manager_;
    bool initialized_ = false;
    bool snapshot_enable_ = false;
    bool strict_traj_ = true;
    std::string snapshot_dir_ = "robot/ros_ws/src/autonomy/4_global/b_planners/ffa_planner/log_debug";

    double corridor_progress_ = 1.0;
    double corridor_range_ = 1.0;
    bool diag_certified_check_ = true;
    // Legacy: feed inflated side voxels of diagonal path steps to FIRI as
    // centres only. Superseded by the N26 pinch rule in the searches.
    bool center_only_diagonal_sides_ = false;
    // Give FIRI each inflated voxel as a solid cube (firi_boxes.hpp) rather
    // than 26 surface samples, so corridors exclude whole cells.
    bool box_obstacles_ = true;
    // Obstacle cubes are shrunk by this (m); negative grows them, so every
    // corridor keeps at least -tolerance from uncertified cells and adjacent
    // cubes overlap (no slits into cells FIRI is not given). Seeds stay
    // separable: grid seeds are half a voxel clear, and the committed end E
    // lies strictly inside a corridor built the same way (position_margin).
    double box_obstacle_tolerance_ = -1.0e-3;
    // [TrajOpt][Bad] dumps: directory ("" disables) and the violation that
    // counts as bad (corridor, m; dynamic limits, relative excess).
    std::string bad_dump_dir_ = "/tmp/scope_bad_opt";
    bool dump_all_ = false;          // dump every optimization result, not only bad ones
    double position_margin_ = 3.0e-3;  // gcopter::SetupOptions::positionMargin
    double bad_corridor_tol_ = 0.01;
    // Start GCOPTER from the inherited plan's remainder (InheritedCorridor).
    bool inherit_initial_guess_ = true;
    // Braking head (makeBrakingHead): deceleration bound (m/s^2), time
    // margin, and the speed below which a plan counts as at rest (m/s).
    double brake_acc_ = 3.0;
    double brake_time_margin_ = 1.2;
    double brake_min_speed_ = 0.05;
    double bad_limit_ratio_ = 1.1;
    mutable std::atomic<int> bad_dump_count_{0};

    double time_weight_ = 20.0;
    double jerk_weight_ = 1.0;
    double length_per_piece_ = 0.0;
    double smoothing_eps_ = 1.0e-2;
    int integral_resolution_ = 16;
    double rel_cost_tol_ = 1.0e-5;
    double yaw_smooth_weight_ = 1.0;
    double max_yaw_rate_ = 1.0;
    double penalty_yaw_rate_ = 1.0e4;
    double init_alloc_speed_ratio_ = 0.5;
    double init_max_acc_ = 1.0;
    double init_time_margin_ = 1.2;
    int visibility_min_pieces_ = 2;

    double max_vel_ = 4.0;
    double max_body_rate_ = 2.1;
    double max_tilt_ = 1.05;
    double min_thrust_ = 2.0;
    double max_thrust_ = 12.0;

    double vehicle_mass_ = 0.61;
    double gravity_ = 9.8;
    double horiz_drag_ = 0.70;
    double vert_drag_ = 0.80;
    double paras_drag_ = 0.01;
    double speed_eps_ = 1.0e-4;

    double penalty_pos_ = 1.0e4;
    double penalty_vel_ = 1.0e4;
    double penalty_omg_ = 1.0e4;
    double penalty_tilt_ = 1.0e4;
    double penalty_thrust_ = 1.0e5;
};

} // namespace traj_optimizer

#endif

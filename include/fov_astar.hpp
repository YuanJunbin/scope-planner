// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

#include "astar_vdb.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

struct SensorFovConfig
{
    // Body-to-sensor translation (body frame: x=forward, y=left, z=up)
    double body_x = 0.0;
    double body_y = 0.0;
    double body_z = 0.0;

    // Body-to-sensor rotation RPY (rotations about body x, y, z)
    double body_roll = 0.0;
    double body_pitch = 0.0;
    double body_yaw = 0.0;

    // Vertical FOV limits (radians, relative to sensor optical axis)
    double theta_u = 0.3;
    double theta_d = -0.3;

    double range = 10.0;
    double fov_min_range = 0.5;
    double observe_min_range = 0.5;
    // Multiplier applied to any step whose resulting search label is
    // CONTAMINATED. We keep the legacy parameter name for compatibility.
    double soft_frontier_cost_multiplier = 3.0;
};

enum class FovClearProfileKind : uint8_t
{
    STANDARD,
    TIGHT
};

struct FovClearProfile
{
    double inflate_rxy = 0.6;
    double inflate_rz = 0.2;
};

struct SearchGoalCandidate
{
    openvdb::Coord coord{0, 0, 0};
    double g_score = 0.0;
    // Observe-only: the sensor->target ray passed through the occ-shell
    // (within occ_shell_radius of a known-occupied voxel) somewhere before
    // the last few voxels at the target. Such a viewpoint is physically
    // marginal (edge grazing). Always false when the shell grid is disabled.
    bool grazing = false;
    // The search path to this candidate crossed the occupancy inflation
    // (TraversalClass::OCC_INFLATED): it is known to see the target, but the
    // search did not find a body-feasible route to it inside the view wall.
    bool sight_only = false;
};

struct PreviewProgressStats
{
    size_t closed_certified = 0;
    size_t ray_checks = 0;
    int best_sample_index = -1;
};

// Diagnostics of the last goal search (FovAstar::search): how far it got
// and which goal test rejected the certified states it closed.
struct GoalSearchStats
{
    size_t closed_certified = 0;
    size_t closed_contaminated = 0;
    // Certified closed states within the safe sensing range of the target,
    // those meeting the FOV test, and those also seeing it (ray clear).
    size_t cert_in_range = 0;
    size_t cert_fov_ok = 0;
    size_t cert_visible = 0;
    // Visible certified states the goal predicate rejected.
    size_t cert_rejected = 0;
    size_t open_left = 0;
    double min_cert_dist = -1.0;  // closest certified closed state to the target (m)
    // View wall (setViewWall): states closed beyond it and not expanded.
    size_t wall_certified = 0;
    size_t wall_contaminated = 0;
    // Closed states inside the occupancy inflation (never goals), and
    // contaminated goals whose search path crossed it.
    size_t closed_occ_inflated = 0;
    size_t sight_only_goals = 0;
};

enum class ReachLabel : uint8_t
{
    CERTIFIED = 0,
    CONTAMINATED = 1
};

enum class GoalSearchStopReason : uint8_t
{
    NONE = 0,
    TIME_LIMIT,
    EXHAUSTED,
    EXHAUSTED_NO_GOAL
};

enum class TraversalClass : uint8_t
{
    BLOCKED_OCC = 0,
    STRICT_FREE = 1,
    SOFT = 2,
    // Inside the occupancy inflation but not itself occupied: the body cannot
    // be there, a viewing ray can pass. Only produced when occupancy-inflation
    // traversal is enabled (setOccInflationTraversal); contaminates the path.
    OCC_INFLATED = 3
};

// Region that contains every viewpoint of one observation target: within the
// largest sensing distance of the target, and (level sensor) within the
// height band the vertical field of view allows. It is convex and contains
// the whole viewing ray of each viewpoint.
struct ViewWall
{
    bool enabled = false;
    double radius = 0.0;       // m, body centre to target
    double half_height = 0.0;  // m, |body z - target z|

    bool outside(const openvdb::Vec3d &body_world, const openvdb::Vec3d &target_world) const
    {
        if (!enabled)
        {
            return false;
        }
        const openvdb::Vec3d d = body_world - target_world;
        return std::abs(d.z()) > half_height || d.lengthSqr() > radius * radius;
    }
};

// Wall for a sensor with body offset t_bs and mounting rotation (roll, pitch),
// viewpoints at sensor-to-target distance < max_range and vertical viewing
// angle inside (theta_d, theta_u). start_world is the search start: the wall
// is grown to contain it, so a search never ends at its own start.
inline ViewWall makeViewWall(double max_range, double theta_u, double theta_d,
                             double sensor_roll, double sensor_pitch,
                             const Eigen::Vector3d &t_bs, double margin,
                             const openvdb::Vec3d &start_world,
                             const openvdb::Vec3d &target_world)
{
    ViewWall wall;
    wall.enabled = true;
    const double pad = t_bs.norm() + margin;
    wall.radius = max_range + pad;
    // |dz| <= range * sin(elevation); the elevation bound is the vertical
    // field of view only for a level sensor with limits on both sides of the
    // optical axis. Otherwise the height band is not cut.
    const bool level = std::abs(sensor_roll) < 1.0e-6 && std::abs(sensor_pitch) < 1.0e-6;
    const double theta_max = std::max(std::abs(theta_u), std::abs(theta_d));
    const bool cut = level && theta_u > 0.0 && theta_d < 0.0 && theta_max < 1.5;
    wall.half_height = (cut ? max_range * std::sin(theta_max) : max_range) + pad;

    const openvdb::Vec3d d = start_world - target_world;
    wall.radius = std::max(wall.radius, d.length() + margin);
    wall.half_height = std::max(wall.half_height, std::abs(d.z()) + margin);
    return wall;
}

// A* search that finds the nearest free-space viewpoint from which a given
// target point P can be safely observed through the sensor FOV.
//
// Differences from base Astar:
//   isGoal   — FOV constraint satisfaction instead of coordinate match
//   heuristic — FOV deficit distance instead of diagonal grid distance
//   isBlocked — blocks ALL inflated voxels (occ + frontier), not just occ
//
// Escape corridor: at startup the robot may sit inside the inflated-frontier
// zone.  buildEscapeCorridor() carves a 10-voxel corridor along body +x so
// the search can reach guaranteed-free space.  Corridor nodes bypass
// isBlocked and use h=0 to be expanded first.
class FovAstar : public Astar
{
public:
    using GoalCandidatePredicate = std::function<bool(const SearchGoalCandidate &, ReachLabel)>;

    int search(const openvdb::Coord &start_pt, const openvdb::Coord &end_pt);
    void setFovConfig(const SensorFovConfig &cfg);
    void setClearProfile(FovClearProfileKind kind, const FovClearProfile &profile);
    void setActiveClearProfile(FovClearProfileKind kind);
    void setTarget(const openvdb::Vec3d &target_world);
    void setAllowSoftFrontierTraversal(bool enable) { allow_soft_frontier_traversal_ = enable; }
    void setSearchAnchor(const openvdb::Vec3d &anchor_world)
    {
        search_anchor_world_ = anchor_world;
        has_search_anchor_ = true;
    }
    void clearSearchAnchor() { has_search_anchor_ = false; }
    void setAnchorBias(double away_weight, double max_multiplier)
    {
        anchor_bias_away_weight_ = std::max(0.0, away_weight);
        anchor_bias_max_multiplier_ = std::max(1.0, max_multiplier);
    }
    void setGoalCandidatePredicate(GoalCandidatePredicate predicate)
    {
        goal_candidate_predicate_ = std::move(predicate);
    }
    void clearGoalCandidatePredicate()
    {
        goal_candidate_predicate_ = nullptr;
    }
    void setPreviewProgressSamples(const std::vector<openvdb::Vec3d> &samples,
                                   const std::vector<double> &sample_progress);
    void clearPreviewProgressSamples();
    const std::vector<std::vector<SearchGoalCandidate>> &getPreviewProgressBuckets() const
    {
        return preview_progress_buckets_;
    }
    PreviewProgressStats getPreviewProgressStats() const
    {
        return preview_progress_stats_;
    }

    // Soft standoff: edges leaving a node with any occ-inflated 26-neighbor
    // cost mult x (1 = off). Feasibility/admissibility unchanged.
    void setClearanceSoftCost(double mult) { clearance_soft_cost_mult_ = std::max(mult, 1.0); }

    // View wall: states outside the region that can hold a viewpoint of the
    // target (ViewWall) are closed without being expanded, so the search
    // domain is finite and "exhausted" is a definite answer. Off by default;
    // the preview search must keep it off (its samples are other targets).
    void setViewWall(bool enable, double margin_m = 0.2)
    {
        view_wall_enabled_ = enable;
        view_wall_margin_ = std::max(margin_m, 0.0);
    }
    const ViewWall &getLastViewWall() const { return view_wall_; }

    // Occupancy-inflation traversal: the candidate search may also step
    // through cells of the occupancy inflation that are not occupied
    // themselves. Such a step contaminates the path and costs cost_mult x;
    // those cells are never viewpoints. With it, every position that sees the
    // target is enumerated whether or not a body-feasible route to it exists
    // inside the wall; reaching it is left to the optimistic guidance search.
    // Only effective together with soft frontier traversal.
    void setOccInflationTraversal(bool enable, double cost_mult = 20.0)
    {
        occ_inflation_traversal_ = enable;
        occ_inflation_cost_mult_ = std::max(cost_mult, 1.0);
    }

    // Time limit that applies while no certified goal has been found (the
    // larger of this and max_search_time). Deciding that no certified
    // viewpoint exists needs the search to exhaust its domain; once one is
    // found the ordinary limit applies. <= 0: no separate limit.
    void setNoCertifiedSearchTime(double seconds) { no_certified_search_time_ = seconds; }

    // Expand goal cells too. Off (default): a cell that satisfies the goal
    // test is recorded and not expanded, so only the layer of the visible
    // region facing the search tree is enumerated. On: the whole visible
    // region inside the wall is enumerated, which "all candidates rejected,
    // hence exhausted" needs. Only use together with the view wall.
    void setExpandGoalCells(bool enable) { expand_goal_cells_ = enable; }

    void buildEscapeCorridor(const openvdb::Coord &start_ijk, double body_yaw);
    void clearEscapeCorridor();

    bool extractPathToGoal(const openvdb::Coord &goal_ijk, ReachLabel label);
    bool extractPathToClosedState(const openvdb::Coord &ijk, ReachLabel label);
    ReachLabel getLastPathLabel() const { return last_path_label_; }
    GoalSearchStopReason getLastGoalSearchStopReason() const { return last_goal_search_stop_reason_; }
    const GoalSearchStats &getLastGoalSearchStats() const { return goal_search_stats_; }
    double getActiveSafeRange() const { return active_safe_range_; }
    double getActiveSafeMinRange() const { return active_safe_min_range_; }
    const std::vector<SearchGoalCandidate> &getCertifiedGoalCandidates() const
    {
        return certified_goal_candidates_;
    }
    const std::vector<SearchGoalCandidate> &getContaminatedGoalCandidates() const
    {
        return contaminated_goal_candidates_;
    }
    std::vector<SearchGoalCandidate> getClosedCandidates(ReachLabel label) const;
    visualization_msgs::msg::Marker getDebugTreeMarker(const std::string &frame_id) const;

protected:
    bool isGoal(const openvdb::Coord &current, const openvdb::Coord &target) const override;
    double computeHeuristic(const openvdb::Coord &from, const openvdb::Coord &target) const override;
    bool isBlocked(const openvdb::Coord &coord, int inflate_val, bool is_active) const override;
    double getTraversalCostMultiplier(const openvdb::Coord &coord,
                                      int inflate_val,
                                      bool is_active) const override;
    double getEdgeCostMultiplier(const openvdb::Coord &current,
                                 const openvdb::Coord &next,
                                 int inflate_val,
                                 bool is_active) const override;

private:
    struct LabelSearchNode
    {
        openvdb::Coord ijk;
        ReachLabel label = ReachLabel::CERTIFIED;
        double f_score = 0.0;
        double g_score = 0.0;
        LabelSearchNode *parent = nullptr;
        // The path to this state crossed the occupancy inflation.
        bool via_occ_inflation = false;
    };

    struct DualLabelRecord
    {
        LabelSearchNode *open_nodes[2] = {nullptr, nullptr};
        const LabelSearchNode *closed_nodes[2] = {nullptr, nullptr};
        bool closed[2] = {false, false};
        double best_g[2] = {
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity()};
    };

    void updateActiveProfileCache();
    void backtrackLabeled(const LabelSearchNode *end_node);
    TraversalClass classifyTraversal(const openvdb::Coord &coord,
                                     int inflate_val,
                                     bool is_active) const;
    ReachLabel advanceLabel(ReachLabel current_label,
                            TraversalClass traversal) const;
    int labelIndex(ReachLabel label) const;
    struct FovCheckResult
    {
        bool satisfied = false;
        double deficit_range = 0.0;
        double deficit_min_range = 0.0;
        double deficit_theta1 = 0.0;
        double deficit_theta2 = 0.0;
    };

    FovCheckResult evaluateFov(const openvdb::Vec3d &body_world) const;
    FovCheckResult evaluateFov(const openvdb::Vec3d &body_world,
                               const openvdb::Vec3d &target_world) const;
    openvdb::Vec3d sensorWorldForTarget(const openvdb::Vec3d &body_world,
                                        const openvdb::Vec3d &target_world) const;
    bool isGoalWithAccessor(const openvdb::Coord &current,
                            const openvdb::Vec3d &target_world,
                            openvdb::FloatGrid::ConstAccessor &occ_acc) const;
    bool rayTraceClear(const openvdb::Vec3d &sensor_world,
                       const openvdb::Vec3d &target_world) const;
    bool rayTraceClearWithAccessor(const openvdb::Vec3d &sensor_world,
                                   const openvdb::Vec3d &target_world,
                                   openvdb::FloatGrid::ConstAccessor &occ_acc) const;
    void resetPreviewProgressResults();
    void updatePreviewProgressBuckets(const LabelSearchNode *node,
                                      openvdb::FloatGrid::ConstAccessor &occ_acc);
    // Cheap geometric "stay near search anchor" bias applied on every step
    // (no FOV/LOS evaluation). Intended for tie-breaking in the bulk search.
    double computeAnchorBiasMultiplier(const openvdb::Coord &current,
                                       const openvdb::Coord &next) const;

    SensorFovConfig cfg_;
    FovClearProfile standard_profile_;
    FovClearProfile tight_profile_;
    FovClearProfileKind active_profile_kind_ = FovClearProfileKind::STANDARD;
    openvdb::Vec3d target_world_{0, 0, 0};

    // Precomputed from config
    Eigen::Matrix3d R_bs_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_bs_ = Eigen::Vector3d::Zero();
    double psi_off_ = 0.0;
    double active_inflate_rxy_ = 0.0;
    double active_inflate_rz_ = 0.0;
    double active_margin_R_ = 0.0;
    double active_safe_range_ = 0.0;
    double active_safe_min_range_ = 0.0;
    bool allow_soft_frontier_traversal_ = false;
    openvdb::Vec3d search_anchor_world_{0, 0, 0};
    bool has_search_anchor_ = false;
    double anchor_bias_away_weight_ = 0.1;
    double anchor_bias_max_multiplier_ = 1.1;
    bool view_wall_enabled_ = false;
    double view_wall_margin_ = 0.2;
    ViewWall view_wall_;  // of the last search
    bool occ_inflation_traversal_ = false;
    double occ_inflation_cost_mult_ = 20.0;
    double no_certified_search_time_ = 0.0;
    bool expand_goal_cells_ = false;

    // Startup escape corridor (non-occupied voxels along body +x)
    std::unordered_set<openvdb::Coord, CoordHash> escape_set_;
    double clearance_soft_cost_mult_ = 1.0;

    std::unordered_map<openvdb::Coord, DualLabelRecord, CoordHash> state_table_;
    std::vector<std::unique_ptr<LabelSearchNode>> search_nodes_;
    std::unordered_map<openvdb::Coord, const LabelSearchNode *, CoordHash> certified_goal_nodes_;
    std::unordered_map<openvdb::Coord, const LabelSearchNode *, CoordHash> contaminated_goal_nodes_;
    std::vector<SearchGoalCandidate> certified_goal_candidates_;
    std::vector<SearchGoalCandidate> contaminated_goal_candidates_;
    ReachLabel last_path_label_ = ReachLabel::CERTIFIED;
    GoalSearchStopReason last_goal_search_stop_reason_ = GoalSearchStopReason::NONE;
    GoalCandidatePredicate goal_candidate_predicate_;
    std::vector<openvdb::Vec3d> preview_progress_samples_;
    std::vector<double> preview_sample_progress_;
    std::vector<std::vector<SearchGoalCandidate>> preview_progress_buckets_;
    PreviewProgressStats preview_progress_stats_;
    GoalSearchStats goal_search_stats_;
};

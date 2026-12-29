// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// Grid A* over the VDB-EDT inflated occupancy map.
//
// The planner searches on integer voxel coordinates with a 26-connected
// neighbourhood, an octile-distance heuristic weighted by lambda_heu, and an
// optional wall-clock budget. Traversability, goal test, heuristic and edge
// costs are virtual hooks so the FOV / observe / connect searches can
// specialise them without touching the loop.
//
// Nodes live in a flat arena (std::vector) addressed by index; parent links
// and the open heap store indices, never pointers, so the arena may grow on
// demand without invalidating anything.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <openvdb/openvdb.h>
#include <visualization_msgs/msg/marker.hpp>

#include <vdb_edt/vdbmap.h>

#include "coord_hash.hpp"
#include "reverse_reach.hpp"

// Search configuration. Field names double as the YAML parameter names in
// the planner configs (<prefix>_astar_allocate_num, ...).
struct AstarParams
{
    int allocate_num = 1000000;    // hard cap on nodes created per search
    double tie_breaker = 1.001;    // multiplier on the heuristic to prefer deeper nodes on ties
    double lambda_heu = 1.0;       // heuristic weight (1.0 = plain A*, >1 = weighted)
    double max_search_time = 0.05; // seconds; <= 0 means unlimited
};

class Astar
{
public:
    Astar();
    virtual ~Astar();

    // The arena and the heap comparator refer to this object's storage, so
    // copies would alias each other. The planner keeps one instance per role.
    Astar(const Astar &) = delete;
    Astar &operator=(const Astar &) = delete;

    enum
    {
        PATH_FOUND = 1,
        PATH_NOT_FOUND = 2
    };

    enum class SearchFailureReason
    {
        NONE = 0,
        MAP_UNAVAILABLE,
        UNINITIALIZED,
        TIME_LIMIT,
        NODE_POOL_EXHAUSTED,
        OPEN_SET_EMPTY
    };

    void initialize(std::shared_ptr<VDBMap> &map_manager,
                    const AstarParams &params = AstarParams{});
    void reset();

    // Voxels treated as blocked in addition to the map's occupancy inflation.
    void setExtraBlockedVoxels(const std::unordered_set<openvdb::Coord, CoordHash> &blocked);
    void clearExtraBlockedVoxels();

    // Runs a fresh search. Returns PATH_FOUND or PATH_NOT_FOUND; on failure
    // getLastFailureReasonString() says why.
    int search(const openvdb::Coord &start_pt, const openvdb::Coord &end_pt);

    // Reverse refutation, for the single-goal guidance searches. With
    // forward_per_reverse = k > 0, search() also grows the set of voxels the
    // goal can be reached from (reverse_reach.hpp), one expansion for every k
    // of its own. That set running empty ends the search as OPEN_SET_EMPTY:
    // no path exists, even while the forward open set would never run empty
    // because the start can leave the observed region. The path, when there
    // is one, is the forward search's alone. 0 disables. Needs the base
    // isGoal (one target voxel) and an isBlocked that depends on the voxel
    // only.
    void setReverseRefutation(int forward_per_reverse)
    {
        reverse_ratio_ = std::max(forward_per_reverse, 0);
    }
    // True if the last search ended because the reverse set ran empty.
    bool lastSearchRefutedFromGoal() const { return refuted_from_goal_; }
    int getLastReverseExpansions() const { return reverse_reach_.expansions(); }

    std::vector<openvdb::Vec3d> getPathAstar();
    std::vector<openvdb::Coord> getVisited() const;
    double getEarlyTerminateCost() const;
    const char *getLastFailureReasonString() const;
    SearchFailureReason getLastFailureReason() const { return last_failure_reason_; }
    bool lastSearchTimedOut() const;
    int getLastExpansions() const { return expansions_; }

    // Public so the derived searches can read the configured weights.
    double lambda_heu_;
    double max_search_time_;

    // Greedy shortening of the last path against the cells this search
    // cannot enter (occupancy inflation and the extra blocked voxels for a
    // guidance search), with the line of sight of pathShortenStrict: a
    // shortcut that touches one of their grown cubes is refused.
    void pathShorten(std::vector<openvdb::Vec3d> &sparse_path_out);

    // pathShortenStrict for a given chain of voxels instead of the last
    // path. Every pair of consecutive voxels must already pass its line of
    // sight; the output then does too.
    std::vector<openvdb::Vec3d> shortenCoordsStrict(const std::vector<openvdb::Coord> &nodes) const;
    double corridorCubeGrowth() const { return corridor_cube_growth_; }

    // Greedy shortening of the last path for the optimizer. A shortcut is
    // taken only if its segment stays clear of every inflated voxel cube
    // grown by the corridor builder's cube growth, which is the condition
    // under which a convex corridor around the segment exists. Where no
    // shortcut is possible the raw steps are kept; a step of a pinch-rule
    // search already satisfies the condition.
    void pathShortenStrict(std::vector<openvdb::Vec3d> &sparse_path_out);

    // Growth (metres per face) the corridor builder applies to obstacle
    // cubes. pathShortenStrict must use the same value.
    void setCorridorCubeGrowth(double growth_m) { corridor_cube_growth_ = std::max(growth_m, 0.0); }

    visualization_msgs::msg::Marker getDebugTreeMarker(const std::string &frame_id,
                                                       int max_edges = 0) const;

    using ProgressCallback =
        std::function<void(double elapsed_s, int used_nodes, size_t open_size)>;
    void setProgressCallback(ProgressCallback cb, double interval_s = 1.0);

    // Steps taken from a voxel adjacent to occupied inflation cost this much
    // more (>= 1.0; 1.0 disables).
    void setClearanceSoftCost(double mult) { clearance_soft_cost_mult_ = std::max(mult, 1.0); }

protected:
    virtual bool isGoal(const openvdb::Coord &current, const openvdb::Coord &target) const;
    virtual double computeHeuristic(const openvdb::Coord &from, const openvdb::Coord &target) const;
    virtual bool isBlocked(int inflate_val, bool is_active) const;
    virtual bool isBlocked(const openvdb::Coord &coord, int inflate_val, bool is_active) const;
    virtual double getTraversalCostMultiplier(const openvdb::Coord &coord,
                                              int inflate_val,
                                              bool is_active) const;
    virtual double getEdgeCostMultiplier(const openvdb::Coord &current,
                                         const openvdb::Coord &next,
                                         int inflate_val,
                                         bool is_active) const;

    std::shared_ptr<VDBMap> map_manager_;
    std::vector<openvdb::Coord> path_nodes_;
    ProgressCallback progress_cb_;
    double progress_interval_s_ = 1.0;
    double clearance_soft_cost_mult_ = 1.0;
    double corridor_cube_growth_ = 0.0;

private:
    struct GridNode
    {
        openvdb::Coord ijk;
        double g = 0.0;
        double f = 0.0;
        int parent = -1; // arena index, -1 for the root
    };

    // Orders arena indices by the node's CURRENT f value. A node whose cost
    // improves is pushed again; both heap entries then see the new f.
    struct HeapOrder
    {
        const std::vector<GridNode> *nodes = nullptr;
        bool operator()(int a, int b) const noexcept
        {
            return (*nodes)[a].f > (*nodes)[b].f;
        }
    };
    using OpenHeap = std::priority_queue<int, std::vector<int>, HeapOrder>;

    static constexpr int kNoNode = -1;

    // Appends a node to the arena; returns kNoNode when the cap is reached.
    int allocNode(const openvdb::Coord &ijk, double g, double f, int parent);
    // 3-D octile distance in voxel units, scaled by the tie-breaker.
    double octileDistance(const openvdb::Coord &a, const openvdb::Coord &b) const;
    void backtrack(int end_index);
    void logStartDiagnostic(const char *reason,
                            const openvdb::Coord &start_ijk,
                            const openvdb::Coord &end_ijk,
                            openvdb::Int32Grid::ConstAccessor &inf_acc) const;

    std::vector<GridNode> nodes_;
    OpenHeap open_heap_;
    std::unordered_map<openvdb::Coord, int, CoordHash> frontier_by_coord_; // open set: coord -> arena index
    std::unordered_set<openvdb::Coord, CoordHash> expanded_;               // closed set (also holds blocked voxels)
    std::unordered_set<openvdb::Coord, CoordHash> extra_blocked_voxels_;

    ffa::ReverseReach reverse_reach_;
    int reverse_ratio_ = 0;
    bool refuted_from_goal_ = false;

    int node_cap_ = 0;
    int expansions_ = 0;
    double tie_break_ = 1.0;
    double cutoff_cost_estimate_ = 0.0;
    SearchFailureReason last_failure_reason_ = SearchFailureReason::NONE;
};

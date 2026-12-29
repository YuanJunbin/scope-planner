// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// Reverse reachability for the guidance search (Astar::search).
//
// The forward search enters a voxel v from a 26-neighbour u if v is not
// blocked and, for a diagonal step, none of the step's side cells is blocked
// (n26_edge.hpp). The source u is never tested: it is the start, which may
// lie in a blocked voxel, or a voxel that was itself entered and is
// therefore not blocked.
//
// ReverseReach grows the set R of voxels from which the goal can be reached
// under exactly that rule, starting at the goal: from v in R it adds every
// neighbour u that is not blocked (or is the start) and whose step u -> v
// has no blocked side cell. The side cells of a step are the same seen from
// either end, so one mask test around v decides it.
//
// The blocked voxels come from a finite number of observations, so they are
// bounded, and the space they leave has exactly one unbounded component.
// With no path from start to goal, the component of the start or R is
// therefore finite. The forward search alone never ends when the finite one
// is R (the goal sealed off, the start able to leave the observed region
// through unknown space); R running empty without containing the start
// proves the same "no path" in at most |R| expansions.
//
// Order: best first towards the start. The order does not change the number
// of expansions needed to run R empty; it only matters while a path exists.

#include <cmath>
#include <cstdint>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>

#include <openvdb/openvdb.h>

#include "coord_hash.hpp"
#include "n26_edge.hpp"

namespace ffa
{

class ReverseReach
{
public:
    enum class Step
    {
        CONTINUE,      // one voxel expanded, more are open
        EXHAUSTED,     // R is complete and does not contain the start: no path
        REACHED_START  // the start can reach the goal; nothing left to refute
    };

    void reset()
    {
        open_ = Open();
        if (seen_.bucket_count() > kReleaseBuckets)
        {
            decltype(seen_)().swap(seen_);
        }
        seen_.clear();
        expansions_ = 0;
        start_is_goal_ = false;
    }

    // blocked(coord) -> bool must be the forward search's own test.
    // A blocked goal can never be entered, so R is empty from the start.
    template <class BlockedFn>
    void begin(const openvdb::Coord &start, const openvdb::Coord &goal, BlockedFn &&blocked)
    {
        reset();
        start_ = start;
        start_is_goal_ = goal == start;
        if (start_is_goal_ || blocked(goal))
        {
            return;
        }
        seen_.insert(goal);
        open_.push(Entry{octile(goal, start), 0.0, goal});
    }

    // Expands one voxel of R.
    template <class BlockedFn>
    Step expandOne(BlockedFn &&blocked)
    {
        if (start_is_goal_)
        {
            return Step::REACHED_START;
        }
        if (open_.empty())
        {
            return Step::EXHAUSTED;
        }
        const Entry cur = open_.top();
        open_.pop();
        ++expansions_;

        uint32_t blocked_mask = 0;
        for (int dx = -1; dx <= 1; ++dx)
        {
            for (int dy = -1; dy <= 1; ++dy)
            {
                for (int dz = -1; dz <= 1; ++dz)
                {
                    if (dx == 0 && dy == 0 && dz == 0)
                    {
                        continue;
                    }
                    if (blocked(cur.ijk.offsetBy(dx, dy, dz)))
                    {
                        blocked_mask |= 1u << n26::index(dx, dy, dz);
                    }
                }
            }
        }

        for (int dx = -1; dx <= 1; ++dx)
        {
            for (int dy = -1; dy <= 1; ++dy)
            {
                for (int dz = -1; dz <= 1; ++dz)
                {
                    if (dx == 0 && dy == 0 && dz == 0)
                    {
                        continue;
                    }
                    const int i = n26::index(dx, dy, dz);
                    // Side cells of the step nbr -> cur, as the forward
                    // search tests them around nbr.
                    if (blocked_mask & n26::kSideMask[i])
                    {
                        continue;
                    }
                    const openvdb::Coord nbr = cur.ijk.offsetBy(dx, dy, dz);
                    if (nbr == start_)
                    {
                        return Step::REACHED_START;
                    }
                    if ((blocked_mask >> i) & 1u)
                    {
                        continue;
                    }
                    if (!seen_.insert(nbr).second)
                    {
                        continue;
                    }
                    const double g = cur.g + std::sqrt(static_cast<double>(dx * dx + dy * dy + dz * dz));
                    open_.push(Entry{g + octile(nbr, start_), g, nbr});
                }
            }
        }
        return open_.empty() ? Step::EXHAUSTED : Step::CONTINUE;
    }

    int expansions() const { return expansions_; }
    size_t reached() const { return seen_.size(); }

private:
    struct Entry
    {
        double f;
        double g;
        openvdb::Coord ijk;
    };
    struct Order
    {
        bool operator()(const Entry &a, const Entry &b) const noexcept { return a.f > b.f; }
    };
    using Open = std::priority_queue<Entry, std::vector<Entry>, Order>;

    static constexpr size_t kReleaseBuckets = 1u << 20;

    static double octile(const openvdb::Coord &a, const openvdb::Coord &b)
    {
        double d0 = std::abs(static_cast<double>(a.x() - b.x()));
        double d1 = std::abs(static_cast<double>(a.y() - b.y()));
        double d2 = std::abs(static_cast<double>(a.z() - b.z()));
        if (d0 > d1)
        {
            std::swap(d0, d1);
        }
        if (d1 > d2)
        {
            std::swap(d1, d2);
        }
        if (d0 > d1)
        {
            std::swap(d0, d1);
        }
        return std::sqrt(3.0) * d0 + std::sqrt(2.0) * (d1 - d0) + (d2 - d1);
    }

    Open open_;
    std::unordered_set<openvdb::Coord, CoordHash> seen_;
    openvdb::Coord start_;
    bool start_is_goal_ = false;
    int expansions_ = 0;
};

}  // namespace ffa

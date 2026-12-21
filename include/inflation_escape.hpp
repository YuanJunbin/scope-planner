// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// Way out of occupied inflation for a robot at rest.
//
// The planner only sends the robot to voxels outside every inflation, and it
// assumes that a voxel known to be free stays free. When a voxel near the
// resting robot turns occupied all the same, the robot's own voxel ends up
// inside occupied inflation and no search can start from it. This is outside
// what the planner guarantees; the escape below is the reaction to it.
//
// The escape is a chain of 26-connected voxels from the start to a voxel
// outside every inflation, at most `max_steps` voxels away from the start
// along each axis, with two rules:
//   - every voxel of the chain is known and not occupied;
//   - along the chain the distance to the nearest occupied voxel, measured in
//     safety boxes, never decreases: the robot is never closer to an obstacle
//     than the map change has already put it.
// Targets that keep one voxel of standoff from occupied inflation (no
// occupied-inflated voxel among their 26 neighbours) are preferred, so the
// next change of the same boundary voxel does not cover the robot again.
// Among targets of the same kind the shortest chain wins.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include <openvdb/openvdb.h>

namespace inflation_escape
{

struct Result
{
    bool found = false;
    // The voxels after the start, in order; the last one is the target.
    std::vector<openvdb::Coord> chain;
    // The target has no occupied-inflated voxel among its 26 neighbours.
    bool target_has_standoff = false;
    // Length of the chain in voxels.
    double length = 0.0;
};

// `box_distance(c)`: distance from voxel c to the nearest occupied voxel in
//   units of the safety box. A value <= 1 means c lies in occupied inflation;
//   any value > 1, +infinity included, means no occupied voxel within the box.
// `known_free(c)`: the voxel is known and not occupied.
// `inflated(c)`: the voxel carries occupancy or frontier inflation.
// `occ_inflated(c)`: the voxel carries occupancy inflation.
template <typename BoxDistanceFn, typename KnownFreeFn, typename InflatedFn, typename OccInflatedFn>
inline Result plan(const openvdb::Coord &start,
                   int max_steps,
                   BoxDistanceFn &&box_distance,
                   KnownFreeFn &&known_free,
                   InflatedFn &&inflated,
                   OccInflatedFn &&occ_inflated)
{
    Result result;
    if (max_steps <= 0)
    {
        return result;
    }

    const int side = 2 * max_steps + 1;
    const std::size_t count = static_cast<std::size_t>(side) * side * side;
    const auto index_of = [&](const openvdb::Coord &c)
    {
        const openvdb::Coord d = c - start;
        return (static_cast<std::size_t>(d.x() + max_steps) * side + static_cast<std::size_t>(d.y() + max_steps)) *
                   side +
               static_cast<std::size_t>(d.z() + max_steps);
    };
    const auto in_range = [&](const openvdb::Coord &c)
    {
        const openvdb::Coord d = c - start;
        return std::abs(d.x()) <= max_steps && std::abs(d.y()) <= max_steps && std::abs(d.z()) <= max_steps;
    };

    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kUnset = -1.0;
    std::vector<double> length(count, kInf);
    std::vector<double> clearance(count, kUnset);
    std::vector<openvdb::Coord> parent(count, start);
    std::vector<char> closed(count, 0);
    const auto clearance_of = [&](const openvdb::Coord &c)
    {
        double &v = clearance[index_of(c)];
        if (v == kUnset)
        {
            v = box_distance(c);
        }
        return v;
    };

    // Shortest chains (Euclidean, in voxels) from the start under the two rules.
    using Item = std::pair<double, std::array<int, 3>>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
    length[index_of(start)] = 0.0;
    open.push({0.0, {start.x(), start.y(), start.z()}});
    while (!open.empty())
    {
        const Item item = open.top();
        open.pop();
        const openvdb::Coord cur(item.second[0], item.second[1], item.second[2]);
        const std::size_t cur_index = index_of(cur);
        if (closed[cur_index])
        {
            continue;
        }
        closed[cur_index] = 1;
        const double cur_clearance = clearance_of(cur);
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
                    const openvdb::Coord next = cur.offsetBy(dx, dy, dz);
                    if (!in_range(next))
                    {
                        continue;
                    }
                    const std::size_t next_index = index_of(next);
                    if (closed[next_index] || !known_free(next) || clearance_of(next) < cur_clearance)
                    {
                        continue;
                    }
                    const double next_length = item.first + std::sqrt(static_cast<double>(dx * dx + dy * dy + dz * dz));
                    if (next_length < length[next_index])
                    {
                        length[next_index] = next_length;
                        parent[next_index] = cur;
                        open.push({next_length, {next.x(), next.y(), next.z()}});
                    }
                }
            }
        }
    }

    // The target: outside every inflation; with standoff before without; the
    // shortest chain among those.
    bool have_target = false;
    openvdb::Coord target = start;
    bool target_standoff = false;
    double target_length = kInf;
    for (int dx = -max_steps; dx <= max_steps; ++dx)
    {
        for (int dy = -max_steps; dy <= max_steps; ++dy)
        {
            for (int dz = -max_steps; dz <= max_steps; ++dz)
            {
                const openvdb::Coord c = start.offsetBy(dx, dy, dz);
                const double c_length = length[index_of(c)];
                if (c == start || c_length == kInf || inflated(c))
                {
                    continue;
                }
                bool standoff = true;
                for (int nx = -1; nx <= 1 && standoff; ++nx)
                {
                    for (int ny = -1; ny <= 1 && standoff; ++ny)
                    {
                        for (int nz = -1; nz <= 1 && standoff; ++nz)
                        {
                            standoff = !occ_inflated(c.offsetBy(nx, ny, nz));
                        }
                    }
                }
                const bool better = !have_target || (standoff && !target_standoff) ||
                                    (standoff == target_standoff && c_length < target_length);
                if (better)
                {
                    have_target = true;
                    target = c;
                    target_standoff = standoff;
                    target_length = c_length;
                }
            }
        }
    }
    if (!have_target)
    {
        return result;
    }

    result.found = true;
    result.target_has_standoff = target_standoff;
    result.length = target_length;
    for (openvdb::Coord c = target; !(c == start); c = parent[index_of(c)])
    {
        result.chain.push_back(c);
    }
    std::reverse(result.chain.begin(), result.chain.end());
    return result;
}

}  // namespace inflation_escape

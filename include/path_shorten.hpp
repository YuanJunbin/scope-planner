// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// Greedy line-of-sight shortening of a voxel path.
//
// Keeps the first node as anchor and extends the current shortcut while
// clear(anchor, node) holds. When it fails the previous node becomes the next
// anchor. Each output segment is therefore either a shortcut that clear()
// accepted or a single step of the input path, so an invariant that holds
// for both (input steps and accepted shortcuts) holds for every output
// segment.

#include <cstddef>
#include <vector>

namespace path_shorten
{

// Added to the obstacle cube growth in the shortener's line of sight
// (metres). A segment that exactly touches a grown cube is decided by
// rounding, and the corridor builder evaluates the same contact with
// different arithmetic. With this pad an accepted shortcut clears the
// corridor builder's cubes by at least this much, whichever way either
// rounding goes.
constexpr double kTouchPad = 1.0e-6;

template <typename Node, typename ClearFn>
inline std::vector<Node> greedy(const std::vector<Node> &nodes, ClearFn &&clear)
{
    std::vector<Node> sparse;
    if (nodes.size() < 2)
    {
        return sparse;
    }
    std::size_t anchor = 0;
    sparse.push_back(nodes[anchor]);
    for (std::size_t i = 1; i < nodes.size(); ++i)
    {
        if (i > anchor + 1 && !clear(nodes[anchor], nodes[i]))
        {
            anchor = i - 1;
            sparse.push_back(nodes[anchor]);
        }
    }
    sparse.push_back(nodes.back());
    return sparse;
}

}  // namespace path_shorten

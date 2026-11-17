// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// N26 edge admissibility (pinch rule).
//
// A straight step between 26-adjacent voxel centres lies in the closure of
// its two end cells: per axis, |p - a| <= 1/2 for the first half of the step
// and |p - b| <= 1/2 for the second. A diagonal step also touches the side
// cells around the edge or vertex it crosses. A face diagonal has 2 side
// cells and a body diagonal has 6, and the step meets them only on their
// boundary. If any side cell is inadmissible, the step squeezes through a
// zero-width pinch that no corridor of positive width can follow.
//
// So a step is admissible in a graph only if its side cells are admissible in
// the same graph, and its traversal class is the worst class among its
// target and side cells. Every side cell is a 26-neighbour of the source, so
// the rule reuses the expansion's own neighbour probes and costs one mask
// test per step.

#include <array>
#include <cstdint>

namespace n26
{

// Bit index of offset (dx, dy, dz) in [-1, 1]^3; the source itself is 13.
constexpr int index(int dx, int dy, int dz)
{
    return (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1);
}

constexpr int iabs(int v) { return v < 0 ? -v : v; }

// Side cells of step d: offsets s with s_i in {0, d_i} on every axis, other
// than the source and the target. Zero for face (axis-aligned) steps.
constexpr std::array<uint32_t, 27> makeSideMasks()
{
    std::array<uint32_t, 27> masks{};
    for (int dx = -1; dx <= 1; ++dx)
    {
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dz = -1; dz <= 1; ++dz)
            {
                uint32_t m = 0;
                for (int ax = 0; ax <= iabs(dx); ++ax)
                {
                    for (int ay = 0; ay <= iabs(dy); ++ay)
                    {
                        for (int az = 0; az <= iabs(dz); ++az)
                        {
                            const int sx = ax * dx, sy = ay * dy, sz = az * dz;
                            const bool source = sx == 0 && sy == 0 && sz == 0;
                            const bool target = sx == dx && sy == dy && sz == dz;
                            if (!source && !target)
                            {
                                m |= 1u << index(sx, sy, sz);
                            }
                        }
                    }
                }
                masks[index(dx, dy, dz)] = m;
            }
        }
    }
    return masks;
}

inline constexpr std::array<uint32_t, 27> kSideMask = makeSideMasks();

static_assert(kSideMask[index(1, 0, 0)] == 0, "face steps have no side cells");
static_assert(kSideMask[index(1, 1, 0)] == ((1u << index(1, 0, 0)) | (1u << index(0, 1, 0))),
              "face diagonal: two side cells");
static_assert(__builtin_popcount(kSideMask[index(-1, 1, -1)]) == 6, "body diagonal: six side cells");

}  // namespace n26

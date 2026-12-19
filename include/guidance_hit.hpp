// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

// First hit of a guidance polyline.
//
// The polyline is a list of voxels; each segment is the straight line
// between two voxel centres. A segment is certified when it is disjoint from
// every inflated voxel cube grown by `growth` voxels, which is the line of
// sight of the strict shortener (ffa::segmentClearOfGrownCubes). A segment
// that only touches a cube, through a face, an edge or a vertex, is not
// certified: the cube it meets first is the hit.
//
// So "no hit up to here" and "the strict shortener accepts this segment" are
// one condition, and the certified part of the polyline can be handed to the
// corridor builder as it is.

#include <cstddef>
#include <vector>

#include <openvdb/openvdb.h>
#include <vdb_edt/ray_trace_util.h>

namespace guidance_hit
{

struct Result
{
    bool hit = false;
    // Segment [seg, seg + 1] of the polyline holds the hit.
    std::size_t seg = 0;
    // The inflated voxel met first.
    openvdb::Coord cube{0, 0, 0};
    // The last voxel on the polyline before the hit. The polyline up to
    // vertex `seg`, followed by the segment to this voxel, is certified.
    // Without a hit: the last vertex.
    bool has_last_clear = false;
    openvdb::Coord last_clear{0, 0, 0};
};

// `inflated(c)`: the voxel carries occupancy or frontier inflation.
template <typename InflatedFn>
inline Result firstHit(const std::vector<openvdb::Coord> &polyline,
                       double growth,
                       InflatedFn &&inflated)
{
    Result result;
    for (std::size_t seg = 0; seg + 1 < polyline.size(); ++seg)
    {
        const openvdb::Coord &c0 = polyline[seg];
        const openvdb::Coord &c1 = polyline[seg + 1];
        openvdb::Coord cube;
        double t_hit = 0.0;
        if (!ffa::firstGrownCubeOnSegment(c0, c1, growth, inflated, cube, t_hit))
        {
            result.has_last_clear = true;
            result.last_clear = c1;
            continue;
        }

        result.hit = true;
        result.seg = seg;
        result.cube = cube;

        // Voxels the segment enters before it meets the cube, in order.
        std::vector<openvdb::Coord> before;
        double t_in = 0.0;
        ffa::traverseSegment(
            openvdb::Vec3d(c0.x(), c0.y(), c0.z()),
            openvdb::Vec3d(c1.x(), c1.y(), c1.z()),
            [&](const openvdb::Coord &v, double t_exit, bool)
            {
                if (!(t_in < t_hit))
                {
                    return false;
                }
                before.push_back(v);
                t_in = t_exit;
                return true;
            });
        // The line from c0 to the centre of such a voxel is not the segment
        // itself, so it is tested on its own; the walk goes back until one
        // passes. c0 passes whenever it is not inflated.
        for (std::size_t i = before.size(); i-- > 0;)
        {
            if (ffa::segmentClearOfGrownCubes(c0, before[i], growth, inflated))
            {
                result.has_last_clear = true;
                result.last_clear = before[i];
                return result;
            }
        }
        // c0 is inflated. For seg > 0 the previous segment would have hit
        // it; for seg == 0 the polyline has no certified part.
        result.has_last_clear = false;
        return result;
    }
    return result;
}

}  // namespace guidance_hit

// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#pragma once

#include "fov_astar.hpp"
#include "traj_optimizer/traj_optimizer.hpp"

#include <rclcpp/rclcpp.hpp>

#include <openvdb/openvdb.h>
#include <vdb_edt/vdbmap.h>

#include <functional>
#include <memory>

// Builds the visibility polytope of an observation witness q1 = (v1, psi1):
// the corridor element in which the trajectory observes the target.
//
// A voxel is visible when it is certified and its centre observes the target
// under psi1, the yaw commanded at the observation knot. The polytope is
// grown around v1 inside the visible voxels (visibility_polytope::build), so
// every voxel it meets is visible and v1 is an interior point. Nothing is
// claimed for positions between voxel centres; whether the observation
// worked is checked online by the hit point advancing.
class VisibilityCellBuilder
{
public:
    // (body position, target, profile, body yaw) -> observes the target.
    using ObservesFn = std::function<bool(const openvdb::Vec3d &,
                                          const openvdb::Vec3d &,
                                          FovClearProfileKind,
                                          double)>;

    struct Config
    {
        double roi_xy = 0.0;          // half-extent of the tested box around v1 [m]
        double roi_z = 0.0;
        double voxel_size = 0.0;
        double body_sensor_yaw = 0.0;
        double cube_growth = 0.0;     // growth of obstacle cubes, as in the motion corridor [m]
    };

    VisibilityCellBuilder(std::shared_ptr<VDBMap> map_manager,
                          Config config,
                          ObservesFn observes_fn,
                          rclcpp::Logger logger);

    // False when v1 itself is no longer visible: the search result is stale.
    bool build(const openvdb::Vec3d &witness_viewpoint,
               const openvdb::Vec3d &target_world,
               traj_optimizer::VisibilityCell &cell_out) const;

private:
    std::shared_ptr<VDBMap> map_manager_;
    Config config_;
    ObservesFn observes_fn_;
    rclcpp::Logger logger_;
};

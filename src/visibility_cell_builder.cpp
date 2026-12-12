// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#include "../include/visibility_cell_builder.hpp"

#include "traj_optimizer/geo_utils.hpp"
#include "traj_optimizer/visibility_polytope.hpp"

#include <algorithm>
#include <cmath>

namespace
{
// Gap between the seed cube and the grown cubes of the neighbouring voxels.
constexpr double kSeedGap = 1.0e-3;

double targetFacingYaw(const openvdb::Vec3d &body_world,
                       const openvdb::Vec3d &target_world,
                       double body_sensor_yaw)
{
    const double dx = target_world.x() - body_world.x();
    const double dy = target_world.y() - body_world.y();
    if (dx * dx + dy * dy <= 1.0e-12)
    {
        return 0.0;
    }
    return std::atan2(dy, dx) - body_sensor_yaw;
}
} // namespace

VisibilityCellBuilder::VisibilityCellBuilder(std::shared_ptr<VDBMap> map_manager,
                                             Config config,
                                             ObservesFn observes_fn,
                                             rclcpp::Logger logger)
    : map_manager_(std::move(map_manager)),
      config_(config),
      observes_fn_(std::move(observes_fn)),
      logger_(std::move(logger))
{
}

bool VisibilityCellBuilder::build(const openvdb::Vec3d &witness_viewpoint,
                                  const openvdb::Vec3d &target_world,
                                  traj_optimizer::VisibilityCell &cell_out) const
{
    cell_out = traj_optimizer::VisibilityCell{};

    if (!map_manager_ || !observes_fn_ || config_.voxel_size <= 0.0)
    {
        return false;
    }
    const auto tf = map_manager_->get_grid_transform();
    if (!tf)
    {
        return false;
    }

    // Search, preview windows and arrival checks all certify under STANDARD.
    const FovClearProfileKind profile_kind = FovClearProfileKind::STANDARD;

    const openvdb::Coord witness_coord =
        openvdb::Coord::round(tf->worldToIndex(witness_viewpoint));
    const openvdb::Vec3d witness_world = tf->indexToWorld(witness_coord);
    const double psi = targetFacingYaw(witness_world, target_world, config_.body_sensor_yaw);

    const int roi_xy = std::max(1, static_cast<int>(std::ceil(config_.roi_xy / config_.voxel_size)));
    const int roi_z = std::max(1, static_cast<int>(std::ceil(config_.roi_z / config_.voxel_size)));

    visibility_polytope::VoxelBox visible;
    const Eigen::Vector3i witness(witness_coord.x(), witness_coord.y(), witness_coord.z());
    visible.lo = witness - Eigen::Vector3i(roi_xy, roi_xy, roi_z);
    visible.hi = witness + Eigen::Vector3i(roi_xy, roi_xy, roi_z);
    visible.flag.assign(static_cast<size_t>(visible.dims().prod()), 0);

    size_t visible_count = 0;
    Eigen::Vector3i c;
    for (c.z() = visible.lo.z(); c.z() <= visible.hi.z(); ++c.z())
    {
        for (c.y() = visible.lo.y(); c.y() <= visible.hi.y(); ++c.y())
        {
            for (c.x() = visible.lo.x(); c.x() <= visible.hi.x(); ++c.x())
            {
                const openvdb::Vec3d body_world = tf->indexToWorld(openvdb::Coord(c.x(), c.y(), c.z()));
                const Eigen::Vector3d body(body_world.x(), body_world.y(), body_world.z());
                float logodds = 0.0f;
                if (!map_manager_->query_log_odds_at_world(body, logodds) || logodds > 0.0f)
                {
                    continue;
                }
                int inflate_val = 0;
                if (map_manager_->query_is_inflated_at_world(body, inflate_val) && inflate_val > 0)
                {
                    continue;
                }
                if (observes_fn_(body_world, target_world, profile_kind, psi))
                {
                    visible.flag[visible.index(c)] = 1;
                    ++visible_count;
                }
            }
        }
    }

    if (!visible.at(witness))
    {
        RCLCPP_WARN(logger_,
                    "[Local][VisCell] witness viewpoint [%.2f, %.2f, %.2f] is not locally visible under chosen profile",
                    witness_viewpoint.x(), witness_viewpoint.y(), witness_viewpoint.z());
        return false;
    }

    // Index space (voxel units), then to the world frame: x_w = s x_i + o.
    const double s = config_.voxel_size;
    const double growth = std::max(config_.cube_growth, 0.0) / s;
    const double seed_gap = kSeedGap / s;
    Eigen::MatrixX4d hpoly;
    visibility_polytope::VoxelBox component;
    if (!visibility_polytope::build(visible, witness, growth, seed_gap, hpoly, &component))
    {
        RCLCPP_ERROR(logger_,
                     "[Local][VisCell] no polytope around the visible witness [%.2f, %.2f, %.2f]",
                     witness_viewpoint.x(), witness_viewpoint.y(), witness_viewpoint.z());
        return false;
    }
    const openvdb::Vec3d o = tf->indexToWorld(openvdb::Coord(0, 0, 0));
    hpoly.rightCols<1>() = s * hpoly.rightCols<1>() - hpoly.leftCols<3>() * Eigen::Vector3d(o.x(), o.y(), o.z());

    cell_out.hpoly = hpoly;
    cell_out.witness = Eigen::Vector3d(witness_world.x(), witness_world.y(), witness_world.z());
    cell_out.witness_half = (0.5 - growth - seed_gap) * s;
    cell_out.target = Eigen::Vector3d(target_world.x(), target_world.y(), target_world.z());
    cell_out.certified_yaw = psi;
    cell_out.valid = true;

    Eigen::Matrix3Xd verts;
    Eigen::Vector3d extent = Eigen::Vector3d::Zero();
    if (geo_utils::enumerateVs(hpoly, verts) && verts.cols() > 0)
    {
        extent = verts.rowwise().maxCoeff() - verts.rowwise().minCoeff();
    }
    size_t component_count = 0;
    for (const uint8_t f : component.flag)
    {
        component_count += f ? 1 : 0;
    }
    RCLCPP_INFO(logger_,
                "[Local][VisCell] polytope around witness [%.2f, %.2f, %.2f] | extent %.2f x %.2f x %.2f m, "
                "%ld faces | visible voxels %zu (component %zu)",
                witness_viewpoint.x(), witness_viewpoint.y(), witness_viewpoint.z(),
                extent.x(), extent.y(), extent.z(), static_cast<long>(hpoly.rows()),
                visible_count, component_count);
    return true;
}

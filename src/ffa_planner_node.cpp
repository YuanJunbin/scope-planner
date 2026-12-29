// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Carnegie Mellon University

#include "../include/ffa_planner_node.hpp"
#include "../include/certified_diag.hpp"
#include "../include/guidance_hit.hpp"
#include "../include/inflation_escape.hpp"
#include "../include/path_shorten.hpp"
#include <vdb_edt/ray_trace_util.h>
#include "../include/vis_tools.hpp"
#include "../include/visibility_cell_builder.hpp"

#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <type_traits>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/filter.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/create_timer_ros.h>



namespace
{
Eigen::Vector3d worldDirection(const openvdb::Vec3d &from,
                               const openvdb::Vec3d &to)
{
    Eigen::Vector3d dir(to.x() - from.x(), to.y() - from.y(), to.z() - from.z());
    const double norm = dir.norm();
    if (norm > 1.0e-6)
    {
        return (dir / norm).eval();
    }
    return Eigen::Vector3d::Zero();
}

traj_optimizer::BoundaryState makeBoundaryState(const openvdb::Vec3d &pos,
                                                const Eigen::Vector3d &vel = Eigen::Vector3d::Zero(),
                                                const Eigen::Vector3d &acc = Eigen::Vector3d::Zero())
{
    traj_optimizer::BoundaryState out;
    out.pos = Eigen::Vector3d(pos.x(), pos.y(), pos.z());
    out.vel = vel;
    out.acc = acc;
    return out;
}

double durationToSeconds(const builtin_interfaces::msg::Duration &duration)
{
    return static_cast<double>(duration.sec) +
           static_cast<double>(duration.nanosec) * 1.0e-9;
}

bool stampIsZero(const builtin_interfaces::msg::Time &stamp)
{
    return stamp.sec == 0 && stamp.nanosec == 0;
}

bool stampsEqual(const builtin_interfaces::msg::Time &a,
                 const builtin_interfaces::msg::Time &b)
{
    return a.sec == b.sec && a.nanosec == b.nanosec;
}

} // namespace

// Status -> String helpers

const char *FFAPlannerNode::globalStatusStr(GlobalStatus s)
{
    switch (s)
    {
    case GlobalStatus::IDLE:
        return "GLOBAL_IDLE";
    case GlobalStatus::PLANNING:
        return "GLOBAL_PLANNING";
    case GlobalStatus::READY:
        return "GLOBAL_READY";
    }
    return "UNKNOWN";
}

const char *FFAPlannerNode::localStatusStr(LocalStatus s)
{
    switch (s)
    {
    case LocalStatus::IDLE:
        return "LOCAL_IDLE";
    case LocalStatus::NAVIGATING:
        return "LOCAL_NAVIGATING";
    case LocalStatus::RECOVERY:
        return "LOCAL_RECOVERY";
    }
    return "UNKNOWN";
}

const char *FFAPlannerNode::subgoalTypeStr(SubgoalType t)
{
    switch (t)
    {
    case SubgoalType::ROOT_GOAL:
        return "ROOT_GOAL";
    case SubgoalType::FOV_CLEAR:
        return "FOV_CLEAR";
    case SubgoalType::OBSERVE_UNKNOWN:
        return "OBSERVE_UNKNOWN";
    }
    return "UNKNOWN";
}

// Construction & Destruction

FFAPlannerNode::FFAPlannerNode()
{
    node_handle_ = std::make_shared<rclcpp::Node>("ffa_plan_node");
    initialize();
}

FFAPlannerNode::~FFAPlannerNode()
{
    shutdown_.store(true);
    {
        std::lock_guard<std::mutex> lk(global_cv_mtx_);
    }
    global_cv_.notify_all();
    if (global_thread_.joinable())
    {
        global_thread_.join();
    }
}

void FFAPlannerNode::initialize()
{
    // TF
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(node_handle_->get_clock());
    tf_buffer_->setCreateTimerInterface(
        std::make_shared<tf2_ros::CreateTimerROS>(
            node_handle_->get_node_base_interface(),
            node_handle_->get_node_timers_interface()));
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, node_handle_);

    // VDB Map
    map_manager_ = std::make_shared<VDBMap>(node_handle_, tf_buffer_, tf_listener_);
    RCLCPP_INFO(node_handle_->get_logger(), "Initialized VDB grids");

    // Parameters (must come before planner init)
    setup_parameters();


    traj_optimizer_ = std::make_unique<traj_optimizer::TrajOptimizer>();
    if (!traj_optimizer_->initialize(node_handle_, map_manager_))
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "Trajectory optimizer failed to initialize; debug visualization disabled");
        traj_optimizer_.reset();
    }

    // A* Planners
    AstarParams gp;
    gp.allocate_num = global_astar_allocate_num_;
    gp.max_search_time = global_astar_max_search_time_;
    gp.lambda_heu = global_astar_lambda_heu_;
    global_astar_.initialize(map_manager_, gp);
    subgoal_guidance_astar_.initialize(map_manager_, gp);
    global_astar_.setReverseRefutation(guidance_reverse_refute_ratio_);
    subgoal_guidance_astar_.setReverseRefutation(guidance_reverse_refute_ratio_);
    // The guidance A*s run with an unlimited budget by design (exhaustion of
    // G_opt is the machine-checkable infeasibility certificate), so a sealed
    // target means a multi-second flood: report progress + a decimated
    // debug-tree snapshot every second instead of going silent.
    global_astar_.setProgressCallback(
        [this](double elapsed_s, int used_nodes, size_t open_size)
        {
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Global] guidance A* still searching: %.1f s, closed %d, open %zu",
                        elapsed_s, used_nodes, open_size);
            auto tree_mk = global_astar_.getDebugTreeMarker(world_frame_id_, 60000);
            tree_mk.header.stamp = node_handle_->now();
            publishDebugTreeVis(tree_mk, DebugTreeKind::GUIDANCE, VisLayer::ROOT);
        },
        1.0);
    subgoal_guidance_astar_.setProgressCallback(
        [this](double elapsed_s, int used_nodes, size_t open_size)
        {
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Subgoal] guidance A* still searching: %.1f s, closed %d, open %zu",
                        elapsed_s, used_nodes, open_size);
            auto tree_mk = subgoal_guidance_astar_.getDebugTreeMarker(world_frame_id_, 60000);
            tree_mk.header.stamp = node_handle_->now();
            publishDebugTreeVis(tree_mk, DebugTreeKind::GUIDANCE, VisLayer::SUBGOAL);
        },
        1.0);

    AstarParams lfp;
    lfp.allocate_num = fov_astar_allocate_num_;
    lfp.max_search_time = fov_astar_max_search_time_;
    lfp.lambda_heu = fov_astar_lambda_heu_;
    fov_astar_.initialize(map_manager_, lfp);
    fov_astar_.setFovConfig(fov_cfg_);
    fov_astar_.setClearProfile(FovClearProfileKind::STANDARD, fov_standard_profile_);
    fov_astar_.setClearProfile(FovClearProfileKind::TIGHT, fov_tight_profile_);
    fov_astar_.setActiveClearProfile(FovClearProfileKind::STANDARD);
    fov_astar_.setAnchorBias(anchor_bias_away_weight_, anchor_bias_max_multiplier_);

    AstarParams obp;
    obp.allocate_num = observe_astar_allocate_num_;
    obp.max_search_time = observe_astar_max_search_time_;
    obp.lambda_heu = observe_astar_lambda_heu_;
    observe_astar_.initialize(map_manager_, obp);
    observe_astar_.setFovConfig(fov_cfg_);
    observe_astar_.setAnchorBias(anchor_bias_away_weight_, anchor_bias_max_multiplier_);
    observe_astar_.setOccShellSkipVoxels(observe_graze_skip_vox_);
    // The observe search always looks for viewpoints of one unknown voxel, so
    // its wall and traversal mode are fixed. The FOV search also serves the
    // preview plan and sets them per call (buildTargetCentricFovPlan).
    observe_astar_.setViewWall(view_wall_enable_, view_wall_margin_);
    // Without the wall the search domain is unbounded and cannot run empty.
    observe_astar_.setNoCandidateSearchTime(view_wall_enable_ ? observe_astar_no_candidate_search_time_ : 0.0);
    observe_astar_.setOccInflationTraversal(occ_inflation_traversal_, occ_inflation_cost_multiplier_);
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Init] viewpoint search: view wall %s (margin %.2f m), occupancy-inflation traversal %s (cost x%.1f), goal cells %s",
                view_wall_enable_ ? "ON" : "off", view_wall_margin_,
                occ_inflation_traversal_ ? "ON" : "off", occ_inflation_cost_multiplier_,
                fov_expand_goal_cells_ ? "expanded" : "not expanded");

    AstarParams cap;
    cap.allocate_num = connect_astar_allocate_num_;
    cap.max_search_time = connect_astar_max_search_time_;
    cap.lambda_heu = connect_astar_lambda_heu_;
    connect_astar_.initialize(map_manager_, cap);

    if (diag_candidate_exhaust_)
    {
        AstarParams dp;
        dp.allocate_num = 1000;  // the labelled searches keep their own nodes
        dp.max_search_time = diag_candidate_exhaust_cap_s_;
        dp.lambda_heu = fov_astar_lambda_heu_;
        diag_fov_astar_.initialize(map_manager_, dp);
        diag_fov_astar_.setFovConfig(fov_cfg_);
        diag_fov_astar_.setClearProfile(FovClearProfileKind::STANDARD, fov_standard_profile_);
        diag_fov_astar_.setClearProfile(FovClearProfileKind::TIGHT, fov_tight_profile_);
        diag_fov_astar_.setActiveClearProfile(FovClearProfileKind::STANDARD);
        diag_fov_astar_.setAnchorBias(anchor_bias_away_weight_, anchor_bias_max_multiplier_);
        diag_fov_astar_.setClearanceSoftCost(clearance_soft_cost_multiplier_);
        diag_fov_astar_.setViewWall(true, view_wall_margin_);
        diag_fov_astar_.setOccInflationTraversal(occ_inflation_traversal_, occ_inflation_cost_multiplier_);
        diag_fov_astar_.setExpandGoalCells(fov_expand_goal_cells_);

        dp.lambda_heu = observe_astar_lambda_heu_;
        diag_observe_astar_.initialize(map_manager_, dp);
        diag_observe_astar_.setFovConfig(fov_cfg_);
        diag_observe_astar_.setAnchorBias(anchor_bias_away_weight_, anchor_bias_max_multiplier_);
        diag_observe_astar_.setOccShellSkipVoxels(observe_graze_skip_vox_);
        diag_observe_astar_.setClearanceSoftCost(clearance_soft_cost_multiplier_);
        diag_observe_astar_.setViewWall(true, view_wall_margin_);
        diag_observe_astar_.setOccInflationTraversal(occ_inflation_traversal_, occ_inflation_cost_multiplier_);
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[ExhDiag] candidate-exhaustion diagnostic ON (cap %.1f s per search, wall margin %.2f m)",
                    diag_candidate_exhaust_cap_s_, view_wall_margin_);
    }

    // Soft standoff from occ-inflated space on the geometry-shaping searches
    // (fov/observe/connect). Guidance A*s stay at 1.0: their result is
    // topological and the unlimited floods must stay cheap per node.
    fov_astar_.setClearanceSoftCost(clearance_soft_cost_multiplier_);
    observe_astar_.setClearanceSoftCost(clearance_soft_cost_multiplier_);
    connect_astar_.setClearanceSoftCost(clearance_soft_cost_multiplier_);

    // The strict shortener and the corridor builder must agree on the
    // obstacle cubes.
    const double cube_growth = traj_optimizer_ ? traj_optimizer_->obstacleCubeGrowth() : 0.0;
    fov_astar_.setCorridorCubeGrowth(cube_growth);
    observe_astar_.setCorridorCubeGrowth(cube_growth);
    connect_astar_.setCorridorCubeGrowth(cube_growth);
    // The guidance shortcuts use the same line of sight, against occupancy
    // inflation only.
    global_astar_.setCorridorCubeGrowth(cube_growth);
    subgoal_guidance_astar_.setCorridorCubeGrowth(cube_growth);

    occlusion_analyzer_.initialize(node_handle_, map_manager_, fov_cfg_, world_frame_id_);

    RCLCPP_INFO(node_handle_->get_logger(),
                "Global A*: pool=%d, time_limit=%.3fs | FOV A*: pool=%d, time_limit=%.3fs | "
                "Observe A*: pool=%d, time_limit=%.3fs | Connect A*: pool=%d, time_limit=%.3fs",
                global_astar_allocate_num_, global_astar_max_search_time_,
                fov_astar_allocate_num_, fov_astar_max_search_time_,
                observe_astar_allocate_num_, observe_astar_max_search_time_,
                connect_astar_allocate_num_, connect_astar_max_search_time_);

    // Callback Groups
    cbg_local_ = node_handle_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    cbg_subs_ = node_handle_->create_callback_group(rclcpp::CallbackGroupType::Reentrant);

    // Subscriptions
    rclcpp::SubscriptionOptions sub_opt;
    sub_opt.callback_group = cbg_subs_;

    sub_tracking_point_ = node_handle_->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/tracking_point", rclcpp::QoS(10),
        std::bind(&FFAPlannerNode::tracking_point_callback, this, std::placeholders::_1),
        sub_opt);

    sub_tracking_point_state_ = node_handle_->create_subscription<pid_path_tracker::msg::TrackingPointState>(
        "/tracking_point_state", rclcpp::QoS(10),
        std::bind(&FFAPlannerNode::tracking_point_state_callback, this, std::placeholders::_1),
        sub_opt);

    rclcpp::QoS goal_qos(10);
    goal_qos.reliable();
    goal_qos.transient_local();
    sub_goal_pose_ = node_handle_->create_subscription<geometry_msgs::msg::Pose>(
        "/goal_point", goal_qos,
        std::bind(&FFAPlannerNode::goal_pose_callback, this, std::placeholders::_1),
        sub_opt);

    // Publishers
    pub_guidance_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/guidance_path_astar_vis", 10);
    pub_guidance_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/guidance_path_short_vis", 10);
    pub_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/astar_debug_tree", 10);
    pub_trajectory_ = node_handle_->create_publisher<trajectory_msgs::msg::MultiDOFJointTrajectory>(
        "/cmd_trajectory", 10);
    pub_safe_edge_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/safe_edge_vis", 10);
    pub_fov_viewpoint_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/fov_viewpoint_vis", 10);
    pub_fov_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/fov_path_astar_vis", 10);
    pub_fov_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/fov_path_short_vis", 10);
    pub_fov_candidate_set_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/fov_candidate_set_vis", 10);
    pub_fov_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/fov_debug_tree", 10);
    pub_observe_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/observe_debug_tree", 10);
    pub_observe_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/observe_path_astar_vis", 10);
    pub_observe_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/observe_path_short_vis", 10);
    pub_observe_candidate_set_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/observe_candidate_set_vis", 10);
    pub_observe_frustum_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/observe_frustum_vis", 10);
    pub_connect_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/connect_debug_tree", 10);
    pub_connect_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/connect_path_astar_vis", 10);
    pub_connect_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/connect_path_short_vis", 10);
    pub_fov_frustum_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/fov_frustum_vis", 10);
    pub_subgoal_guidance_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_guidance_path_astar_vis", 10);
    pub_subgoal_guidance_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_guidance_path_short_vis", 10);
    pub_subgoal_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/subgoal_guidance_debug_tree", 10);
    pub_subgoal_safe_edge_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_safe_edge_vis", 10);
    pub_subgoal_fov_viewpoint_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_fov_viewpoint_vis", 10);
    pub_subgoal_fov_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_fov_path_astar_vis", 10);
    pub_subgoal_fov_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_fov_path_short_vis", 10);
    pub_subgoal_fov_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/subgoal_fov_debug_tree", 10);
    pub_subgoal_observe_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/subgoal_observe_debug_tree", 10);
    pub_subgoal_observe_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_observe_path_astar_vis", 10);
    pub_subgoal_observe_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_observe_path_short_vis", 10);
    pub_subgoal_connect_debug_tree_ = node_handle_->create_publisher<visualization_msgs::msg::Marker>(
        "/subgoal_connect_debug_tree", 10);
    pub_subgoal_connect_path_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_connect_path_astar_vis", 10);
    pub_subgoal_connect_short_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_connect_path_short_vis", 10);
    pub_subgoal_fov_frustum_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/subgoal_fov_frustum_vis", 10);
    pub_traj_optimizer_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/traj_optimizer_path_vis", 10);
    pub_traj_sfc_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/traj_optimizer_sfc_vis", 10);
    pub_lookahead_vis_ = node_handle_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/lookahead_point_vis", 10);

    // Local timer
    local_timer_ = rclcpp::create_timer(
        node_handle_, node_handle_->get_clock(),
        rclcpp::Duration::from_seconds(local_timer_period_),
        std::bind(&FFAPlannerNode::localTimerCallback, this),
        cbg_local_);

    // Goal-reach status heartbeat (0 in-progress / 1 reached / 2 failed), 2 s.
    pub_goal_reach_status_ = node_handle_->create_publisher<std_msgs::msg::Int8>(
        "/goal_reach_status", 10);
    goal_reach_status_timer_ = rclcpp::create_timer(
        node_handle_, node_handle_->get_clock(),
        rclcpp::Duration::from_seconds(2.0),
        std::bind(&FFAPlannerNode::goalReachStatusTimerCallback, this),
        cbg_local_);

    // Global planner thread (sleeps until woken by goal or replan request)
    global_thread_ = std::thread(&FFAPlannerNode::globalPlannerLoop, this);

    RCLCPP_INFO(node_handle_->get_logger(),
                "FFAPlannerNode ready.  Global: event-driven thread  |  Local: %.1f Hz",
                1.0 / local_timer_period_);
}

void FFAPlannerNode::setup_parameters()
{
    auto log = node_handle_->get_logger();

    auto to_str = [](const auto &v) -> std::string
    {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::string>)
        {
            return v;
        }
        else if constexpr (std::is_same_v<T, bool>)
        {
            return v ? "true" : "false";
        }
        else
        {
            return std::to_string(v);
        }
    };

    auto param_set = [&](std::string_view name, const auto &def, auto &out)
    {
        using T = std::decay_t<decltype(out)>;
        const std::string key{name};
        T val{};

        if (!node_handle_->has_parameter(key))
        {
            val = node_handle_->template declare_parameter<T>(key, static_cast<T>(def));
        }
        else
        {
            node_handle_->get_parameter(key, val);
        }
        out = val;

        if (val == static_cast<T>(def))
        {
            RCLCPP_INFO(log, "  %s = %s (default)", key.c_str(), to_str(val).c_str());
        }
        else
        {
            RCLCPP_INFO(log, "  %s = %s (config)", key.c_str(), to_str(val).c_str());
        }
    };

    RCLCPP_INFO(log, "Loading parameters");

    param_set("world_frame_id", "map", world_frame_id_);
    param_set("robot_frame_id", "base_link", robot_frame_id_);
    param_set("vox_size", 0.2, voxel_size_);
    param_set("vis_debug_tree", false, vis_debug_tree_);
    param_set("vis_fov_debug_tree", false, vis_fov_debug_tree_);
    param_set("diag_candidate_exhaust", false, diag_candidate_exhaust_);
    param_set("diag_candidate_exhaust_cap_s", 3.0, diag_candidate_exhaust_cap_s_);
    param_set("diag_candidate_exhaust_max", 60, diag_candidate_exhaust_max_);
    param_set("view_wall_enable", true, view_wall_enable_);
    param_set("view_wall_margin", 0.2, view_wall_margin_);
    param_set("occ_inflation_traversal", true, occ_inflation_traversal_);
    param_set("occ_inflation_cost_multiplier", 20.0, occ_inflation_cost_multiplier_);
    param_set("vis_traj_optimizer", true, vis_traj_optimizer_);

    param_set("local_timer_period", 0.5, local_timer_period_);
    param_set("continuation_horizon", 1.0, continuation_horizon_);
    param_set("continuation_dt", 0.1, continuation_dt_);

    param_set("global_astar_allocate_num", 300000000, global_astar_allocate_num_);
    param_set("global_astar_max_search_time", 0.0, global_astar_max_search_time_);
    param_set("global_astar_lambda_heu", 1.0, global_astar_lambda_heu_);
    param_set("guidance_reverse_refute_ratio", 4, guidance_reverse_refute_ratio_);
    param_set("clearance_soft_cost_multiplier", 1.0, clearance_soft_cost_multiplier_);
    param_set("inflation_escape_max_steps", 3, inflation_escape_max_steps_);

    param_set("body_sensor_x", 0.1, fov_cfg_.body_x);
    param_set("body_sensor_y", 0.0, fov_cfg_.body_y);
    param_set("body_sensor_z", 0.0, fov_cfg_.body_z);
    param_set("body_sensor_roll", 0.0, fov_cfg_.body_roll);
    param_set("body_sensor_pitch", 0.0, fov_cfg_.body_pitch);
    param_set("body_sensor_yaw", 0.0, fov_cfg_.body_yaw);
    param_set("fov_theta_u", 0.3, fov_cfg_.theta_u);
    param_set("fov_theta_d", -0.3, fov_cfg_.theta_d);
    param_set("fov_min_range", 0.5, fov_cfg_.fov_min_range);
    param_set("observe_min_range", 0.5, fov_cfg_.observe_min_range);
    param_set("soft_frontier_cost_multiplier", 3.0, fov_cfg_.soft_frontier_cost_multiplier);
    param_set("anchor_bias_away_weight", 0.1, anchor_bias_away_weight_);
    param_set("anchor_bias_max_multiplier", 1.1, anchor_bias_max_multiplier_);

    double sensor_range = 10.0, safe_rxy = 0.6, safe_rz = 0.2;
    double fov_range = -1.0;
    param_set("sensor_range", 10.0, sensor_range);
    param_set("fov_range", -1.0, fov_range);
    param_set("safe_robot_radius_xy", 0.6, safe_rxy);
    param_set("safe_robot_height_z", 0.2, safe_rz);
    param_set("tight_additional_radius_xy", 0.0, tight_additional_radius_xy_);
    param_set("tight_additional_height_z", 0.0, tight_additional_height_z_);
    fov_cfg_.range = (fov_range > 0.0) ? fov_range : sensor_range;
    fov_standard_profile_.inflate_rxy = safe_rxy;
    fov_standard_profile_.inflate_rz = safe_rz;
    fov_tight_profile_.inflate_rxy = safe_rxy + std::max(0.0, tight_additional_radius_xy_);
    fov_tight_profile_.inflate_rz = safe_rz + std::max(0.0, tight_additional_height_z_);


    param_set("fov_astar_allocate_num", 500000, fov_astar_allocate_num_);
    param_set("fov_astar_max_search_time", 0.1, fov_astar_max_search_time_);
    param_set("fov_astar_no_certified_search_time", 0.5, fov_astar_no_certified_search_time_);
    param_set("fov_expand_goal_cells", true, fov_expand_goal_cells_);
    param_set("fov_astar_lambda_heu", 2.0, fov_astar_lambda_heu_);

    param_set("observe_astar_allocate_num", 500000, observe_astar_allocate_num_);
    param_set("observe_astar_max_search_time", 0.2, observe_astar_max_search_time_);
    param_set("observe_astar_no_candidate_search_time", 1.0, observe_astar_no_candidate_search_time_);
    param_set("observe_astar_lambda_heu", 2.0, observe_astar_lambda_heu_);

    param_set("connect_astar_allocate_num", 500000, connect_astar_allocate_num_);
    param_set("connect_astar_max_search_time", 0.2, connect_astar_max_search_time_);
    param_set("replan_guidance_on_hit_cleared", false, replan_guidance_on_hit_cleared_);
    param_set("connect_astar_lambda_heu", 1.0, connect_astar_lambda_heu_);
    param_set("preview_connect_max_search_time", 0.05, preview_connect_max_search_time_);

    param_set("interpolate_step", 0.2, interpolate_step_);
    param_set("cruise_speed", 1.0, cruise_speed_);
    // FFA-search ablation: bypass the SFC trajectory optimizer entirely and
    // publish the searched waypoint path via the constant-cruise-speed linear
    // interpolator (the optimizer's own fallback) — the same densify style the
    // baselines use. Search/FSM/yaw semantics are untouched.
    param_set("ffa_disable_traj_opt", false, disable_traj_opt_);
    param_set("viewpoint_reach_tol", 0.5, viewpoint_reach_tol_);
    param_set("fov_stitch_lookahead_dist", 1.5, fov_stitch_lookahead_dist_);
    param_set("visibility_cell_roi_xy", 1.5, visibility_cell_roi_xy_);
    param_set("visibility_cell_roi_z", 0.8, visibility_cell_roi_z_);
    // Azimuth half-FOV bound used only by fixed-yaw validation; <=0 falls
    // back to theta_u (conservative when horizontal FOV >= vertical FOV).
    param_set("fov_theta_h", -1.0, fov_theta_h_);

    // Observe-phase failsafe (arrived at observe viewpoint but the locked
    // unknown was not resolved). See handleObserveDwell.
    param_set("observe_dwell_map_updates", 3, observe_dwell_map_updates_);
    param_set("observe_arrival_max_ticks", 10, observe_arrival_max_ticks_);
    param_set("observe_resume_budget", 0.2, observe_resume_budget_);
    param_set("observe_graze_penalty_vox", 5.0, observe_graze_penalty_vox_);
    param_set("observe_graze_skip_vox", 2, observe_graze_skip_vox_);

    param_set("lookahead_buffer_time_s", 0.2, lookahead_buffer_time_s_);
    // true = anchor lookahead to tracker-reported progress (real-robot fix,
    // fc93f2c); false = benchmark-era wall-clock schedule.
    param_set("lookahead_progress_driven", true, lookahead_progress_driven_);
    param_set("tp_divergence_threshold_m", 0.5, tp_divergence_threshold_m_);
}

rclcpp::Node::SharedPtr FFAPlannerNode::get_node_handle() const
{
    return node_handle_;
}

// TF Helper

bool FFAPlannerNode::getRobotPose(Eigen::Vector3d &pos_out, double &yaw_out) const
{
    try
    {
        auto ts = tf_buffer_->lookupTransform(world_frame_id_, robot_frame_id_, rclcpp::Time(0));

        pos_out.x() = ts.transform.translation.x;
        pos_out.y() = ts.transform.translation.y;
        pos_out.z() = ts.transform.translation.z;

        tf2::Quaternion q;
        tf2::fromMsg(ts.transform.rotation, q);
        q.normalize();
        double roll, pitch;
        tf2::Matrix3x3(q).getRPY(roll, pitch, yaw_out);

        return true;
    }
    catch (tf2::TransformException &ex)
    {
        RCLCPP_ERROR_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 3000,
                              "Robot TF not available: %s", ex.what());
        return false;
    }
}

// Preferred planning start: lookahead if available, else current TF.
// We keep the logic deliberately simple (no staleness / divergence checks)
// so it's easy to reason about. The only fallback case in practice is the
// very first plan after startup, before any trajectory has been published.
bool FFAPlannerNode::getPlanStartState(Eigen::Vector3d &pos, double &yaw, LookaheadState *used) const
{
    const LookaheadState s = getLookaheadState();
    if (used != nullptr)
    {
        *used = s;
    }
    if (s.valid)
    {
        pos = s.pos;
        // Wrap to (-pi, pi]. The lookahead cache stores yaw as a monotonically
        // unwrapped, possibly drifting accumulator (good for sampling
        // continuity inside one trajectory). Leaking that drift into a new
        // plan's start-yaw boundary lets gcopter's unwrapAngleNear(start,
        // target) pick a multi-turn equivalence class for `target` — the
        // optimizer then commands an extra ~2pi rotation. Normalizing here
        // keeps every new plan's start in the same frame as freshly computed
        // target yaws (atan2 outputs).
        yaw = wrapToPi(s.yaw);
        return true;
    }

    RCLCPP_WARN_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                         "[Lookahead] cache not yet valid, falling back to TF "
                         "(expected only on first plan after startup)");
    const bool ok = getRobotPose(pos, yaw);
    if (ok)
    {
        yaw = wrapToPi(yaw);
    }
    return ok;
}

// State Reset

void FFAPlannerNode::resetLocalPlanState()
{
    needs_escape_corridor_ = true;
    occlusion_analyzer_.reset();
    deactivateStitchMonitoring();
    startup_escape_completed_ = false;
    startup_escape_traj_active_ = false;
    startup_escape_endpoint_ = openvdb::Vec3d(0, 0, 0);
    inflation_escape_active_ = false;
    // NOTE: we intentionally do NOT invalidate last_published_traj_ on new
    // goals. The robot is still physically tracking the old trajectory for
    // ~0.1-0.3s after replan is requested, so the cached lookahead point
    // (a short buffer ahead of now) remains a valid, absolute-safe start
    // for the next search. needs_escape_corridor_ still flips true so the
    // first plan after each reset allows frontier-traversal near start.
    resetSubgoalChain();
    resetRefutationState();
    global_guidance_budget_scale_.store(1.0);
    subgoal_guidance_budget_scale_.store(1.0);
    goal_connect_budget_scale_.store(1.0);
    observe_connect_budget_scale_.store(1.0);
    slow_plan_brake_requested_ = false;
    rest_hold_active_ = false;
}

void FFAPlannerNode::resetRefutationState()
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    child_failures_by_context_.clear();
    carried_root_memory_ = ffa::RefutationMemory{};
    has_carried_root_memory_ = false;
    if (root_subgoal_)
    {
        clearRefutationStateRecursive(*root_subgoal_);
    }
}

void FFAPlannerNode::clearRefutationStateRecursive(SubgoalNode &node)
{
    node.clearRejections();
    if (node.child)
    {
        clearRefutationStateRecursive(*node.child);
    }
}

void FFAPlannerNode::resetSubgoalChain(bool keep_root_memory)
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    if (!keep_root_memory)
    {
        carried_root_memory_ = ffa::RefutationMemory{};
        has_carried_root_memory_ = false;
    }
    else if (root_subgoal_ && root_subgoal_->hasRejections())
    {
        carried_root_memory_ = static_cast<const ffa::RefutationMemory &>(*root_subgoal_);
        has_carried_root_memory_ = true;
    }
    root_subgoal_.reset();
    next_subgoal_id_ = 1;
    child_failures_by_context_.clear(); // node ids restart, so do the counts
    clearSubgoalVisualization();
}


FFAPlannerNode::SubgoalNode *FFAPlannerNode::ensureRootSubgoal()
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    if (!root_subgoal_)
    {
        root_subgoal_ = std::make_unique<SubgoalNode>();
        root_subgoal_->node_id = next_subgoal_id_++;
        root_subgoal_->type = SubgoalType::ROOT_GOAL;
        root_subgoal_->status = SubgoalStatus::ACTIVE;
        if (has_carried_root_memory_)
        {
            static_cast<ffa::RefutationMemory &>(*root_subgoal_) = std::move(carried_root_memory_);
            carried_root_memory_ = ffa::RefutationMemory{};
            has_carried_root_memory_ = false;
        }
    }

    return root_subgoal_.get();
}

void FFAPlannerNode::refreshRootSubgoalGoal()
{
    SubgoalNode *root = ensureRootSubgoal();
    std::lock_guard<std::mutex> lk(goal_mtx_);
    root->anchor_point = openvdb::Vec3d(curr_goal_xyz_.x(), curr_goal_xyz_.y(), curr_goal_xyz_.z());
    root->goal_pos = root->anchor_point;
    root->goal_yaw = curr_goal_yaw_;
}

bool FFAPlannerNode::refreshRootSubgoalGuidance()
{
    SubgoalNode *root = ensureRootSubgoal();

    std::shared_lock<std::shared_mutex> lk(guidance_path_mtx_);
    if (shared_guidance_path_short_.empty())
    {
        root->guidance_path_raw.clear();
        root->guidance_path_short.clear();
        return false;
    }

    updateNodeGuidance(*root, shared_guidance_path_, shared_guidance_path_short_);
    return true;
}

// The guidance of `leaf` is certified all the way to its target, yet the
// connect search from the plan start did not return a path to that target.
// Nothing is published; the robot stays on what it has committed to and the
// search is repeated on the next tick.
//   - cut by its time limit: nothing is concluded, the next search of this
//     kind gets twice the time;
//   - anything else (in particular an open set that ran empty): the certified
//     region no longer connects the plan start to a target that was reached
//     through it. That contradicts the map model.
// PLACEHOLDER for the second case: it is only reported and retried. It
// belongs with the handling of certified voxels that turn uncertified.
void FFAPlannerNode::holdOnGoalConnectFailure(const SubgoalNode &leaf,
                                              const openvdb::Coord &plan_start_ijk,
                                              const openvdb::Coord &goal_ijk,
                                              double conn_ms,
                                              Astar::SearchFailureReason reason,
                                              const char *reason_str,
                                              int expansions,
                                              const char *chain_failure)
{
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Vec3d start_w = tf->indexToWorld(plan_start_ijk);
    const openvdb::Vec3d goal_w = tf->indexToWorld(goal_ijk);

    if (reason == Astar::SearchFailureReason::TIME_LIMIT)
    {
        const double scale = std::min(goal_connect_budget_scale_.load() * 2.0, 1024.0);
        goal_connect_budget_scale_.store(scale);
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Local] Connect search from [%.2f, %.2f, %.2f] to the target [%.2f, %.2f, %.2f] of %s "
                    "node %llu cut by its time limit (%.1f ms, %d expansions), and the certified guidance "
                    "could not be joined (%s): nothing is concluded and nothing is published; the next "
                    "search gets %.2f s",
                    start_w.x(), start_w.y(), start_w.z(), goal_w.x(), goal_w.y(), goal_w.z(),
                    subgoalTypeStr(leaf.type), static_cast<unsigned long long>(leaf.node_id),
                    conn_ms, expansions, chain_failure,
                    connect_astar_max_search_time_ * scale);
        requestBrakeForSlowPlanning("connect search to the target cut by its time limit");
        return;
    }

    RCLCPP_ERROR_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                          "[Local][Anomaly] No certified path from the plan start [%.2f, %.2f, %.2f] "
                          "(strict-free %d) to the target [%.2f, %.2f, %.2f] (strict-free %d) of %s node "
                          "%llu, although its guidance is certified to the end | connect %s, %.1f ms, %d "
                          "expansions | joining the certified guidance: %s | nothing is published; "
                          "holding and searching again",
                          start_w.x(), start_w.y(), start_w.z(), isStrictFreeVoxel(plan_start_ijk) ? 1 : 0,
                          goal_w.x(), goal_w.y(), goal_w.z(), isStrictFreeVoxel(goal_ijk) ? 1 : 0,
                          subgoalTypeStr(leaf.type), static_cast<unsigned long long>(leaf.node_id),
                          reason_str, conn_ms, expansions, chain_failure);
}

FFAPlannerNode::GuidanceOutcome FFAPlannerNode::classifyGuidanceFailure(
    const Astar &astar, std::atomic<double> &budget_scale, const char *who)
{
    const Astar::SearchFailureReason reason = astar.getLastFailureReason();
    if (reason == Astar::SearchFailureReason::OPEN_SET_EMPTY)
    {
        return GuidanceOutcome::NO_PATH;
    }
    if (reason == Astar::SearchFailureReason::NODE_POOL_EXHAUSTED ||
        (reason == Astar::SearchFailureReason::TIME_LIMIT &&
         budget_scale.load() >= kMaxGuidanceBudgetScale))
    {
        return GuidanceOutcome::OUT_OF_BUDGET;
    }
    if (reason == Astar::SearchFailureReason::TIME_LIMIT)
    {
        const double scale = std::min(budget_scale.load() * 2.0, kMaxGuidanceBudgetScale);
        budget_scale.store(scale);
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[%s] Guidance search cut by its time limit after %d expansions: nothing is "
                    "concluded from it; the next search gets %.1f s",
                    who, astar.getLastExpansions(), global_astar_max_search_time_ * scale);
    }
    else
    {
        RCLCPP_ERROR(node_handle_->get_logger(),
                     "[%s] Guidance search stopped without a result (%s, %d expansions): nothing is "
                     "concluded from it",
                     who, astar.getLastFailureReasonString(), astar.getLastExpansions());
    }
    return GuidanceOutcome::UNDECIDED;
}

void FFAPlannerNode::giveUpGoalOutOfBudget(const char *who, const Astar &astar)
{
    RCLCPP_ERROR(node_handle_->get_logger(),
                 "[%s] Guidance search stopped without a result (%s, %d expansions) on the largest budget "
                 "there is (%d nodes, %.0f s): the region the optimistic search can enter is larger than "
                 "that, so repeating the search decides nothing. Giving up the goal. This is NOT a proof "
                 "that the goal is unreachable",
                 who, astar.getLastFailureReasonString(), astar.getLastExpansions(),
                 global_astar_allocate_num_, global_astar_max_search_time_ * kMaxGuidanceBudgetScale);
    goal_reach_status_.store(GoalReachStatus::FAILED);
    global_status_.store(GlobalStatus::IDLE);
}

FFAPlannerNode::GuidanceOutcome FFAPlannerNode::planGuidanceToSubgoal(SubgoalNode &node,
                                                                      const Eigen::Vector3d &robot_pos)
{
    openvdb::math::Transform::ConstPtr grid_tf = map_manager_->get_grid_transform();
    openvdb::Coord start_ijk = openvdb::Coord::round(
        grid_tf->worldToIndex(openvdb::Vec3d(robot_pos.x(), robot_pos.y(), robot_pos.z())));
    // Subgoal guidance starts at the node's own creation-time lookahead (or
    // the start of its last blocked replan), NOT the parent's a(h): a
    // boundary-hugging origin makes the child's first march step re-hit the
    // same frontier pocket and chain grandchildren (take-025 class). Falls
    // back to the live plan start when that origin was invalidated by map
    // updates.
    if (node.has_guidance_origin &&
        isStrictFreeVoxel(node.guidance_origin_ijk))
    {
        start_ijk = node.guidance_origin_ijk;
    }
    openvdb::Coord goal_ijk = openvdb::Coord::round(grid_tf->worldToIndex(node.goal_pos));

    // Same pre-check as the global guidance: a target voxel inside occupied
    // inflation is not part of G_opt, so no path to it exists, and the search
    // would flood the space around it without ever running empty. A viewpoint
    // chosen while its surroundings were unknown ends up here once the
    // surface next to it has been observed.
    {
        int goal_inflate_val = 0;
        const bool goal_active = map_manager_->query_is_inflated_at_index(goal_ijk, goal_inflate_val);
        if (goal_active && (goal_inflate_val % VDBMap::FRONTIER_INFLATION_DELTA) > 0)
        {
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Subgoal] Target [%.2f, %.2f, %.2f] of node %llu lies inside occupied inflation: "
                        "no guidance path exists",
                        node.goal_pos.x(), node.goal_pos.y(), node.goal_pos.z(),
                        static_cast<unsigned long long>(node.node_id));
            node.guidance_path_raw.clear();
            node.guidance_path_short.clear();
            return GuidanceOutcome::NO_PATH;
        }
    }

    auto blocked = buildGuidanceBlockedSet(node);
    blocked.erase(start_ijk);
    subgoal_guidance_astar_.setExtraBlockedVoxels(blocked);
    subgoal_guidance_astar_.reset();
    if (global_astar_max_search_time_ > 0.0)
    {
        subgoal_guidance_astar_.max_search_time_ =
            global_astar_max_search_time_ * subgoal_guidance_budget_scale_.load();
    }
    const auto sg_t0 = std::chrono::steady_clock::now();
    const int sg_result = subgoal_guidance_astar_.search(start_ijk, goal_ijk);
    if (diag_candidate_exhaust_)
    {
        const double sg_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - sg_t0)
                                 .count();
        const openvdb::Vec3d sw = grid_tf->indexToWorld(start_ijk);
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[GuideDiag] node %lu %s | %s | %.1f ms, %d expansions | blocked %zu | "
                    "from [%.2f, %.2f, %.2f] to [%.2f, %.2f, %.2f]",
                    static_cast<unsigned long>(node.node_id),
                    sg_result == Astar::PATH_FOUND ? "found" : "FAILED",
                    sg_result == Astar::PATH_FOUND ? "-" : subgoal_guidance_astar_.getLastFailureReasonString(),
                    sg_ms, subgoal_guidance_astar_.getLastExpansions(), blocked.size(),
                    sw.x(), sw.y(), sw.z(),
                    node.goal_pos.x(), node.goal_pos.y(), node.goal_pos.z());
    }
    if (sg_result != Astar::PATH_FOUND)
    {
        const GuidanceOutcome outcome =
            classifyGuidanceFailure(subgoal_guidance_astar_, subgoal_guidance_budget_scale_, "Subgoal");
        if (outcome == GuidanceOutcome::UNDECIDED)
        {
            requestBrakeForSlowPlanning("subgoal guidance search cut by its time limit");
        }
        else if (outcome == GuidanceOutcome::OUT_OF_BUDGET)
        {
            // The local loop leaves NAVIGATING on its next tick.
            giveUpGoalOutOfBudget("Subgoal", subgoal_guidance_astar_);
        }
        subgoal_guidance_astar_.clearExtraBlockedVoxels();
        node.guidance_path_raw.clear();
        node.guidance_path_short.clear();
        return outcome;
    }

    std::vector<openvdb::Vec3d> raw = subgoal_guidance_astar_.getPathAstar();
    std::vector<openvdb::Vec3d> shortened;
    subgoal_guidance_astar_.pathShorten(shortened);
    subgoal_guidance_astar_.clearExtraBlockedVoxels();
    if (shortened.empty())
    {
        shortened = raw;
    }

    updateNodeGuidance(node, raw, shortened);
    node.has_guidance_progress_floor = false;
    node.guidance_progress_floor = openvdb::Vec3d(0, 0, 0);
    clearSubgoalVisualization();
    publishGuidancePathVis(node.guidance_path_raw, node.guidance_path_short, VisLayer::SUBGOAL);
    if (vis_debug_tree_)
    {
        auto tree_mk = subgoal_guidance_astar_.getDebugTreeMarker(world_frame_id_);
        tree_mk.header.stamp = node_handle_->now();
        publishDebugTreeVis(tree_mk, DebugTreeKind::GUIDANCE, VisLayer::SUBGOAL);
    }
    return GuidanceOutcome::FOUND;
}

void FFAPlannerNode::updateNodeGuidance(SubgoalNode &node,
                                        const std::vector<openvdb::Vec3d> &raw_path,
                                        const std::vector<openvdb::Vec3d> &short_path)
{
    node.guidance_path_raw = raw_path;
    node.guidance_path_short = short_path;
}

void FFAPlannerNode::clearNodeExecutionState(SubgoalNode &node)
{
    node.has_active_plan = false;
    node.has_preview_plan = false;
    node.active_viewpoint = openvdb::Vec3d(0, 0, 0);
    node.active_anchor_seed = openvdb::Vec3d(0, 0, 0);
    node.active_plan_hit_point = openvdb::Vec3d(0, 0, 0);
    clearActivePlanHitSearchStart(node);
    node.active_target_yaw = 0.0;
    node.goal_traj_published = false;
    node.status = SubgoalStatus::ACTIVE;
    node.has_receding_preview_state = false;
    node.preview_next_anchor_seed = openvdb::Vec3d(0, 0, 0);
    node.preview_next_anchor_yaw = 0.0;
    node.active_anchor_progress = PreviewProgressWindow{};
    node.next_anchor_progress = PreviewProgressWindow{};
    node.last_anchor_hitpoint = HitpointKey{};
    node.has_last_anchor_hitpoint = false;
    node.at_viewpoint_for_anchor = false;
    releaseObserveLock(node);
    deactivateStitchMonitoring();
}

void FFAPlannerNode::setActivePlanHitFromSafeEdge(SubgoalNode &node,
                                                  const SafeEdgeHitResult &hit)
{
    node.active_plan_hit_point = hit.hit_pt;
    // Certification is monotone (observation never regresses): a strict-free
    // search start, once established for this context, stays valid. A hit
    // marched from the trimmed guidance suffix can legitimately carry no
    // strict-free prefix (hit at idx 0 with the progress floor advanced into
    // the contested tail); in that case KEEP the previously certified start
    // instead of clearing it — clearing would strand the observe phase with
    // no search seed (defer livelock).
    if (hit.has_search_start)
    {
        node.active_plan_has_search_start = true;
        node.active_plan_search_start_ijk = hit.search_start_ijk;
        node.active_plan_search_start_world = hit.search_start_world;
        node.has_certified_guidance_start = true;
        node.certified_guidance_start_ijk = hit.search_start_ijk;
        node.certified_guidance_start_world = hit.search_start_world;
    }
}

void FFAPlannerNode::clearActivePlanHitSearchStart(SubgoalNode &node)
{
    node.active_plan_has_search_start = false;
    node.active_plan_search_start_ijk = openvdb::Coord(0, 0, 0);
    node.active_plan_search_start_world = openvdb::Vec3d(0, 0, 0);
}

FFAPlannerNode::SubgoalNode *FFAPlannerNode::createOrUpdateChildSubgoal(
    SubgoalNode &parent,
    SubgoalType type,
    const openvdb::Vec3d &anchor_point,
    const openvdb::Vec3d &goal_pos,
    double goal_yaw)
{
    clearNodeExecutionState(parent);

    if (!parent.child || parent.child->type != type)
    {
        parent.child = std::make_unique<SubgoalNode>();
        parent.child->node_id = next_subgoal_id_++;
        parent.child->type = type;
    }

    SubgoalNode *child = parent.child.get();
    child->status = SubgoalStatus::ACTIVE;
    child->anchor_point = anchor_point;
    child->goal_pos = goal_pos;
    child->goal_yaw = goal_yaw;
    {
        const HitpointKey anchor = canonicalizeHitpoint(anchor_point);
        std::size_t held_viewpoints = 0;
        std::size_t held_hitpoints = 0;
        {
            std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
            const auto held = parent.pending_no_good_by_hitpoint.find(anchor);
            if (held != parent.pending_no_good_by_hitpoint.end())
            {
                held_viewpoints = held->second.rejected_viewpoint_voxels.size();
                held_hitpoints = held->second.exhausted_hitpoints.size();
            }
            child->inheritFrom(parent, anchor);
        }
        if (held_viewpoints + held_hitpoints > 0)
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Refute] Child node %llu for hitpoint [%d,%d,%d] of context node %llu starts with "
                        "what was found for that hitpoint before: %zu rejected viewpoints, %zu exhausted "
                        "hitpoints",
                        static_cast<unsigned long long>(child->node_id),
                        anchor.coord.x(), anchor.coord.y(), anchor.coord.z(),
                        static_cast<unsigned long long>(parent.node_id),
                        held_viewpoints, held_hitpoints);
        }
    }
    clearNodeExecutionState(*child);
    child->assigned_has_search_start = false;
    child->assigned_search_start_ijk = openvdb::Coord(0, 0, 0);
    child->assigned_search_start_world = openvdb::Vec3d(0, 0, 0);
    child->assigned_has_unknown = false;
    child->assigned_unknown = openvdb::Coord(0, 0, 0);
    child->assigned_unknown_hitpoint = HitpointKey{};
    child->direct_clear_tried.clear();
    child->has_certified_guidance_start = false;
    child->certified_guidance_start_ijk = openvdb::Coord(0, 0, 0);
    child->certified_guidance_start_world = openvdb::Vec3d(0, 0, 0);
    child->has_guidance_progress_floor = false;
    child->guidance_progress_floor = openvdb::Vec3d(0, 0, 0);
    child->child.reset();
    return child;
}

void FFAPlannerNode::pruneSubgoalChildren(SubgoalNode &node)
{
    if (node.child)
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Subgoal] Pruning child chain under node %llu (%s)",
                    static_cast<unsigned long long>(node.node_id), subgoalTypeStr(node.type));
        clearSubgoalVisualization();
    }
    node.child.reset();
}

bool FFAPlannerNode::pruneSubgoalNodeById(SubgoalNode &node, uint64_t node_id)
{
    if (!node.child)
    {
        return false;
    }

    if (node.child->node_id == node_id)
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Subgoal] Removing node %llu under parent %llu (%s -> %s)",
                    static_cast<unsigned long long>(node_id),
                    static_cast<unsigned long long>(node.node_id),
                    subgoalTypeStr(node.type),
                    subgoalTypeStr(node.child->type));
        clearSubgoalVisualization();
        node.child.reset();
        return true;
    }

    return pruneSubgoalNodeById(*node.child, node_id);
}

FFAPlannerNode::SubgoalNode *
FFAPlannerNode::findParentSubgoalByChildId(SubgoalNode &node, uint64_t child_id)
{
    if (!node.child)
    {
        return nullptr;
    }

    if (node.child->node_id == child_id)
    {
        return &node;
    }

    return findParentSubgoalByChildId(*node.child, child_id);
}

FFAPlannerNode::SubgoalNode *FFAPlannerNode::getDeepestActiveSubgoal()
{
    SubgoalNode *node = root_subgoal_.get();
    SubgoalNode *leaf = node;

    while (node)
    {
        if (node->status == SubgoalStatus::ACTIVE ||
            node->status == SubgoalStatus::EXECUTING)
        {
            leaf = node;
        }
        node = node->child.get();
    }

    return leaf;
}

// Subscription Callbacks

void FFAPlannerNode::tracking_point_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
{
    std::unique_lock<std::shared_mutex> lk(tp_mtx_);
    has_tracking_point_ = true;
    current_tracking_point_ = *msg;
}

void FFAPlannerNode::tracking_point_state_callback(
    const pid_path_tracker::msg::TrackingPointState::SharedPtr msg)
{
    const double tp_time = durationToSeconds(msg->time_from_start);
    {
        std::lock_guard<std::mutex> slk(stitch_monitor_mtx_);
        if (stitch_monitoring_active_ && !stitch_vp1_reached_ &&
            stampsEqual(msg->trajectory_stamp, stitch_monitored_trajectory_stamp_))
        {
            if (tp_time + 1.0e-3 >= stitch_monitored_anchor_time_)
            {
                stitch_vp1_reached_ = true;
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Stitch] Tracking point reached vp1 milestone at t=%.2fs on traj stamp %d.%09u",
                            tp_time,
                            msg->trajectory_stamp.sec,
                            msg->trajectory_stamp.nanosec);
            }
        }
    }

    const Eigen::Vector3d tp_pos(msg->pose.pose.position.x,
                                 msg->pose.pose.position.y,
                                 msg->pose.pose.position.z);
    refreshLookaheadFromTracking(node_handle_->now(), tp_pos, tp_time,
                                 msg->trajectory_stamp);
}

void FFAPlannerNode::activateStitchMonitoring(const builtin_interfaces::msg::Time &trajectory_stamp,
                                              double anchor_time)
{
    if (stampIsZero(trajectory_stamp) || !std::isfinite(anchor_time) || anchor_time < 0.0)
    {
        std::lock_guard<std::mutex> lk(stitch_monitor_mtx_);
        stitch_monitoring_active_ = false;
        stitch_monitored_trajectory_stamp_ = builtin_interfaces::msg::Time{};
        stitch_monitored_anchor_time_ = 0.0;
        stitch_vp1_reached_ = false;
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Stitch] refusing to arm vp1 monitoring: invalid handle "
                    "(trajectory_stamp=%d.%09u anchor_time=%.3f)",
                    trajectory_stamp.sec, trajectory_stamp.nanosec, anchor_time);
        return;
    }

    std::lock_guard<std::mutex> lk(stitch_monitor_mtx_);
    stitch_monitoring_active_ = true;
    stitch_monitored_trajectory_stamp_ = trajectory_stamp;
    stitch_monitored_anchor_time_ = anchor_time;
    stitch_vp1_reached_ = anchor_time <= 1.0e-3;
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Stitch] Armed vp1 monitoring on traj stamp %d.%09u at t=%.2fs%s",
                trajectory_stamp.sec, trajectory_stamp.nanosec, anchor_time,
                stitch_vp1_reached_ ? " (already reached)" : "");
}

void FFAPlannerNode::deactivateStitchMonitoring()
{
    std::lock_guard<std::mutex> lk(stitch_monitor_mtx_);
    stitch_monitoring_active_ = false;
    stitch_monitored_trajectory_stamp_ = builtin_interfaces::msg::Time{};
    stitch_monitored_anchor_time_ = 0.0;
    stitch_vp1_reached_ = false;
}

void FFAPlannerNode::goal_pose_callback(const geometry_msgs::msg::Pose::SharedPtr msg)
{
    Eigen::Vector3d goal_pos(msg->position.x, msg->position.y, msg->position.z);
    double goal_yaw = 0.0;
    {
        std::lock_guard<std::mutex> lk(goal_mtx_);
        curr_goal_xyz_ = goal_pos;

        tf2::Quaternion q;
        tf2::fromMsg(msg->orientation, q);
        q.normalize();
        double roll, pitch;
        tf2::Matrix3x3(q).getRPY(roll, pitch, goal_yaw);
        curr_goal_yaw_ = goal_yaw;
    }


    has_new_goal_.store(true);
    goal_reach_status_.store(GoalReachStatus::IN_PROGRESS);
    resetLocalPlanState();

    RCLCPP_INFO(node_handle_->get_logger(),
                "[Goal] Received: [%.2f, %.2f, %.2f]  yaw=%.2f",
                msg->position.x, msg->position.y, msg->position.z, curr_goal_yaw_);

    wakeGlobalPlanner();
}

// Wake the global planner thread from its CV wait

void FFAPlannerNode::wakeGlobalPlanner()
{
    {
        std::lock_guard<std::mutex> lk(global_cv_mtx_);
    }
    global_cv_.notify_one();
}

// Fixed-interval heartbeat of the current goal-reach state on /goal_reach_status.
void FFAPlannerNode::goalReachStatusTimerCallback()
{
    std_msgs::msg::Int8 msg;
    msg.data = static_cast<int8_t>(goal_reach_status_.load());
    pub_goal_reach_status_->publish(msg);
}

// Global Planner Thread
// Sleeps until woken by new goal or replan request, runs A*, then goes back to sleep.

void FFAPlannerNode::globalPlannerLoop()
{
    RCLCPP_INFO(node_handle_->get_logger(), "[Global] Thread started, waiting for events");

    while (!shutdown_.load())
    {
        // Sleep until signalled
        {
            std::unique_lock<std::mutex> lk(global_cv_mtx_);
            global_cv_.wait(lk, [this]()
                            { return shutdown_.load() || has_new_goal_.load() || need_global_replan_.load(); });
        }

        if (shutdown_.load())
        {
            break;
        }

        // Consume flags
        bool new_goal = has_new_goal_.exchange(false);
        bool replan = need_global_replan_.exchange(false);
        std::optional<openvdb::Coord> start_override;
        {
            std::lock_guard<std::mutex> lk(global_cv_mtx_);
            if (!new_goal && replan)
            {
                start_override = pending_global_replan_start_override_;
            }
            pending_global_replan_start_override_.reset();
        }

        if (!new_goal && !replan)
        {
            continue;
        }

        GlobalStatus prev = global_status_.load();
        global_status_.store(GlobalStatus::PLANNING);

        if (new_goal)
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Global] %s -> PLANNING (new goal)", globalStatusStr(prev));
        }
        else
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Global] %s -> PLANNING (local requested replan)", globalStatusStr(prev));
        }

        // Plan start pose — prefers the cached lookahead point (a short
        // buffer ahead on the currently executing traj) so new plans stitch
        // smoothly onto what the controller is already following. Falls back
        // to TF when no trajectory has been published yet. Retries on
        // transient failure instead of dropping the task (the flags have
        // already been consumed above).
        Eigen::Vector3d start_pos;
        double start_yaw = 0.0;
        if (start_override)
        {
            openvdb::math::Transform::ConstPtr grid_tf = map_manager_->get_grid_transform();
            const openvdb::Vec3d start_world = grid_tf->indexToWorld(*start_override);
            start_pos = Eigen::Vector3d(start_world.x(), start_world.y(), start_world.z());
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Global] Using virtual guidance start [%d,%d,%d] -> [%.2f, %.2f, %.2f]",
                        start_override->x(), start_override->y(), start_override->z(),
                        start_pos.x(), start_pos.y(), start_pos.z());
        }
        else
        {
            // From where the robot is (the plan start), not from the a(h) of
            // an earlier hit: the robot may have left that point long ago,
            // and guidance that does not start at the robot cannot be
            // followed from it.
            LookaheadState global_start_la;
            if (!getPlanStartState(start_pos, start_yaw, &global_start_la))
            {
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Global] plan-start pose not ready, will retry...");
                if (new_goal)
                {
                    has_new_goal_.store(true);
                }
                if (replan)
                {
                    need_global_replan_.store(true);
                }
                global_status_.store(GlobalStatus::IDLE);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }
            // Start where the local replans do: the end of the executing
            // plan's committed segment, when it has one.
            std::lock_guard<std::mutex> lock(committed_end_mtx_);
            if (committed_end_valid_ && committed_end_traj_id_ == global_start_la.traj_id)
            {
                start_pos = committed_end_;
            }
        }

        Eigen::Vector3d goal;
        {
            std::lock_guard<std::mutex> lk(goal_mtx_);
            goal = curr_goal_xyz_;
        }

        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Global] Planning  start=[%.2f, %.2f, %.2f]  goal=[%.2f, %.2f, %.2f]",
                    start_pos.x(), start_pos.y(), start_pos.z(),
                    goal.x(), goal.y(), goal.z());

        openvdb::math::Transform::ConstPtr grid_tf = map_manager_->get_grid_transform();
        openvdb::Vec3d s_w(start_pos.x(), start_pos.y(), start_pos.z());
        openvdb::Vec3d g_w(goal.x(), goal.y(), goal.z());
        openvdb::Coord s_ijk(openvdb::Coord::round(grid_tf->worldToIndex(s_w)));
        openvdb::Coord g_ijk(openvdb::Coord::round(grid_tf->worldToIndex(g_w)));

        // Goal pre-check: a goal voxel inside occupied inflation is unreachable
        // in G_opt by definition, and the guidance A* would otherwise flood the
        // (unbounded) unknown space until its budget runs out. Frontier
        // inflation and unknown are fine (optimistic target). No snapping:
        // fail plainly so the cause is visible.
        {
            int goal_inflate_val = 0;
            const bool goal_active =
                map_manager_->query_is_inflated_at_index(g_ijk, goal_inflate_val);
            const bool goal_in_occ =
                goal_active && (goal_inflate_val % VDBMap::FRONTIER_INFLATION_DELTA) > 0;
            if (goal_in_occ)
            {
                RCLCPP_ERROR(node_handle_->get_logger(),
                             "[Global] Goal [%.2f, %.2f, %.2f] (ijk %d,%d,%d) lies inside occupied "
                             "inflation; unreachable, returning to IDLE",
                             goal.x(), goal.y(), goal.z(), g_ijk.x(), g_ijk.y(), g_ijk.z());
                goal_reach_status_.store(GoalReachStatus::FAILED);
                global_status_.store(GlobalStatus::IDLE);
                continue;
            }
        }

        std::unordered_set<openvdb::Coord, CoordHash> blocked;
        {
            std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
            if (root_subgoal_)
            {
                blocked = root_subgoal_->exhaustedBlockedSet();
            }
            else if (has_carried_root_memory_)
            {
                blocked = carried_root_memory_.exhaustedBlockedSet();
            }
        }
        blocked.erase(s_ijk);
        if (!blocked.empty())
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Global] Guidance avoids %zu exhausted hitpoint voxels of the root context",
                        blocked.size());
        }
        global_astar_.setExtraBlockedVoxels(blocked);

        // A search cut by its time limit decides nothing. Repeat it with a
        // doubled limit until it finds a path or runs its open set empty
        // (unless a new goal arrives meanwhile).
        int result = Astar::PATH_NOT_FOUND;
        double elapsed_ms = 0.0;
        GuidanceOutcome outcome = GuidanceOutcome::UNDECIDED;
        while (true)
        {
            global_astar_.reset();
            if (global_astar_max_search_time_ > 0.0)
            {
                global_astar_.max_search_time_ =
                    global_astar_max_search_time_ * global_guidance_budget_scale_.load();
            }
            const auto t0 = std::chrono::steady_clock::now();
            result = global_astar_.search(s_ijk, g_ijk);
            elapsed_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
            if (result == Astar::PATH_FOUND)
            {
                outcome = GuidanceOutcome::FOUND;
                break;
            }
            outcome = classifyGuidanceFailure(global_astar_, global_guidance_budget_scale_, "Global");
            if (outcome != GuidanceOutcome::UNDECIDED || !global_astar_.lastSearchTimedOut() ||
                shutdown_.load() || has_new_goal_.load())
            {
                break;
            }
        }

        if (outcome == GuidanceOutcome::FOUND)
        {
            std::vector<openvdb::Vec3d> raw = global_astar_.getPathAstar();
            std::vector<openvdb::Vec3d> shortened;
            global_astar_.pathShorten(shortened);
            global_astar_.clearExtraBlockedVoxels();

            // Degenerate success: start cell == goal cell, so the shortened path
            // is empty and there is nothing to navigate. The robot is already at
            // the goal -> mark reached and go IDLE. Going READY here instead would
            // livelock the local planner flipping NAVIGATING<->IDLE forever on an
            // empty guidance path.
            if (shortened.empty())
            {
                {
                    std::unique_lock<std::shared_mutex> lk(guidance_path_mtx_);
                    shared_guidance_path_.clear();
                    shared_guidance_path_short_.clear();
                }
                goal_reach_status_.store(GoalReachStatus::REACHED);
                global_status_.store(GlobalStatus::IDLE);
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Global] Start already at goal (%.3f ms, A* %zu pts); marking reached",
                            elapsed_ms, raw.size());
                continue;
            }

            {
                std::unique_lock<std::shared_mutex> lk(guidance_path_mtx_);
                shared_guidance_path_ = raw;
                shared_guidance_path_short_ = shortened;
            }

            global_status_.store(GlobalStatus::READY);

            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Global] Planning took %.3f ms  (A* %zu pts, short %zu pts)",
                        elapsed_ms, raw.size(), shortened.size());

            publishGuidancePathVis(raw, shortened, VisLayer::ROOT);
            if (vis_debug_tree_)
            {
                auto tree_mk = global_astar_.getDebugTreeMarker(world_frame_id_);
                tree_mk.header.stamp = node_handle_->now();
                publishDebugTreeVis(tree_mk, DebugTreeKind::GUIDANCE, VisLayer::ROOT);
            }
        }
        else if (outcome == GuidanceOutcome::OUT_OF_BUDGET)
        {
            global_astar_.clearExtraBlockedVoxels();
            giveUpGoalOutOfBudget("Global", global_astar_);
        }
        else if (outcome == GuidanceOutcome::UNDECIDED)
        {
            // Not a proof that the goal is unreachable, so it is not reported
            // as one. The search is requested again; a new goal takes over.
            global_astar_.clearExtraBlockedVoxels();
            global_status_.store(GlobalStatus::IDLE);
            if (!shutdown_.load() && !has_new_goal_.load())
            {
                RCLCPP_ERROR(node_handle_->get_logger(),
                             "[Global] Guidance search undecided (%s, %.1f ms); the goal is NOT "
                             "reported unreachable, searching again in 2 s",
                             global_astar_.getLastFailureReasonString(), elapsed_ms);
                std::this_thread::sleep_for(std::chrono::seconds(2));
                need_global_replan_.store(true);
            }
        }
        else
        {
            global_astar_.clearExtraBlockedVoxels();
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Global] No path found (%.1f ms), returning to IDLE", elapsed_ms);
            // A goal we were actively pursuing is unreachable (e.g. occupied).
            // Fires on the initial plan AND on execution-time replans, since a
            // replan that can no longer find a path means the goal is lost.
            goal_reach_status_.store(GoalReachStatus::FAILED);
            global_status_.store(GlobalStatus::IDLE);
        }
    }

    RCLCPP_INFO(node_handle_->get_logger(), "[Global] Thread exiting");
}

// Local Timer
// IDLE -[guidance ready]-> NAVIGATING -[stuck/occluded]-> RECOVERY

void FFAPlannerNode::localTimerCallback()
{
    LocalStatus ls = local_status_.load();
    GlobalStatus gs = global_status_.load();

    switch (ls)
    {
    case LocalStatus::IDLE:
    {
        if (gs == GlobalStatus::READY)
        {
            refreshRootSubgoalGoal();
            refreshRootSubgoalGuidance();
            local_status_.store(LocalStatus::NAVIGATING);
            clearNodeExecutionState(*ensureRootSubgoal());
            RCLCPP_INFO(node_handle_->get_logger(), "[Local] IDLE -> NAVIGATING");
        }
        else
        {
            RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 3000,
                                 "[Local] IDLE, hovering  (Global: %s)", globalStatusStr(gs));
        }
        break;
    }

    case LocalStatus::NAVIGATING:
    {
        if (gs != GlobalStatus::READY)
        {
            local_status_.store(LocalStatus::IDLE);
            // The goal is unchanged here (a new goal resets the chain and the
            // rejection memory in its own handler), so what the root context
            // has refuted so far stays valid for the replan.
            resetSubgoalChain(true);
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Local] NAVIGATING -> IDLE (guidance path lost, Global: %s)",
                        globalStatusStr(gs));
            break;
        }

        refreshRootSubgoalGoal();
        if (!refreshRootSubgoalGuidance())
        {
            // Completeness backstop: a root-level guidance failure while
            // rejection memory is present may be caused by stale no-goods.
            // Reset the memory once (rate-limited) and retry on the next
            // tick; a repeated failure with empty memory falls through to
            // IDLE as before.
            const double now_sec = node_handle_->get_clock()->now().seconds();
            constexpr double kBackstopCooldownSec = 5.0;
            if (hasRefutationMemory() &&
                (last_refutation_backstop_sec_ < 0.0 ||
                 now_sec - last_refutation_backstop_sec_ > kBackstopCooldownSec))
            {
                last_refutation_backstop_sec_ = now_sec;
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Local] Root guidance failed with rejection memory present; "
                            "resetting refutation memory as a completeness backstop and retrying");
                resetRefutationState();
                break;
            }
            local_status_.store(LocalStatus::IDLE);
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Local] NAVIGATING -> IDLE (guidance path is empty)");
            break;
        }

        // Top-down necessity check: walk root -> ... -> deepest child and
        // drop the first subtree whose justification is no longer valid.
        // A non-root subgoal exists because some upstream hit_pt needed to
        // be cleared (FOV_CLEAR) or observed (OBSERVE_UNKNOWN). That hit
        // is recorded on the child as `anchor_point`. If perception
        // collected while flying the chain has already cleared that
        // anchor, the child and everything below it become redundant and
        // we should immediately fall back to the parent for replanning.
        bool root_replan_requested = false;
        if (root_subgoal_)
        {
            SubgoalNode *node = root_subgoal_.get();
            while (node && node->child)
            {
                SubgoalNode *child = node->child.get();
                if (isHitPointCleared(child->anchor_point))
                {
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[Subgoal] Top-down validation: anchor [%.2f, %.2f, %.2f] of "
                                "child %llu (%s) cleared, pruning subtree under parent %llu (%s) "
                                "and replanning from parent",
                                child->anchor_point.x(), child->anchor_point.y(), child->anchor_point.z(),
                                static_cast<unsigned long long>(child->node_id),
                                subgoalTypeStr(child->type),
                                static_cast<unsigned long long>(node->node_id),
                                subgoalTypeStr(node->type));
                    {
                        std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
                        node->dropPending(canonicalizeHitpoint(child->anchor_point));
                    }
                    pruneSubgoalChildren(*node);
                    clearNodeExecutionState(*node);
                    occlusion_analyzer_.reset();
                    if (replan_guidance_on_hit_cleared_)
                    {
                        // The subtree may have carried the robot far from the
                        // guidance this node had: search it again from where
                        // the robot is now. What the node has refuted so far
                        // is kept; it is filed by hitpoint, not by guidance.
                        RCLCPP_INFO(node_handle_->get_logger(),
                                    "[Subgoal] Hit cleared under %s node %llu: searching its guidance "
                                    "again from the robot (replan_guidance_on_hit_cleared)",
                                    subgoalTypeStr(node->type),
                                    static_cast<unsigned long long>(node->node_id));
                        node->has_guidance_progress_floor = false;
                        node->guidance_progress_floor = openvdb::Vec3d(0, 0, 0);
                        if (node->type == SubgoalType::ROOT_GOAL)
                        {
                            need_global_replan_.store(true);
                            wakeGlobalPlanner();
                            root_replan_requested = true;
                        }
                        else
                        {
                            node->has_guidance_origin = false;
                            node->guidance_path_raw.clear();
                            node->guidance_path_short.clear();
                        }
                    }
                    break;
                }
                node = child;
            }
        }
        if (root_replan_requested)
        {
            // Nothing is planned on the guidance that is being replaced.
            break;
        }

        // Dependency-triggered invalidation of the rejection memory: walk the
        // chain and drop the memory of any context one of whose recorded
        // hitpoints has been cleared by new observations (paper Sec. IV-D).
        if (root_subgoal_)
        {
            SubgoalNode *node = root_subgoal_.get();
            while (node)
            {
                for (auto it = node->direct_clear_tried.begin(); it != node->direct_clear_tried.end();)
                {
                    it = isHitpointKeyCleared(*it) ? node->direct_clear_tried.erase(it) : std::next(it);
                }
                if (invalidateClearedRejections(*node))
                {
                    occlusion_analyzer_.reset();
                    break; // descendants were pruned together with the reset
                }
                node = node->child.get();
            }
        }

        SubgoalNode *leaf = getDeepestActiveSubgoal();
        if (!leaf)
        {
            local_status_.store(LocalStatus::IDLE);
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Local] NAVIGATING -> IDLE (subgoal chain is empty)");
            break;
        }

        if (leaf->type == SubgoalType::ROOT_GOAL)
        {
            clearSubgoalVisualization();
        }

        // Real current pose (from TF) — used only for arrival / distance
        // checks and logging below. Search starts and published-traj start
        // yaws use plan_start_pos/plan_start_yaw instead, so that waypoint[0]
        // is a certified-safe point ahead of the robot rather than the
        // possibly-in-inflation current TF voxel.
        Eigen::Vector3d robot_pos;
        double robot_yaw;
        if (!getRobotPose(robot_pos, robot_yaw))
        {
            break;
        }

        Eigen::Vector3d plan_start_pos;
        double plan_start_yaw = 0.0;
        if (!getPlanStartWithCommitment(plan_start_pos, plan_start_yaw))
        {
            break;
        }

        // Slow planning (see rest_hold_active_): brake once, then plan
        // nothing until the lookahead is at rest.
        if (slow_plan_brake_requested_)
        {
            slow_plan_brake_requested_ = false;
            rest_hold_active_ = true;
            std::string why_not;
            if (!publishBrakeToRest(why_not))
            {
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Brake] No braking trajectory published (%s); planning resumes when the "
                            "robot is at rest",
                            why_not.c_str());
            }
        }
        if (rest_hold_active_)
        {
            const LookaheadState &la = plan_start_lookahead_;
            constexpr double kRestSpeed = 0.05;  // m/s
            if (la.valid && !la.at_end && la.vel.norm() > kRestSpeed)
            {
                RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                                     "[Brake] Waiting for the robot to come to rest before planning "
                                     "(lookahead at %.2f m/s)",
                                     la.vel.norm());
                break;
            }
            rest_hold_active_ = false;
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Brake] At rest at [%.2f, %.2f, %.2f]: planning from here",
                        plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z());
        }

        if (startup_escape_traj_active_)
        {
            const Eigen::Vector3d escape_goal(startup_escape_endpoint_.x(),
                                              startup_escape_endpoint_.y(),
                                              startup_escape_endpoint_.z());
            const double escape_dist = (robot_pos - escape_goal).norm();
            if (escape_dist > viewpoint_reach_tol_)
            {
                RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                                     "[StartupEscape] En route to corridor head [%.2f, %.2f, %.2f] (dist %.2f m)",
                                     startup_escape_endpoint_.x(),
                                     startup_escape_endpoint_.y(),
                                     startup_escape_endpoint_.z(),
                                     escape_dist);
                break;
            }

            startup_escape_traj_active_ = false;
            startup_escape_completed_ = true;
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[StartupEscape] Reached corridor head [%.2f, %.2f, %.2f], resuming normal subgoal planning",
                        startup_escape_endpoint_.x(),
                        startup_escape_endpoint_.y(),
                        startup_escape_endpoint_.z());
        }

        // An escape from occupied inflation is being flown (tryInflationEscape):
        // nothing is planned until the robot has arrived.
        if (inflation_escape_active_)
        {
            const LookaheadState &la = plan_start_lookahead_;
            const Eigen::Vector3d escape_goal(inflation_escape_endpoint_.x(),
                                              inflation_escape_endpoint_.y(),
                                              inflation_escape_endpoint_.z());
            const bool arrived = !(la.valid && !la.at_end) && (robot_pos - escape_goal).norm() <= voxel_size_;
            if (!arrived && node_handle_->now() < inflation_escape_deadline_)
            {
                break;
            }
            inflation_escape_active_ = false;
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[InflationEscape] %s [%.2f, %.2f, %.2f] (robot %.2f m from it): planning resumes",
                        arrived ? "Arrived at" : "Not at rest in time at",
                        escape_goal.x(), escape_goal.y(), escape_goal.z(), (robot_pos - escape_goal).norm());
        }

        std::vector<openvdb::Vec3d> startup_escape_prefix;
        Eigen::Vector3d effective_plan_start_pos = plan_start_pos;
        if (!startup_escape_completed_)
        {
            int inflate_val = 0;
            const bool start_inflated =
                map_manager_->query_is_inflated_at_world(plan_start_pos, inflate_val);
            if (!start_inflated)
            {
                startup_escape_completed_ = true;
            }
            else if (buildStartupEscapePrefix(plan_start_pos, plan_start_yaw,
                                              startup_escape_prefix, effective_plan_start_pos))
            {
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[StartupEscape] Using body+x corridor prefix (%zu pts) from [%.2f, %.2f, %.2f] "
                            "to virtual free start [%.2f, %.2f, %.2f]",
                            startup_escape_prefix.size(),
                            plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(),
                            effective_plan_start_pos.x(), effective_plan_start_pos.y(), effective_plan_start_pos.z());
            }
        }

        // At rest in a voxel no certified search can leave: the robot leaves
        // the inflation first. Whatever this node was doing from here (a
        // viewpoint it stands on, an observation) is dropped with it; the
        // node plans afresh from where the escape ends.
        if (startup_escape_completed_ && tryInflationEscapeWhenEnclosed(plan_start_pos, plan_start_yaw))
        {
            clearSecondaryFovPlanVis((leaf->type == SubgoalType::ROOT_GOAL) ? VisLayer::ROOT : VisLayer::SUBGOAL);
            clearNodeExecutionState(*leaf);
            occlusion_analyzer_.reset();
            break;
        }

        // A child whose goal the robot already stands on has arrived, whatever
        // its guidance looks like (its own child was sent to the same
        // viewpoint and has just returned, say): it takes up its assignment
        // here. At most a turn to the yaw of the goal is missing.
        if (leaf->type != SubgoalType::ROOT_GOAL && !leaf->has_active_plan &&
            !leaf->at_viewpoint_for_anchor)
        {
            const Eigen::Vector3d leaf_goal(leaf->goal_pos.x(), leaf->goal_pos.y(), leaf->goal_pos.z());
            // Within the arrival tolerance the robot may still stand in a
            // voxel next to the goal. It has arrived only if the last step
            // onto the goal is certified now; a goal that is not (a viewpoint
            // the child is still clearing its way to) is left to the node's
            // own guidance below, which clears it or finds it unreachable.
            const std::vector<openvdb::Vec3d> turn_path = {
                openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z()),
                leaf->goal_pos};
            std::string not_certified_why;
            const bool within_tol = (robot_pos - leaf_goal).norm() < viewpoint_reach_tol_ &&
                                    (plan_start_pos - leaf_goal).norm() < viewpoint_reach_tol_;
            if (within_tol && !pathCertifiedNow(turn_path, not_certified_why))
            {
                RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                                     "[Subgoal] Node %llu: the robot is %.2f m from its goal [%.2f, %.2f, %.2f] "
                                     "but the step onto it is not certified (%s): not arrived, the node goes "
                                     "on with its guidance",
                                     static_cast<unsigned long long>(leaf->node_id),
                                     (robot_pos - leaf_goal).norm(),
                                     leaf->goal_pos.x(), leaf->goal_pos.y(), leaf->goal_pos.z(),
                                     not_certified_why.c_str());
            }
            else if (within_tol)
            {
                const double yaw_err = wrapToPi(robot_yaw - leaf->goal_yaw);
                if (std::fabs(yaw_err) > yaw_reach_tol_)
                {
                    if (!interpolateAndPublishTrajectory(turn_path, plan_start_yaw, leaf->goal_yaw).published)
                    {
                        RCLCPP_WARN_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                                             "[Subgoal] Node %llu: the robot stands on its goal [%.2f, %.2f, %.2f] "
                                             "but the turn to its yaw (%.1f deg off) could not be published; "
                                             "trying again",
                                             static_cast<unsigned long long>(leaf->node_id),
                                             leaf->goal_pos.x(), leaf->goal_pos.y(), leaf->goal_pos.z(),
                                             yaw_err * 180.0 / M_PI);
                        break;
                    }
                }
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Subgoal] The robot already stands on the goal [%.2f, %.2f, %.2f] of node %llu "
                            "(%.2f m, yaw %.1f deg off%s): no guidance needed",
                            leaf->goal_pos.x(), leaf->goal_pos.y(), leaf->goal_pos.z(),
                            static_cast<unsigned long long>(leaf->node_id),
                            (robot_pos - leaf_goal).norm(), yaw_err * 180.0 / M_PI,
                            std::fabs(yaw_err) > yaw_reach_tol_ ? ", turning" : "");
                takeUpAssignmentAtGoal(*leaf);
                break;
            }
        }

        if (leaf->type != SubgoalType::ROOT_GOAL &&
            (leaf->guidance_path_raw.empty() || leaf->guidance_path_short.empty()))
        {
            const GuidanceOutcome leaf_guidance =
                planGuidanceToSubgoal(*leaf, effective_plan_start_pos);
            if (leaf_guidance == GuidanceOutcome::UNDECIDED ||
                leaf_guidance == GuidanceOutcome::OUT_OF_BUDGET)
            {
                // Incomplete tick: the node stays and its guidance is
                // searched again on the next tick (unless the goal was
                // given up).
                break;
            }
            if (leaf_guidance == GuidanceOutcome::NO_PATH)
            {
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Subgoal] Leaf node %llu has no valid optimistic guidance, pruning it and returning to parent",
                            static_cast<unsigned long long>(leaf->node_id));
                if (root_subgoal_)
                {
                    markParentViewpointRejected(*leaf);
                    pruneSubgoalNodeById(*root_subgoal_, leaf->node_id);
                }
                break;
            }
        }

        // --- Monitor active FOV plan ---
        if (leaf->has_active_plan)
        {
            const VisLayer vis_layer =
                (leaf->type == SubgoalType::ROOT_GOAL) ? VisLayer::ROOT : VisLayer::SUBGOAL;
            if (leaf->has_preview_plan)
            {
                bool anchor_reached;
                {
                    std::lock_guard<std::mutex> slk(stitch_monitor_mtx_);
                    anchor_reached = stitch_vp1_reached_;
                }

                // The root goal reachable mid-flight ends exploration: the
                // anchor and the preview are moot, so drop them now and fall
                // through to the clear-path branch, which connects to the
                // goal (leaving the current plan by its braking stretch).
                bool goal_cleared = false;
                if (!anchor_reached)
                {
                    if (leaf->type == SubgoalType::ROOT_GOAL &&
                        rootGoalClearedInFlight(*leaf, effective_plan_start_pos))
                    {
                        const LookaheadState la = getLookaheadState();
                        RCLCPP_INFO(node_handle_->get_logger(),
                                    "[Local] Root goal reachable mid-flight; dropping the preview plan and "
                                    "connecting to the goal from lookahead [%.2f, %.2f, %.2f] (v=%.2f, traj=%lu, "
                                    "t=%.2fs)",
                                    la.pos.x(), la.pos.y(), la.pos.z(), la.vel.norm(),
                                    static_cast<unsigned long>(la.traj_id), la.t_eval);
                        clearSecondaryFovPlanVis(vis_layer);
                        clearNodeExecutionState(*leaf);
                        occlusion_analyzer_.reset();
                        goal_cleared = true;
                    }
                    else
                    {
                        RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1500,
                                             "[Local] Flying preview plan for %s node %llu, waiting for anchor arrival",
                                             subgoalTypeStr(leaf->type),
                                             static_cast<unsigned long long>(leaf->node_id));
                        break;
                    }
                }

                if (!goal_cleared &&
                    handleRecedingPreviewAnchorReached(*leaf,
                                                       vis_layer,
                                                       plan_start_pos,
                                                       plan_start_yaw))
                {
                    break;
                }

                if (!goal_cleared && isHitPointCleared(leaf->active_plan_hit_point))
                {
                    const LookaheadState la = getLookaheadState();
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[Local] Anchor hit point [%.2f, %.2f, %.2f] cleared after preview anchor reached, "
                                "continuing immediate replan from current lookahead [%.2f, %.2f, %.2f] "
                                "(valid=%d, traj=%lu, t=%.2fs)",
                                leaf->active_plan_hit_point.x(),
                                leaf->active_plan_hit_point.y(),
                                leaf->active_plan_hit_point.z(),
                                la.pos.x(), la.pos.y(), la.pos.z(),
                                la.valid ? 1 : 0,
                                static_cast<unsigned long>(la.traj_id),
                                la.t_eval);
                    clearSecondaryFovPlanVis(vis_layer);
                    clearNodeExecutionState(*leaf);
                    occlusion_analyzer_.reset();
                    // Fall through to fresh hit-point search / replanning.
                }
            }

            if (leaf->has_active_plan)
            {
                if (isHitPointCleared(leaf->active_plan_hit_point))
                {
                    const uint64_t leaf_id = leaf->node_id;
                    // A child is done when the hit it was created for is
                    // cleared. A hit on its own guidance being cleared is
                    // ordinary progress: it goes on along that guidance,
                    // like the root does.
                    const bool remove_leaf =
                        leaf->type != SubgoalType::ROOT_GOAL &&
                        canonicalizeHitpoint(leaf->active_plan_hit_point) ==
                            canonicalizeHitpoint(leaf->anchor_point);
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[Local] Hit point [%.2f, %.2f, %.2f] cleared, re-planning",
                                leaf->active_plan_hit_point.x(), leaf->active_plan_hit_point.y(), leaf->active_plan_hit_point.z());
                    clearSecondaryFovPlanVis(vis_layer);
                    pruneSubgoalChildren(*leaf);
                    clearNodeExecutionState(*leaf);
                    occlusion_analyzer_.reset();
                    if (remove_leaf && root_subgoal_)
                    {
                        pruneSubgoalNodeById(*root_subgoal_, leaf_id);
                        break;
                    }
                    // No break — fall through to findFirstSafeEdgeHit() which
                    // re-walks the guidance path and updates hit point.
                }
                else
                {
                    Eigen::Vector3d vp(leaf->active_viewpoint.x(), leaf->active_viewpoint.y(), leaf->active_viewpoint.z());
                    double dist = (robot_pos - vp).norm();
                    if (dist < viewpoint_reach_tol_)
                    {
                        double yaw_err = wrapToPi(robot_yaw - leaf->active_target_yaw);
                        if (std::fabs(yaw_err) > yaw_reach_tol_)
                        {
                            RCLCPP_INFO_THROTTLE(
                                node_handle_->get_logger(),
                                *node_handle_->get_clock(), 1000,
                                "[Local] At viewpoint but yaw not settled "
                                "(cur=%.2f, tgt=%.2f, err=%.2f°)",
                                robot_yaw, leaf->active_target_yaw,
                                yaw_err * 180.0 / M_PI);
                            break;
                        }

                        // pos+yaw converged, hit point still not cleared.
                        // First arrival: pick + lock an unknown and plan the
                        // observe viewpoint. Later arrivals: dwell on the locked
                        // unknown and escalate on failure (handleObserveDwell).
                        handleObserveDwell(*leaf, vis_layer, robot_pos);
                        break;
                    }
                    RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                                         "[Local] En route to viewpoint for %s node %llu (dist %.2f m)",
                                         subgoalTypeStr(leaf->type),
                                         static_cast<unsigned long long>(leaf->node_id),
                                         dist);
                    break;
                }
            }
        }

        // --- No active plan: find safe edge and plan ---
        const std::vector<openvdb::Vec3d> local_guidance_path =
            localGuidancePath(*leaf);
        SafeEdgeHitResult hit = findFirstSafeEdgeHit(local_guidance_path);

        if (hit.path_blocked)
        {
            leaf->has_guidance_progress_floor = false;
            leaf->guidance_progress_floor = openvdb::Vec3d(0, 0, 0);

            const openvdb::Vec3d plan_start_world(plan_start_pos.x(),
                                                  plan_start_pos.y(),
                                                  plan_start_pos.z());
            const openvdb::Coord virtual_start_ijk =
                chooseTargetCentricSearchStart(hit.hit_pt, plan_start_world);
            const bool have_virtual_start = isStrictFreeVoxel(virtual_start_ijk);
            const auto grid_tf = map_manager_->get_grid_transform();
            const openvdb::Vec3d virtual_start_world =
                grid_tf->indexToWorld(virtual_start_ijk);

            // Blocked by the very voxel the plan starts from, and no certified
            // voxel to restart this node's guidance from: a replan from here
            // would end here again. The robot leaves the inflation first; the
            // node and its guidance are dealt with afterwards, by this same
            // branch, from a voxel a search can start from.
            if (!have_virtual_start && tryInflationEscape(hit, plan_start_pos, plan_start_yaw))
            {
                break;
            }

            if (leaf->type == SubgoalType::ROOT_GOAL)
            {
                if (have_virtual_start)
                {
                    {
                        std::lock_guard<std::mutex> lk(global_cv_mtx_);
                        pending_global_replan_start_override_ = virtual_start_ijk;
                    }
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[Local] Path blocked at idx %zu [%.2f, %.2f, %.2f], requesting root guidance replan "
                                "from virtual start [%.2f, %.2f, %.2f]",
                                hit.hit_idx, hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(),
                                virtual_start_world.x(), virtual_start_world.y(), virtual_start_world.z());
                }
                else
                {
                    {
                        std::lock_guard<std::mutex> lk(global_cv_mtx_);
                        pending_global_replan_start_override_.reset();
                    }
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[Local] Path blocked at idx %zu [%.2f, %.2f, %.2f], virtual guidance start unavailable; "
                                "requesting lookahead-based replan",
                                hit.hit_idx, hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z());
                }
                need_global_replan_.store(true);
                wakeGlobalPlanner();
            }
            else
            {
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Subgoal] Guidance to %s node %llu blocked at idx %zu [%.2f, %.2f, %.2f], replanning subgoal guidance",
                            subgoalTypeStr(leaf->type),
                            static_cast<unsigned long long>(leaf->node_id),
                            hit.hit_idx, hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z());
                const Eigen::Vector3d subgoal_guidance_start =
                    have_virtual_start
                        ? Eigen::Vector3d(virtual_start_world.x(),
                                          virtual_start_world.y(),
                                          virtual_start_world.z())
                        : plan_start_pos;
                if (have_virtual_start)
                {
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[Subgoal] Replanning guidance from virtual start [%.2f, %.2f, %.2f]",
                                virtual_start_world.x(), virtual_start_world.y(), virtual_start_world.z());
                }
                // Blocked replan is the one event that re-freezes the subtree
                // guidance origin: staleness resets exactly when a new
                // polyline is being cut anyway, never mid-march.
                leaf->has_guidance_origin = true;
                leaf->guidance_origin_world = openvdb::Vec3d(subgoal_guidance_start.x(),
                                                             subgoal_guidance_start.y(),
                                                             subgoal_guidance_start.z());
                leaf->guidance_origin_ijk = openvdb::Coord::round(
                    map_manager_->get_grid_transform()->worldToIndex(leaf->guidance_origin_world));
                const GuidanceOutcome replan_outcome =
                    planGuidanceToSubgoal(*leaf, subgoal_guidance_start);
                if (replan_outcome == GuidanceOutcome::UNDECIDED ||
                    replan_outcome == GuidanceOutcome::OUT_OF_BUDGET)
                {
                    // Incomplete tick: the node stays without guidance, which
                    // is searched again on the next tick (unless the goal was
                    // given up).
                }
                else if (replan_outcome == GuidanceOutcome::NO_PATH)
                {
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[Subgoal] Replan failed for %s node %llu, pruning it and returning to parent",
                                subgoalTypeStr(leaf->type),
                                static_cast<unsigned long long>(leaf->node_id));
                    if (root_subgoal_)
                    {
                        markParentViewpointRejected(*leaf);
                        pruneSubgoalNodeById(*root_subgoal_, leaf->node_id);
                    }
                }
                else
                {
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[Subgoal] Replanned guidance to %s node %llu (raw %zu, short %zu)",
                                subgoalTypeStr(leaf->type),
                                static_cast<unsigned long long>(leaf->node_id),
                                leaf->guidance_path_raw.size(),
                                leaf->guidance_path_short.size());
                }
            }
            break;
        }

        if (hit.safe_edge_reached)
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Local] Safe edge at idx %zu [%.2f, %.2f, %.2f] | ijk (%d,%d,%d) val=%d "
                        "below_val=%d | path front [%.2f, %.2f, %.2f] pts %zu",
                        hit.hit_idx, hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(),
                        hit.hit_ijk.x(), hit.hit_ijk.y(), hit.hit_ijk.z(),
                        hit.hit_inflate_val, hit.below_inflate_val,
                        local_guidance_path.empty() ? 0.0 : local_guidance_path.front().x(),
                        local_guidance_path.empty() ? 0.0 : local_guidance_path.front().y(),
                        local_guidance_path.empty() ? 0.0 : local_guidance_path.front().z(),
                        local_guidance_path.size());
            const VisLayer vis_layer =
                (leaf->type == SubgoalType::ROOT_GOAL) ? VisLayer::ROOT : VisLayer::SUBGOAL;
            publishSafeEdgeVis(hit, vis_layer);
            if (hit.has_search_start)
            {
                leaf->has_certified_guidance_start = true;
                leaf->certified_guidance_start_ijk = hit.search_start_ijk;
                leaf->certified_guidance_start_world = hit.search_start_world;
            }

            const openvdb::Vec3d plan_start_world(effective_plan_start_pos.x(),
                                                  effective_plan_start_pos.y(),
                                                  effective_plan_start_pos.z());
            const auto fov_candidate_state_str = [](FovCandidateState s) -> const char *
            {
                switch (s)
                {
                case FovCandidateState::CERTIFIED:
                    return "CERTIFIED";
                case FovCandidateState::CONTAMINATED:
                    return "CONTAMINATED";
                case FovCandidateState::INVALID:
                default:
                    return "INVALID";
                }
            };
            const auto maybe_publish_startup_escape = [&]()
            {
                if (startup_escape_prefix.size() <= 1)
                {
                    return;
                }
                // Slew yaw during the escape so the sensor lands pointing at
                // the current hit point. By the time the robot reaches the
                // corridor head, FOV is already clearing the hit, dramatically
                // improving vp1 search success on the next planning cycle.
                const openvdb::Vec3d &endp = startup_escape_prefix.back();
                const double dx = hit.hit_pt.x() - endp.x();
                const double dy = hit.hit_pt.y() - endp.y();
                double end_yaw = plan_start_yaw;
                if (dx * dx + dy * dy > 1.0e-6)
                {
                    end_yaw = std::atan2(dy, dx) - fov_cfg_.body_yaw;
                }
                interpolateAndPublishTrajectory(startup_escape_prefix,
                                                plan_start_yaw, end_yaw, false, false);
                startup_escape_traj_active_ = true;
                startup_escape_endpoint_ = startup_escape_prefix.back();
            };

            std::vector<openvdb::Vec3d> vp1_path;
            std::vector<openvdb::Vec3d> vp1_short;
            openvdb::Vec3d vp1_viewpoint;
            double vp1_target_yaw = 0.0;
            double vp1_ms = 0.0;
            FovCandidateState vp1_state = FovCandidateState::INVALID;
            CandidateSetSnapshot vp1_candidate_snapshot;
            auto publish_fov_candidate_snapshot = [this](const CandidateSetSnapshot &snapshot)
            {
                publishCandidateSetVis(CandidateSetVisKind::FOV,
                                       snapshot.certified_candidates,
                                       snapshot.contaminated_candidates,
                                       snapshot.selected_coord,
                                       snapshot.has_selected,
                                       snapshot.selected_label);
            };
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Local][FOV] Cycle start for %s node %llu | start [%.2f, %.2f, %.2f] yaw %.2f | hit [%.2f, %.2f, %.2f] idx %zu",
                        subgoalTypeStr(leaf->type),
                        static_cast<unsigned long long>(leaf->node_id),
                        plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(),
                        plan_start_yaw,
                        hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(),
                        hit.hit_idx);
            openvdb::Coord fov_search_start_ijk;
            if (hit.has_search_start)
            {
                fov_search_start_ijk = hit.search_start_ijk;
            }
            else
            {
                if (startup_escape_prefix.size() > 1)
                {
                    const auto grid_tf = map_manager_->get_grid_transform();
                    fov_search_start_ijk = openvdb::Coord::round(
                        grid_tf->worldToIndex(plan_start_world));
                    if (!isStrictFreeVoxel(fov_search_start_ijk))
                    {
                        RCLCPP_WARN(node_handle_->get_logger(),
                                    "[StartupEscape] Virtual free start [%.2f, %.2f, %.2f] is not strict-free; "
                                    "cannot seed FOV search",
                                    plan_start_world.x(), plan_start_world.y(), plan_start_world.z());
                        clearNodeExecutionState(*leaf);
                        break;
                    }
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[StartupEscape] Using corridor endpoint [%.2f, %.2f, %.2f] as FOV search start "
                                "because hitpoint is at guidance idx 0",
                                plan_start_world.x(), plan_start_world.y(), plan_start_world.z());
                }
                else if (leaf->has_certified_guidance_start &&
                         isStrictFreeVoxel(leaf->certified_guidance_start_ijk))
                {
                    fov_search_start_ijk = leaf->certified_guidance_start_ijk;
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[FOV] Safe-edge hit [%.2f, %.2f, %.2f] has no path-local predecessor; "
                                "using cached certified a(h) [%.2f, %.2f, %.2f] as FOV search start",
                                hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(),
                                leaf->certified_guidance_start_world.x(),
                                leaf->certified_guidance_start_world.y(),
                                leaf->certified_guidance_start_world.z());
                }
                else
                {
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[FOV] Safe-edge hit [%.2f, %.2f, %.2f] has no strict-free predecessor; "
                                "guidance invariant is broken",
                                hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z());
                    clearNodeExecutionState(*leaf);
                    if (leaf->type == SubgoalType::ROOT_GOAL)
                    {
                        need_global_replan_.store(true);
                        wakeGlobalPlanner();
                    }
                    else if (root_subgoal_)
                    {
                        markParentViewpointRejected(*leaf);
                        pruneSubgoalNodeById(*root_subgoal_, leaf->node_id);
                    }
                    break;
                }
            }
            auto cache_active_hit_search_start = [&](SubgoalNode &node)
            {
                const auto grid_tf = map_manager_->get_grid_transform();
                node.active_plan_hit_point = hit.hit_pt;
                node.active_plan_has_search_start = true;
                node.active_plan_search_start_ijk = fov_search_start_ijk;
                node.active_plan_search_start_world =
                    grid_tf->indexToWorld(fov_search_start_ijk);
                node.has_certified_guidance_start = true;
                node.certified_guidance_start_ijk = node.active_plan_search_start_ijk;
                node.certified_guidance_start_world = node.active_plan_search_start_world;
            };
            const bool vp1_result = buildTargetCentricFovPlan(
                *leaf,
                hit.hit_pt,
                plan_start_world,
                fov_search_start_ijk,
                FovClearProfileKind::STANDARD,
                true,
                vp1_path,
                vp1_short,
                vp1_viewpoint,
                vp1_target_yaw,
                vp1_ms,
                vp1_state,
                vis_layer,
                true,
                &vp1_candidate_snapshot);

            if (!vp1_result)
            {
                clearCandidateSetVis(CandidateSetVisKind::FOV);
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Local] Target-centric VP1 search failed for hitpoint [%.2f, %.2f, %.2f] (%.1f ms)",
                            hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(), vp1_ms);
                const GoalSearchStopReason stop_reason = fov_astar_.getLastGoalSearchStopReason();
                if (stop_reason == GoalSearchStopReason::EXHAUSTED_NO_GOAL)
                {
                    cache_active_hit_search_start(*leaf);
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[Local] FOV clear candidates exhausted for hitpoint "
                                "[%.2f, %.2f, %.2f]; falling back to observe a witness unknown",
                                hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z());
                    handleOccludedFrontier(*leaf, vis_layer);
                }
                else
                {
                    clearNodeExecutionState(*leaf);
                }
                break;
            }

            pruneSubgoalChildren(*leaf);
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Local][FOV] vp1 standard success | hit [%.2f, %.2f, %.2f] -> viewpoint [%.2f, %.2f, %.2f] "
                        "yaw %.2f | label=%s | raw %zu short %zu | %.1f ms",
                        hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(),
                        vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z(),
                        vp1_target_yaw,
                        fov_candidate_state_str(vp1_state),
                        vp1_path.size(), vp1_short.size(), vp1_ms);

            clearSecondaryFovPlanVis(vis_layer);

            bool degenerate_subgoal_goal = false;
            if (leaf->type != SubgoalType::ROOT_GOAL)
            {
                auto grid_tf = map_manager_->get_grid_transform();
                const openvdb::Coord vp1_ijk =
                    openvdb::Coord::round(grid_tf->worldToIndex(vp1_viewpoint));
                const openvdb::Coord leaf_goal_ijk =
                    openvdb::Coord::round(grid_tf->worldToIndex(leaf->goal_pos));
                degenerate_subgoal_goal = (vp1_ijk == leaf_goal_ijk);
            }

            if (degenerate_subgoal_goal)
            {
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Subgoal] Degenerate recursion detected for %s node %llu: "
                            "vp1 [%.2f, %.2f, %.2f] falls in the same goal voxel as current leaf goal "
                            "[%.2f, %.2f, %.2f]; switching directly to observe for hit [%.2f, %.2f, %.2f]",
                            subgoalTypeStr(leaf->type),
                            static_cast<unsigned long long>(leaf->node_id),
                            vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z(),
                            leaf->goal_pos.x(), leaf->goal_pos.y(), leaf->goal_pos.z(),
                            hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z());
                cache_active_hit_search_start(*leaf);
                clearCandidateSetVis(CandidateSetVisKind::FOV);
                handleOccludedFrontier(*leaf, vis_layer);
                needs_escape_corridor_ = false;
                break;
            }

            // One child per hitpoint for clearing it at once. After that
            // attempt the hitpoint is cleared by observing its unknowns one
            // by one (a viewpoint the robot reaches on a certified path
            // needs no child and is still used above).
            const auto observe_instead_of_another_child = [&]() -> bool
            {
                if (leaf->direct_clear_tried.count(canonicalizeHitpoint(hit.hit_pt)) == 0)
                {
                    return false;
                }
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Subgoal] A child was already sent to clear hit [%.2f, %.2f, %.2f] of %s node %llu at "
                            "once; no second one to viewpoint [%.2f, %.2f, %.2f], observing its unknowns instead",
                            hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(),
                            subgoalTypeStr(leaf->type),
                            static_cast<unsigned long long>(leaf->node_id),
                            vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z());
                cache_active_hit_search_start(*leaf);
                clearCandidateSetVis(CandidateSetVisKind::FOV);
                handleOccludedFrontier(*leaf, vis_layer);
                needs_escape_corridor_ = false;
                return true;
            };

            if (vp1_state != FovCandidateState::CERTIFIED)
            {
                if (observe_instead_of_another_child())
                {
                    break;
                }
                publish_fov_candidate_snapshot(vp1_candidate_snapshot);
                if (!activateFovClearSubgoal(*leaf, &hit, hit.hit_pt, vp1_viewpoint, vp1_target_yaw,
                                             effective_plan_start_pos, plan_start_yaw))
                {
                    RCLCPP_WARN(node_handle_->get_logger(),
                            "[Subgoal] Contaminated VP1 branch [%.2f, %.2f, %.2f] found but no optimistic guidance path from robot",
                            vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z());
                    pruneSubgoalChildren(*leaf);
                    clearNodeExecutionState(*leaf);
                    clearCandidateSetVis(CandidateSetVisKind::FOV);
                    break;
                }

                SubgoalNode *child = leaf->child.get();
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Subgoal] VP1 branch is contaminated; created FOV_CLEAR child node %llu "
                            "from hitpoint [%.2f, %.2f, %.2f] to viewpoint [%.2f, %.2f, %.2f] "
                            "(guidance %zu pts, %.1f ms)",
                            child ? static_cast<unsigned long long>(child->node_id) : 0ULL,
                            hit.hit_pt.x(), hit.hit_pt.y(), hit.hit_pt.z(),
                            vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z(),
                            child ? child->guidance_path_short.size() : 0u,
                            vp1_ms);
                if (child)
                {
                    child->status = SubgoalStatus::ACTIVE;
                }
                maybe_publish_startup_escape();
                needs_escape_corridor_ = false;
                break;
            }

            std::vector<openvdb::Vec3d> primary_exec_path_raw;
            std::vector<openvdb::Vec3d> primary_exec_path_short;
            double primary_access_ms = 0.0;
            std::string primary_access_failure;
            bool primary_access_ok =
                buildCertifiedAccessPath(plan_start_world, vp1_viewpoint,
                                         primary_exec_path_raw, primary_exec_path_short,
                                         &primary_access_ms, &primary_access_failure);
            if (!primary_access_ok)
            {
                // The path is already known in two certified pieces: the
                // guidance up to a(h), and the viewpoint search's own path
                // from a(h) to the viewpoint. The robot only needs a
                // certified path onto them, which is a short search.
                const auto grid_tf = map_manager_->get_grid_transform();
                std::vector<openvdb::Coord> chain = certifiedGuidanceChain(local_guidance_path, hit);
                if (!chain.empty() && !vp1_path.empty() &&
                    openvdb::Coord::round(grid_tf->worldToIndex(vp1_path.front())) == chain.back())
                {
                    for (const openvdb::Vec3d &p : vp1_path)
                    {
                        chain.push_back(openvdb::Coord::round(grid_tf->worldToIndex(p)));
                    }
                    double via_ms = 0.0;
                    std::string via_failure;
                    primary_access_ok = buildPathViaCertifiedChain(
                        openvdb::Coord::round(grid_tf->worldToIndex(plan_start_world)), chain,
                        primary_exec_path_raw, primary_exec_path_short, &via_ms, &via_failure);
                    if (primary_access_ok)
                    {
                        RCLCPP_INFO(node_handle_->get_logger(),
                                    "[Local][FOV] Direct connect to viewpoint [%.2f, %.2f, %.2f] failed (%s, %.1f "
                                    "ms); using the certified guidance up to a(h) and the viewpoint search's "
                                    "path instead (%.1f ms, raw %zu, short %zu)",
                                    vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z(),
                                    primary_access_failure.c_str(), primary_access_ms,
                                    via_ms, primary_exec_path_raw.size(), primary_exec_path_short.size());
                    }
                    else
                    {
                        primary_access_failure += "; certified pieces: " + via_failure;
                    }
                }
            }
            if (!primary_access_ok)
            {
                if (observe_instead_of_another_child())
                {
                    break;
                }
                if (!activateFovClearSubgoal(*leaf, &hit, hit.hit_pt, vp1_viewpoint, vp1_target_yaw,
                                             effective_plan_start_pos, plan_start_yaw))
                {
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[Subgoal] Certified VP1 candidate [%.2f, %.2f, %.2f] found but neither certified connect nor optimistic guidance succeeded "
                                "(certified-connect reason=%s)",
                                vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z(),
                                primary_access_failure.c_str());
                    pruneSubgoalChildren(*leaf);
                    clearNodeExecutionState(*leaf);
                    clearCandidateSetVis(CandidateSetVisKind::FOV);
                    break;
                }
                publish_fov_candidate_snapshot(vp1_candidate_snapshot);

                SubgoalNode *child = leaf->child.get();
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Subgoal] VP1 is certified as a candidate but requires contaminated refinement; created FOV_CLEAR child node %llu "
                            "for viewpoint [%.2f, %.2f, %.2f] (guidance %zu pts, certified-connect failed after %.1f ms, reason=%s)",
                            child ? static_cast<unsigned long long>(child->node_id) : 0ULL,
                            vp1_viewpoint.x(), vp1_viewpoint.y(), vp1_viewpoint.z(),
                            child ? child->guidance_path_short.size() : 0u,
                            primary_access_ms,
                            primary_access_failure.c_str());
                if (child)
                {
                    child->status = SubgoalStatus::ACTIVE;
                }
                maybe_publish_startup_escape();
                needs_escape_corridor_ = false;
                break;
            }

            std::vector<openvdb::Vec3d> primary_fov_path = vp1_path;
            std::vector<openvdb::Vec3d> primary_fov_short = vp1_short;
            openvdb::Vec3d primary_viewpoint = vp1_viewpoint;
            double primary_target_yaw = vp1_target_yaw;
            double primary_ms = vp1_ms;
            bool using_tight_primary = false;
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Local][FOV] using standard primary anchor [%.2f, %.2f, %.2f]; "
                        "tight anchor search is bypassed by receding-preview mode",
                        primary_viewpoint.x(), primary_viewpoint.y(), primary_viewpoint.z());

            publish_fov_candidate_snapshot(vp1_candidate_snapshot);

            PreviewSegmentPlan preview_plan;
            if (hit.has_search_start)
            {
                advanceGuidanceProgressFloor(*leaf, hit.search_start_world);
            }

            const bool have_preview = buildCertifiedPreviewSegment(*leaf,
                                                                   primary_viewpoint,
                                                                   local_guidance_path,
                                                                   hit.hit_pt,
                                                                   fov_search_start_ijk,
                                                                   vis_layer,
                                                                   preview_plan);
            if (have_preview)
            {
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Local][FOV] vp2 preview candidate | preview target [%.2f, %.2f, %.2f] "
                            "-> viewpoint [%.2f, %.2f, %.2f] yaw %.2f | stop [%.2f, %.2f, %.2f] "
                            "| fov raw %zu short %zu | preview exec %zu",
                            preview_plan.hypothetical_hit_point.x(),
                            preview_plan.hypothetical_hit_point.y(),
                            preview_plan.hypothetical_hit_point.z(),
                            preview_plan.viewpoint.x(),
                            preview_plan.viewpoint.y(),
                            preview_plan.viewpoint.z(),
                            preview_plan.target_yaw,
                            preview_plan.stop_point.x(),
                            preview_plan.stop_point.y(),
                            preview_plan.stop_point.z(),
                            preview_plan.fov_path_raw.size(),
                            preview_plan.fov_path_short.size(),
                            preview_plan.exec_path.size());
            }
            else
            {
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Local][FOV] vp2 preview unavailable from primary [%.2f, %.2f, %.2f] "
                            "(reason=%s); falling back to single-stage clear",
                            primary_viewpoint.x(), primary_viewpoint.y(), primary_viewpoint.z(),
                            preview_plan.failure_reason.c_str());
            }

            // Always route execution through the optimizer. Short / degenerate
            // path cases (e.g. plan_start already at viewpoint, requiring mostly
            // yaw change) are valid optimizer inputs: connect A* still produces
            // a 1-2 point path, and the optimizer handles short-distance +
            // large-yaw-change inputs by tuning piece durations. Keeping a
            // separate "already at viewpoint → publish yaw-in-place" branch
            // means two different reach-tolerance standards (tp progress vs TF
            // distance) that can deadlock against each other.
            if (have_preview && preview_plan.exec_path.size() > 1)
            {
                std::vector<openvdb::Vec3d> primary_exec_path_for_preview =
                    (primary_exec_path_short.size() >= 2)
                        ? primary_exec_path_short
                        : std::vector<openvdb::Vec3d>{plan_start_world, primary_viewpoint};

                // g1 = h: the primary anchor was searched against the hit point,
                // so its visibility cell and yaw use that same point.
                PreviewProgressWindow primary_anchor_progress;
                primary_anchor_progress.valid = true;
                primary_anchor_progress.window_start = hit.hit_pt;
                primary_anchor_progress.window_end = hit.hit_pt;
                primary_anchor_progress.predicted_clear_point = hit.hit_pt;

                if (!publishRecedingPreviewFromAnchor(*leaf,
                                                       vis_layer,
                                                       plan_start_world,
                                                       primary_exec_path_for_preview,
                                                       startup_escape_prefix,
                                                       primary_viewpoint,
                                                       primary_anchor_progress,
                                                       preview_plan,
                                                       plan_start_yaw,
                                                       "Local"))
                {
                    clearSecondaryFovPlanVis(vis_layer);
                    break;
                }

                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Local] Preview FOV clear: primary anchor [%.2f, %.2f, %.2f] (%s) -> vp2 [%.2f, %.2f, %.2f] "
                            "for preview target [%.2f, %.2f, %.2f] (primary %.1f ms, preview %.1f ms, path %zu pts)",
                            primary_viewpoint.x(), primary_viewpoint.y(), primary_viewpoint.z(),
                            using_tight_primary ? "tight" : "standard",
                            preview_plan.viewpoint.x(), preview_plan.viewpoint.y(), preview_plan.viewpoint.z(),
                            preview_plan.hypothetical_hit_point.x(),
                            preview_plan.hypothetical_hit_point.y(),
                            preview_plan.hypothetical_hit_point.z(),
                            primary_ms, preview_plan.fov_search_ms, preview_plan.exec_path.size());

                publishFovPlanVis(primary_fov_path, primary_fov_short, primary_viewpoint, hit.hit_pt, vis_layer,
                                  using_tight_primary);

                cache_active_hit_search_start(*leaf);
                leaf->last_anchor_hitpoint = canonicalizeHitpoint(hit.hit_pt);
                leaf->has_last_anchor_hitpoint = true;
                needs_escape_corridor_ = false;
                break;
            }

            publishFovPlanVis(primary_fov_path, primary_fov_short, primary_viewpoint, hit.hit_pt, vis_layer,
                              using_tight_primary);
            clearSecondaryFovPlanVis(vis_layer);

            std::vector<openvdb::Vec3d> primary_exec_path =
                (primary_exec_path_short.size() > 1) ? primary_exec_path_short : primary_exec_path_raw;
            if (primary_exec_path.size() <= 1)
            {
                primary_exec_path = {plan_start_world, primary_viewpoint};
            }
            primary_exec_path = prependPathPrefix(startup_escape_prefix, primary_exec_path);
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Local] FOV primary viewpoint [%.2f, %.2f, %.2f] (%s) "
                        "(%.1f ms total, fov raw %zu, fov short %zu, exec %zu)",
                        primary_viewpoint.x(), primary_viewpoint.y(), primary_viewpoint.z(),
                        using_tight_primary ? "tight" : "standard",
                        primary_ms, primary_fov_path.size(), primary_fov_short.size(), primary_exec_path.size());
            if (!interpolateAndPublishTrajectory(primary_exec_path, plan_start_yaw, primary_target_yaw,
                                                 startup_escape_prefix.empty(), startup_escape_prefix.empty())
                     .published)
            {
                // Nothing is in flight for this viewpoint: no plan to monitor.
                // The next cycle samples its start and searches afresh.
                clearCandidateSetVis(CandidateSetVisKind::FOV);
                break;
            }

            leaf->active_viewpoint = primary_viewpoint;
            leaf->active_anchor_seed = primary_viewpoint;
            cache_active_hit_search_start(*leaf);
            leaf->active_target_yaw = primary_target_yaw;
            leaf->has_active_plan = true;
            leaf->goal_traj_published = false;
            needs_escape_corridor_ = false;
            break;
        }

        // Path clear all the way to goal
        if (!leaf->goal_traj_published)
        {
            if (leaf->guidance_path_short.empty())
            {
                if (leaf->type == SubgoalType::ROOT_GOAL)
                {
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[Local] Root guidance is clear but shortened path is empty, requesting global replan");
                    need_global_replan_.store(true);
                    wakeGlobalPlanner();
                }
                else
                {
                    const uint64_t leaf_id = leaf->node_id;
                    RCLCPP_WARN(node_handle_->get_logger(),
                                "[Subgoal] %s node %llu has clear guidance but empty shortened path, pruning it",
                                subgoalTypeStr(leaf->type),
                                static_cast<unsigned long long>(leaf_id));
                    if (root_subgoal_)
                    {
                        pruneSubgoalNodeById(*root_subgoal_, leaf_id);
                    }
                }
                break;
            }

            if (!local_guidance_path.empty())
            {
                pruneSubgoalChildren(*leaf);

                const openvdb::Vec3d goal_world = local_guidance_path.back();
                openvdb::math::Transform::ConstPtr grid_tf = map_manager_->get_grid_transform();
                openvdb::Coord plan_start_ijk = openvdb::Coord::round(
                    grid_tf->worldToIndex(openvdb::Vec3d(effective_plan_start_pos.x(),
                                                         effective_plan_start_pos.y(),
                                                         effective_plan_start_pos.z())));
                openvdb::Coord goal_ijk = openvdb::Coord::round(grid_tf->worldToIndex(goal_world));

                // This search may take the doubled limit of an earlier cut;
                // the other connect searches keep the configured one.
                if (connect_astar_max_search_time_ > 0.0)
                {
                    connect_astar_.max_search_time_ =
                        connect_astar_max_search_time_ * goal_connect_budget_scale_.load();
                }
                auto t_conn = std::chrono::steady_clock::now();
                int conn_result = connect_astar_.search(plan_start_ijk, goal_ijk);
                double conn_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t_conn)
                                     .count();
                connect_astar_.max_search_time_ = connect_astar_max_search_time_;

                const VisLayer vis_layer =
                    (leaf->type == SubgoalType::ROOT_GOAL) ? VisLayer::ROOT : VisLayer::SUBGOAL;

                std::vector<openvdb::Vec3d> conn_path;
                std::vector<openvdb::Vec3d> conn_short;
                bool via_guidance = false;
                if (conn_result != Astar::PATH_FOUND)
                {
                    // The guidance has no hit, so all of it passes the line
                    // of sight of the strict shortener: the robot only needs
                    // a certified path onto it, which is a short search. The
                    // guidance is never published without that piece.
                    const Astar::SearchFailureReason conn_reason = connect_astar_.getLastFailureReason();
                    const std::string conn_reason_str = connect_astar_.getLastFailureReasonString();
                    const int conn_expansions = connect_astar_.getLastExpansions();
                    double via_ms = 0.0;
                    std::string via_failure;
                    if (!buildPathViaCertifiedChain(plan_start_ijk,
                                                    certifiedGuidanceChain(local_guidance_path, hit),
                                                    conn_path, conn_short, &via_ms, &via_failure))
                    {
                        holdOnGoalConnectFailure(*leaf, plan_start_ijk, goal_ijk, conn_ms, conn_reason,
                                                 conn_reason_str.c_str(), conn_expansions,
                                                 via_failure.c_str());
                        break;
                    }
                    via_guidance = true;
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[Local] Direct connect to the target of %s node %llu failed (%s, %.1f ms, %d "
                                "expansions); joined its certified guidance instead (%.1f ms, raw %zu, short %zu)",
                                subgoalTypeStr(leaf->type),
                                static_cast<unsigned long long>(leaf->node_id),
                                conn_reason_str.c_str(), conn_ms, conn_expansions,
                                via_ms, conn_path.size(), conn_short.size());
                }
                else
                {
                    conn_path = connect_astar_.getPathAstar();
                    connect_astar_.pathShortenStrict(conn_short);
                    if (conn_short.empty())
                    {
                        conn_short = conn_path;
                    }
                }

                double goal_yaw;
                {
                    std::lock_guard<std::mutex> lk(goal_mtx_);
                    goal_yaw = (leaf->type == SubgoalType::ROOT_GOAL) ? curr_goal_yaw_ : leaf->goal_yaw;
                }

                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Local] Path clear to %s node %llu, %s to goal "
                            "[%.2f, %.2f, %.2f] (%.1f ms, %zu pts)",
                            subgoalTypeStr(leaf->type),
                            static_cast<unsigned long long>(leaf->node_id),
                            via_guidance ? "certified guidance" : "connect A*",
                            goal_world.x(), goal_world.y(), goal_world.z(),
                            conn_ms, conn_short.size());

                publishConnectPlanVis(conn_path, conn_short, vis_layer);
                if (!interpolateAndPublishTrajectory(
                         prependPathPrefix(startup_escape_prefix, conn_short),
                         plan_start_yaw, goal_yaw, startup_escape_prefix.empty(), startup_escape_prefix.empty())
                         .published)
                {
                    break;  // nothing in flight; searched again on the next cycle
                }
                leaf->goal_traj_published = true;
                leaf->status = SubgoalStatus::EXECUTING;
            }
        }
        else
        {
            if (leaf->type == SubgoalType::ROOT_GOAL && leaf->guidance_path_short.empty())
            {
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Local] Root guidance execution lost shortened path, requesting global replan");
                leaf->goal_traj_published = false;
                need_global_replan_.store(true);
                wakeGlobalPlanner();
                break;
            }

            const openvdb::Vec3d target_pos =
                (leaf->type == SubgoalType::ROOT_GOAL) ? leaf->guidance_path_short.back() : leaf->goal_pos;
            Eigen::Vector3d target_world(target_pos.x(), target_pos.y(), target_pos.z());
            const double dist_to_goal = (robot_pos - target_world).norm();

            if (leaf->type == SubgoalType::ROOT_GOAL &&
                dist_to_goal < viewpoint_reach_tol_)
            {
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Local] Reached ROOT_GOAL node %llu [%.2f, %.2f, %.2f] "
                            "(dist %.2f m), returning to IDLE",
                            static_cast<unsigned long long>(leaf->node_id),
                            target_world.x(), target_world.y(), target_world.z(),
                            dist_to_goal);

                {
                    std::unique_lock<std::shared_mutex> lk(guidance_path_mtx_);
                    shared_guidance_path_.clear();
                    shared_guidance_path_short_.clear();
                }

                resetSubgoalChain();
                occlusion_analyzer_.reset();
                deactivateStitchMonitoring();
                clearCandidateSetVis(CandidateSetVisKind::FOV);
                clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
                clearObserveFrustumVis();
                goal_reach_status_.store(GoalReachStatus::REACHED);
                global_status_.store(GlobalStatus::IDLE);
                local_status_.store(LocalStatus::IDLE);
                break;
            }

            if (leaf->type != SubgoalType::ROOT_GOAL)
            {
                if (dist_to_goal < viewpoint_reach_tol_)
                {
                    RCLCPP_INFO(node_handle_->get_logger(),
                                "[Subgoal] Reached node %llu staging pose [%.2f, %.2f, %.2f], activating local clear/observe phase",
                                static_cast<unsigned long long>(leaf->node_id),
                                leaf->goal_pos.x(), leaf->goal_pos.y(), leaf->goal_pos.z());
                    takeUpAssignmentAtGoal(*leaf);
                    break;
                }
            }

            RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                                 "[Local] Following %s node %llu guidance (dist %.2f m)",
                                 subgoalTypeStr(leaf->type),
                                 static_cast<unsigned long long>(leaf->node_id),
                                 dist_to_goal);
        }
        break;
    }

    case LocalStatus::RECOVERY:
    {
        // TODO: yaw-scan recovery
        RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 3000,
                             "[Local] RECOVERY, stub hovering");
        break;
    }
    }
}

// Hit Point Clearance Check

bool FFAPlannerNode::isHitPointCleared(const openvdb::Vec3d &hit_pt) const
{
    openvdb::math::Transform::ConstPtr grid_tf = map_manager_->get_grid_transform();
    openvdb::Coord ijk = openvdb::Coord::round(grid_tf->worldToIndex(hit_pt));

    int val = 0;
    bool active = map_manager_->query_is_inflated_at_index(ijk, val);
    return !(active && val > 0);
}

// Occluded Frontier Handler

// ---------------------------------------------------------------------------
// Observe phase (unknown-observation plan, paper Sec. IV-B/IV-E) with the
// arrival failsafe.
//
// Engineering failsafe, not part of the analyzed planner: the paper's model
// assumes an executed observation q |= {u} resolves u (Lemma 5). Physically it
// can fail (sensor edge effects, a ray grazing a known obstacle edge, map
// flicker). We then keep u locked, exclude the viewpoint the robot actually
// stood at, and re-select from the (resumed) candidate search with a small
// connect penalty on candidates whose ray grazes the occ-shell. Certified
// candidates are consumed first; contaminated ones (subgoals) only after
// that, matching Alg. 1's order. Physical failures therefore end in H_exh
// exactly like planning refutations once every candidate for u has been
// tried; the semantic gap versus the paper's Exh is accepted (see
// markHitpointExhausted callers).
// ---------------------------------------------------------------------------

bool FFAPlannerNode::isVoxelUnknown(const openvdb::Coord &ijk) const
{
    float ll = 0.0f;
    return !map_manager_->query_log_odds_at_index(ijk, ll);
}

void FFAPlannerNode::releaseObserveLock(SubgoalNode &leaf)
{
    leaf.has_locked_unknown = false;
    leaf.locked_unknown = openvdb::Coord(0, 0, 0);
    leaf.locked_unknown_hitpoint = HitpointKey{};
    leaf.observe_failed_voxels.clear();
    leaf.observe_failure_count = 0;
    resetObserveArrivalCounters(leaf);
}

void FFAPlannerNode::resetObserveArrivalCounters(SubgoalNode &leaf)
{
    leaf.observe_arrival_ticks = 0;
    leaf.observe_dwell_valid = false;
    leaf.observe_dwell_start_count = 0;
}

bool FFAPlannerNode::observeGeometryOkFromPose(const Eigen::Vector3d &robot_pos,
                                               const openvdb::Coord &unknown_ijk)
{
    // Pure FOV geometry (range + vertical angle, yaw assumed aligned to the
    // target) evaluated at the REAL robot position instead of the planned
    // voxel center. No line-of-sight test: that part is what the dwell is
    // for. Reuses the observe search's own predicate for consistency.
    observe_astar_.setTargetUnknown(unknown_ijk);
    return observe_astar_.fovSatisfiedAt(openvdb::Vec3d(robot_pos.x(), robot_pos.y(), robot_pos.z()));
}

void FFAPlannerNode::handleObserveDwell(SubgoalNode &leaf, VisLayer layer,
                                        const Eigen::Vector3d &robot_pos)
{
    if (childAtViewpointOnAssignment(leaf))
    {
        // One attempt from this viewpoint, then the child ends whatever the
        // outcome. (The hit being cleared is caught before this is called.)
        const HitpointKey anchor_key = canonicalizeHitpoint(leaf.anchor_point);
        if (leaf.has_locked_unknown && !(leaf.locked_unknown_hitpoint == anchor_key))
        {
            releaseObserveLock(leaf); // left over from a hit on the way here
        }
        if (!leaf.has_locked_unknown)
        {
            // Sent to clear the hit at once: give the map the same number of
            // updates an observation gets, then conclude.
            const int map_count = map_manager_->get_occu_update_count();
            if (!leaf.observe_dwell_valid)
            {
                leaf.observe_dwell_valid = true;
                leaf.observe_dwell_start_count = map_count;
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Subgoal] Child node %llu at its viewpoint [%.2f, %.2f, %.2f] for hit "
                            "[%.2f, %.2f, %.2f]: waiting %d map update(s) for the hit to clear",
                            static_cast<unsigned long long>(leaf.node_id),
                            leaf.goal_pos.x(), leaf.goal_pos.y(), leaf.goal_pos.z(),
                            leaf.anchor_point.x(), leaf.anchor_point.y(), leaf.anchor_point.z(),
                            observe_dwell_map_updates_);
                return;
            }
            if (map_count - leaf.observe_dwell_start_count < observe_dwell_map_updates_)
            {
                return;
            }
            returnChildAtViewpointToParent(leaf, "its viewpoint did not clear the hit");
            return;
        }
        if (!isVoxelUnknown(leaf.locked_unknown))
        {
            returnChildAtViewpointToParent(
                leaf, "the unknown it was sent to observe is resolved and the hit is not cleared yet");
            return;
        }
        // Still unknown: dwell below; a failed dwell ends the child in
        // handleObserveFailure.
    }

    if (!leaf.has_locked_unknown)
    {
        // First arrival at a clearing/observe viewpoint with the hit still
        // uncleared: choose and lock an unknown, plan its viewpoint.
        handleOccludedFrontier(leaf, layer);
        return;
    }

    const HitpointKey current_hit = canonicalizeHitpoint(leaf.active_plan_hit_point);
    if (!(leaf.locked_unknown_hitpoint == current_hit))
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Observe] Active hitpoint changed; dropping locked unknown [%d,%d,%d]",
                    leaf.locked_unknown.x(), leaf.locked_unknown.y(), leaf.locked_unknown.z());
        releaseObserveLock(leaf);
        handleOccludedFrontier(leaf, layer);
        return;
    }

    if (!isVoxelUnknown(leaf.locked_unknown))
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Observe] Locked unknown [%d,%d,%d] resolved after %d failure(s); "
                    "releasing lock and picking the next unknown",
                    leaf.locked_unknown.x(), leaf.locked_unknown.y(), leaf.locked_unknown.z(),
                    leaf.observe_failure_count);
        releaseObserveLock(leaf);
        handleOccludedFrontier(leaf, layer);
        return;
    }

    ++leaf.observe_arrival_ticks;
    const int map_count = map_manager_->get_occu_update_count();
    const bool geom_ok = observeGeometryOkFromPose(robot_pos, leaf.locked_unknown);
    if (geom_ok)
    {
        if (!leaf.observe_dwell_valid)
        {
            leaf.observe_dwell_valid = true;
            leaf.observe_dwell_start_count = map_count;
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Observe] At viewpoint [%.2f, %.2f, %.2f] for unknown [%d,%d,%d]; "
                        "geometry ok from real pose, dwelling for %d map update(s)",
                        leaf.active_viewpoint.x(), leaf.active_viewpoint.y(), leaf.active_viewpoint.z(),
                        leaf.locked_unknown.x(), leaf.locked_unknown.y(), leaf.locked_unknown.z(),
                        observe_dwell_map_updates_);
            return;
        }
        const int updates = map_count - leaf.observe_dwell_start_count;
        if (updates < observe_dwell_map_updates_)
        {
            RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                                 "[Observe] Dwelling: %d/%d map updates, unknown [%d,%d,%d] still unknown",
                                 updates, observe_dwell_map_updates_,
                                 leaf.locked_unknown.x(), leaf.locked_unknown.y(), leaf.locked_unknown.z());
            return;
        }
        handleObserveFailure(leaf, layer, "observe");
        return;
    }

    if (leaf.observe_arrival_ticks < observe_arrival_max_ticks_)
    {
        RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                             "[Observe] Within reach tol but real pose fails FOV geometry for "
                             "unknown [%d,%d,%d] (tick %d/%d)",
                             leaf.locked_unknown.x(), leaf.locked_unknown.y(), leaf.locked_unknown.z(),
                             leaf.observe_arrival_ticks, observe_arrival_max_ticks_);
        return;
    }
    handleObserveFailure(leaf, layer, "pose");
}

void FFAPlannerNode::handleObserveFailure(SubgoalNode &leaf, VisLayer layer, const char *reason)
{
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord vp_ijk = openvdb::Coord::round(tf->worldToIndex(leaf.active_viewpoint));
    leaf.observe_failed_voxels.insert(vp_ijk);
    ++leaf.observe_failure_count;
    resetObserveArrivalCounters(leaf);

    RCLCPP_WARN(node_handle_->get_logger(),
                "[Observe][Failsafe] unknown [%d,%d,%d] not resolved at viewpoint "
                "[%.2f, %.2f, %.2f] (class=%s, failure #%d, excluded voxels %zu); reselecting",
                leaf.locked_unknown.x(), leaf.locked_unknown.y(), leaf.locked_unknown.z(),
                leaf.active_viewpoint.x(), leaf.active_viewpoint.y(), leaf.active_viewpoint.z(),
                reason, leaf.observe_failure_count, leaf.observe_failed_voxels.size());

    // A child at its viewpoint had this one attempt: the parent picks what
    // comes next for the hit, with this viewpoint excluded for the unknown.
    if (returnChildAtViewpointToParent(leaf, "the observation from its viewpoint left the unknown unresolved"))
    {
        return;
    }

    Eigen::Vector3d plan_start_pos;
    double plan_start_yaw = 0.0;
    if (!getPlanStartWithCommitment(plan_start_pos, plan_start_yaw))
    {
        return;
    }
    if (!leaf.active_plan_has_search_start)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Observe][Failsafe] no cached strict-free search start; deferring");
        return;
    }
    const openvdb::Coord start_ijk = leaf.active_plan_search_start_ijk;
    const openvdb::Coord u = leaf.locked_unknown;

    const HitpointKey failsafe_hitpoint = canonicalizeHitpoint(leaf.active_plan_hit_point);
    auto predicate = [this, &leaf, failsafe_hitpoint](const SearchGoalCandidate &candidate, ReachLabel label)
    {
        if (leaf.observe_failed_voxels.count(candidate.coord) > 0)
        {
            return false;
        }
        if (label == ReachLabel::CERTIFIED)
        {
            return true;
        }
        return !isViewpointRejected(leaf, candidate.coord, failsafe_hitpoint);
    };

    int result = Astar::PATH_NOT_FOUND;
    double obs_ms = 0.0;
    bool used_resume = false;
    observe_astar_.setTargetUnknown(u);
    observe_astar_.setSearchAnchor(openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z()));
    observe_astar_.clearEscapeCorridor();
    observe_astar_.setAllowSoftFrontierTraversal(true);

    if (observe_astar_.sessionMatches(start_ijk, u))
    {
        const size_t removed = observe_astar_.revalidateCandidates(leaf.observe_failed_voxels);
        const bool untried_certified = !observe_astar_.getCertifiedGoalCandidates().empty();
        if (untried_certified || !observe_astar_.openSetEmpty())
        {
            observe_astar_.setGoalCandidatePredicate(predicate);
            const auto t0 = std::chrono::steady_clock::now();
            result = observe_astar_.resume(observe_resume_budget_);
            obs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            observe_astar_.clearGoalCandidatePredicate();
            used_resume = true;
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Observe][Failsafe] resumed search (removed %zu stale, certified %zu, "
                        "contaminated %zu, open %s, %.1f ms)",
                        removed,
                        observe_astar_.getCertifiedGoalCandidates().size(),
                        observe_astar_.getContaminatedGoalCandidates().size(),
                        observe_astar_.openSetEmpty() ? "empty" : "nonempty",
                        obs_ms);
        }
    }

    const bool resume_gave_nothing =
        used_resume &&
        observe_astar_.getCertifiedGoalCandidates().empty() &&
        observe_astar_.getContaminatedGoalCandidates().empty();
    if (!used_resume || resume_gave_nothing)
    {
        // Fresh search: with the failed voxels in the predicate, previously
        // failed certified candidates no longer set certified_found, so
        // contaminated branches get enumerated (Alg. 1 order).
        observe_astar_.setGoalCandidatePredicate(predicate);
        const auto t0 = std::chrono::steady_clock::now();
        result = observe_astar_.search(start_ijk, u);
        obs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        observe_astar_.clearGoalCandidatePredicate();
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Observe][Failsafe] fresh search (certified %zu, contaminated %zu, %.1f ms)",
                    observe_astar_.getCertifiedGoalCandidates().size(),
                    observe_astar_.getContaminatedGoalCandidates().size(),
                    obs_ms);
        if (result != Astar::PATH_FOUND)
        {
            clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
            clearObserveFrustumVis();
            if (observe_astar_.getLastGoalSearchStopReason() == GoalSearchStopReason::EXHAUSTED_NO_GOAL)
            {
                // Every admissible candidate for the locked u has been tried
                // (or none exists): treat like a planning refutation.
                markHitpointExhausted(leaf, canonicalizeHitpoint(leaf.active_plan_hit_point),
                                      "locked unknown: all observe viewpoints failed or none");
            }
            else
            {
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[Observe][Failsafe] no viewpoint for unknown [%d,%d,%d] within budget; "
                            "will retry next tick",
                            u.x(), u.y(), u.z());
            }
            return;
        }
    }
    else if (result != Astar::PATH_FOUND)
    {
        // Resume hit the budget without adding candidates but old ones remain.
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Observe][Failsafe] resume returned %d; selecting among remaining candidates",
                    result);
    }

    if (layer == VisLayer::ROOT ? (pub_observe_debug_tree_->get_subscription_count() > 0)
                                : (pub_subgoal_observe_debug_tree_->get_subscription_count() > 0))
    {
        auto tree_mk = observe_astar_.getDebugTreeMarker(world_frame_id_);
        tree_mk.header.stamp = node_handle_->now();
        publishDebugTreeVis(tree_mk, DebugTreeKind::OBSERVE, layer);
    }

    selectAndPublishObserveViewpoint(leaf, layer, plan_start_pos, plan_start_yaw, obs_ms);
}

void FFAPlannerNode::handleOccludedFrontier(SubgoalNode &leaf, VisLayer layer)
{
    const openvdb::Vec3d hit_pt = leaf.active_plan_hit_point;
    const HitpointKey hitpoint = canonicalizeHitpoint(hit_pt);
    occlusion_analyzer_.analyzeTick(hit_pt);

    Eigen::Vector3d plan_start_pos;
    double plan_start_yaw = 0.0;
    if (!getPlanStartWithCommitment(plan_start_pos, plan_start_yaw))
    {
        return;
    }

    const auto &unknowns = occlusion_analyzer_.getCurrentUnknowns();
    if (unknowns.empty())
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Observe] No unknowns remain near hit point; clearing active observe plan");
        clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
        clearObserveFrustumVis();
        const uint64_t leaf_id = leaf.node_id;
        // Only a child working on the hit it was created for ends here; for
        // a hit on its own guidance it replans along that guidance.
        const bool remove_leaf =
            leaf.type != SubgoalType::ROOT_GOAL &&
            hitpoint == canonicalizeHitpoint(leaf.anchor_point);
        pruneSubgoalChildren(leaf);
        clearNodeExecutionState(leaf);
        occlusion_analyzer_.reset();
        if (remove_leaf && root_subgoal_)
        {
            pruneSubgoalNodeById(*root_subgoal_, leaf_id);
        }
        return;
    }

    if (!leaf.active_plan_has_search_start)
    {
        RCLCPP_WARN_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                             "[Observe] Active hit [%.2f, %.2f, %.2f] has no cached strict-free search start; "
                             "deferring observe",
                             hit_pt.x(), hit_pt.y(), hit_pt.z());
        return;
    }
    const openvdb::Coord start_ijk = leaf.active_plan_search_start_ijk;

    // Lock the observation target: keep the previously locked unknown while
    // it is still unknown and belongs to this hitpoint; otherwise sample a
    // fresh one from Omega(h) (Alg. 1 line 26).
    if (leaf.has_locked_unknown &&
        leaf.locked_unknown_hitpoint == hitpoint &&
        isVoxelUnknown(leaf.locked_unknown))
    {
        // keep
    }
    else
    {
        releaseObserveLock(leaf);
        const size_t idx = static_cast<size_t>(std::rand()) % unknowns.size();
        leaf.locked_unknown = unknowns[idx];
        leaf.locked_unknown_hitpoint = hitpoint;
        leaf.has_locked_unknown = true;
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Observe] Locked unknown [%d,%d,%d] (of %zu) for hit [%.2f, %.2f, %.2f]",
                    leaf.locked_unknown.x(), leaf.locked_unknown.y(), leaf.locked_unknown.z(),
                    unknowns.size(), hit_pt.x(), hit_pt.y(), hit_pt.z());
    }
    const openvdb::Coord target_unknown = leaf.locked_unknown;

    observe_astar_.setTargetUnknown(target_unknown);
    observe_astar_.setSearchAnchor(openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z()));
    observe_astar_.clearEscapeCorridor();
    observe_astar_.setAllowSoftFrontierTraversal(true);
    observe_astar_.setGoalCandidatePredicate(
        [this, &leaf, hitpoint](const SearchGoalCandidate &candidate, ReachLabel label)
        {
            if (leaf.observe_failed_voxels.count(candidate.coord) > 0)
            {
                return false;
            }
            if (label == ReachLabel::CERTIFIED)
            {
                return true;
            }
            return !isViewpointRejected(leaf, candidate.coord, hitpoint);
        });

    auto t0 = std::chrono::steady_clock::now();
    int result = observe_astar_.search(start_ijk, target_unknown);
    double obs_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    observe_astar_.clearGoalCandidatePredicate();
    {
        // Completeness diagnostic: how the observe candidate search ended.
        const GoalSearchStopReason stop = observe_astar_.getLastGoalSearchStopReason();
        const ObserveAstar::SearchCounts &sc = observe_astar_.getSearchCounts();
        const ViewWall &wall = observe_astar_.getLastViewWall();
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Observe][Diag] unknown (%d,%d,%d) hit [%.2f, %.2f, %.2f] | stop=%s %.1f ms open_left=%zu | "
                    "closed cert=%zu cont=%zu | wall r=%.2f h=%.2f at_wall cert=%zu cont=%zu | "
                    "certified goals=%zu contaminated goals=%zu | occ_inflated closed=%zu sight_only goals=%zu",
                    target_unknown.x(), target_unknown.y(), target_unknown.z(),
                    hit_pt.x(), hit_pt.y(), hit_pt.z(),
                    stop == GoalSearchStopReason::TIME_LIMIT          ? "time_limit"
                    : stop == GoalSearchStopReason::EXHAUSTED         ? "exhausted"
                    : stop == GoalSearchStopReason::EXHAUSTED_NO_GOAL ? "exhausted_no_goal"
                                                                       : "none",
                    obs_ms, sc.open_left, sc.closed_certified, sc.closed_contaminated,
                    wall.enabled ? wall.radius : -1.0, wall.enabled ? wall.half_height : -1.0,
                    sc.wall_certified, sc.wall_contaminated,
                    observe_astar_.getCertifiedGoalCandidates().size(),
                    observe_astar_.getContaminatedGoalCandidates().size(),
                    sc.closed_occ_inflated, sc.sight_only_goals);
    }

    if (layer == VisLayer::ROOT ? (pub_observe_debug_tree_->get_subscription_count() > 0)
                                : (pub_subgoal_observe_debug_tree_->get_subscription_count() > 0))
    {
        auto tree_mk = observe_astar_.getDebugTreeMarker(world_frame_id_);
        tree_mk.header.stamp = node_handle_->now();
        publishDebugTreeVis(tree_mk, DebugTreeKind::OBSERVE, layer);
    }

    if (result != Astar::PATH_FOUND)
    {
        clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
        clearObserveFrustumVis();
        const GoalSearchStopReason stop_reason = observe_astar_.getLastGoalSearchStopReason();
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Observe] No viewpoint found for unknown [%d,%d,%d] "
                    "(label-aware %.1fms)",
                    target_unknown.x(), target_unknown.y(), target_unknown.z(),
                    obs_ms);
        if (stop_reason == GoalSearchStopReason::EXHAUSTED_NO_GOAL)
        {
            markHitpointExhausted(leaf, hitpoint, "sampled witness unknown exhausted");
        }
        return;
    }

    selectAndPublishObserveViewpoint(leaf, layer, plan_start_pos, plan_start_yaw, obs_ms);
}

bool FFAPlannerNode::selectAndPublishObserveViewpoint(SubgoalNode &leaf,
                                                      VisLayer layer,
                                                      const Eigen::Vector3d &plan_start_pos,
                                                      double plan_start_yaw,
                                                      double obs_ms)
{
    const openvdb::Vec3d hit_pt = leaf.active_plan_hit_point;
    const openvdb::Coord target_unknown = leaf.locked_unknown;
    auto grid_tf = map_manager_->get_grid_transform();
    const openvdb::Vec3d target_unknown_world = grid_tf->indexToWorld(target_unknown);
    const auto &certified_candidates = observe_astar_.getCertifiedGoalCandidates();
    const auto &contaminated_candidates = observe_astar_.getContaminatedGoalCandidates();
    const bool failsafe_active = leaf.observe_failure_count > 0;

    // The connect searches of this function start at the plan start and end
    // at a certified viewpoint: which certified viewpoint is nearest, and the
    // path to the chosen one. A certified viewpoint is connected to the
    // search start through uninflated space, and so was the robot when it
    // left that region, so a path is expected. A search cut by its time limit
    // concludes nothing: nothing is published, no other class of viewpoint
    // is tried instead, and the next search gets twice the time. A search
    // that ends without a path for any other reason contradicts the map
    // model and is reported as an anomaly.
    const double connect_scale = observe_connect_budget_scale_.load();
    const auto setConnectLimit = [&](bool scaled)
    {
        if (connect_astar_max_search_time_ > 0.0)
        {
            connect_astar_.max_search_time_ =
                connect_astar_max_search_time_ * (scaled ? connect_scale : 1.0);
        }
    };
    const auto holdOnConnectCut = [&](const char *what, double ms, int expansions)
    {
        const double next_scale = std::min(connect_scale * 2.0, 1024.0);
        observe_connect_budget_scale_.store(next_scale);
        clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
        clearObserveFrustumVis();
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Connect] Search from plan start [%.2f, %.2f, %.2f] %s for hit [%.2f, %.2f, %.2f] "
                    "cut by its time limit (%.1f ms, %d expansions): nothing is concluded and nothing "
                    "is published; the next search gets %.2f s",
                    plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(), what,
                    hit_pt.x(), hit_pt.y(), hit_pt.z(), ms, expansions,
                    connect_astar_max_search_time_ * next_scale);
        requestBrakeForSlowPlanning("connect search to an observe viewpoint cut by its time limit");
    };

    bool selected_candidate_path = false;
    ReachLabel selected_label = observe_astar_.getLastPathLabel();
    if (!certified_candidates.empty())
    {
        openvdb::Vec3d selected_goal_world;
        double select_ms = 0.0;
        std::string select_fail;
        const openvdb::Vec3d start_world(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z());
        setConnectLimit(true);
        const bool selected =
            failsafe_active
                ? selectGoalFromSeeds(start_world, certified_candidates,
                                      observe_graze_penalty_vox_, leaf.observe_failed_voxels,
                                      selected_goal_world, &select_ms, &select_fail)
                : selectGoalFromSet(start_world, certified_candidates,
                                    selected_goal_world, &select_ms, &select_fail);
        setConnectLimit(false);
        // Both selectors answer "no free path ..." only after a search.
        const bool select_searched = !selected && select_fail.rfind("no free path", 0) == 0;
        if (selected)
        {
            const openvdb::Coord selected_goal_ijk =
                openvdb::Coord::round(grid_tf->worldToIndex(selected_goal_world));
            if (observe_astar_.extractPathToGoal(selected_goal_ijk, ReachLabel::CERTIFIED))
            {
                selected_candidate_path = true;
                selected_label = ReachLabel::CERTIFIED;
            }
        }
        else if (select_searched &&
                 connect_astar_.getLastGoalSetStop() == ConnectAstar::GoalSetStop::TIME_LIMIT)
        {
            holdOnConnectCut("to the certified viewpoints", select_ms,
                             connect_astar_.getLastGoalSetExpansions());
            return false;
        }
        else
        {
            if (select_searched)
            {
                const openvdb::Coord start_ijk_diag =
                    openvdb::Coord::round(grid_tf->worldToIndex(start_world));
                RCLCPP_ERROR(node_handle_->get_logger(),
                             "[Local][Anomaly] No certified path from the plan start [%.2f, %.2f, %.2f] "
                             "(strict-free %d) to any of the %zu certified viewpoints for hit "
                             "[%.2f, %.2f, %.2f] | connect %s, %.1f ms, %d expansions",
                             plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(),
                             isStrictFreeVoxel(start_ijk_diag) ? 1 : 0, certified_candidates.size(),
                             hit_pt.x(), hit_pt.y(), hit_pt.z(),
                             ConnectAstar::goalSetStopStr(connect_astar_.getLastGoalSetStop()),
                             select_ms, connect_astar_.getLastGoalSetExpansions());
            }
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Observe] %zu certified VPs unreachable from plan start "
                        "[%.2f, %.2f, %.2f] (%s, %.1f ms); falling back to contaminated set",
                        certified_candidates.size(),
                        plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(),
                        select_fail.c_str(), select_ms);
        }
    }
    if (!selected_candidate_path && !contaminated_candidates.empty())
    {
        openvdb::Coord selected_goal_ijk;
        if (selectLowestCostGoalFromSet(contaminated_candidates, selected_goal_ijk) &&
            observe_astar_.extractPathToGoal(selected_goal_ijk, ReachLabel::CONTAMINATED))
        {
            selected_candidate_path = true;
            selected_label = ReachLabel::CONTAMINATED;
        }
    }

    std::vector<openvdb::Vec3d> obs_path = observe_astar_.getPathAstar();
    if (obs_path.empty())
    {
        clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
        clearObserveFrustumVis();
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Observe] Search reached end but returned empty path for unknown [%d,%d,%d]",
                    target_unknown.x(), target_unknown.y(), target_unknown.z());
        return false;
    }
    openvdb::Vec3d viewpoint = obs_path.back();
    const double yaw_dx = target_unknown_world.x() - viewpoint.x();
    const double yaw_dy = target_unknown_world.y() - viewpoint.y();
    double target_yaw = 0.0;
    if (yaw_dx * yaw_dx + yaw_dy * yaw_dy > 1.0e-6)
    {
        target_yaw = std::atan2(yaw_dy, yaw_dx) - fov_cfg_.body_yaw;
    }
    const openvdb::Coord viewpoint_ijk = openvdb::Coord::round(grid_tf->worldToIndex(viewpoint));
    if (selected_label == ReachLabel::CONTAMINATED &&
        isViewpointRejected(leaf, viewpoint_ijk, canonicalizeHitpoint(hit_pt)))
    {
        clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
        clearObserveFrustumVis();
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Observe] Selected contaminated viewpoint voxel [%d,%d,%d] for unknown [%d,%d,%d] is rejected; skipping",
                    viewpoint_ijk.x(), viewpoint_ijk.y(), viewpoint_ijk.z(),
                    target_unknown.x(), target_unknown.y(), target_unknown.z());
        return false;
    }
    if (leaf.observe_failed_voxels.count(viewpoint_ijk) > 0)
    {
        clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
        clearObserveFrustumVis();
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Observe][Failsafe] Selected viewpoint voxel [%d,%d,%d] already failed for unknown "
                    "[%d,%d,%d]; skipping",
                    viewpoint_ijk.x(), viewpoint_ijk.y(), viewpoint_ijk.z(),
                    target_unknown.x(), target_unknown.y(), target_unknown.z());
        return false;
    }

    publishCandidateSetVis(CandidateSetVisKind::OBSERVE,
                           certified_candidates,
                           contaminated_candidates,
                           viewpoint_ijk,
                           true,
                           selected_label);
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Observe] VP candidate set for unknown [%d,%d,%d]: certified %zu, contaminated %zu, selected=%s%s",
                target_unknown.x(), target_unknown.y(), target_unknown.z(),
                certified_candidates.size(), contaminated_candidates.size(),
                selected_label == ReachLabel::CERTIFIED ? "certified" : "contaminated",
                failsafe_active ? " (failsafe seeded)" : "");

    if (selected_label == ReachLabel::CONTAMINATED)
    {
        // A further child for the hit is created by the context the hit
        // belongs to, never by a child standing at its viewpoint for it.
        if (returnChildAtViewpointToParent(leaf, "another viewpoint is needed for the hit"))
        {
            return false;
        }
        SubgoalNode *parent = &leaf;
        const bool parent_has_search_start = leaf.active_plan_has_search_start;
        const openvdb::Coord parent_search_start_ijk = leaf.active_plan_search_start_ijk;
        const openvdb::Vec3d parent_search_start_world = leaf.active_plan_search_start_world;
        // Snapshot the observe lock: createOrUpdateChildSubgoal clears the
        // parent's execution state (and thus the lock); the child inherits
        // it and the parent keeps it as data for when it becomes leaf again.
        const bool lock_valid = leaf.has_locked_unknown;
        const openvdb::Coord lock_u = leaf.locked_unknown;
        const HitpointKey lock_hit = leaf.locked_unknown_hitpoint;
        const auto lock_failed = leaf.observe_failed_voxels;
        const int lock_failures = leaf.observe_failure_count;
        SubgoalNode *child = createOrUpdateChildSubgoal(
            *parent, SubgoalType::OBSERVE_UNKNOWN, hit_pt, viewpoint, target_yaw);
        for (SubgoalNode *n : {parent, child})
        {
            n->has_locked_unknown = lock_valid;
            n->locked_unknown = lock_u;
            n->locked_unknown_hitpoint = lock_hit;
            n->observe_failed_voxels = lock_failed;
            n->observe_failure_count = lock_failures;
        }
        child->active_plan_hit_point = hit_pt;
        child->active_plan_has_search_start = parent_has_search_start;
        child->active_plan_search_start_ijk =
            parent_has_search_start ? parent_search_start_ijk : openvdb::Coord(0, 0, 0);
        child->active_plan_search_start_world =
            parent_has_search_start ? parent_search_start_world : openvdb::Vec3d(0, 0, 0);
        if (parent_has_search_start)
        {
            child->has_certified_guidance_start = true;
            child->certified_guidance_start_ijk = parent_search_start_ijk;
            child->certified_guidance_start_world = parent_search_start_world;
            child->assigned_has_search_start = true;
            child->assigned_search_start_ijk = parent_search_start_ijk;
            child->assigned_search_start_world = parent_search_start_world;
        }
        child->assigned_has_unknown = lock_valid;
        child->assigned_unknown = lock_u;
        child->assigned_unknown_hitpoint = lock_hit;
        // The child's guidance starts where the robot will be when it is
        // followed: the plan start (lookahead) at creation. Not the parent's
        // origin, which the robot may have left long ago.
        {
            const openvdb::Vec3d origin_w(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z());
            child->has_guidance_origin = true;
            child->guidance_origin_world = origin_w;
            child->guidance_origin_ijk =
                openvdb::Coord::round(grid_tf->worldToIndex(origin_w));
        }

        // UNDECIDED keeps the child: its guidance is searched again on the
        // next tick and nothing is recorded.
        if (planGuidanceToSubgoal(*child, plan_start_pos) == GuidanceOutcome::NO_PATH)
        {
            clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
            clearObserveFrustumVis();
            markViewpointRejected(*parent, viewpoint_ijk, canonicalizeHitpoint(hit_pt));
            stashChildNoGood(*parent, *child);
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Subgoal] Label-contaminated observe fallback found viewpoint [%.2f, %.2f, %.2f] but no optimistic guidance path from robot",
                        viewpoint.x(), viewpoint.y(), viewpoint.z());
            pruneSubgoalChildren(*parent);
            return false;
        }

        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Subgoal] Created OBSERVE_UNKNOWN child node %llu for unknown [%d,%d,%d] "
                    "from anchor [%.2f, %.2f, %.2f] to viewpoint [%.2f, %.2f, %.2f] "
                    "(label-aware %.1f ms, guidance %zu pts; "
                    "child will clear along this guidance before approaching the goal)",
                    static_cast<unsigned long long>(child->node_id),
                    target_unknown.x(), target_unknown.y(), target_unknown.z(),
                    hit_pt.x(), hit_pt.y(), hit_pt.z(),
                    viewpoint.x(), viewpoint.y(), viewpoint.z(),
                    obs_ms, child->guidance_path_short.size());

        publishObservePlanVis(obs_path, obs_path, viewpoint, target_unknown_world, layer);
        child->status = SubgoalStatus::ACTIVE;
        return true;
    }

    std::vector<openvdb::Vec3d> obs_short;
    observe_astar_.pathShortenStrict(obs_short);
    pruneSubgoalChildren(leaf);

    RCLCPP_WARN(node_handle_->get_logger(),
                "[Observe] From safe edge [%.2f,%.2f,%.2f], found viewpoint "
                "[%.2f,%.2f,%.2f] yaw=%.2f for unknown [%d,%d,%d] "
                "(certified path %zu pts, short %zu pts, %.1fms)",
                hit_pt.x(), hit_pt.y(), hit_pt.z(),
                viewpoint.x(), viewpoint.y(), viewpoint.z(),
                target_yaw,
                target_unknown.x(), target_unknown.y(), target_unknown.z(),
                obs_path.size(), obs_short.size(), obs_ms);

    publishObservePlanVis(obs_path, obs_short, viewpoint, target_unknown_world, layer);

    openvdb::Coord plan_start_ijk = openvdb::Coord::round(
        grid_tf->worldToIndex(openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z())));

    setConnectLimit(true);
    auto t1 = std::chrono::steady_clock::now();
    int connect_result = connect_astar_.search(plan_start_ijk, viewpoint_ijk);
    double connect_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t1)
                            .count();
    setConnectLimit(false);

    if (layer == VisLayer::ROOT ? (pub_connect_debug_tree_->get_subscription_count() > 0)
                                : (pub_subgoal_connect_debug_tree_->get_subscription_count() > 0))
    {
        auto tree_mk = connect_astar_.getDebugTreeMarker(world_frame_id_);
        tree_mk.header.stamp = node_handle_->now();
        publishDebugTreeVis(tree_mk, DebugTreeKind::CONNECT, layer);
    }

    std::vector<openvdb::Vec3d> connect_path;
    std::vector<openvdb::Vec3d> connect_short;
    if (connect_result != Astar::PATH_FOUND)
    {
        // The observe search's own path from its start to the viewpoint is
        // certified: the robot only needs a certified path onto it.
        const std::string connect_reason = connect_astar_.getLastFailureReasonString();
        const Astar::SearchFailureReason connect_reason_code = connect_astar_.getLastFailureReason();
        const int connect_expansions = connect_astar_.getLastExpansions();
        std::vector<openvdb::Coord> chain;
        chain.reserve(obs_path.size());
        for (const openvdb::Vec3d &p : obs_path)
        {
            chain.push_back(openvdb::Coord::round(grid_tf->worldToIndex(p)));
        }
        double via_ms = 0.0;
        std::string via_failure;
        if (!buildPathViaCertifiedChain(plan_start_ijk, chain, connect_path, connect_short,
                                        &via_ms, &via_failure))
        {
            if (connect_reason_code == Astar::SearchFailureReason::TIME_LIMIT)
            {
                holdOnConnectCut("to the selected viewpoint", connect_ms, connect_expansions);
                return false;
            }
            clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
            clearObserveFrustumVis();
            RCLCPP_ERROR(node_handle_->get_logger(),
                         "[Local][Anomaly] No certified path from the plan start [%.2f, %.2f, %.2f] "
                         "(strict-free %d) to the certified viewpoint [%.2f, %.2f, %.2f] (strict-free %d) "
                         "for hit [%.2f, %.2f, %.2f] | connect %s, %.1f ms, %d expansions | onto the "
                         "observe search's path: %s",
                         plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(),
                         isStrictFreeVoxel(plan_start_ijk) ? 1 : 0,
                         viewpoint.x(), viewpoint.y(), viewpoint.z(),
                         isStrictFreeVoxel(viewpoint_ijk) ? 1 : 0,
                         hit_pt.x(), hit_pt.y(), hit_pt.z(),
                         connect_reason.c_str(), connect_ms, connect_expansions, via_failure.c_str());
            return false;
        }
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Connect] Direct connect to observe viewpoint failed (%s, %.1f ms); joined the observe "
                    "search's certified path instead (%.1f ms)",
                    connect_reason.c_str(), connect_ms, via_ms);
    }
    else
    {
        connect_path = connect_astar_.getPathAstar();
        connect_astar_.pathShortenStrict(connect_short);
        if (connect_short.empty())
        {
            connect_short = connect_path;
        }
    }

    observe_connect_budget_scale_.store(1.0);

    RCLCPP_WARN(node_handle_->get_logger(),
                "[Connect] Found path to observe viewpoint "
                "[%.2f,%.2f,%.2f] yaw=%.2f (raw %zu, short %zu, %.1fms)",
                viewpoint.x(), viewpoint.y(), viewpoint.z(),
                target_yaw, connect_path.size(), connect_short.size(), connect_ms);

    publishConnectPlanVis(connect_path, connect_short, layer);
    clearSecondaryFovPlanVis(layer);
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Observe] Preview stitch disabled; executing precise observe viewpoint only");

    // Always route through the optimizer-aware publisher. When the connect A*
    // result is degenerate (<=1 point, i.e. plan_start already at the observe
    // viewpoint) we synthesize a 2-point [plan_start, viewpoint] path so the
    // optimizer / linear interpolator can still produce a real trajectory
    // (mostly a yaw change). This avoids maintaining a separate yaw-in-place
    // publishing branch with its own reach-tolerance semantics.
    std::vector<openvdb::Vec3d> exec_path = connect_short;
    if (exec_path.size() < 2)
    {
        exec_path = {openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z()),
                     viewpoint};
    }
    if (!interpolateAndPublishTrajectory(exec_path, plan_start_yaw, target_yaw).published)
    {
        // Nothing is in flight for this viewpoint. The unknown stays locked;
        // the next cycle searches its viewpoint again on the current map.
        clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
        clearObserveFrustumVis();
        return false;
    }

    leaf.active_viewpoint = viewpoint;
    leaf.active_anchor_seed = viewpoint;
    leaf.active_target_yaw = target_yaw;
    leaf.active_plan_hit_point = hit_pt;
    leaf.has_active_plan = true;
    leaf.has_preview_plan = false;
    leaf.has_receding_preview_state = false;
    leaf.goal_traj_published = true;
    resetObserveArrivalCounters(leaf);
    needs_escape_corridor_ = true;
    return true;
}

bool FFAPlannerNode::isStrictFreeVoxel(const openvdb::Coord &coord) const
{
    int inflate_val = 0;
    const bool active = map_manager_->query_is_inflated_at_index(coord, inflate_val);
    if (!active)
    {
        return true;
    }

    const bool has_occ = (inflate_val % VDBMap::FRONTIER_INFLATION_DELTA) > 0;
    const bool has_frontier = inflate_val >= VDBMap::FRONTIER_INFLATION_DELTA;
    return !has_occ && !has_frontier;
}

openvdb::Coord FFAPlannerNode::chooseTargetCentricSearchStart(const openvdb::Vec3d &target_hit,
                                                              const openvdb::Vec3d &search_anchor) const
{
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord target_ijk = openvdb::Coord::round(tf->worldToIndex(target_hit));
    if (isStrictFreeVoxel(target_ijk))
    {
        return target_ijk;
    }

    openvdb::Vec3d dir = search_anchor - target_hit;
    const double dir_norm = dir.length();
    if (dir_norm <= 1e-6)
    {
        return target_ijk;
    }

    dir /= dir_norm;
    const double voxel_size = tf->voxelSize()[0];
    const int max_steps = std::max(2, static_cast<int>(std::ceil(dir_norm / voxel_size)) + 1);
    openvdb::Coord last_ijk = target_ijk;
    for (int step = 1; step <= max_steps; ++step)
    {
        const openvdb::Vec3d sample_world = target_hit + dir * (voxel_size * static_cast<double>(step));
        const openvdb::Coord sample_ijk = openvdb::Coord::round(tf->worldToIndex(sample_world));
        if (sample_ijk == last_ijk)
        {
            continue;
        }
        last_ijk = sample_ijk;
        if (isStrictFreeVoxel(sample_ijk))
        {
            return sample_ijk;
        }
    }

    return last_ijk;
}

bool FFAPlannerNode::selectGoalFromSet(const openvdb::Vec3d &start_world,
                                       const std::vector<SearchGoalCandidate> &goal_set,
                                       openvdb::Vec3d &selected_goal_world,
                                       double *elapsed_ms_out,
                                       std::string *failure_reason_out)
{
    if (goal_set.empty())
    {
        if (failure_reason_out)
        {
            *failure_reason_out = "empty goal set";
        }
        return false;
    }

    std::vector<openvdb::Coord> goal_coords;
    goal_coords.reserve(goal_set.size());
    for (const SearchGoalCandidate &candidate : goal_set)
    {
        goal_coords.push_back(candidate.coord);
    }

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord start_ijk = openvdb::Coord::round(tf->worldToIndex(start_world));

    connect_astar_.reset();
    const auto t0 = std::chrono::steady_clock::now();
    const int result = connect_astar_.searchToGoalSet(start_ijk, goal_coords);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    if (elapsed_ms_out)
    {
        *elapsed_ms_out = elapsed_ms;
    }

    if (result != Astar::PATH_FOUND)
    {
        if (failure_reason_out)
        {
            *failure_reason_out = "no free path to certified goal set";
        }
        return false;
    }

    const std::vector<openvdb::Vec3d> connect_path = connect_astar_.getPathAstar();
    if (connect_path.empty())
    {
        if (failure_reason_out)
        {
            *failure_reason_out = "empty connect path to goal set";
        }
        return false;
    }

    selected_goal_world = connect_path.back();
    return true;
}

bool FFAPlannerNode::selectGoalFromSeeds(const openvdb::Vec3d &start_world,
                                         const std::vector<SearchGoalCandidate> &goal_set,
                                         double graze_penalty_vox,
                                         const std::unordered_set<openvdb::Coord, CoordHash> &excluded,
                                         openvdb::Vec3d &selected_goal_world,
                                         double *elapsed_ms_out,
                                         std::string *failure_reason_out)
{
    std::vector<ConnectAstar::GoalSeed> seeds;
    seeds.reserve(goal_set.size());
    size_t n_grazing = 0;
    for (const SearchGoalCandidate &candidate : goal_set)
    {
        if (excluded.count(candidate.coord) > 0)
        {
            continue;
        }
        ConnectAstar::GoalSeed seed;
        seed.coord = candidate.coord;
        seed.init_cost = candidate.grazing ? std::max(0.0, graze_penalty_vox) : 0.0;
        n_grazing += candidate.grazing ? 1 : 0;
        seeds.push_back(seed);
    }
    if (seeds.empty())
    {
        if (failure_reason_out)
        {
            *failure_reason_out = "goal set empty after exclusion";
        }
        return false;
    }

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord start_ijk = openvdb::Coord::round(tf->worldToIndex(start_world));

    connect_astar_.reset();
    const auto t0 = std::chrono::steady_clock::now();
    const int result = connect_astar_.searchToGoalSet(start_ijk, seeds);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    if (elapsed_ms_out)
    {
        *elapsed_ms_out = elapsed_ms;
    }
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Observe][Failsafe] seeded connect over %zu candidates (%zu grazing, penalty %.1f vox): %s",
                seeds.size(), n_grazing, graze_penalty_vox,
                result == Astar::PATH_FOUND ? "ok" : "no path");

    if (result != Astar::PATH_FOUND)
    {
        if (failure_reason_out)
        {
            *failure_reason_out = "no free path to seeded goal set";
        }
        return false;
    }

    const std::vector<openvdb::Vec3d> connect_path = connect_astar_.getPathAstar();
    if (connect_path.empty())
    {
        if (failure_reason_out)
        {
            *failure_reason_out = "empty connect path to seeded goal set";
        }
        return false;
    }

    selected_goal_world = connect_path.back();
    return true;
}

bool FFAPlannerNode::selectLowestCostGoalFromSet(const std::vector<SearchGoalCandidate> &goal_set,
                                                 openvdb::Coord &selected_goal_ijk) const
{
    if (goal_set.empty())
    {
        return false;
    }

    const SearchGoalCandidate *best = &goal_set.front();
    for (const SearchGoalCandidate &candidate : goal_set)
    {
        if (candidate.g_score < best->g_score)
        {
            best = &candidate;
        }
    }
    selected_goal_ijk = best->coord;
    return true;
}

FFAPlannerNode::HitpointKey
FFAPlannerNode::canonicalizeHitpoint(const openvdb::Vec3d &hit_pt) const
{
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    return HitpointKey{openvdb::Coord::round(tf->worldToIndex(hit_pt))};
}

bool FFAPlannerNode::isViewpointRejected(const SubgoalNode &context,
                                         const openvdb::Coord &viewpoint_ijk,
                                         const HitpointKey &hitpoint) const
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    return context.isViewpointRejected(viewpoint_ijk, hitpoint);
}

bool FFAPlannerNode::markViewpointRejected(SubgoalNode &context,
                                           const openvdb::Coord &viewpoint_ijk,
                                           const HitpointKey &hitpoint)
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    return context.rejectViewpoint(viewpoint_ijk, hitpoint);
}

void FFAPlannerNode::takeUpAssignmentAtGoal(SubgoalNode &leaf)
{
    leaf.active_viewpoint = leaf.goal_pos;
    leaf.active_target_yaw = leaf.goal_yaw;
    leaf.active_plan_hit_point = leaf.anchor_point;
    leaf.at_viewpoint_for_anchor = true;
    leaf.has_preview_plan = false;
    leaf.has_receding_preview_state = false;
    resetObserveArrivalCounters(leaf);
    // Back to what the parent asked for: the hits met on the way here used
    // the same working fields.
    const HitpointKey anchor_key = canonicalizeHitpoint(leaf.anchor_point);
    if (leaf.assigned_has_search_start)
    {
        leaf.active_plan_has_search_start = true;
        leaf.active_plan_search_start_ijk = leaf.assigned_search_start_ijk;
        leaf.active_plan_search_start_world = leaf.assigned_search_start_world;
    }
    const bool lock_is_assignment =
        leaf.has_locked_unknown && leaf.locked_unknown_hitpoint == anchor_key;
    if (leaf.assigned_has_unknown && leaf.assigned_unknown_hitpoint == anchor_key &&
        !lock_is_assignment)
    {
        releaseObserveLock(leaf);
        leaf.has_locked_unknown = true;
        leaf.locked_unknown = leaf.assigned_unknown;
        leaf.locked_unknown_hitpoint = leaf.assigned_unknown_hitpoint;
    }
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Subgoal] Node %llu takes up its assignment for hit [%.2f, %.2f, %.2f]: search "
                "start %s, unknown to resolve %s",
                static_cast<unsigned long long>(leaf.node_id),
                leaf.anchor_point.x(), leaf.anchor_point.y(), leaf.anchor_point.z(),
                leaf.active_plan_has_search_start ? "restored" : "none",
                leaf.has_locked_unknown ? "set" : "none");
    leaf.has_active_plan = true;
    // The trajectory to the goal has been flown (or was never needed). Keep
    // this latched so that a drop of the local-phase state does not publish
    // it again.
    leaf.goal_traj_published = true;
    leaf.status = SubgoalStatus::ACTIVE;
}

bool FFAPlannerNode::childAtViewpointOnAssignment(const SubgoalNode &leaf) const
{
    // Only for the hit the child was created for; a hit on the child's own
    // guidance is the child's.
    return leaf.type != SubgoalType::ROOT_GOAL && leaf.at_viewpoint_for_anchor &&
           canonicalizeHitpoint(leaf.active_plan_hit_point) == canonicalizeHitpoint(leaf.anchor_point);
}

bool FFAPlannerNode::returnChildAtViewpointToParent(SubgoalNode &leaf, const char *why)
{
    if (!root_subgoal_ || !childAtViewpointOnAssignment(leaf))
    {
        return false;
    }
    SubgoalNode *parent = findParentSubgoalByChildId(*root_subgoal_, leaf.node_id);
    if (!parent)
    {
        return false;
    }
    const uint64_t leaf_id = leaf.node_id;
    RCLCPP_WARN(node_handle_->get_logger(),
                "[Subgoal] Child node %llu at its viewpoint [%.2f, %.2f, %.2f] is done with hit "
                "[%.2f, %.2f, %.2f] of parent node %llu (%s): removing it, the parent goes on with the hit",
                static_cast<unsigned long long>(leaf_id),
                leaf.goal_pos.x(), leaf.goal_pos.y(), leaf.goal_pos.z(),
                leaf.anchor_point.x(), leaf.anchor_point.y(), leaf.anchor_point.z(),
                static_cast<unsigned long long>(parent->node_id), why);
    // The parent goes on with the same unknown while it is unresolved; the
    // viewpoints the robot stood at without resolving it stay excluded for
    // that unknown. This is not a rejection of the viewpoint.
    const HitpointKey anchor_key = canonicalizeHitpoint(leaf.anchor_point);
    if (leaf.has_locked_unknown && leaf.locked_unknown_hitpoint == anchor_key &&
        isVoxelUnknown(leaf.locked_unknown))
    {
        const bool same_lock = parent->has_locked_unknown &&
                               parent->locked_unknown == leaf.locked_unknown &&
                               parent->locked_unknown_hitpoint == leaf.locked_unknown_hitpoint;
        if (!same_lock)
        {
            releaseObserveLock(*parent);
            parent->has_locked_unknown = true;
            parent->locked_unknown = leaf.locked_unknown;
            parent->locked_unknown_hitpoint = leaf.locked_unknown_hitpoint;
        }
        parent->observe_failed_voxels.insert(leaf.observe_failed_voxels.begin(),
                                             leaf.observe_failed_voxels.end());
        parent->observe_failure_count = std::max(parent->observe_failure_count, leaf.observe_failure_count);
    }
    clearCandidateSetVis(CandidateSetVisKind::OBSERVE);
    clearObserveFrustumVis();
    occlusion_analyzer_.reset();
    pruneSubgoalNodeById(*root_subgoal_, leaf_id);
    return true;
}

bool FFAPlannerNode::markParentViewpointRejected(SubgoalNode &child)
{
    if (!root_subgoal_)
    {
        return false;
    }

    SubgoalNode *parent = findParentSubgoalByChildId(*root_subgoal_, child.node_id);
    if (!parent)
    {
        return false;
    }

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord viewpoint_ijk =
        openvdb::Coord::round(tf->worldToIndex(child.goal_pos));

    const bool inserted =
        markViewpointRejected(*parent, viewpoint_ijk, canonicalizeHitpoint(child.anchor_point));
    stashChildNoGood(*parent, child);
    return inserted;
}

void FFAPlannerNode::stashChildNoGood(SubgoalNode &parent, const SubgoalNode &child)
{
    const HitpointKey dependency = canonicalizeHitpoint(child.anchor_point);
    int failures = 0;
    {
        std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
        parent.stashChild(dependency, child);
        failures = ++child_failures_by_context_[parent.node_id][dependency];
    }
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Refute] Stashed memory of failed child node %llu under hitpoint [%d,%d,%d] of context "
                "node %llu: %zu rejected viewpoints, %zu exhausted hitpoints (failed children for this "
                "hitpoint here: %d)",
                static_cast<unsigned long long>(child.node_id),
                dependency.coord.x(), dependency.coord.y(), dependency.coord.z(),
                static_cast<unsigned long long>(parent.node_id),
                child.rejected_viewpoint_voxels.size(), child.exhausted_hitpoints.size(), failures);
}

bool FFAPlannerNode::isHitpointKeyCleared(const HitpointKey &key) const
{
    int val = 0;
    const bool active = map_manager_->query_is_inflated_at_index(key.coord, val);
    return !(active && val > 0);
}

// Dependency-triggered invalidation (paper Sec. IV-D). Rejection entries are
// failure certificates derived while some recorded hitpoint was blocked; once
// that hitpoint is observed cleared, the entries of the context that recorded
// it and of all descendant contexts are stale. Stashed child memory keyed by
// a cleared hitpoint is dropped individually; if one of the context's own
// exhausted hitpoints is cleared, the context memory is reset as a whole and
// the descendants are pruned (over-invalidation only costs recomputation).
bool FFAPlannerNode::invalidateClearedRejections(SubgoalNode &node)
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);

    if (!node.invalidateCleared([this](const HitpointKey &key)
                                { return isHitpointKeyCleared(key); }))
    {
        return false;
    }

    RCLCPP_INFO(node_handle_->get_logger(),
                "[Refute] An exhausted hitpoint of context node %llu was cleared by new "
                "observations; resetting the context rejection memory and pruning descendants",
                static_cast<unsigned long long>(node.node_id));

    pruneSubgoalChildren(node);
    clearNodeExecutionState(node);
    return true;
}

bool FFAPlannerNode::hasRefutationMemory() const
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    const SubgoalNode *node = root_subgoal_.get();
    while (node)
    {
        if (node->hasRejections())
        {
            return true;
        }
        node = node->child.get();
    }
    return false;
}

void FFAPlannerNode::markHitpointExhausted(SubgoalNode &leaf,
                                           const HitpointKey &hitpoint,
                                           const char *reason)
{
    bool inserted = false;
    ffa::RefutationMemory::Promotion promotion;
    {
        std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
        inserted = leaf.markExhausted(hitpoint, &promotion);
    }
    if (promotion.had_pending)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Refute] Promoted memory of failed children under hitpoint [%d,%d,%d] into context "
                    "node %llu: +%zu rejected viewpoints (of %zu stashed), +%zu exhausted hitpoints "
                    "(of %zu stashed); context now holds %zu rejected viewpoints, %zu exhausted hitpoints",
                    hitpoint.coord.x(), hitpoint.coord.y(), hitpoint.coord.z(),
                    static_cast<unsigned long long>(leaf.node_id),
                    promotion.new_viewpoints, promotion.stashed_viewpoints,
                    promotion.new_hitpoints, promotion.stashed_hitpoints,
                    leaf.rejected_viewpoint_voxels.size(), leaf.exhausted_hitpoints.size());
    }

    if (!inserted)
    {
        return;
    }

    RCLCPP_WARN(node_handle_->get_logger(),
                "[Refute] Exhausted hitpoint class [%d,%d,%d] in context node %llu (%s); "
                "future guidance in this context will avoid it",
                hitpoint.coord.x(), hitpoint.coord.y(), hitpoint.coord.z(),
                static_cast<unsigned long long>(leaf.node_id),
                reason ? reason : "unspecified");

    leaf.has_guidance_progress_floor = false;
    leaf.guidance_progress_floor = openvdb::Vec3d(0, 0, 0);
    pruneSubgoalChildren(leaf);
    clearNodeExecutionState(leaf);
    occlusion_analyzer_.reset();
    if (leaf.type == SubgoalType::ROOT_GOAL)
    {
        need_global_replan_.store(true);
        wakeGlobalPlanner();
    }
    else
    {
        leaf.guidance_path_raw.clear();
        leaf.guidance_path_short.clear();
    }
}

std::unordered_set<openvdb::Coord, CoordHash>
FFAPlannerNode::buildRejectedHitpointBlockedSet(const SubgoalNode *context) const
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    if (!context)
    {
        return {};
    }
    return context->exhaustedBlockedSet();
}

std::unordered_set<openvdb::Coord, CoordHash>
FFAPlannerNode::buildGuidanceBlockedSet(const SubgoalNode &node) const
{
    std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
    return node.guidanceBlockedSet();
}

FFAPlannerNode::FovCandidateState
FFAPlannerNode::classifyCandidateState(const openvdb::Vec3d &viewpoint) const
{
    int inflate_val = 0;
    const Eigen::Vector3d viewpoint_world(viewpoint.x(), viewpoint.y(), viewpoint.z());
    const bool active = map_manager_->query_is_inflated_at_world(viewpoint_world, inflate_val);
    if (!active)
    {
        return FovCandidateState::CERTIFIED;
    }

    const bool has_occ = (inflate_val % VDBMap::FRONTIER_INFLATION_DELTA) > 0;
    const bool has_frontier = inflate_val >= VDBMap::FRONTIER_INFLATION_DELTA;
    if (has_occ)
    {
        return FovCandidateState::INVALID;
    }
    if (has_frontier)
    {
        return FovCandidateState::CONTAMINATED;
    }
    return FovCandidateState::CERTIFIED;
}

bool FFAPlannerNode::findGuidanceLookAheadTarget(const std::vector<openvdb::Vec3d> &path,
                                                 size_t anchor_idx,
                                                 const openvdb::Vec3d &anchor_pt,
                                                 double look_ahead_dist,
                                                 openvdb::Vec3d &target_out) const
{
    if (path.empty())
    {
        return false;
    }

    if (look_ahead_dist <= 1e-3)
    {
        target_out = anchor_pt;
        return true;
    }

    openvdb::Vec3d prev = anchor_pt;
    for (size_t i = std::min(anchor_idx + 1, path.size() - 1); i < path.size(); ++i)
    {
        const openvdb::Vec3d &curr = path[i];
        const double seg_len = (curr - prev).length();
        if (seg_len < 1e-6)
        {
            prev = curr;
            continue;
        }

        if (look_ahead_dist <= seg_len)
        {
            const double ratio = look_ahead_dist / seg_len;
            target_out = prev + (curr - prev) * ratio;
            return true;
        }

        look_ahead_dist -= seg_len;
        prev = curr;
    }

    target_out = path.back();
    return true;
}

bool FFAPlannerNode::buildTargetCentricFovPlan(const SubgoalNode &context,
                                               const openvdb::Vec3d &target_hit,
                                               const openvdb::Vec3d &search_anchor,
                                               const openvdb::Coord &search_start_ijk,
                                               FovClearProfileKind profile_kind,
                                               bool allow_contaminated_traversal,
                                               std::vector<openvdb::Vec3d> &raw_path_out,
                                               std::vector<openvdb::Vec3d> &short_path_out,
                                               openvdb::Vec3d &viewpoint_out,
                                               double &target_yaw_out,
                                               double &elapsed_ms_out,
                                               FovCandidateState &viewpoint_state_out,
                                               VisLayer layer,
                                               bool publish_debug_tree,
                                               CandidateSetSnapshot *candidate_snapshot_out)
{
    if (candidate_snapshot_out)
    {
        *candidate_snapshot_out = CandidateSetSnapshot{};
    }

    auto grid_tf = map_manager_->get_grid_transform();
    const openvdb::Coord target_ijk = openvdb::Coord::round(grid_tf->worldToIndex(target_hit));

    fov_astar_.setActiveClearProfile(profile_kind);
    fov_astar_.setTarget(target_hit);
    fov_astar_.setSearchAnchor(search_anchor);
    fov_astar_.setAllowSoftFrontierTraversal(allow_contaminated_traversal);
    fov_astar_.setViewWall(view_wall_enable_, view_wall_margin_);
    fov_astar_.setOccInflationTraversal(occ_inflation_traversal_, occ_inflation_cost_multiplier_);
    // Both need the finite domain the wall gives.
    fov_astar_.setNoCertifiedSearchTime(view_wall_enable_ ? fov_astar_no_certified_search_time_ : 0.0);
    fov_astar_.setExpandGoalCells(view_wall_enable_ && fov_expand_goal_cells_);
    fov_astar_.clearEscapeCorridor();
    fov_astar_.setGoalCandidatePredicate(
        [this, &context, fov_hitpoint = canonicalizeHitpoint(target_hit)](
            const SearchGoalCandidate &candidate, ReachLabel label)
        {
            if (label == ReachLabel::CERTIFIED)
            {
                return true;
            }
            return !isViewpointRejected(context, candidate.coord, fov_hitpoint);
        });

    fov_astar_.reset();
    const auto t0 = std::chrono::steady_clock::now();
    const int result = fov_astar_.search(search_start_ijk, target_ijk);
    elapsed_ms_out = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    fov_astar_.clearGoalCandidatePredicate();

    // Completeness diagnostic: no certified viewpoint for this target. Which
    // goal test rejected the certified states the search closed, and whether
    // it stopped on its time limit or exhausted the certified region.
    if (fov_astar_.getCertifiedGoalCandidates().empty())
    {
        const GoalSearchStats &st = fov_astar_.getLastGoalSearchStats();
        const GoalSearchStopReason stop = fov_astar_.getLastGoalSearchStopReason();
        const char *stop_str = stop == GoalSearchStopReason::TIME_LIMIT          ? "time_limit"
                               : stop == GoalSearchStopReason::EXHAUSTED         ? "exhausted"
                               : stop == GoalSearchStopReason::EXHAUSTED_NO_GOAL ? "exhausted_no_goal"
                                                                                  : "none";
        const openvdb::Vec3d start_world = grid_tf->indexToWorld(search_start_ijk);
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[FOV][Diag] no certified viewpoint | %s hit [%.2f, %.2f, %.2f] from [%.2f, %.2f, %.2f] | "
                    "stop=%s %.1f ms open_left=%zu | closed cert=%zu cont=%zu | cert in_range=%zu fov_ok=%zu "
                    "visible=%zu rejected=%zu | nearest cert %.2f m (range %.2f..%.2f) | contaminated goals=%zu | "
                    "wall r=%.2f h=%.2f at_wall cert=%zu cont=%zu | occ_inflated closed=%zu sight_only goals=%zu",
                    profile_kind == FovClearProfileKind::STANDARD ? "standard" : "tight",
                    target_hit.x(), target_hit.y(), target_hit.z(),
                    start_world.x(), start_world.y(), start_world.z(),
                    stop_str, elapsed_ms_out, st.open_left, st.closed_certified, st.closed_contaminated,
                    st.cert_in_range, st.cert_fov_ok, st.cert_visible, st.cert_rejected, st.min_cert_dist,
                    fov_astar_.getActiveSafeMinRange(), fov_astar_.getActiveSafeRange(),
                    fov_astar_.getContaminatedGoalCandidates().size(),
                    fov_astar_.getLastViewWall().enabled ? fov_astar_.getLastViewWall().radius : -1.0,
                    fov_astar_.getLastViewWall().enabled ? fov_astar_.getLastViewWall().half_height : -1.0,
                    st.wall_certified, st.wall_contaminated,
                    st.closed_occ_inflated, st.sight_only_goals);
        if (st.sight_only_goals > 0)
        {
            // Where the sight-only candidates lie relative to the target:
            // height band and horizontal distance, split below / level / above.
            size_t n_below = 0, n_level = 0, n_above = 0;
            double z_min = 1.0e9, z_max = -1.0e9, r_min = 1.0e9, r_max = -1.0e9, g_min = 1.0e18;
            double g_min_regular = 1.0e18, g_max_regular = -1.0;
            for (const SearchGoalCandidate &c : fov_astar_.getContaminatedGoalCandidates())
            {
                if (!c.sight_only)
                {
                    g_min_regular = std::min(g_min_regular, c.g_score);
                    g_max_regular = std::max(g_max_regular, c.g_score);
                    continue;
                }
                const openvdb::Vec3d w = grid_tf->indexToWorld(c.coord);
                const double dz = w.z() - target_hit.z();
                const double r = std::hypot(w.x() - target_hit.x(), w.y() - target_hit.y());
                ++(dz < -0.25 ? n_below : dz > 0.25 ? n_above : n_level);
                z_min = std::min(z_min, w.z());
                z_max = std::max(z_max, w.z());
                r_min = std::min(r_min, r);
                r_max = std::max(r_max, r);
                g_min = std::min(g_min, c.g_score);
            }
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[FOV][Diag] sight-only goals %zu: below=%zu level=%zu above=%zu (dz bands at +-0.25 m) | "
                        "z %.2f..%.2f | horiz dist %.2f..%.2f m | min g %.0f | regular contaminated g %.0f..%.0f",
                        st.sight_only_goals, n_below, n_level, n_above, z_min, z_max, r_min, r_max, g_min,
                        g_min_regular, g_max_regular);
        }
        if (diag_candidate_exhaust_ && profile_kind == FovClearProfileKind::STANDARD)
        {
            runCandidateExhaustDiag(target_hit, search_anchor, search_start_ijk);
        }
    }

    if (publish_debug_tree && vis_fov_debug_tree_)
    {
        auto tree_mk = fov_astar_.getDebugTreeMarker(world_frame_id_);
        tree_mk.header.stamp = node_handle_->now();
        publishDebugTreeVis(tree_mk, DebugTreeKind::FOV, layer);
    }

    if (result != Astar::PATH_FOUND)
    {
        raw_path_out.clear();
        short_path_out.clear();
        viewpoint_out = openvdb::Vec3d(0, 0, 0);
        target_yaw_out = 0.0;
        viewpoint_state_out = FovCandidateState::INVALID;
        return false;
    }

    const auto &certified_candidates = fov_astar_.getCertifiedGoalCandidates();
    const auto &contaminated_candidates = fov_astar_.getContaminatedGoalCandidates();

    bool selected_candidate_path = false;
    ReachLabel selected_label = fov_astar_.getLastPathLabel();
    if (!certified_candidates.empty())
    {
        openvdb::Vec3d selected_goal_world;
        double connect_ms = 0.0;
        std::string connect_failure = "certified path extraction failed";
        if (selectGoalFromSet(search_anchor, certified_candidates, selected_goal_world,
                              &connect_ms, &connect_failure))
        {
            const openvdb::Coord selected_goal_ijk =
                openvdb::Coord::round(grid_tf->worldToIndex(selected_goal_world));
            if (fov_astar_.extractPathToGoal(selected_goal_ijk, ReachLabel::CERTIFIED))
            {
                selected_candidate_path = true;
                selected_label = ReachLabel::CERTIFIED;
            }
        }
        if (!selected_candidate_path)
        {
            // Certified viewpoints exist from a(h) but the anchor does not
            // connect to them: a(h) is then not certified-reachable from the
            // anchor (or the connect search ran out of time).
            const GoalSearchStats &st = fov_astar_.getLastGoalSearchStats();
            const GoalSearchStopReason stop = fov_astar_.getLastGoalSearchStopReason();
            const openvdb::Vec3d start_world = grid_tf->indexToWorld(search_start_ijk);
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[FOV][Diag] certified candidates not connectable | hit [%.2f, %.2f, %.2f] a(h) [%.2f, %.2f, %.2f] "
                        "anchor [%.2f, %.2f, %.2f] | %s (connect %.1f ms) | certified %zu contaminated %zu | "
                        "search stop=%s %.1f ms closed cert=%zu cont=%zu",
                        target_hit.x(), target_hit.y(), target_hit.z(),
                        start_world.x(), start_world.y(), start_world.z(),
                        search_anchor.x(), search_anchor.y(), search_anchor.z(),
                        connect_failure.c_str(), connect_ms,
                        certified_candidates.size(), contaminated_candidates.size(),
                        stop == GoalSearchStopReason::TIME_LIMIT  ? "time_limit"
                        : stop == GoalSearchStopReason::EXHAUSTED ? "exhausted"
                                                                  : "other",
                        elapsed_ms_out,
                        static_cast<size_t>(st.closed_certified), static_cast<size_t>(st.closed_contaminated));
        }
    }
    if (!selected_candidate_path && !contaminated_candidates.empty())
    {
        openvdb::Coord selected_goal_ijk;
        if (selectLowestCostGoalFromSet(contaminated_candidates, selected_goal_ijk) &&
            fov_astar_.extractPathToGoal(selected_goal_ijk, ReachLabel::CONTAMINATED))
        {
            selected_candidate_path = true;
            selected_label = ReachLabel::CONTAMINATED;
        }
    }

    raw_path_out = fov_astar_.getPathAstar();
    if (raw_path_out.empty())
    {
        short_path_out.clear();
        viewpoint_out = openvdb::Vec3d(0, 0, 0);
        target_yaw_out = 0.0;
        viewpoint_state_out = FovCandidateState::INVALID;
        return false;
    }

    // Only a certified path is flown. A contaminated one just carries its
    // viewpoint (the child subgoal re-plans guidance from the robot), and with
    // occupancy-inflation traversal it need not be body-feasible at all.
    if (selected_label == ReachLabel::CERTIFIED)
    {
        fov_astar_.pathShortenStrict(short_path_out);
    }
    else
    {
        short_path_out.clear();
    }
    if (short_path_out.empty())
    {
        short_path_out = raw_path_out;
    }

    viewpoint_out = raw_path_out.back();
    const double dx = target_hit.x() - viewpoint_out.x();
    const double dy = target_hit.y() - viewpoint_out.y();
    target_yaw_out = std::atan2(dy, dx) - fov_cfg_.body_yaw;
    const openvdb::Coord viewpoint_ijk = openvdb::Coord::round(grid_tf->worldToIndex(viewpoint_out));
    if (selected_label == ReachLabel::CONTAMINATED &&
        isViewpointRejected(context, viewpoint_ijk, canonicalizeHitpoint(target_hit)))
    {
        raw_path_out.clear();
        short_path_out.clear();
        viewpoint_out = openvdb::Vec3d(0, 0, 0);
        target_yaw_out = 0.0;
        viewpoint_state_out = FovCandidateState::INVALID;
        return false;
    }

    if (selected_label == ReachLabel::CERTIFIED)
    {
        viewpoint_state_out = FovCandidateState::CERTIFIED;
    }
    else
    {
        viewpoint_state_out = classifyCandidateState(viewpoint_out);
        if (viewpoint_state_out == FovCandidateState::CERTIFIED)
        {
            viewpoint_state_out = FovCandidateState::CONTAMINATED;
        }
    }
    const bool valid_viewpoint = (viewpoint_state_out != FovCandidateState::INVALID);
    if (valid_viewpoint && candidate_snapshot_out)
    {
        candidate_snapshot_out->certified_candidates = certified_candidates;
        candidate_snapshot_out->contaminated_candidates = contaminated_candidates;
        candidate_snapshot_out->selected_coord = viewpoint_ijk;
        candidate_snapshot_out->selected_label = selected_label;
        candidate_snapshot_out->has_selected = true;
    }
    return valid_viewpoint;
}

// Completeness diagnostic, read-only for the planner state. For a hitpoint
// whose budgeted FOV search found no certified viewpoint, run on separate
// search instances and to exhaustion inside a wall at the sensing range:
//   (1) the volume-clearing candidate search, and
//   (2) the unknown-observation candidate search for up to three voxels of
//       Omega(h).
// Reports how long exhaustion takes and whether certified candidates exist.
void FFAPlannerNode::runCandidateExhaustDiag(const openvdb::Vec3d &target_hit,
                                             const openvdb::Vec3d &search_anchor,
                                             const openvdb::Coord &search_start_ijk)
{
    auto grid_tf = map_manager_->get_grid_transform();
    const openvdb::Coord target_ijk = openvdb::Coord::round(grid_tf->worldToIndex(target_hit));
    if (static_cast<int>(diag_exhaust_done_.size()) >= diag_candidate_exhaust_max_ ||
        !diag_exhaust_done_.insert(target_ijk).second)
    {
        return;
    }
    const auto stop_name = [](GoalSearchStopReason stop)
    {
        return stop == GoalSearchStopReason::TIME_LIMIT          ? "time_limit"
               : stop == GoalSearchStopReason::EXHAUSTED         ? "exhausted"
               : stop == GoalSearchStopReason::EXHAUSTED_NO_GOAL ? "exhausted_no_goal"
                                                                  : "none";
    };

    diag_fov_astar_.setActiveClearProfile(FovClearProfileKind::STANDARD);
    diag_fov_astar_.setTarget(target_hit);
    diag_fov_astar_.setSearchAnchor(search_anchor);
    diag_fov_astar_.setAllowSoftFrontierTraversal(true);
    diag_fov_astar_.clearEscapeCorridor();
    diag_fov_astar_.clearGoalCandidatePredicate();
    diag_fov_astar_.reset();
    auto t0 = std::chrono::steady_clock::now();
    diag_fov_astar_.search(search_start_ijk, target_ijk);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
        const GoalSearchStats &st = diag_fov_astar_.getLastGoalSearchStats();
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[ExhDiag][FOV] hit [%.2f, %.2f, %.2f] ijk (%d,%d,%d) | wall r=%.2f h=%.2f m | stop=%s %.1f ms open_left=%zu | "
                    "closed cert=%zu cont=%zu | at wall cert=%zu cont=%zu | cert in_range=%zu fov_ok=%zu visible=%zu | "
                    "certified goals=%zu contaminated goals=%zu | occ_inflated closed=%zu sight_only goals=%zu",
                    target_hit.x(), target_hit.y(), target_hit.z(),
                    target_ijk.x(), target_ijk.y(), target_ijk.z(),
                    diag_fov_astar_.getLastViewWall().radius, diag_fov_astar_.getLastViewWall().half_height,
                    stop_name(diag_fov_astar_.getLastGoalSearchStopReason()), ms, st.open_left,
                    st.closed_certified, st.closed_contaminated, st.wall_certified, st.wall_contaminated,
                    st.cert_in_range, st.cert_fov_ok, st.cert_visible,
                    diag_fov_astar_.getCertifiedGoalCandidates().size(),
                    diag_fov_astar_.getContaminatedGoalCandidates().size(),
                    st.closed_occ_inflated, st.sight_only_goals);
    }

    const std::vector<openvdb::Coord> unknowns = occlusion_analyzer_.enumerateUnknownVoxels(target_hit);
    if (unknowns.empty())
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[ExhDiag][Obs] hit [%.2f, %.2f, %.2f] has no unknown voxel in its kernel",
                    target_hit.x(), target_hit.y(), target_hit.z());
        return;
    }
    std::vector<size_t> picks{0};
    if (unknowns.size() > 2)
    {
        picks.push_back(unknowns.size() / 2);
    }
    if (unknowns.size() > 1)
    {
        picks.push_back(unknowns.size() - 1);
    }
    for (const size_t idx : picks)
    {
        const openvdb::Coord u = unknowns[idx];
        diag_observe_astar_.setTargetUnknown(u);
        diag_observe_astar_.setSearchAnchor(search_anchor);
        diag_observe_astar_.clearEscapeCorridor();
        diag_observe_astar_.setAllowSoftFrontierTraversal(true);
        diag_observe_astar_.clearGoalCandidatePredicate();
        t0 = std::chrono::steady_clock::now();
        diag_observe_astar_.search(search_start_ijk, u);
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const ObserveAstar::SearchCounts &dc = diag_observe_astar_.getSearchCounts();
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[ExhDiag][Obs] hit [%.2f, %.2f, %.2f] unknown (%d,%d,%d) #%zu of %zu | wall r=%.2f h=%.2f m | "
                    "stop=%s %.1f ms open_left=%zu | closed cert=%zu cont=%zu | at wall cert=%zu cont=%zu | "
                    "certified goals=%zu contaminated goals=%zu | occ_inflated closed=%zu sight_only goals=%zu",
                    target_hit.x(), target_hit.y(), target_hit.z(), u.x(), u.y(), u.z(),
                    idx, unknowns.size(),
                    diag_observe_astar_.getLastViewWall().radius, diag_observe_astar_.getLastViewWall().half_height,
                    stop_name(diag_observe_astar_.getLastGoalSearchStopReason()), ms, dc.open_left,
                    dc.closed_certified, dc.closed_contaminated, dc.wall_certified, dc.wall_contaminated,
                    diag_observe_astar_.getCertifiedGoalCandidates().size(),
                    diag_observe_astar_.getContaminatedGoalCandidates().size(),
                    dc.closed_occ_inflated, dc.sight_only_goals);
    }
}

bool FFAPlannerNode::buildPathViaCertifiedChain(const openvdb::Coord &plan_start_ijk,
                                                const std::vector<openvdb::Coord> &chain_in,
                                                std::vector<openvdb::Vec3d> &raw_path_out,
                                                std::vector<openvdb::Vec3d> &short_path_out,
                                                double *elapsed_ms_out,
                                                std::string *failure_reason_out)
{
    raw_path_out.clear();
    short_path_out.clear();
    const auto t0 = std::chrono::steady_clock::now();
    const auto fail = [&](const char *why)
    {
        if (elapsed_ms_out)
        {
            *elapsed_ms_out = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
        }
        if (failure_reason_out)
        {
            *failure_reason_out = why;
        }
        return false;
    };

    std::vector<openvdb::Coord> chain;
    chain.reserve(chain_in.size());
    for (const openvdb::Coord &c : chain_in)
    {
        if (chain.empty() || chain.back() != c)
        {
            chain.push_back(c);
        }
    }
    if (chain.empty())
    {
        return fail("empty chain");
    }

    // The chain was certified by the searches that produced it. It is tested
    // again here, link by link, with the line of sight the strict shortener
    // and the corridor builder use, against the map as it is now.
    const double growth_m = connect_astar_.corridorCubeGrowth() + path_shorten::kTouchPad;
    const auto link_clear = [&](const openvdb::Coord &a, const openvdb::Coord &b)
    {
        return map_manager_->segment_clear_of_grown_inflated_index(a, b, growth_m);
    };
    if (!isStrictFreeVoxel(chain.front()))
    {
        return fail("chain start not strict-free");
    }
    for (size_t i = 0; i + 1 < chain.size(); ++i)
    {
        if (!link_clear(chain[i], chain[i + 1]))
        {
            return fail("chain link not certified");
        }
    }

    // Length left to the chain end from each vertex (voxels).
    const auto dist = [](const openvdb::Coord &a, const openvdb::Coord &b)
    {
        const openvdb::Coord d = b - a;
        return std::sqrt(static_cast<double>(d.x() * d.x() + d.y() * d.y() + d.z() * d.z()));
    };
    std::vector<double> remaining(chain.size(), 0.0);
    for (size_t i = chain.size() - 1; i-- > 0;)
    {
        remaining[i] = remaining[i + 1] + dist(chain[i], chain[i + 1]);
    }

    // Where the robot may join the chain: every vertex, and along a long
    // link every few voxels, where the rest of the link passes the line of
    // sight from that voxel. `next` is the first chain vertex after the join.
    struct Join
    {
        double cost = 0.0;
        size_t next = 0;
    };
    std::unordered_map<openvdb::Coord, Join, CoordHash> joins;
    const auto add_join = [&](const openvdb::Coord &c, double cost, size_t next)
    {
        auto it = joins.find(c);
        if (it == joins.end() || cost < it->second.cost)
        {
            joins[c] = Join{cost, next};
        }
    };
    constexpr int kJoinStride = 5; // voxels
    for (size_t i = 0; i < chain.size(); ++i)
    {
        add_join(chain[i], remaining[i], i + 1);
        if (i + 1 >= chain.size())
        {
            break;
        }
        const openvdb::Coord &a = chain[i];
        const openvdb::Coord &b = chain[i + 1];
        const openvdb::Coord d = b - a;
        const int steps = std::max({std::abs(d.x()), std::abs(d.y()), std::abs(d.z())});
        for (int k = kJoinStride; k + kJoinStride <= steps; k += kJoinStride)
        {
            const double f = static_cast<double>(k) / steps;
            const openvdb::Coord w(a.x() + static_cast<int>(std::lround(d.x() * f)),
                                   a.y() + static_cast<int>(std::lround(d.y() * f)),
                                   a.z() + static_cast<int>(std::lround(d.z() * f)));
            if (isStrictFreeVoxel(w) && link_clear(w, b))
            {
                add_join(w, dist(w, b) + remaining[i + 1], i + 1);
            }
        }
    }

    std::vector<ConnectAstar::GoalSeed> seeds;
    seeds.reserve(joins.size());
    for (const auto &kv : joins)
    {
        ConnectAstar::GoalSeed seed;
        seed.coord = kv.first;
        seed.init_cost = kv.second.cost;
        seeds.push_back(seed);
    }

    connect_astar_.reset();
    if (connect_astar_.searchToGoalSet(plan_start_ijk, seeds) != Astar::PATH_FOUND)
    {
        return fail("no certified path from the plan start onto the chain");
    }
    const std::vector<openvdb::Vec3d> join_world = connect_astar_.getPathAstar();
    if (join_world.empty())
    {
        return fail("empty join path");
    }

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    std::vector<openvdb::Coord> full;
    full.reserve(join_world.size() + chain.size());
    for (const openvdb::Vec3d &p : join_world)
    {
        full.push_back(openvdb::Coord::round(tf->worldToIndex(p)));
    }
    const auto joined = joins.find(full.back());
    if (joined == joins.end())
    {
        return fail("join path does not end on the chain");
    }
    for (size_t i = joined->second.next; i < chain.size(); ++i)
    {
        full.push_back(chain[i]);
    }

    raw_path_out.reserve(full.size());
    for (const openvdb::Coord &c : full)
    {
        raw_path_out.push_back(tf->indexToWorld(c));
    }
    short_path_out = connect_astar_.shortenCoordsStrict(full);
    if (short_path_out.empty())
    {
        short_path_out = raw_path_out;
    }
    if (elapsed_ms_out)
    {
        *elapsed_ms_out = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
    }
    if (failure_reason_out)
    {
        failure_reason_out->clear();
    }
    return true;
}

std::vector<openvdb::Coord> FFAPlannerNode::certifiedGuidanceChain(
    const std::vector<openvdb::Vec3d> &local_guidance_path,
    const SafeEdgeHitResult &hit) const
{
    std::vector<openvdb::Coord> chain;
    if (local_guidance_path.empty())
    {
        return chain;
    }
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const bool has_hit = hit.safe_edge_reached || hit.path_blocked;
    if (has_hit && !hit.has_search_start)
    {
        return chain;
    }
    const size_t last_vertex =
        has_hit ? std::min(hit.hit_idx, local_guidance_path.size() - 1) : local_guidance_path.size() - 1;
    for (size_t i = 0; i <= last_vertex; ++i)
    {
        chain.push_back(openvdb::Coord::round(tf->worldToIndex(local_guidance_path[i])));
    }
    if (has_hit)
    {
        chain.push_back(hit.search_start_ijk);
    }
    return chain;
}

bool FFAPlannerNode::buildCertifiedAccessPath(const openvdb::Vec3d &start_world,
                                              const openvdb::Vec3d &goal_world,
                                              std::vector<openvdb::Vec3d> &raw_path_out,
                                              std::vector<openvdb::Vec3d> &short_path_out,
                                              double *elapsed_ms_out,
                                              std::string *failure_reason_out)
{
    auto grid_tf = map_manager_->get_grid_transform();
    const openvdb::Coord start_ijk = openvdb::Coord::round(grid_tf->worldToIndex(start_world));
    const openvdb::Coord goal_ijk = openvdb::Coord::round(grid_tf->worldToIndex(goal_world));

    connect_astar_.reset();
    const auto t0 = std::chrono::steady_clock::now();
    const int result = connect_astar_.search(start_ijk, goal_ijk);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    if (elapsed_ms_out)
    {
        *elapsed_ms_out = elapsed_ms;
    }

    if (result != Astar::PATH_FOUND)
    {
        if (failure_reason_out)
        {
            *failure_reason_out = connect_astar_.getLastFailureReasonString();
        }
        raw_path_out.clear();
        short_path_out.clear();
        return false;
    }

    if (failure_reason_out)
    {
        failure_reason_out->clear();
    }

    raw_path_out = connect_astar_.getPathAstar();
    if (raw_path_out.empty())
    {
        short_path_out.clear();
        return false;
    }

    connect_astar_.pathShortenStrict(short_path_out);
    if (short_path_out.empty())
    {
        short_path_out = raw_path_out;
    }
    return true;
}

// The guidance of the current node is blocked by the voxel the plan starts
// from, and the caller found no certified voxel to restart it from: a voxel
// near the resting robot turned occupied after the robot was sent here, so
// its own voxel now lies in occupied inflation. This is outside
// what the planner guarantees (a voxel known to be free is assumed to stay
// free). The robot leaves along the chain of inflation_escape.hpp. True: the
// escape was published; planning waits until the robot has flown it.
bool FFAPlannerNode::tryInflationEscape(const SafeEdgeHitResult &hit,
                                        const Eigen::Vector3d &plan_start_pos,
                                        double plan_start_yaw)
{
    if (inflation_escape_max_steps_ <= 0)
    {
        return false;
    }
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord start = openvdb::Coord::round(
        tf->worldToIndex(openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z())));
    if (!(hit.hit_ijk == start))
    {
        return false;
    }
    return publishInflationEscape(plan_start_pos, plan_start_yaw, "its own voxel blocks the guidance");
}

// The robot rests in a voxel of occupied inflation that no certified search
// can leave: none of its 26 neighbours is certified, so every search from the
// plan start ends before its first step (a viewpoint is found, but no path to
// it; a connect search runs out or is cut by its time limit). The guidance
// need not pass through that voxel, so tryInflationEscape does not see this:
// a robot at a viewpoint beside its guidance, say. Same cause (a voxel nearby
// turned occupied after the robot was sent here), same way out.
bool FFAPlannerNode::tryInflationEscapeWhenEnclosed(const Eigen::Vector3d &plan_start_pos, double plan_start_yaw)
{
    if (inflation_escape_max_steps_ <= 0)
    {
        return false;
    }
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord start = openvdb::Coord::round(
        tf->worldToIndex(openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z())));
    int start_val = 0;
    if (!map_manager_->query_is_inflated_at_index(start, start_val) ||
        (start_val % VDBMap::FRONTIER_INFLATION_DELTA) <= 0)
    {
        return false;  // not in occupied inflation
    }
    for (int dx = -1; dx <= 1; ++dx)
    {
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dz = -1; dz <= 1; ++dz)
            {
                if ((dx != 0 || dy != 0 || dz != 0) && isStrictFreeVoxel(start.offsetBy(dx, dy, dz)))
                {
                    return false;  // a search can step out of the voxel
                }
            }
        }
    }
    return publishInflationEscape(plan_start_pos, plan_start_yaw, "no certified search can leave its voxel");
}

// The escape itself, for the callers above, which have established that the
// robot is held by its own voxel. True: published; planning waits until the
// robot has flown it.
bool FFAPlannerNode::publishInflationEscape(const Eigen::Vector3d &plan_start_pos, double plan_start_yaw,
                                            const char *why)
{
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord start = openvdb::Coord::round(
        tf->worldToIndex(openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z())));
    // Only from rest. A robot still flying comes to rest first; the next
    // cycle finds the same situation.
    const LookaheadState &la = plan_start_lookahead_;
    constexpr double kRestSpeed = 0.05;  // m/s
    if (la.valid && !la.at_end && la.vel.norm() > kRestSpeed)
    {
        return false;
    }

    inflation_escape::Result escape;
    double start_box_distance = 0.0;
    {
        std::shared_lock<std::shared_mutex> map_lk(map_manager_->get_map_mutex());
        openvdb::FloatGrid::ConstAccessor occ_acc = map_manager_->get_logocc_accessor();
        openvdb::Int32Grid::ConstAccessor inf_acc = map_manager_->get_inflated_accessor();
        const std::vector<openvdb::Coord> &kernel = map_manager_->get_inflation_kernel();
        int half_xy = 1, half_z = 1;
        for (const openvdb::Coord &k : kernel)
        {
            half_xy = std::max({half_xy, std::abs(k.x()), std::abs(k.y())});
            half_z = std::max(half_z, std::abs(k.z()));
        }
        const auto occupied = [&](const openvdb::Coord &c)
        {
            float logodds = 0.0f;
            return map_manager_->query_log_odds_at_index(c, logodds, occ_acc) && logodds > 0.0f;
        };
        const auto known_free = [&](const openvdb::Coord &c)
        {
            float logodds = 0.0f;
            return map_manager_->query_log_odds_at_index(c, logodds, occ_acc) && logodds <= 0.0f;
        };
        const auto inflation_of = [&](const openvdb::Coord &c)
        {
            int val = 0;
            return map_manager_->query_is_inflated_at_index(c, val, inf_acc) ? val : 0;
        };
        const auto inflated = [&](const openvdb::Coord &c)
        {
            return inflation_of(c) > 0;
        };
        const auto occ_inflated = [&](const openvdb::Coord &c)
        {
            return (inflation_of(c) % VDBMap::FRONTIER_INFLATION_DELTA) > 0;
        };
        // Distance to the nearest occupied voxel in safety boxes; only
        // occupied voxels within the box are looked at.
        const auto box_distance = [&](const openvdb::Coord &c)
        {
            double best = std::numeric_limits<double>::infinity();
            for (const openvdb::Coord &k : kernel)
            {
                if (occupied(c + k))
                {
                    best = std::min(best, std::max({std::abs(k.x()) / static_cast<double>(half_xy),
                                                    std::abs(k.y()) / static_cast<double>(half_xy),
                                                    std::abs(k.z()) / static_cast<double>(half_z)}));
                }
            }
            return best;
        };
        start_box_distance = box_distance(start);
        escape = inflation_escape::plan(start, inflation_escape_max_steps_, box_distance, known_free, inflated,
                                        occ_inflated);
    }

    if (!escape.found)
    {
        RCLCPP_ERROR_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                              "[InflationEscape] The robot rests at [%.2f, %.2f, %.2f] inside occupied inflation "
                              "(nearest occupied voxel at %.2f safety boxes) and no voxel outside the inflation is "
                              "within %d voxels through known-free voxels without approaching an occupied voxel; "
                              "planning goes on from here",
                              plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(), start_box_distance,
                              inflation_escape_max_steps_);
        return false;
    }

    std::vector<openvdb::Vec3d> path;
    path.reserve(escape.chain.size() + 1);
    path.emplace_back(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z());
    for (const openvdb::Coord &c : escape.chain)
    {
        path.push_back(tf->indexToWorld(c));
    }
    // Not optimized and not checked against the certified set: the path
    // starts inside inflation by definition.
    if (!interpolateAndPublishTrajectory(path, plan_start_yaw, plan_start_yaw, false, false).published)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[InflationEscape] The escape from [%.2f, %.2f, %.2f] could not be published; planning goes "
                    "on from here",
                    plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z());
        return false;
    }
    inflation_escape_active_ = true;
    inflation_escape_endpoint_ = path.back();
    inflation_escape_deadline_ = node_handle_->now() + rclcpp::Duration::from_seconds(5.0);
    RCLCPP_WARN(node_handle_->get_logger(),
                "[InflationEscape] The robot rests at [%.2f, %.2f, %.2f] inside occupied inflation (nearest occupied "
                "voxel at %.2f safety boxes) and %s: leaving for [%.2f, %.2f, %.2f], "
                "%zu voxel step(s), %.2f m, %s",
                plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z(), start_box_distance, why,
                path.back().x(), path.back().y(), path.back().z(), escape.chain.size(),
                escape.length * voxel_size_,
                escape.target_has_standoff ? "one voxel off the inflation" : "at the edge of the inflation");
    return true;
}

bool FFAPlannerNode::buildStartupEscapePrefix(const Eigen::Vector3d &plan_start_pos,
                                              double plan_start_yaw,
                                              std::vector<openvdb::Vec3d> &prefix_out,
                                              Eigen::Vector3d &virtual_start_out)
{
    prefix_out.clear();
    virtual_start_out = plan_start_pos;

    int start_inflate_val = 0;
    const bool start_inflated =
        map_manager_->query_is_inflated_at_world(plan_start_pos, start_inflate_val);
    if (!start_inflated)
    {
        startup_escape_completed_ = true;
        return false;
    }

    const bool start_has_occ = (start_inflate_val % VDBMap::FRONTIER_INFLATION_DELTA) > 0;
    if (start_has_occ)
    {
        return false;
    }

    prefix_out.emplace_back(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z());

    const double step = std::max(voxel_size_, 1.0e-2);
    const int max_steps = std::max(1, static_cast<int>(std::ceil(1.0 / step)));
    const double cos_yaw = std::cos(plan_start_yaw);
    const double sin_yaw = std::sin(plan_start_yaw);

    for (int i = 1; i <= max_steps; ++i)
    {
        const Eigen::Vector3d sample =
            plan_start_pos + Eigen::Vector3d(step * i * cos_yaw,
                                             step * i * sin_yaw,
                                             0.0);

        int inflate_val = 0;
        const bool active = map_manager_->query_is_inflated_at_world(sample, inflate_val);
        const bool has_occ = active && ((inflate_val % VDBMap::FRONTIER_INFLATION_DELTA) > 0);
        if (has_occ)
        {
            prefix_out.clear();
            virtual_start_out = plan_start_pos;
            return false;
        }

        prefix_out.emplace_back(sample.x(), sample.y(), sample.z());
        if (!active)
        {
            virtual_start_out = sample;
            return true;
        }
    }

    prefix_out.clear();
    virtual_start_out = plan_start_pos;
    return false;
}

bool FFAPlannerNode::buildOptimisticGuidancePath(const openvdb::Vec3d &start_world,
                                                 const openvdb::Vec3d &goal_world,
                                                 std::vector<openvdb::Vec3d> &raw_path_out,
                                                 std::vector<openvdb::Vec3d> &short_path_out,
                                                 double *elapsed_ms_out)
{
    auto grid_tf = map_manager_->get_grid_transform();
    const openvdb::Coord start_ijk = openvdb::Coord::round(grid_tf->worldToIndex(start_world));
    const openvdb::Coord goal_ijk = openvdb::Coord::round(grid_tf->worldToIndex(goal_world));

    std::unordered_set<openvdb::Coord, CoordHash> blocked;
    {
        std::lock_guard<std::recursive_mutex> lk(refute_state_mtx_);
        if (root_subgoal_)
        {
            for (const HitpointKey &hitpoint : root_subgoal_->exhausted_hitpoints)
            {
                blocked.insert(hitpoint.coord);
            }
        }
    }
    blocked.erase(start_ijk);
    subgoal_guidance_astar_.setExtraBlockedVoxels(blocked);
    subgoal_guidance_astar_.reset();
    const auto t0 = std::chrono::steady_clock::now();
    const int result = subgoal_guidance_astar_.search(start_ijk, goal_ijk);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    if (elapsed_ms_out)
    {
        *elapsed_ms_out = elapsed_ms;
    }

    if (result != Astar::PATH_FOUND)
    {
        subgoal_guidance_astar_.clearExtraBlockedVoxels();
        raw_path_out.clear();
        short_path_out.clear();
        return false;
    }

    raw_path_out = subgoal_guidance_astar_.getPathAstar();
    if (raw_path_out.empty())
    {
        subgoal_guidance_astar_.clearExtraBlockedVoxels();
        short_path_out.clear();
        return false;
    }

    subgoal_guidance_astar_.pathShorten(short_path_out);
    subgoal_guidance_astar_.clearExtraBlockedVoxels();
    if (short_path_out.empty())
    {
        short_path_out = raw_path_out;
    }
    return true;
}

std::vector<openvdb::Vec3d> FFAPlannerNode::prependPathPrefix(const std::vector<openvdb::Vec3d> &prefix,
                                                              const std::vector<openvdb::Vec3d> &suffix) const
{
    if (prefix.empty())
    {
        return suffix;
    }
    if (suffix.empty())
    {
        return prefix;
    }

    std::vector<openvdb::Vec3d> combined = prefix;
    const openvdb::Vec3d &tail = combined.back();
    const openvdb::Vec3d &head = suffix.front();
    const bool duplicate_join = (tail - head).length() <= 1.0e-6;
    combined.insert(combined.end(),
                    suffix.begin() + (duplicate_join ? 1 : 0),
                    suffix.end());
    return combined;
}

bool FFAPlannerNode::activateFovClearSubgoal(SubgoalNode &parent,
                                             const SafeEdgeHitResult *target_hit_context,
                                             const openvdb::Vec3d &target_hit,
                                             const openvdb::Vec3d &viewpoint,
                                             double target_yaw,
                                             const Eigen::Vector3d &plan_start_pos,
                                             double /*plan_start_yaw*/)
{
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const openvdb::Coord viewpoint_ijk = openvdb::Coord::round(tf->worldToIndex(viewpoint));
    if (isViewpointRejected(parent, viewpoint_ijk, canonicalizeHitpoint(target_hit)))
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Subgoal] Refusing rejected FOV_CLEAR viewpoint voxel [%d,%d,%d] "
                    "for hit [%.2f, %.2f, %.2f] -> viewpoint [%.2f, %.2f, %.2f]",
                    viewpoint_ijk.x(), viewpoint_ijk.y(), viewpoint_ijk.z(),
                    target_hit.x(), target_hit.y(), target_hit.z(),
                    viewpoint.x(), viewpoint.y(), viewpoint.z());
        return false;
    }

    // This is the one attempt for the hitpoint, however it ends.
    parent.direct_clear_tried.insert(canonicalizeHitpoint(target_hit));

    SubgoalNode *child = createOrUpdateChildSubgoal(
        parent, SubgoalType::FOV_CLEAR, target_hit, viewpoint, target_yaw);
    if (target_hit_context && target_hit_context->has_search_start)
    {
        child->has_certified_guidance_start = true;
        child->certified_guidance_start_ijk = target_hit_context->search_start_ijk;
        child->certified_guidance_start_world = target_hit_context->search_start_world;
        child->assigned_has_search_start = true;
        child->assigned_search_start_ijk = target_hit_context->search_start_ijk;
        child->assigned_search_start_world = target_hit_context->search_start_world;
    }
    // The child's guidance starts where the robot will be when it is
    // followed: the plan start (lookahead) at creation. Not the parent's
    // origin, which the robot may have left long ago.
    {
        const openvdb::Vec3d origin_w(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z());
        child->has_guidance_origin = true;
        child->guidance_origin_world = origin_w;
        child->guidance_origin_ijk = openvdb::Coord::round(tf->worldToIndex(origin_w));
    }
    // UNDECIDED keeps the child: its guidance is searched again on the next
    // tick and nothing is recorded.
    if (planGuidanceToSubgoal(*child, plan_start_pos) == GuidanceOutcome::NO_PATH)
    {
        markViewpointRejected(parent, viewpoint_ijk, canonicalizeHitpoint(target_hit));
        stashChildNoGood(parent, *child);
        return false;
    }
    if (target_hit_context)
    {
        setActivePlanHitFromSafeEdge(*child, *target_hit_context);
    }
    return true;
}

double FFAPlannerNode::pathLengthWorld(const std::vector<openvdb::Vec3d> &path) const
{
    double total = 0.0;
    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        total += (path[i + 1] - path[i]).length();
    }
    return total;
}

openvdb::Vec3d FFAPlannerNode::samplePointAlongPath(const std::vector<openvdb::Vec3d> &path,
                                                    double distance_along_path) const
{
    if (path.empty())
    {
        return openvdb::Vec3d(0, 0, 0);
    }
    if (distance_along_path <= 0.0)
    {
        return path.front();
    }

    double remaining = distance_along_path;
    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        const openvdb::Vec3d seg = path[i + 1] - path[i];
        const double seg_len = seg.length();
        if (seg_len < 1e-6)
        {
            continue;
        }
        if (remaining <= seg_len)
        {
            return path[i] + seg * (remaining / seg_len);
        }
        remaining -= seg_len;
    }

    return path.back();
}

std::vector<openvdb::Vec3d> FFAPlannerNode::trimPathFromPoint(
    const std::vector<openvdb::Vec3d> &path,
    const openvdb::Vec3d &point) const
{
    if (path.size() < 2)
    {
        return path;
    }

    double best_dist_sq = std::numeric_limits<double>::infinity();
    double best_progress = 0.0;
    double accum = 0.0;

    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        const openvdb::Vec3d ab = path[i + 1] - path[i];
        const double seg_len = ab.length();
        if (seg_len < 1e-6)
        {
            continue;
        }
        double t = (point - path[i]).dot(ab) / (seg_len * seg_len);
        t = std::clamp(t, 0.0, 1.0);
        const openvdb::Vec3d proj = path[i] + ab * t;
        const double dist_sq = (point - proj).lengthSqr();
        if (dist_sq < best_dist_sq)
        {
            best_dist_sq = dist_sq;
            best_progress = accum + t * seg_len;
        }
        accum += seg_len;
    }

    std::vector<openvdb::Vec3d> trimmed;
    trimmed.push_back(samplePointAlongPath(path, best_progress));
    double seg_accum = 0.0;
    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        seg_accum += (path[i + 1] - path[i]).length();
        if (seg_accum > best_progress + 1e-4)
        {
            trimmed.push_back(path[i + 1]);
        }
    }
    if (trimmed.size() == 1 && (trimmed.back() - path.back()).length() > 1e-6)
    {
        trimmed.push_back(path.back());
    }
    return trimmed;
}

std::vector<openvdb::Vec3d> FFAPlannerNode::prefixPathToPoint(
    const std::vector<openvdb::Vec3d> &path,
    const openvdb::Vec3d &point) const
{
    if (path.size() < 2)
    {
        return path;
    }

    double best_dist_sq = std::numeric_limits<double>::infinity();
    double best_progress = 0.0;
    double accum = 0.0;

    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        const openvdb::Vec3d ab = path[i + 1] - path[i];
        const double seg_len = ab.length();
        if (seg_len < 1e-6)
        {
            continue;
        }
        double t = (point - path[i]).dot(ab) / (seg_len * seg_len);
        t = std::clamp(t, 0.0, 1.0);
        const openvdb::Vec3d proj = path[i] + ab * t;
        const double dist_sq = (point - proj).lengthSqr();
        if (dist_sq < best_dist_sq)
        {
            best_dist_sq = dist_sq;
            best_progress = accum + t * seg_len;
        }
        accum += seg_len;
    }

    std::vector<openvdb::Vec3d> prefix;
    prefix.push_back(path.front());
    double seg_accum = 0.0;
    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        const double seg_len = (path[i + 1] - path[i]).length();
        seg_accum += seg_len;
        if (seg_accum + 1.0e-4 < best_progress)
        {
            prefix.push_back(path[i + 1]);
            continue;
        }

        prefix.push_back(samplePointAlongPath(path, best_progress));
        break;
    }

    if (prefix.size() == 1 && (prefix.back() - point).length() > 1.0e-6)
    {
        prefix.push_back(point);
    }
    return prefix;
}

bool FFAPlannerNode::rayTraceClearKnownOcc(const openvdb::Vec3d &sensor_world,
                                           const openvdb::Vec3d &target_world,
                                           RayDiag *diag) const
{
    // Exact Amanatides-Woo traversal (see ray_trace_util.h): the former
    // max-axis sampler could skip thin inclined slabs the segment crosses.
    auto grid_tf = map_manager_->get_grid_transform();
    std::shared_lock<std::shared_mutex> map_lk(map_manager_->get_map_mutex());
    openvdb::FloatGrid::ConstAccessor occ_acc = map_manager_->get_logocc_accessor();

    return ffa::rayTraceVisitClear(
        *grid_tf, sensor_world, target_world,
        [&](const openvdb::Coord &vox) {
            float logodds = 0.0f;
            const bool active =
                map_manager_->query_log_odds_at_index(vox, logodds, occ_acc);
            const bool blocks = active && logodds > 0.0f;
            if (diag != nullptr)
            {
                if (!active)
                {
                    diag->unknown.push_back(vox);
                }
                if (blocks)
                {
                    diag->blocked = true;
                    diag->blocker = vox;
                    diag->blocker_logodds = logodds;
                }
            }
            return blocks;
        });
}

bool FFAPlannerNode::isTargetClearableFromAnchor(const openvdb::Vec3d &anchor_body_world,
                                                 const openvdb::Vec3d &target_world,
                                                 FovClearProfileKind profile_kind,
                                                 bool *geometry_ok,
                                                 RayDiag *ray) const
{
    const double dx = target_world.x() - anchor_body_world.x();
    const double dy = target_world.y() - anchor_body_world.y();
    double psi_body = 0.0;
    if (dx * dx + dy * dy >= 1e-12)
    {
        psi_body = std::atan2(dy, dx) - fov_cfg_.body_yaw;
    }
    return isTargetClearableFromAnchorYaw(anchor_body_world, target_world,
                                          profile_kind, psi_body,
                                          /*check_horizontal=*/false,
                                          geometry_ok, ray);
}

bool FFAPlannerNode::isTargetClearableFromAnchorYaw(const openvdb::Vec3d &anchor_body_world,
                                                    const openvdb::Vec3d &target_world,
                                                    FovClearProfileKind profile_kind,
                                                    double psi_body,
                                                    bool check_horizontal,
                                                    bool *geometry_ok,
                                                    RayDiag *ray) const
{
    if (geometry_ok != nullptr)
    {
        *geometry_ok = false;
    }
    const FovClearProfile &profile =
        (profile_kind == FovClearProfileKind::STANDARD) ? fov_standard_profile_ : fov_tight_profile_;

    // Worst-case horizontal half-extent of the world-axis-aligned inflation
    // box (45-degree azimuth diagonal); must stay in sync with
    // FovAstar::updateActiveProfileCache so preview/visibility checks agree
    // with the search goal test.
    const double inflate_rxy = std::sqrt(2.0) * profile.inflate_rxy;
    const double inflate_rz = profile.inflate_rz;
    const double margin_R = std::sqrt(inflate_rxy * inflate_rxy + inflate_rz * inflate_rz);
    const double safe_range = std::max(fov_cfg_.range - margin_R, 0.0);
    const double safe_min_range = std::max(fov_cfg_.fov_min_range + margin_R, 0.0);

    const double cos_psi = std::cos(psi_body);
    const double sin_psi = std::sin(psi_body);

    const Eigen::Vector3d t_bs(fov_cfg_.body_x, fov_cfg_.body_y, fov_cfg_.body_z);
    const Eigen::Matrix3d R_bs =
        (Eigen::AngleAxisd(fov_cfg_.body_yaw, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(fov_cfg_.body_pitch, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(fov_cfg_.body_roll, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();

    const openvdb::Vec3d sensor_world(
        anchor_body_world.x() + t_bs.x() * cos_psi - t_bs.y() * sin_psi,
        anchor_body_world.y() + t_bs.x() * sin_psi + t_bs.y() * cos_psi,
        anchor_body_world.z() + t_bs.z());

    Eigen::Matrix3d R_yaw;
    R_yaw << cos_psi, -sin_psi, 0,
        sin_psi, cos_psi, 0,
        0, 0, 1;
    const Eigen::Matrix3d R_ws = R_yaw * R_bs;

    const Eigen::Vector3d d_w(target_world.x() - sensor_world.x(),
                              target_world.y() - sensor_world.y(),
                              target_world.z() - sensor_world.z());
    const Eigen::Vector3d d_s = R_ws.transpose() * d_w;

    const double d_h = d_s.x();
    const double d_norm = d_s.norm();
    const double theta_1 = std::atan2(d_s.z() + inflate_rz, d_h - inflate_rxy);
    const double theta_2 = std::atan2(d_s.z() - inflate_rz, d_h - inflate_rxy);

    const bool range_ok = (d_norm < safe_range) && (safe_range > 0.0);
    const bool min_range_ok = d_norm > safe_min_range;
    const bool theta1_ok = theta_1 < fov_cfg_.theta_u;
    const bool theta2_ok = theta_2 > fov_cfg_.theta_d;

    if (!(range_ok && min_range_ok && theta1_ok && theta2_ok))
    {
        return false;
    }

    if (check_horizontal)
    {
        // With a caller-fixed yaw the target is no longer on the optical
        // axis; require azimuth containment. Default bound reuses theta_u,
        // conservative for sensors whose horizontal FOV >= vertical FOV.
        const double theta_h = (fov_theta_h_ > 0.0) ? fov_theta_h_ : fov_cfg_.theta_u;
        const double az = std::atan2(std::abs(d_s.y()), d_h);
        if (!(az < theta_h))
        {
            return false;
        }
    }

    if (geometry_ok != nullptr)
    {
        *geometry_ok = true;
    }
    return rayTraceClearKnownOcc(sensor_world, target_world, ray);
}

FFAPlannerNode::ViewpointCheck FFAPlannerNode::checkViewpointByCellStandard(
    const openvdb::Vec3d &viewpoint, const openvdb::Vec3d &target) const
{
    // The same three conditions, on the same voxel centre, as
    // VisibilityCellBuilder::build applies to each voxel of the cell.
    ViewpointCheck check;
    const auto tf = map_manager_->get_grid_transform();
    const openvdb::Vec3d body = tf->indexToWorld(openvdb::Coord::round(tf->worldToIndex(viewpoint)));
    const Eigen::Vector3d body_eig(body.x(), body.y(), body.z());
    check.logodds_known = map_manager_->query_log_odds_at_world(body_eig, check.logodds);
    if (!map_manager_->query_is_inflated_at_world(body_eig, check.inflate_val))
    {
        check.inflate_val = 0;
    }
    isTargetClearableFromAnchor(body, target, FovClearProfileKind::STANDARD, &check.geometry_ok, &check.ray);
    return check;
}

void FFAPlannerNode::recordViewpointSelection(const openvdb::Vec3d &viewpoint,
                                              const openvdb::Vec3d &target) const
{
    const ViewpointCheck check = checkViewpointByCellStandard(viewpoint, target);
    ViewpointSelectRecord rec;
    rec.viewpoint = openvdb::Coord::round(map_manager_->get_grid_transform()->worldToIndex(viewpoint));
    rec.target = target;
    rec.stamp = node_handle_->now();
    rec.pass = check.pass();
    rec.ray_unknown = check.ray.unknown;
    if (viewpoint_select_records_.size() >= 32)
    {
        viewpoint_select_records_.erase(viewpoint_select_records_.begin());
    }
    viewpoint_select_records_.push_back(rec);

    const int occ_n = check.inflate_val % VDBMap::FRONTIER_INFLATION_DELTA;
    const int frontier_n = check.inflate_val / VDBMap::FRONTIER_INFLATION_DELTA;
    if (rec.pass)
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[VisDiag] select vp [%.2f, %.2f, %.2f] target [%.2f, %.2f, %.2f]: cell standard PASS "
                    "(%zu unknown voxels on the ray)",
                    viewpoint.x(), viewpoint.y(), viewpoint.z(), target.x(), target.y(), target.z(),
                    rec.ray_unknown.size());
    }
    else
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[VisDiag] select vp [%.2f, %.2f, %.2f] target [%.2f, %.2f, %.2f]: cell standard FAIL "
                    "(map changed after the search snapshot) | "
                    "logodds %s %.2f, inflation occ %d frontier %d, geometry %s, ray %s [%d,%d,%d] logodds %.2f",
                    viewpoint.x(), viewpoint.y(), viewpoint.z(), target.x(), target.y(), target.z(),
                    check.logodds_known ? "known" : "UNKNOWN", check.logodds, occ_n, frontier_n,
                    check.geometry_ok ? "ok" : "FAIL", check.ray.blocked ? "BLOCKED by" : "clear",
                    check.ray.blocker.x(), check.ray.blocker.y(), check.ray.blocker.z(),
                    check.ray.blocker_logodds);
    }
}

void FFAPlannerNode::diagnoseViewpointNotVisible(const openvdb::Vec3d &viewpoint,
                                                 const openvdb::Vec3d &target) const
{
    const auto tf = map_manager_->get_grid_transform();
    const openvdb::Coord vp_ijk = openvdb::Coord::round(tf->worldToIndex(viewpoint));
    const ViewpointCheck now = checkViewpointByCellStandard(viewpoint, target);
    const ViewpointSelectRecord *rec = nullptr;
    for (auto it = viewpoint_select_records_.rbegin(); it != viewpoint_select_records_.rend(); ++it)
    {
        if (it->viewpoint == vp_ijk)
        {
            rec = &*it;
            break;
        }
    }
    const int occ_n = now.inflate_val % VDBMap::FRONTIER_INFLATION_DELTA;
    const int frontier_n = now.inflate_val / VDBMap::FRONTIER_INFLATION_DELTA;

    // Nearest occupied voxel around the viewpoint, when it is occ-inflated.
    openvdb::Coord near_occ(0, 0, 0);
    float near_occ_logodds = 0.0f;
    int near_occ_d2 = -1;
    if (occ_n > 0)
    {
        std::shared_lock<std::shared_mutex> map_lk(map_manager_->get_map_mutex());
        openvdb::FloatGrid::ConstAccessor occ_acc = map_manager_->get_logocc_accessor();
        const int r = 10;
        for (int dx = -r; dx <= r; ++dx)
            for (int dy = -r; dy <= r; ++dy)
                for (int dz = -r; dz <= r; ++dz)
                {
                    float lo = 0.0f;
                    const openvdb::Coord c = vp_ijk.offsetBy(dx, dy, dz);
                    const int d2 = dx * dx + dy * dy + dz * dz;
                    if (map_manager_->query_log_odds_at_index(c, lo, occ_acc) && lo > 0.0f &&
                        (near_occ_d2 < 0 || d2 < near_occ_d2))
                    {
                        near_occ_d2 = d2;
                        near_occ = c;
                        near_occ_logodds = lo;
                    }
                }
    }

    const bool same_target = rec != nullptr && (rec->target - target).length() < 1.0e-6;
    bool blocker_was_unknown = false;
    if (rec != nullptr && now.ray.blocked)
    {
        blocker_was_unknown =
            std::find(rec->ray_unknown.begin(), rec->ray_unknown.end(), now.ray.blocker) != rec->ray_unknown.end();
    }

    const char *cls = "?";
    if (rec == nullptr)
    {
        cls = "NO_SELECT_RECORD";
    }
    else if (!rec->pass)
    {
        // The search holds the map read lock, so a queued cloud is written
        // right after it returns and before the selection check runs.
        cls = "CHANGED_AFTER_SEARCH (the map changed between the search snapshot and the selection check)";
    }
    else if (!same_target)
    {
        cls = "TARGET_CHANGED (cell target is not the one the viewpoint was selected for)";
    }
    else if (now.pass())
    {
        cls = "PASSES_NOW (the viewpoint voxel meets the cell standard; the cell failed for another reason)";
    }
    else if (!now.logodds_known)
    {
        cls = "VP_UNKNOWN (viewpoint voxel has no occupancy evidence)";
    }
    else if (now.logodds > 0.0f)
    {
        cls = "FLIP (viewpoint voxel became occupied)";
    }
    else if (occ_n > 0)
    {
        cls = "FLIP (a voxel near the viewpoint became occupied; viewpoint now occ-inflated)";
    }
    else if (frontier_n > 0)
    {
        cls = "FRONTIER (viewpoint now frontier-inflated)";
    }
    else if (!now.geometry_ok)
    {
        cls = "GEOMETRY (range or view angle, unexpected)";
    }
    else if (now.ray.blocked)
    {
        cls = blocker_was_unknown ? "NEW_OBSERVATION (ray blocker was unknown when selected)"
                                  : "FLIP (ray blocker was known free when selected)";
    }

    RCLCPP_WARN(node_handle_->get_logger(),
                "[VisDiag] cell vp [%.2f, %.2f, %.2f] ijk [%d,%d,%d] target [%.2f, %.2f, %.2f] | class=%s | "
                "selected %.2f s ago | now: logodds %s %.2f, inflation occ %d frontier %d, geometry %s, "
                "ray %s [%d,%d,%d] logodds %.2f | nearest occupied [%d,%d,%d] logodds %.2f at %.1f voxels",
                viewpoint.x(), viewpoint.y(), viewpoint.z(), vp_ijk.x(), vp_ijk.y(), vp_ijk.z(),
                target.x(), target.y(), target.z(), cls,
                rec != nullptr ? (node_handle_->now() - rec->stamp).seconds() : -1.0,
                now.logodds_known ? "known" : "UNKNOWN", now.logodds, occ_n, frontier_n,
                now.geometry_ok ? "ok" : "FAIL", now.ray.blocked ? "BLOCKED by" : "clear",
                now.ray.blocker.x(), now.ray.blocker.y(), now.ray.blocker.z(), now.ray.blocker_logodds,
                near_occ.x(), near_occ.y(), near_occ.z(), near_occ_logodds,
                near_occ_d2 >= 0 ? std::sqrt(static_cast<double>(near_occ_d2)) : -1.0);
}

bool FFAPlannerNode::buildVisibilityAnchorCell(const openvdb::Vec3d &witness_viewpoint,
                                               const openvdb::Vec3d &target_world,
                                               traj_optimizer::VisibilityCell &cell_out) const
{
    VisibilityCellBuilder::Config config;
    config.roi_xy = visibility_cell_roi_xy_;
    config.roi_z = visibility_cell_roi_z_;
    config.voxel_size = voxel_size_;
    config.body_sensor_yaw = fov_cfg_.body_yaw;
    config.cube_growth = traj_optimizer_ ? traj_optimizer_->obstacleCubeGrowth() : 0.0;

    // Every voxel is tested under the yaw commanded at the observation knot,
    // so the target must also lie inside the horizontal field of view.
    VisibilityCellBuilder builder(
        map_manager_,
        config,
        [this](const openvdb::Vec3d &body_world,
               const openvdb::Vec3d &target_world_cb,
               FovClearProfileKind profile_kind,
               double psi_body)
        {
            return isTargetClearableFromAnchorYaw(body_world,
                                                  target_world_cb,
                                                  profile_kind,
                                                  psi_body,
                                                  /*check_horizontal=*/true);
        },
        node_handle_->get_logger());
    return builder.build(witness_viewpoint, target_world, cell_out);
}

double FFAPlannerNode::yawTowardTarget(const openvdb::Vec3d &from,
                                       const openvdb::Vec3d &target) const
{
    const double dx = target.x() - from.x();
    const double dy = target.y() - from.y();
    if (dx * dx + dy * dy <= 1.0e-6)
    {
        return 0.0;
    }
    return std::atan2(dy, dx) - fov_cfg_.body_yaw;
}

double FFAPlannerNode::projectProgressAlongPath(
    const std::vector<openvdb::Vec3d> &path,
    const openvdb::Vec3d &point) const
{
    if (path.size() < 2)
    {
        return 0.0;
    }

    double best_dist_sq = std::numeric_limits<double>::infinity();
    double best_progress = 0.0;
    double accum = 0.0;
    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        const openvdb::Vec3d ab = path[i + 1] - path[i];
        const double seg_len = ab.length();
        if (seg_len < 1.0e-6)
        {
            continue;
        }

        double t = (point - path[i]).dot(ab) / (seg_len * seg_len);
        t = std::clamp(t, 0.0, 1.0);
        const openvdb::Vec3d proj = path[i] + ab * t;
        const double dist_sq = (point - proj).lengthSqr();
        if (dist_sq < best_dist_sq)
        {
            best_dist_sq = dist_sq;
            best_progress = accum + t * seg_len;
        }
        accum += seg_len;
    }
    return best_progress;
}

std::vector<openvdb::Vec3d> FFAPlannerNode::localGuidancePath(
    const SubgoalNode &node) const
{
    if (!node.has_guidance_progress_floor)
    {
        return node.guidance_path_short;
    }

    return trimPathFromPoint(node.guidance_path_short,
                             node.guidance_progress_floor);
}

bool FFAPlannerNode::isAheadOfGuidanceProgressFloor(
    const SubgoalNode &node,
    const openvdb::Vec3d &point,
    double eps) const
{
    if (!node.has_guidance_progress_floor)
    {
        return true;
    }

    const double floor_progress =
        projectProgressAlongPath(node.guidance_path_short,
                                 node.guidance_progress_floor);
    const double point_progress =
        projectProgressAlongPath(node.guidance_path_short, point);
    return point_progress > floor_progress + eps;
}

void FFAPlannerNode::advanceGuidanceProgressFloor(
    SubgoalNode &node,
    const openvdb::Vec3d &point)
{
    if (!isAheadOfGuidanceProgressFloor(node, point, -1.0e-4))
    {
        return;
    }

    node.guidance_progress_floor = point;
    node.has_guidance_progress_floor = true;
}

bool FFAPlannerNode::buildPreviewProgressWindow(
    const openvdb::Vec3d &anchor_viewpoint,
    const std::vector<openvdb::Vec3d> &guidance_path,
    const openvdb::Vec3d &window_start,
    double lookahead_dist,
    FovClearProfileKind profile_kind,
    PreviewProgressWindow &window_out) const
{
    window_out = PreviewProgressWindow{};
    if (guidance_path.size() < 2)
    {
        return false;
    }

    std::vector<openvdb::Vec3d> tail = trimPathFromPoint(guidance_path, window_start);
    if (tail.size() < 2)
    {
        return false;
    }

    const double total_len = pathLengthWorld(tail);
    if (total_len <= 1.0e-6)
    {
        return false;
    }

    const double step = std::max(voxel_size_, 1.0e-3);
    const double window_len = std::min(std::max(lookahead_dist, step), total_len);
    const openvdb::Vec3d window_end = samplePointAlongPath(tail, window_len);
    const std::vector<openvdb::Vec3d> window_path = prefixPathToPoint(tail, window_end);

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    return fillPreviewProgressWindow(anchor_viewpoint,
                                     window_path,
                                     openvdb::Coord::round(tf->worldToIndex(window_start)),
                                     openvdb::Coord::round(tf->worldToIndex(window_end)),
                                     profile_kind,
                                     window_out);
}

bool FFAPlannerNode::buildPreviewProgressWindowToTarget(
    const openvdb::Vec3d &anchor_viewpoint,
    const std::vector<openvdb::Vec3d> &guidance_path,
    const openvdb::Vec3d &window_start,
    const openvdb::Vec3d &window_end,
    FovClearProfileKind profile_kind,
    PreviewProgressWindow &window_out) const
{
    window_out = PreviewProgressWindow{};
    if (guidance_path.size() < 2)
    {
        return false;
    }

    std::vector<openvdb::Vec3d> tail = trimPathFromPoint(guidance_path, window_start);
    if (tail.size() < 2)
    {
        return false;
    }

    const double end_progress = projectProgressAlongPath(tail, window_end);
    if (end_progress <= 1.0e-6)
    {
        return false;
    }

    const std::vector<openvdb::Vec3d> window_path =
        prefixPathToPoint(tail, samplePointAlongPath(tail, end_progress));

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    return fillPreviewProgressWindow(anchor_viewpoint,
                                     window_path,
                                     openvdb::Coord::round(tf->worldToIndex(window_start)),
                                     openvdb::Coord::round(tf->worldToIndex(window_end)),
                                     profile_kind,
                                     window_out);
}

// Observation targets are voxel centres. The window runs from the start voxel
// to the end voxel; each sample in between is the voxel that a point of the
// guidance polyline lies in, taken once and in guidance order.
bool FFAPlannerNode::fillPreviewProgressWindow(
    const openvdb::Vec3d &anchor_viewpoint,
    const std::vector<openvdb::Vec3d> &window_path,
    const openvdb::Coord &start_ijk,
    const openvdb::Coord &end_ijk,
    FovClearProfileKind profile_kind,
    PreviewProgressWindow &window_out) const
{
    window_out = PreviewProgressWindow{};
    const double actual_len = pathLengthWorld(window_path);
    if (actual_len <= 1.0e-6)
    {
        return false;
    }

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    std::unordered_set<openvdb::Coord, CoordHash> seen{start_ijk};
    const auto add_sample = [&](const openvdb::Coord &ijk, double progress)
    {
        if (seen.insert(ijk).second)
        {
            window_out.samples.push_back(tf->indexToWorld(ijk));
            window_out.sample_progress.push_back(progress);
        }
    };

    const double step = std::max(voxel_size_, 1.0e-3);
    for (double d = step; d < actual_len; d += step)
    {
        add_sample(openvdb::Coord::round(
                       tf->worldToIndex(samplePointAlongPath(window_path, d))),
                   d);
    }
    add_sample(end_ijk, actual_len);
    if (window_out.samples.empty())
    {
        return false;
    }

    window_out.window_start = tf->indexToWorld(start_ijk);
    window_out.window_end = window_out.samples.back();
    window_out.predicted_clear_point = window_out.window_start;
    window_out.predicted_clear_distance = 0.0;
    window_out.valid = true;

    for (size_t rev = window_out.samples.size(); rev > 0; --rev)
    {
        const size_t i = rev - 1;
        if (isTargetClearableFromAnchor(anchor_viewpoint,
                                        window_out.samples[i],
                                        profile_kind))
        {
            window_out.predicted_clear_point = window_out.samples[i];
            window_out.predicted_clear_distance = window_out.sample_progress[i];
            return true;
        }
    }

    return true;
}

bool FFAPlannerNode::findFreshCertifiedWindowJump(
    const openvdb::Vec3d &anchor_viewpoint,
    const std::vector<openvdb::Vec3d> &guidance_path,
    const openvdb::Vec3d &window_start,
    openvdb::Vec3d &jump_point_out,
    std::vector<openvdb::Vec3d> *connect_path_out)
{
    if (connect_path_out)
    {
        connect_path_out->clear();
    }
    if (guidance_path.size() < 2)
    {
        return false;
    }

    std::vector<openvdb::Vec3d> tail = trimPathFromPoint(guidance_path, window_start);
    if (tail.size() < 2)
    {
        return false;
    }

    const double total_len = pathLengthWorld(tail);
    if (total_len <= 1.0e-6)
    {
        return false;
    }

    const double step = std::max(voxel_size_, 1.0e-3);
    const double window_len = std::min(std::max(fov_stitch_lookahead_dist_, step), total_len);

    std::vector<openvdb::Coord> goal_coords;
    goal_coords.reserve(static_cast<size_t>(std::ceil(window_len / step)) + 1);
    std::unordered_set<openvdb::Coord, CoordHash> seen_goals;

    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    for (double d = step; d < window_len; d += step)
    {
        const openvdb::Coord sample_ijk =
            openvdb::Coord::round(tf->worldToIndex(samplePointAlongPath(tail, d)));
        if (seen_goals.insert(sample_ijk).second && isStrictFreeVoxel(sample_ijk))
        {
            goal_coords.push_back(sample_ijk);
        }
    }

    const openvdb::Coord end_ijk =
        openvdb::Coord::round(tf->worldToIndex(samplePointAlongPath(tail, window_len)));
    if (seen_goals.insert(end_ijk).second && isStrictFreeVoxel(end_ijk))
    {
        goal_coords.push_back(end_ijk);
    }

    if (goal_coords.empty())
    {
        return false;
    }

    const openvdb::Coord anchor_ijk =
        openvdb::Coord::round(tf->worldToIndex(anchor_viewpoint));
    const double old_timeout = connect_astar_.max_search_time_;
    connect_astar_.max_search_time_ = std::max(0.0, preview_connect_max_search_time_);
    connect_astar_.reset();
    const int result = connect_astar_.searchToGoalSet(anchor_ijk, goal_coords);
    connect_astar_.max_search_time_ = old_timeout;
    if (result != Astar::PATH_FOUND)
    {
        return false;
    }

    std::vector<openvdb::Vec3d> raw = connect_astar_.getPathAstar();
    if (raw.empty())
    {
        return false;
    }
    std::vector<openvdb::Vec3d> short_path;
    connect_astar_.pathShortenStrict(short_path);
    if (short_path.empty())
    {
        short_path = raw;
    }

    jump_point_out = raw.back();
    if (connect_path_out)
    {
        *connect_path_out = short_path;
    }
    return true;
}

bool FFAPlannerNode::buildCertifiedPreviewSegment(
    const SubgoalNode &,
    const openvdb::Vec3d &anchor_viewpoint,
    const std::vector<openvdb::Vec3d> &guidance_path,
    const openvdb::Vec3d &window_start,
    const openvdb::Coord &search_start_ijk,
    VisLayer layer,
    PreviewSegmentPlan &plan_out,
    const openvdb::Vec3d *fixed_window_end)
{
    plan_out = PreviewSegmentPlan{};

    PreviewProgressWindow search_window;
    const bool have_window =
        fixed_window_end
            ? buildPreviewProgressWindowToTarget(anchor_viewpoint,
                                                 guidance_path,
                                                 window_start,
                                                 *fixed_window_end,
                                                 FovClearProfileKind::STANDARD,
                                                 search_window)
            : buildPreviewProgressWindow(anchor_viewpoint,
                                         guidance_path,
                                         window_start,
                                         fov_stitch_lookahead_dist_,
                                         FovClearProfileKind::STANDARD,
                                         search_window);
    if (!have_window)
    {
        plan_out.failure_reason = "preview_window_unavailable";
        return false;
    }

    auto grid_tf = map_manager_->get_grid_transform();
    const openvdb::Coord target_ijk =
        openvdb::Coord::round(grid_tf->worldToIndex(search_window.window_end));

    fov_astar_.setActiveClearProfile(FovClearProfileKind::STANDARD);
    fov_astar_.setTarget(search_window.window_end);
    fov_astar_.setSearchAnchor(anchor_viewpoint);
    fov_astar_.setAllowSoftFrontierTraversal(false);
    // No view wall here: the search starts at vp1, which may lie outside the
    // wall of window_end, and the progress samples are other targets.
    fov_astar_.setViewWall(false);
    // Unbounded domain: ordinary time limit, goal cells not expanded.
    fov_astar_.setNoCertifiedSearchTime(0.0);
    fov_astar_.setExpandGoalCells(false);
    fov_astar_.clearEscapeCorridor();
    fov_astar_.setPreviewProgressSamples(search_window.samples,
                                         search_window.sample_progress);
    fov_astar_.setGoalCandidatePredicate(
        [](const SearchGoalCandidate & /*candidate*/, ReachLabel label)
        {
            return label == ReachLabel::CERTIFIED;
        });

    fov_astar_.reset();
    const auto t0 = std::chrono::steady_clock::now();
    const int result = fov_astar_.search(search_start_ijk, target_ijk);
    plan_out.fov_search_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    fov_astar_.clearGoalCandidatePredicate();

    if (vis_fov_debug_tree_)
    {
        auto tree_mk = fov_astar_.getDebugTreeMarker(world_frame_id_);
        tree_mk.header.stamp = node_handle_->now();
        publishDebugTreeVis(tree_mk, DebugTreeKind::FOV, layer);
    }

    const std::vector<std::vector<SearchGoalCandidate>> progress_buckets =
        fov_astar_.getPreviewProgressBuckets();
    const PreviewProgressStats progress_stats =
        fov_astar_.getPreviewProgressStats();
    fov_astar_.clearPreviewProgressSamples();

    struct Incumbent
    {
        bool valid = false;
        openvdb::Coord coord{0, 0, 0};
        openvdb::Vec3d viewpoint{0, 0, 0};
        openvdb::Vec3d clear_point{0, 0, 0};
        double clear_distance = 0.0;
        double target_yaw = 0.0;
        std::vector<openvdb::Vec3d> access_raw;
        std::vector<openvdb::Vec3d> access_short;
        std::vector<openvdb::Vec3d> fov_path;
    } best;

    size_t connect_searches = 0;
    size_t connect_goal_candidates = 0;
    const openvdb::Coord anchor_ijk =
        openvdb::Coord::round(grid_tf->worldToIndex(anchor_viewpoint));

    struct ScopedConnectTimeout
    {
        ConnectAstar &astar;
        double old_timeout;

        ScopedConnectTimeout(ConnectAstar &astar_in, double timeout)
            : astar(astar_in), old_timeout(astar_in.max_search_time_)
        {
            astar.max_search_time_ = timeout;
        }

        ~ScopedConnectTimeout()
        {
            astar.max_search_time_ = old_timeout;
        }
    } scoped_preview_timeout(connect_astar_,
                             std::max(0.0, preview_connect_max_search_time_));

    for (int bucket_idx = static_cast<int>(progress_buckets.size()) - 1;
         bucket_idx >= 0; --bucket_idx)
    {
        const std::vector<SearchGoalCandidate> &bucket =
            progress_buckets[static_cast<size_t>(bucket_idx)];
        if (bucket.empty())
        {
            continue;
        }

        const openvdb::Vec3d &clear_point =
            search_window.samples[static_cast<size_t>(bucket_idx)];
        const double clear_distance =
            search_window.sample_progress[static_cast<size_t>(bucket_idx)];

        std::vector<openvdb::Coord> goal_coords;
        goal_coords.reserve(bucket.size());
        for (const SearchGoalCandidate &candidate : bucket)
        {
            if (candidate.coord == anchor_ijk)
            {
                continue;
            }
            goal_coords.push_back(candidate.coord);
        }
        if (goal_coords.empty())
        {
            continue;
        }
        connect_goal_candidates += goal_coords.size();

        connect_astar_.reset();
        ++connect_searches;
        const int connect_result = connect_astar_.searchToGoalSet(anchor_ijk, goal_coords);
        if (connect_result != Astar::PATH_FOUND)
        {
            plan_out.failure_reason = "preview_connect_failed_at_farthest_bucket";
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Preview] farthest progress bucket connect failed "
                        "(bucket=%d, clear_progress=%.2fm, candidates=%zu, "
                        "result=%d, preview_timeout=%.3fs); abandoning preview extension",
                        bucket_idx,
                        clear_distance,
                        goal_coords.size(),
                        connect_result,
                        connect_astar_.max_search_time_);
            return false;
        }

        std::vector<openvdb::Vec3d> access_raw = connect_astar_.getPathAstar();
        if (access_raw.empty())
        {
            plan_out.failure_reason = "preview_connect_empty_path_at_farthest_bucket";
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Preview] farthest progress bucket connect returned empty path "
                        "(bucket=%d, clear_progress=%.2fm, candidates=%zu); "
                        "abandoning preview extension",
                        bucket_idx,
                        clear_distance,
                        goal_coords.size());
            return false;
        }
        std::vector<openvdb::Vec3d> access_short;
        connect_astar_.pathShortenStrict(access_short);
        if (access_short.empty())
        {
            access_short = access_raw;
        }

        const openvdb::Vec3d selected_viewpoint = access_raw.back();
        const openvdb::Coord selected_coord =
            openvdb::Coord::round(grid_tf->worldToIndex(selected_viewpoint));
        const double selected_yaw =
            yawTowardTarget(selected_viewpoint, clear_point);

        std::vector<openvdb::Vec3d> fov_path;
        if (fov_astar_.extractPathToClosedState(selected_coord,
                                                ReachLabel::CERTIFIED))
        {
            fov_path = fov_astar_.getPathAstar();
        }
        if (fov_path.empty())
        {
            fov_path = {clear_point, selected_viewpoint};
        }

        best.valid = true;
        best.coord = selected_coord;
        best.viewpoint = selected_viewpoint;
        best.clear_point = clear_point;
        best.clear_distance = clear_distance;
        best.target_yaw = selected_yaw;
        best.access_raw = std::move(access_raw);
        best.access_short = std::move(access_short);
        best.fov_path = std::move(fov_path);
        break;
    }

    if (!best.valid)
    {
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Preview] no connectable incumbent from search-time progress buckets "
                    "(search_result=%d, closed_certified=%zu, ray_checks=%zu, best_sample=%d, "
                    "connect_searches=%zu, connect_goal_candidates=%zu)",
                    result,
                    progress_stats.closed_certified,
                    progress_stats.ray_checks,
                    progress_stats.best_sample_index,
                    connect_searches,
                    connect_goal_candidates);
        plan_out.failure_reason = "preview_no_connectable_progress_candidate";
        return false;
    }

    plan_out.valid = true;
    plan_out.last_clearable_point = best.clear_point;
    plan_out.hypothetical_hit_point = search_window.window_end;
    plan_out.viewpoint = best.viewpoint;
    plan_out.stop_point = best.viewpoint;
    plan_out.target_yaw = best.target_yaw;
    plan_out.fov_path_raw = best.fov_path;
    plan_out.fov_path_short = best.fov_path;
    if (best.access_short.size() >= 2)
    {
        plan_out.exec_path = best.access_short;
    }
    else
    {
        plan_out.exec_path = best.access_raw;
    }
    plan_out.guidance_raw = best.access_raw;
    plan_out.guidance_short = plan_out.exec_path;
    plan_out.progress = search_window;
    plan_out.progress.predicted_clear_point = best.clear_point;
    plan_out.progress.predicted_clear_distance = best.clear_distance;
    recordViewpointSelection(best.viewpoint, best.clear_point);
    RCLCPP_INFO(node_handle_->get_logger(),
                "[Preview] search-time incumbent selected progress %.2fm/%.2fm "
                "from bucketed certified VPs (closed_certified=%zu, ray_checks=%zu, "
                "best_sample=%d, connect_searches=%zu, connect_goal_candidates=%zu)",
                best.clear_distance,
                search_window.sample_progress.empty() ? 0.0 : search_window.sample_progress.back(),
                progress_stats.closed_certified,
                progress_stats.ray_checks,
                progress_stats.best_sample_index,
                connect_searches,
                connect_goal_candidates);
    return plan_out.exec_path.size() >= 2;
}

bool FFAPlannerNode::publishRecedingPreviewFromAnchor(
    SubgoalNode &leaf,
    VisLayer layer,
    const openvdb::Vec3d &plan_start_world,
    const std::vector<openvdb::Vec3d> &entry_path_short,
    const std::vector<openvdb::Vec3d> &path_prefix,
    const openvdb::Vec3d &anchor_seed,
    const PreviewProgressWindow &anchor_progress,
    const PreviewSegmentPlan &next_preview,
    double start_yaw,
    const char *log_prefix,
    bool inherit_corridor,
    bool *anchor_cell_unavailable,
    bool *search_stale)
{
    if (anchor_cell_unavailable != nullptr)
    {
        *anchor_cell_unavailable = false;
    }
    if (search_stale != nullptr)
    {
        *search_stale = false;
    }
    if (!next_preview.valid || entry_path_short.empty() ||
        next_preview.exec_path.size() < 2)
    {
        return false;
    }

    const openvdb::Vec3d visibility_target =
        anchor_progress.valid ? anchor_progress.predicted_clear_point
                              : next_preview.progress.window_start;
    const double anchor_yaw = yawTowardTarget(anchor_seed, visibility_target);

    PreviewTrajectoryExecutionResult preview_exec;
    if (!executePreviewTrajectoryPlan(log_prefix ? std::string_view(log_prefix)
                                                 : std::string_view("Receding"),
                                      plan_start_world,
                                      entry_path_short,
                                      path_prefix,
                                      anchor_seed,
                                      anchor_yaw,
                                      visibility_target,
                                      next_preview,
                                      start_yaw,
                                      preview_exec,
                                      inherit_corridor))
    {
        if (anchor_cell_unavailable != nullptr)
        {
            *anchor_cell_unavailable = preview_exec.anchor_cell_unavailable;
        }
        if (search_stale != nullptr)
        {
            *search_stale = preview_exec.search_stale;
        }
        clearSecondaryFovPlanVis(layer);
        return false;
    }

    publishSecondaryFovPlanVis(next_preview.fov_path_raw,
                               next_preview.fov_path_short,
                               next_preview.viewpoint,
                               next_preview.progress.window_end,
                               layer);
    publishActiveFrustumVis(preview_exec.active_preview_anchor,
                            visibility_target,
                            layer);

    leaf.active_anchor_seed = preview_exec.active_preview_anchor;
    leaf.active_viewpoint = preview_exec.active_preview_anchor;
    leaf.active_target_yaw = preview_exec.active_preview_yaw;
    leaf.has_preview_plan = true;
    leaf.has_active_plan = true;
    leaf.goal_traj_published = false;
    leaf.has_receding_preview_state = true;
    leaf.preview_next_anchor_seed = next_preview.viewpoint;
    leaf.preview_next_anchor_yaw = next_preview.target_yaw;
    leaf.active_anchor_progress = anchor_progress;
    leaf.next_anchor_progress = next_preview.progress;
    activateStitchMonitoring(preview_exec.trajectory_stamp, preview_exec.anchor_time);

    RCLCPP_INFO(node_handle_->get_logger(),
                "[%s][Preview] published receding stitch: anchor [%.2f, %.2f, %.2f] "
                "-> next [%.2f, %.2f, %.2f], predicted progress %.2fm",
                log_prefix ? log_prefix : "Receding",
                anchor_seed.x(), anchor_seed.y(), anchor_seed.z(),
                next_preview.viewpoint.x(), next_preview.viewpoint.y(), next_preview.viewpoint.z(),
                next_preview.progress.predicted_clear_distance);
    return true;
}

void FFAPlannerNode::promotePreviewAnchorWithoutExtension(
    SubgoalNode &leaf,
    VisLayer layer,
    const openvdb::Vec3d &promoted_anchor,
    const openvdb::Vec3d &visibility_target)
{
    clearSecondaryFovPlanVis(layer);
    leaf.active_anchor_seed = promoted_anchor;
    leaf.active_viewpoint = promoted_anchor;
    // The trajectory in flight ends at the promoted anchor with the yaw it
    // was planned with. Keep that yaw: the arrival check compares against it,
    // and no trajectory is published here that would turn the robot.
    leaf.active_target_yaw = leaf.has_receding_preview_state
                                 ? leaf.preview_next_anchor_yaw
                                 : yawTowardTarget(promoted_anchor, visibility_target);
    leaf.has_active_plan = true;
    leaf.has_preview_plan = false;
    leaf.goal_traj_published = false;
    leaf.has_receding_preview_state = false;
    leaf.preview_next_anchor_seed = openvdb::Vec3d(0, 0, 0);
    leaf.preview_next_anchor_yaw = 0.0;
    leaf.active_anchor_progress = PreviewProgressWindow{};
    leaf.next_anchor_progress = PreviewProgressWindow{};
    deactivateStitchMonitoring();
    publishActiveFrustumVis(promoted_anchor, visibility_target, layer);
}

bool FFAPlannerNode::handleRecedingPreviewAnchorReached(
    SubgoalNode &leaf,
    VisLayer layer,
    const Eigen::Vector3d &plan_start_pos,
    double plan_start_yaw)
{
    if (!leaf.has_receding_preview_state)
    {
        return false;
    }

    const openvdb::Vec3d plan_start_world(plan_start_pos.x(),
                                          plan_start_pos.y(),
                                          plan_start_pos.z());

    RCLCPP_INFO(node_handle_->get_logger(),
                "[Preview] Anchor reached; extending receding preview from lookahead "
                "[%.2f, %.2f, %.2f]",
                plan_start_world.x(), plan_start_world.y(), plan_start_world.z());

    const std::vector<openvdb::Vec3d> active_guidance_path = localGuidancePath(leaf);
    const openvdb::Vec3d fresh_window_start =
        leaf.has_guidance_progress_floor && !active_guidance_path.empty()
            ? active_guidance_path.front()
            : leaf.active_plan_hit_point;
    openvdb::Vec3d jump_point;
    std::vector<openvdb::Vec3d> jump_connect_path;
    const bool have_jump =
        findFreshCertifiedWindowJump(leaf.active_anchor_seed,
                                     active_guidance_path,
                                     fresh_window_start,
                                     jump_point,
                                     &jump_connect_path) &&
        isAheadOfGuidanceProgressFloor(leaf, jump_point);

    SafeEdgeHitResult latest_hit;
    bool hitpoint_progressed = false;
    bool have_extension_hit = false;
    bool stop_receding_preview_for_stuck_hit = false;
    openvdb::Vec3d extension_hit_point(0, 0, 0);
    if (have_jump)
    {
        advanceGuidanceProgressFloor(leaf, jump_point);
        latest_hit = findFirstSafeEdgeHit(localGuidancePath(leaf));
        if (latest_hit.safe_edge_reached)
        {
            const HitpointKey latest_key = canonicalizeHitpoint(latest_hit.hit_pt);
            if (leaf.has_last_anchor_hitpoint &&
                latest_key == leaf.last_anchor_hitpoint)
            {
                stop_receding_preview_for_stuck_hit = true;
            }
            else
            {
                hitpoint_progressed = true;
            }
            setActivePlanHitFromSafeEdge(leaf, latest_hit);
            publishSafeEdgeVis(latest_hit, layer);
            leaf.last_anchor_hitpoint = latest_key;
            leaf.has_last_anchor_hitpoint = true;
            have_extension_hit = true;
            extension_hit_point = latest_hit.hit_pt;
        }
        else if (!latest_hit.path_blocked)
        {
            leaf.active_plan_hit_point = jump_point;
            clearActivePlanHitSearchStart(leaf);
        }
        RCLCPP_INFO(node_handle_->get_logger(),
                    "[Preview] Anchor [%.2f, %.2f, %.2f] found fresh certified window jump "
                    "[%.2f, %.2f, %.2f] (connect pts %zu)",
                    leaf.active_anchor_seed.x(), leaf.active_anchor_seed.y(), leaf.active_anchor_seed.z(),
                    jump_point.x(), jump_point.y(), jump_point.z(),
                    jump_connect_path.size());
        if (latest_hit.path_blocked)
        {
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Preview] Guidance after jump point is blocked near "
                        "[%.2f, %.2f, %.2f]; dropping preview state so the next "
                        "cycle replans guidance",
                        latest_hit.hit_pt.x(), latest_hit.hit_pt.y(), latest_hit.hit_pt.z());
            clearSecondaryFovPlanVis(layer);
            clearNodeExecutionState(leaf);
            return true;
        }
        if (!latest_hit.safe_edge_reached)
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Preview] Jump point clears the remaining guidance tail; "
                        "dropping preview state");
            clearSecondaryFovPlanVis(layer);
            clearNodeExecutionState(leaf);
            occlusion_analyzer_.reset();
            return true;
        }
    }
    else
    {
        latest_hit = findFirstSafeEdgeHit(active_guidance_path);
        if (latest_hit.safe_edge_reached)
        {
            const HitpointKey latest_key = canonicalizeHitpoint(latest_hit.hit_pt);
            if (leaf.has_last_anchor_hitpoint &&
                latest_key == leaf.last_anchor_hitpoint)
            {
                stop_receding_preview_for_stuck_hit = true;
            }
            else
            {
                hitpoint_progressed = true;
            }
            leaf.last_anchor_hitpoint = latest_key;
            leaf.has_last_anchor_hitpoint = true;
            setActivePlanHitFromSafeEdge(leaf, latest_hit);
            have_extension_hit = true;
            extension_hit_point = latest_hit.hit_pt;
        }
        else if (!latest_hit.path_blocked)
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Preview] Guidance tail is clear after anchor; dropping preview state");
            clearSecondaryFovPlanVis(layer);
            clearNodeExecutionState(leaf);
            occlusion_analyzer_.reset();
            return true;
        }
        else
        {
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Preview] Guidance became blocked near [%.2f, %.2f, %.2f] "
                        "and no fresh certified window jump was available; dropping preview "
                        "state so the next cycle replans guidance | ijk (%d,%d,%d) val=%d "
                        "below_val=%d | path front [%.2f, %.2f, %.2f] pts %zu",
                        latest_hit.hit_pt.x(), latest_hit.hit_pt.y(), latest_hit.hit_pt.z(),
                        latest_hit.hit_ijk.x(), latest_hit.hit_ijk.y(), latest_hit.hit_ijk.z(),
                        latest_hit.hit_inflate_val, latest_hit.below_inflate_val,
                        active_guidance_path.empty() ? 0.0 : active_guidance_path.front().x(),
                        active_guidance_path.empty() ? 0.0 : active_guidance_path.front().y(),
                        active_guidance_path.empty() ? 0.0 : active_guidance_path.front().z(),
                        active_guidance_path.size());
            clearSecondaryFovPlanVis(layer);
            // Keep the guidance progress floor: the next cycle must re-march
            // the exact suffix this check marched, so the blocked verdict
            // reproduces and the cycle-start blocked branch replans guidance.
            // Resetting the floor changes the marched polyline (DDA phase)
            // and can flip the verdict to safe-edge, starving the replan.
            clearNodeExecutionState(leaf);
            return true;
        }

        if (hitpoint_progressed)
        {
            if (latest_hit.has_search_start)
            {
                advanceGuidanceProgressFloor(leaf, latest_hit.search_start_world);
            }
        }
    }

    if (stop_receding_preview_for_stuck_hit)
    {
        const openvdb::Vec3d promoted_anchor = leaf.preview_next_anchor_seed;
        const openvdb::Vec3d visibility_target =
            leaf.next_anchor_progress.valid
                ? leaf.next_anchor_progress.predicted_clear_point
                : latest_hit.hit_pt;
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Preview] Hitpoint [%.2f, %.2f, %.2f] did not advance after anchor arrival; "
                    "stopping receding extension and keeping current preview endpoint "
                    "[%.2f, %.2f, %.2f] as the terminal sensing pose",
                    latest_hit.hit_pt.x(), latest_hit.hit_pt.y(), latest_hit.hit_pt.z(),
                    promoted_anchor.x(), promoted_anchor.y(), promoted_anchor.z());
        promotePreviewAnchorWithoutExtension(leaf, layer, promoted_anchor, visibility_target);
        return true;
    }

    const openvdb::Vec3d promoted_anchor = leaf.preview_next_anchor_seed;
    PreviewProgressWindow promoted_anchor_progress = leaf.next_anchor_progress;
    const std::vector<openvdb::Vec3d> preview_guidance_path =
        localGuidancePath(leaf);
    if (!promoted_anchor_progress.valid)
    {
        buildPreviewProgressWindow(promoted_anchor,
                                   preview_guidance_path,
                                   have_jump ? jump_point : leaf.active_plan_hit_point,
                                   fov_stitch_lookahead_dist_,
                                   FovClearProfileKind::STANDARD,
                                   promoted_anchor_progress);
    }

    const std::vector<openvdb::Vec3d> &comparison_guidance_path =
        leaf.guidance_path_short.empty() ? preview_guidance_path : leaf.guidance_path_short;

    const double preview_eps = std::max(0.5 * voxel_size_, 1.0e-4);
    const bool have_comparison_path = comparison_guidance_path.size() >= 2;
    auto progress_of = [&](const openvdb::Vec3d &point) -> double
    {
        return projectProgressAlongPath(comparison_guidance_path, point);
    };
    auto is_ahead = [&](const openvdb::Vec3d &candidate,
                        const openvdb::Vec3d &reference) -> bool
    {
        return have_comparison_path &&
               progress_of(candidate) > progress_of(reference) + preview_eps;
    };

    openvdb::Vec3d extension_start =
        promoted_anchor_progress.valid
            ? promoted_anchor_progress.predicted_clear_point
            : (latest_hit.safe_edge_reached ? latest_hit.hit_pt : leaf.active_plan_hit_point);

    // The receding preview should advance from the promoted anchor's actual
    // certified clear progress, not from the previous preview window end.
    // Jump/search-start progress can only move that base forward.
    if (have_jump && (!have_comparison_path || is_ahead(jump_point, extension_start)))
    {
        extension_start = jump_point;
    }
    if (latest_hit.has_search_start &&
        is_ahead(latest_hit.search_start_world, extension_start))
    {
        extension_start = latest_hit.search_start_world;
    }

    std::optional<openvdb::Vec3d> fixed_preview_target;
    if (have_comparison_path)
    {
        const double base_progress = progress_of(extension_start);
        const double total_progress = pathLengthWorld(comparison_guidance_path);
        const double default_target_progress =
            std::min(base_progress + fov_stitch_lookahead_dist_,
                     total_progress);
        openvdb::Vec3d default_preview_target =
            samplePointAlongPath(comparison_guidance_path,
                                 default_target_progress);

        if (have_extension_hit)
        {
            const double hit_progress = progress_of(extension_hit_point);
            if (hit_progress > default_target_progress + preview_eps)
            {
                fixed_preview_target = extension_hit_point;
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[Preview] Latest hitpoint [%.2f, %.2f, %.2f] is ahead of promoted-clear "
                            "preview target [%.2f, %.2f, %.2f]; targeting the hitpoint directly "
                            "(base progress %.2f, default %.2f, hit %.2f)",
                            extension_hit_point.x(), extension_hit_point.y(), extension_hit_point.z(),
                            default_preview_target.x(), default_preview_target.y(), default_preview_target.z(),
                            base_progress, default_target_progress, hit_progress);
            }
        }

        if (!fixed_preview_target)
        {
            fixed_preview_target = default_preview_target;
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Preview] Rolling preview target from promoted clear base "
                        "[%.2f, %.2f, %.2f] to [%.2f, %.2f, %.2f] "
                        "(base progress %.2f, target %.2f / %.2f)",
                        extension_start.x(), extension_start.y(), extension_start.z(),
                        fixed_preview_target->x(), fixed_preview_target->y(), fixed_preview_target->z(),
                        base_progress, default_target_progress, total_progress);
        }
    }

    PreviewSegmentPlan next_preview;
    if (!leaf.active_plan_has_search_start)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Preview] Promoted anchor has no cached strict-free search start after "
                    "hit [%.2f, %.2f, %.2f]; keeping promoted anchor "
                    "[%.2f, %.2f, %.2f] active",
                    leaf.active_plan_hit_point.x(),
                    leaf.active_plan_hit_point.y(),
                    leaf.active_plan_hit_point.z(),
                    promoted_anchor.x(), promoted_anchor.y(), promoted_anchor.z());
        promotePreviewAnchorWithoutExtension(leaf, layer, promoted_anchor, extension_start);
        return true;
    }
    const openvdb::Coord preview_search_start_ijk = leaf.active_plan_search_start_ijk;
    if (!buildCertifiedPreviewSegment(leaf,
                                      promoted_anchor,
                                      preview_guidance_path,
                                      extension_start,
                                      preview_search_start_ijk,
                                      layer,
                                      next_preview,
                                      fixed_preview_target ? &(*fixed_preview_target) : nullptr))
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Preview] Failed to extend from promoted anchor [%.2f, %.2f, %.2f] "
                    "(reason=%s); keeping promoted anchor active",
                    promoted_anchor.x(), promoted_anchor.y(), promoted_anchor.z(),
                    next_preview.failure_reason.c_str());
        promotePreviewAnchorWithoutExtension(leaf, layer, promoted_anchor, extension_start);
        return true;
    }

    std::vector<openvdb::Vec3d> entry_raw;
    std::vector<openvdb::Vec3d> entry_short;
    if (!buildCertifiedAccessPath(plan_start_world, promoted_anchor,
                                  entry_raw, entry_short))
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Preview] Cannot connect current lookahead to promoted anchor "
                    "[%.2f, %.2f, %.2f]; keeping promoted anchor active",
                    promoted_anchor.x(), promoted_anchor.y(), promoted_anchor.z());
        promotePreviewAnchorWithoutExtension(leaf, layer, promoted_anchor, extension_start);
        return true;
    }

    if (entry_short.empty())
    {
        entry_short = entry_raw;
    }

    bool anchor_cell_unavailable = false;
    bool search_stale = false;
    const bool published =
        publishRecedingPreviewFromAnchor(leaf,
                                         layer,
                                         plan_start_world,
                                         entry_short,
                                         {},
                                         promoted_anchor,
                                         promoted_anchor_progress,
                                         next_preview,
                                         plan_start_yaw,
                                         "Receding",
                                         true,
                                         &anchor_cell_unavailable,
                                         &search_stale);
    if (!published && search_stale)
    {
        // The map changed under the extension that was searched. The
        // trajectory in flight is kept; the next cycle plans afresh from its
        // braking segment, on the map as it is then.
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Preview] Extension from promoted anchor [%.2f, %.2f, %.2f] is no longer certified on the "
                    "current map; dropping preview state so the next cycle plans from the braking segment",
                    promoted_anchor.x(), promoted_anchor.y(), promoted_anchor.z());
        clearSecondaryFovPlanVis(layer);
        clearNodeExecutionState(leaf);
        return true;
    }
    if (!published && anchor_cell_unavailable)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Preview] Promoted anchor [%.2f, %.2f, %.2f] no longer observes its clear point "
                    "[%.2f, %.2f, %.2f]; dropping preview state so the next cycle plans from the "
                    "braking segment",
                    promoted_anchor.x(), promoted_anchor.y(), promoted_anchor.z(),
                    promoted_anchor_progress.predicted_clear_point.x(),
                    promoted_anchor_progress.predicted_clear_point.y(),
                    promoted_anchor_progress.predicted_clear_point.z());
        clearSecondaryFovPlanVis(layer);
        clearNodeExecutionState(leaf);
        return true;
    }
    if (!published)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Preview] Failed to publish extension from promoted anchor "
                    "[%.2f, %.2f, %.2f]; keeping promoted anchor active",
                    promoted_anchor.x(), promoted_anchor.y(), promoted_anchor.z());
        promotePreviewAnchorWithoutExtension(leaf, layer, promoted_anchor, extension_start);
    }
    return true;
}

traj_optimizer::BoundaryState FFAPlannerNode::makeOptimizerStartBoundaryState(
    const openvdb::Vec3d &start_pos) const
{
    // The lookahead this plan was searched from, not the live cache: the
    // cache has moved on by the search time, so its velocity would belong to
    // a point 0.1-0.25 m further along.
    const LookaheadState &la = plan_start_lookahead_;
    if (!la.valid)
    {
        return makeBoundaryState(start_pos);
    }
    traj_optimizer::BoundaryState state = makeBoundaryState(start_pos, la.vel, la.acc);
    // Continuation (diagnostic): the executing trajectory just after the
    // lookahead. Only when the plan starts at the lookahead (paths start at
    // its voxel centre, so allow one voxel).
    const Eigen::Vector3d start(start_pos.x(), start_pos.y(), start_pos.z());
    if (la.at_end || (start - la.pos).norm() > voxel_size_ || continuation_horizon_ <= 0.0 ||
        continuation_dt_ <= 0.0)
    {
        return state;
    }
    for (double dt = continuation_dt_; dt <= continuation_horizon_ + 1.0e-9; dt += continuation_dt_)
    {
        Eigen::Vector3d pos, vel, acc;
        double yaw = 0.0;
        bool at_end = false;
        uint64_t traj_id = 0;
        if (!sampleLastPublishedTrajectory(la.t_eval + dt, pos, vel, acc, yaw, at_end, traj_id) ||
            traj_id != la.traj_id)
        {
            break;
        }
        state.continuation.push_back(pos);
        if (at_end)
        {
            break;
        }
    }
    return state;
}

bool FFAPlannerNode::lookaheadOnPublishedCorridor(std::string &reason) const
{
    const uint64_t la_id = plan_start_lookahead_.traj_id;
    const uint64_t pc_id = published_corridor_.traj_id;
    if (pc_id != 0 && pc_id == la_id)
    {
        return true;
    }
    // Trajectory ids grow with every publish. The lookahead moves to a new
    // trajectory once the tracker reports progress on it, a tick or two after
    // the publish; a trajectory newer than the corridor did not come from the
    // optimizer.
    reason = pc_id > la_id ? "the lookahead is still on the previous trajectory"
                           : "the executing trajectory has no optimizer corridor";
    return false;
}

bool FFAPlannerNode::makeInheritedCorridor(const openvdb::Vec3d &anchor,
                                           traj_optimizer::InheritedCorridor &out,
                                           std::string &reason) const
{
    const LookaheadState &la = plan_start_lookahead_;
    const PublishedCorridor &pc = published_corridor_;
    if (!la.valid)
    {
        reason = "no lookahead";
        return false;
    }
    if (!lookaheadOnPublishedCorridor(reason))
    {
        return false;
    }
    if (la.at_end)
    {
        reason = "the lookahead is at the end of the executing trajectory";
        return false;
    }
    const double total = pc.traj.getTotalDuration();
    const Eigen::Vector3d end = pc.traj.getPos(total);
    const Eigen::Vector3d anchor_pos(anchor.x(), anchor.y(), anchor.z());
    if ((end - anchor_pos).norm() > voxel_size_)
    {
        std::ostringstream o;
        o << std::fixed << std::setprecision(2) << "the executing trajectory stops at [" << end.x() << ", " << end.y()
          << ", " << end.z() << "], not at the anchor";
        reason = o.str();
        return false;
    }
    // The piece holding the lookahead time, then every polytope after it.
    const double t = std::clamp(la.t_eval, 0.0, total);
    const Eigen::VectorXd durs = pc.traj.getDurations();
    int k = 0;
    double t_piece = 0.0;
    while (k + 1 < durs.size() && t_piece + durs(k) <= t)
    {
        t_piece += durs(k);
        ++k;
    }
    // New pieces along the remainder: the rest of piece k, then the pieces
    // after it, each with its polytope, duration and end knot.
    struct Piece
    {
        int poly;
        double duration;
        Eigen::Vector3d knot;
    };
    std::vector<Piece> pieces;
    double t_end = t_piece;
    for (int i = k; i < durs.size(); ++i)
    {
        t_end += durs(i);
        const int poly = pc.piece_poly[i];
        if (poly < 0 || poly >= static_cast<int>(pc.polytopes.size()))
        {
            reason = "corrupt piece-to-polytope map";
            return false;
        }
        pieces.push_back({poly, i == k ? t_end - t : durs(i), pc.traj.getPos(std::min(t_end, total))});
    }
    // MINCO is ill-conditioned for very short pieces (see GCOPTER's
    // setInitial), so a short first piece joins the next one when the start
    // also lies in that piece's polytope.
    constexpr double kMinFirstPiece = 0.1;
    const Eigen::Vector3d start_pos = pc.traj.getPos(t);
    if (pieces.size() >= 2 && pieces[0].duration < kMinFirstPiece &&
        (pieces[0].poly == pieces[1].poly ||
         scope_diag::corridorExcess({pc.polytopes[pieces[1].poly]}, start_pos) <=
             traj_optimizer::TrajOptimizer::kContainmentTol))
    {
        pieces[1].duration += pieces[0].duration;
        pieces.erase(pieces.begin());
    }
    out.polytopes.clear();
    out.types.clear();
    std::vector<int> counts;
    std::vector<double> bounds{t};
    int last = -1;
    for (const Piece &p : pieces)
    {
        if (p.poly != last)
        {
            out.polytopes.push_back(pc.polytopes[p.poly]);
            out.types.push_back(p.poly < static_cast<int>(pc.cell_types.size()) ? pc.cell_types[p.poly] : -1);
            counts.push_back(0);
            bounds.push_back(bounds.back());
            last = p.poly;
        }
        ++counts.back();
        bounds.back() += p.duration;
    }
    bounds.back() = total;
    out.tau_bounds = Eigen::Map<const Eigen::VectorXd>(bounds.data(), static_cast<Eigen::Index>(bounds.size()));
    out.pieces = Eigen::Map<const Eigen::VectorXi>(counts.data(), static_cast<Eigen::Index>(counts.size()));
    out.knots.resize(3, static_cast<Eigen::Index>(pieces.size()));
    out.times.resize(static_cast<Eigen::Index>(pieces.size()));
    for (size_t i = 0; i < pieces.size(); ++i)
    {
        out.knots.col(static_cast<Eigen::Index>(i)) = pieces[i].knot;
        out.times(static_cast<Eigen::Index>(i)) = pieces[i].duration;
    }
    // Start exactly on the executing plan (the cache interpolates samples).
    out.start.pos = pc.traj.getPos(t);
    out.start.vel = pc.traj.getVel(t);
    out.start.acc = pc.traj.getAcc(t);
    out.end = end;
    out.tau_end = total;
    out.built = pc.built;
    out.note = "receding remainder to the anchor";

    // Diagnostics: how far the remainder leaves its own polytopes, and the
    // continuation for [TrajOpt][Bad] reports.
    out.witness_excess = 0.0;
    double t_seg_end = t_piece;
    for (int i = k; i < durs.size(); ++i)
    {
        const double t0 = std::max(t, t_seg_end);
        t_seg_end += durs(i);
        const int poly = pc.piece_poly[i];
        if (poly < 0 || poly >= static_cast<int>(pc.polytopes.size()))
        {
            continue;
        }
        const std::vector<Eigen::MatrixX4d> own{pc.polytopes[poly]};
        for (double ts = t0; ts <= t_seg_end + 1.0e-9; ts += 0.01)
        {
            out.witness_excess =
                std::max(out.witness_excess, scope_diag::corridorExcess(own, pc.traj.getPos(std::min(ts, total))));
        }
    }
    out.start.continuation.clear();
    for (double dt = continuation_dt_; continuation_dt_ > 0.0 && dt <= continuation_horizon_ + 1.0e-9;
         dt += continuation_dt_)
    {
        out.start.continuation.push_back(pc.traj.getPos(std::min(t + dt, total)));
        if (t + dt >= total)
        {
            break;
        }
    }
    return !out.polytopes.empty();
}

bool FFAPlannerNode::makeBrakingCorridor(traj_optimizer::InheritedCorridor &out, std::string &reason) const
{
    reason.clear();
    const LookaheadState &la = plan_start_lookahead_;
    if (!traj_optimizer_ || !la.valid || la.at_end)
    {
        return false;  // nothing in flight
    }
    const PublishedCorridor &pc = published_corridor_;
    if (!lookaheadOnPublishedCorridor(reason))
    {
        return false;
    }
    if (!traj_optimizer_->makeBrakingHead(pc.traj, pc.polytopes, pc.piece_poly, pc.cell_types, la.t_eval, out,
                                          reason))
    {
        return false;
    }
    out.built = pc.built;
    const double total = pc.traj.getTotalDuration();
    const double t = std::clamp(la.t_eval, 0.0, total);
    out.start.continuation.clear();
    for (double dt = continuation_dt_; continuation_dt_ > 0.0 && dt <= continuation_horizon_ + 1.0e-9;
         dt += continuation_dt_)
    {
        out.start.continuation.push_back(pc.traj.getPos(std::min(t + dt, total)));
        if (t + dt >= total)
        {
            break;
        }
    }
    return true;
}

bool FFAPlannerNode::fillCommittedSegment(traj_optimizer::InheritedCorridor &&witness, const char *kind,
                                          CommittedSegment &out, std::string &reason) const
{
    out = CommittedSegment{};
    if (!traj_optimizer_ || witness.polytopes.empty())
    {
        reason = "no polytopes";
        return false;
    }
    const PublishedCorridor &pc = published_corridor_;
    const double total = pc.traj.getTotalDuration();
    const double t0 = std::clamp(plan_start_lookahead_.t_eval, 0.0, total);
    const double t1 = std::clamp(witness.tau_end, t0, total);
    std::vector<std::vector<Eigen::Vector3d>> cubes;
    if (!traj_optimizer_->checkInheritedCorridor(witness, reason, &cubes))
    {
        size_t n_cubes = 0, n_polys = 0;
        for (const auto &c : cubes)
        {
            n_cubes += c.size();
            n_polys += c.empty() ? 0 : 1;
        }
        // The braking segment is what the robot flies before it can stop,
        // whatever is published now: it is kept even where the map changed
        // on its curve, so that no plan has to start at speed without it.
        const bool keep_anyway = std::string_view(kind) == "brake";
        const bool have_curve =
            witness.tau_bounds.size() == static_cast<Eigen::Index>(witness.polytopes.size()) + 1;
        if (n_cubes == 0 || (!have_curve && !keep_anyway))
        {
            return false;  // not a map change, or nothing to cut around
        }
        // The map changed under the segment: uncertified cubes now reach into
        // its polytopes. Each such polytope is rebuilt inside itself around
        // the committed curve with those cubes as obstacles, so the segment
        // is kept unless a cube meets the curve itself. A braking segment is
        // then kept all the same, with the cubes that could not be cut away
        // recorded as tolerated.
        const double half = 0.5 * voxel_size_ + traj_optimizer_->obstacleCubeGrowth();
        std::vector<Eigen::Matrix3Xd> curve(witness.polytopes.size());
        double gap = std::numeric_limits<double>::infinity();
        for (size_t i = 0; have_curve && i < curve.size(); ++i)
        {
            const double ta = std::clamp(witness.tau_bounds(static_cast<Eigen::Index>(i)), 0.0, total);
            const double tb = std::clamp(witness.tau_bounds(static_cast<Eigen::Index>(i) + 1), ta, total);
            std::vector<Eigen::Vector3d> pts;
            for (double t = ta;; t += 0.01)
            {
                pts.push_back(pc.traj.getPos(std::min(t, tb)));
                if (t >= tb)
                {
                    break;
                }
            }
            curve[i].resize(3, static_cast<Eigen::Index>(pts.size()));
            for (size_t k = 0; k < pts.size(); ++k)
            {
                curve[i].col(static_cast<Eigen::Index>(k)) = pts[k];
                for (const auto &poly_cubes : cubes)
                {
                    for (const Eigen::Vector3d &c : poly_cubes)
                    {
                        gap = std::min(gap, ((pts[k] - c).cwiseAbs().array() - half).max(0.0).matrix().norm());
                    }
                }
            }
        }
        std::ostringstream o;
        o << std::fixed << std::setprecision(3) << " | [FlipDiag] " << kind << " " << (t1 - t0) << " s: " << n_cubes
          << " cube(s) in " << n_polys << " of " << witness.polytopes.size() << " polytope(s), " << gap
          << " m from the committed curve";
        std::string cut_reason;
        if (!traj_optimizer_->cutInheritedCorridor(witness, cubes, curve, cut_reason, keep_anyway))
        {
            reason += o.str() + " | not cut: " + cut_reason;
            return false;
        }
        std::string recheck;
        std::vector<std::vector<Eigen::Vector3d>> left;
        if (!traj_optimizer_->checkInheritedCorridor(witness, recheck, keep_anyway ? &left : nullptr))
        {
            const auto grid_tf = map_manager_->get_grid_transform();
            for (const auto &poly_cubes : left)
            {
                for (const Eigen::Vector3d &c : poly_cubes)
                {
                    const openvdb::Coord ijk =
                        openvdb::Coord::round(grid_tf->worldToIndex(openvdb::Vec3d(c.x(), c.y(), c.z())));
                    if (std::find(witness.tolerated.begin(), witness.tolerated.end(), ijk) ==
                        witness.tolerated.end())
                    {
                        witness.tolerated.push_back(ijk);
                    }
                }
            }
            if (witness.tolerated.empty())
            {
                reason += o.str() + " | still uncertified after the cut: " + recheck;
                return false;
            }
            RCLCPP_WARN_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                                 "[Committed] %s segment kept through %zu voxel(s) that turned uncertified on "
                                 "its curve after it was published (not judged again): %s%s | %s",
                                 kind, witness.tolerated.size(), reason.c_str(), o.str().c_str(),
                                 cut_reason.c_str());
        }
        else
        {
            RCLCPP_INFO_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                                 "[Committed] %s segment kept, polytope(s) cut: %s%s", kind, reason.c_str(),
                                 o.str().c_str());
        }
        reason.clear();
    }
    constexpr double kPrefixDt = 0.05;
    for (double t = t0; t < t1; t += kPrefixDt)
    {
        const Eigen::Vector3d p = pc.traj.getPos(t);
        out.prefix.emplace_back(p.x(), p.y(), p.z());
    }
    out.prefix.emplace_back(witness.end.x(), witness.end.y(), witness.end.z());
    out.end = witness.end;
    out.kind = kind;
    out.witness = std::move(witness);
    out.valid = true;
    return true;
}

void FFAPlannerNode::refreshCommittedSegment()
{
    committed_ = CommittedSegment{};
    committed_missing_reason_.clear();
    traj_optimizer::InheritedCorridor witness;
    std::string reason;
    if (makeBrakingCorridor(witness, reason))
    {
        // The map changed under the braking segment: reported whether or not
        // this cycle plans.
        if (!fillCommittedSegment(std::move(witness), "brake", committed_, reason))
        {
            RCLCPP_WARN_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 1000,
                                 "[Committed] braking segment unusable: %s", reason.c_str());
            committed_missing_reason_ = reason;
        }
    }
    else
    {
        // Empty when nothing is in flight. Otherwise a plan made this cycle
        // reports it (warnUncommittedStart); most cycles make none.
        committed_missing_reason_ = reason;
    }
    std::lock_guard<std::mutex> lock(committed_end_mtx_);
    committed_end_valid_ = committed_.valid;
    committed_end_ = committed_.end;
    committed_end_traj_id_ = plan_start_lookahead_.traj_id;
}

void FFAPlannerNode::requestBrakeForSlowPlanning(const char *why)
{
    if (slow_plan_brake_requested_ || rest_hold_active_)
    {
        return;
    }
    const LookaheadState la = getLookaheadState();
    if (!la.valid || la.at_end || la.vel.norm() <= 0.05)
    {
        return;  // at rest already: a plan from here cannot go stale
    }
    slow_plan_brake_requested_ = true;
    RCLCPP_WARN(node_handle_->get_logger(),
                "[Brake] %s while the robot is moving (lookahead at %.2f m/s): braking to rest before the "
                "search is repeated",
                why, la.vel.norm());
}

bool FFAPlannerNode::publishBrakeToRest(std::string &why_not)
{
    why_not.clear();
    const LookaheadState &la = plan_start_lookahead_;
    const PublishedCorridor &pc = published_corridor_;
    if (!la.valid || la.at_end || la.vel.norm() <= 0.05)
    {
        why_not = "already at rest";
        return false;
    }
    if (!committed_.valid || committed_.kind != "brake" || pc.traj_id == 0 || pc.traj_id != la.traj_id)
    {
        why_not = "no usable braking segment on the executing plan" +
                  (committed_missing_reason_.empty() ? std::string() : " (" + committed_missing_reason_ + ")") +
                  ": the robot follows it to its end";
        return false;
    }
    const double total = pc.traj.getTotalDuration();
    const double t0 = std::clamp(la.t_eval, 0.0, total);
    const double tau_end = std::clamp(committed_.witness.tau_end, t0, total);
    if (tau_end >= total - 1.0e-6)
    {
        why_not = "the executing plan stops by itself within the braking time";
        return false;
    }
    const double T = 2.0 * (tau_end - t0);  // the warp uses T / 2 of plan time
    if (T < 1.0e-3)
    {
        why_not = "degenerate braking time";
        return false;
    }

    trajectory_msgs::msg::MultiDOFJointTrajectory traj;
    traj.header.stamp = node_handle_->now();
    traj.header.frame_id = world_frame_id_;
    traj.joint_names.push_back(robot_frame_id_);

    std::vector<Eigen::Vector3d> cache_positions, cache_velocities, cache_accelerations;
    std::vector<double> cache_yaws, cache_times, cache_arclen;
    double accum_len = 0.0;
    const auto append_point = [&](double t)
    {
        const double u = std::clamp(t / T, 0.0, 1.0);
        const double sigma = std::min(t0 + T * traj_optimizer::brakeWarp(u), tau_end);
        const double rate = traj_optimizer::brakeWarpRate(u);
        const Eigen::Vector3d plan_vel = pc.traj.getVel(sigma);
        const Eigen::Vector3d pos = pc.traj.getPos(sigma);
        const Eigen::Vector3d vel = plan_vel * rate;
        const Eigen::Vector3d acc = pc.traj.getAcc(sigma) * rate * rate +
                                    plan_vel * (traj_optimizer::brakeWarpRateSlope(u) / T);
        Eigen::Vector3d sp, sv, sa;
        double yaw = la.yaw;
        bool s_end = false;
        uint64_t s_id = 0;
        if (!sampleLastPublishedTrajectory(sigma, sp, sv, sa, yaw, s_end, s_id) || s_id != pc.traj_id)
        {
            yaw = cache_yaws.empty() ? la.yaw : cache_yaws.back();
        }

        trajectory_msgs::msg::MultiDOFJointTrajectoryPoint pt;
        geometry_msgs::msg::Transform tf;
        tf.translation.x = pos.x();
        tf.translation.y = pos.y();
        tf.translation.z = pos.z();
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, yaw);
        tf.rotation = tf2::toMsg(q);
        pt.transforms.push_back(tf);
        geometry_msgs::msg::Twist tw;
        tw.linear.x = vel.x();
        tw.linear.y = vel.y();
        tw.linear.z = vel.z();
        pt.velocities.push_back(tw);
        pt.time_from_start = rclcpp::Duration::from_seconds(t);
        traj.points.push_back(pt);

        if (!cache_positions.empty())
        {
            accum_len += (pos - cache_positions.back()).norm();
        }
        cache_positions.push_back(pos);
        cache_velocities.push_back(vel);
        cache_accelerations.push_back(acc);
        cache_yaws.push_back(yaw);
        cache_times.push_back(t);
        cache_arclen.push_back(accum_len);
    };
    const double sample_dt = publishSampleDt();
    for (double t = 0.0; t < T; t += sample_dt)
    {
        append_point(t);
    }
    append_point(T);
    if (cache_positions.size() < 2)
    {
        why_not = "degenerate braking trajectory";
        return false;
    }

    const Eigen::Vector3d stop = cache_positions.back();
    RCLCPP_WARN(node_handle_->get_logger(),
                "[Brake] Publishing braking trajectory along the executing plan: %zu points, %.2f s, "
                "%.2f m, from [%.2f, %.2f, %.2f] at %.2f m/s to rest at [%.2f, %.2f, %.2f]",
                traj.points.size(), T, accum_len, la.pos.x(), la.pos.y(), la.pos.z(), la.vel.norm(),
                stop.x(), stop.y(), stop.z());
    const rclcpp::Time t_pub(traj.header.stamp);
    pub_trajectory_->publish(traj);
    // The braked curve is the executing plan's own curve up to its stop
    // point: no new corridor. The cache switches to it so that the lookahead
    // follows the tracker along it; it has no corridor of its own, and none
    // is needed, since nothing is planned before the robot is at rest.
    const double effective_speed = accum_len / std::max(T, 1.0e-6);
    cachePublishedTrajectory(std::move(cache_positions), std::move(cache_velocities),
                             std::move(cache_accelerations), std::move(cache_yaws),
                             std::move(cache_arclen), std::move(cache_times), effective_speed, t_pub);
    published_corridor_ = PublishedCorridor{};
    return true;
}

bool FFAPlannerNode::getPlanStartWithCommitment(Eigen::Vector3d &pos, double &yaw)
{
    if (!getPlanStartState(pos, yaw, &plan_start_lookahead_))
    {
        return false;
    }
    refreshCommittedSegment();
    if (committed_.valid)
    {
        pos = committed_.end;
    }
    return true;
}

void FFAPlannerNode::warnUncommittedStart(std::string_view log_prefix, const std::string &remainder_reason) const
{
    const LookaheadState &la = plan_start_lookahead_;
    std::string why;
    if (!committed_missing_reason_.empty())
    {
        why += " | braking segment: " + committed_missing_reason_;
    }
    if (!remainder_reason.empty())
    {
        why += " | remainder: " + remainder_reason;
    }
    RCLCPP_WARN(node_handle_->get_logger(),
                "[%.*s][Committed] start at the lookahead at %.2f m/s without a committed segment "
                "(no feasibility guarantee)%s",
                static_cast<int>(log_prefix.size()), log_prefix.data(), la.valid ? la.vel.norm() : 0.0,
                why.c_str());
}

bool FFAPlannerNode::startsAtCommittedEnd(const openvdb::Vec3d &p) const
{
    return committed_.valid &&
           (Eigen::Vector3d(p.x(), p.y(), p.z()) - committed_.end).norm() <= voxel_size_;
}

std::vector<openvdb::Vec3d> FFAPlannerNode::withCommittedPrefix(const std::vector<openvdb::Vec3d> &path,
                                                                size_t *split_index) const
{
    if (path.empty() || !startsAtCommittedEnd(path.front()))
    {
        return path;
    }
    std::vector<openvdb::Vec3d> out = committed_.prefix;
    const Eigen::Vector3d f(path.front().x(), path.front().y(), path.front().z());
    const size_t skip = (f - committed_.end).norm() < 1.0e-6 ? 1 : 0;
    out.insert(out.end(), path.begin() + static_cast<std::ptrdiff_t>(skip), path.end());
    if (split_index != nullptr)
    {
        *split_index += out.size() - path.size();
    }
    return out;
}

namespace
{
// `path` starting exactly at `p` (its first point is usually p's voxel centre).
std::vector<openvdb::Vec3d> withExactFront(const std::vector<openvdb::Vec3d> &path, const Eigen::Vector3d &p)
{
    const openvdb::Vec3d q(p.x(), p.y(), p.z());
    std::vector<openvdb::Vec3d> out;
    out.reserve(path.size() + 1);
    out.push_back(q);
    for (size_t i = 0; i < path.size(); ++i)
    {
        if (i == 0 && (path[i] - q).length() < 1.0e-6)
        {
            continue;
        }
        out.push_back(path[i]);
    }
    return out;
}
}  // namespace

namespace
{
// Runs `attempt` (an optimization and the publishing of its curve). A result
// the current map refused gets one second run per publish call, after
// `recheck` has confirmed on the current map that what was searched still
// holds; when it does not, the result comes back stale and nothing is to be
// published from this search.
template <typename Attempt, typename Recheck>
auto publishWithOneRedo(Attempt &&attempt, Recheck &&recheck, bool &redo_used) -> decltype(attempt())
{
    auto result = attempt();
    if (result.published || !result.rejected || redo_used)
    {
        return result;
    }
    redo_used = true;
    if (!recheck())
    {
        result.stale = true;
        return result;
    }
    return attempt();
}
}  // namespace

bool FFAPlannerNode::rootGoalClearedInFlight(const SubgoalNode &leaf, const Eigen::Vector3d &plan_start_pos)
{
    const double now_s = node_handle_->now().seconds();
    if (now_s - last_goal_clear_check_s_ < goal_clear_check_period_)
    {
        return false;
    }
    last_goal_clear_check_s_ = now_s;
    const std::vector<openvdb::Vec3d> path = localGuidancePath(leaf);
    if (path.empty())
    {
        return false;
    }
    const SafeEdgeHitResult hit = findFirstSafeEdgeHit(path);
    if (hit.safe_edge_reached || hit.path_blocked)
    {
        return false;
    }
    const auto grid_tf = map_manager_->get_grid_transform();
    const openvdb::Coord start_ijk = openvdb::Coord::round(
        grid_tf->worldToIndex(openvdb::Vec3d(plan_start_pos.x(), plan_start_pos.y(), plan_start_pos.z())));
    const openvdb::Coord goal_ijk = openvdb::Coord::round(grid_tf->worldToIndex(path.back()));
    return connect_astar_.search(start_ijk, goal_ijk) == Astar::PATH_FOUND;
}

FFAPlannerNode::PublishResult FFAPlannerNode::tryPublishOptimizedTrajectory(
    const std::vector<openvdb::Vec3d> &waypoints,
    double start_yaw,
    double final_yaw,
    bool verify_certified)
{
    PublishResult result;
    // FFA-search ablation: source-level gate so NO optimizer path can publish
    // (the visibility-cell pipeline does not route through the interpolate
    // wrappers, so gating only there is insufficient).
    if (disable_traj_opt_ || !traj_optimizer_ || waypoints.size() < 2)
    {
        return result;
    }

    const traj_optimizer::BoundaryState goal_state = makeBoundaryState(waypoints.back());
    traj_optimizer::DebugInfo debug_info;
    // One optimization and the publishing of its curve: with the committed
    // segment (the path starts at its end), or through the committed curve
    // without its polytopes.
    const auto attempt = [&](bool with_committed) -> PublishResult
    {
        traj_optimizer::OptimizedPlan plan;
        debug_info = traj_optimizer::DebugInfo{};
        const std::vector<openvdb::Vec3d> path =
            with_committed ? withExactFront(waypoints, committed_.end) : withCommittedPrefix(waypoints);
        if (!traj_optimizer_->optimizePath(path, makeOptimizerStartBoundaryState(path.front()), goal_state,
                                           start_yaw, final_yaw, plan, &debug_info,
                                           with_committed ? &committed_.witness : nullptr))
        {
            PublishResult failed;
            // The map changed under the committed segment since this cycle
            // began: it is worth taking the segment again on the current map.
            failed.rejected = with_committed && debug_info.witness_rejected;
            return failed;
        }
        publishSfcDebugVis(debug_info);
        publishOptimizedTrajectoryVis(plan.position_traj, &debug_info);
        return publishOptimizedPlanTrajectory(plan);
    };
    const bool at_committed_end = startsAtCommittedEnd(waypoints.front());
    // What the search of this cycle rests on, on the map as it is now: the
    // committed segment (taken again) and the searched path.
    const auto recheck = [&]() -> bool
    {
        refreshCommittedSegment();
        std::string why;
        if (startsAtCommittedEnd(waypoints.front()) != at_committed_end)
        {
            why = "the committed segment it starts from is gone";
        }
        else if (!verify_certified || pathCertifiedNow(waypoints, why))
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[Publish] The searched path still holds on the current map: optimizing once more");
            return true;
        }
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Publish] The searched path is no longer certified on the current map (%s): nothing is "
                    "published, the next cycle searches again",
                    why.c_str());
        return false;
    };
    bool redo_used = false;
    if (at_committed_end)
    {
        result = publishWithOneRedo([&]() { return attempt(true); }, recheck, redo_used);
        if (result.published || result.stale)
        {
            return result;
        }
        // Without the committed polytopes, through the committed curve.
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Committed] path optimization with the %s segment failed (%s); retrying through it "
                    "without its polytopes (no feasibility guarantee)",
                    committed_.kind.c_str(),
                    debug_info.witness_rejected ? debug_info.witness_reason.c_str()
                                                : (result.rejected ? "refused by the certified check" : "optimizer"));
    }
    else if (!committed_missing_reason_.empty())
    {
        warnUncommittedStart("Path", std::string());
    }
    result = publishWithOneRedo([&]() { return attempt(false); }, recheck, redo_used);
    if (!result.published)
    {
        clearOptimizedTrajectoryVis();
        if (!debug_info.corridor_hpolys.empty() || !debug_info.inflated_points.empty())
        {
            publishSfcDebugVis(debug_info);
        }
        else
        {
            clearSfcDebugVis();
        }
    }
    return result;
}

FFAPlannerNode::PublishResult FFAPlannerNode::tryPublishOptimizedVisibilityStitchedTrajectory(
    const openvdb::Vec3d &start_point,
    const std::vector<openvdb::Vec3d> &path_in,
    const traj_optimizer::VisibilityCell &visibility_cell,
    const std::vector<openvdb::Vec3d> &path_out,
    double start_yaw,
    double observation_yaw,
    double final_yaw,
    const traj_optimizer::InheritedCorridor *inherited)
{
    PublishResult result;
    if (disable_traj_opt_ || !traj_optimizer_ || !visibility_cell.valid || path_out.size() < 2)
    {
        return result;
    }

    const traj_optimizer::BoundaryState stitched_start =
        makeOptimizerStartBoundaryState(path_in.empty() ? start_point : path_in.front());
    const traj_optimizer::BoundaryState stitched_goal =
        makeBoundaryState(path_out.back());

    traj_optimizer::ObservationHint observation_hint;
    observation_hint.cell_index = -1; // resolved inside traj optimizer to T_in.size()
    observation_hint.yaw_ref = observation_yaw;
    observation_hint.yaw_weight = 1.0e4;

    traj_optimizer::OptimizedPlan stitched_plan;
    traj_optimizer::DebugInfo stitched_debug_info;
    if (traj_optimizer_->optimizeThroughVisibilityCell(path_in,
                                                       visibility_cell,
                                                       path_out,
                                                       stitched_start,
                                                       stitched_goal,
                                                       start_yaw,
                                                       final_yaw,
                                                       observation_hint,
                                                       stitched_plan,
                                                       &stitched_debug_info,
                                                       inherited))
    {
        publishSfcDebugVis(stitched_debug_info);
        publishOptimizedTrajectoryVis(stitched_plan.position_traj, &stitched_debug_info);
        return publishOptimizedPlanTrajectory(stitched_plan);
    }
    // The map changed under the committed segment since this cycle began: it
    // is worth taking the segment again on the current map.
    result.rejected = inherited != nullptr && stitched_debug_info.witness_rejected;

    clearOptimizedTrajectoryVis();
    if (!stitched_debug_info.corridor_hpolys.empty() || !stitched_debug_info.inflated_points.empty())
    {
        publishSfcDebugVis(stitched_debug_info);
    }
    else
    {
        clearSfcDebugVis();
    }

    return result;
}

bool FFAPlannerNode::executePreviewTrajectoryPlan(
    std::string_view log_prefix,
    const openvdb::Vec3d &plan_start_world,
    const std::vector<openvdb::Vec3d> &entry_exec_path_short,
    const std::vector<openvdb::Vec3d> &path_prefix,
    const openvdb::Vec3d &observation_viewpoint,
    double observation_yaw,
    const openvdb::Vec3d &visibility_target_world,
    const PreviewSegmentPlan &preview_plan,
    double start_yaw,
    PreviewTrajectoryExecutionResult &result,
    bool inherit_corridor)
{
    result = PreviewTrajectoryExecutionResult();
    result.active_preview_anchor = observation_viewpoint;
    result.active_preview_yaw = observation_yaw;

    if (entry_exec_path_short.empty() || preview_plan.exec_path.size() <= 1)
    {
        return false;
    }

    // The searched path through the viewpoint, for the interpolated fallback.
    std::vector<openvdb::Vec3d> stitched =
        prependPathPrefix(path_prefix, entry_exec_path_short);
    const size_t split_index = stitched.size() - 1;
    stitched.insert(stitched.end(),
                    preview_plan.exec_path.begin() + 1,
                    preview_plan.exec_path.end());
    result.stitched_path_size = stitched.size();

    // Same check as interpolateAndPublishTrajectory, for every route below.
    if (path_prefix.empty())
    {
        std::string why;
        if (!pathCertifiedNow(stitched, why))
        {
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[%.*s][Publish] The searched path is no longer certified on the current map (%s): "
                        "nothing is published, the next cycle searches again",
                        static_cast<int>(log_prefix.size()), log_prefix.data(), why.c_str());
            return false;
        }
    }

    traj_optimizer::VisibilityCell visibility_cell;
    if (!buildVisibilityAnchorCell(observation_viewpoint, visibility_target_world, visibility_cell))
    {
        // The viewpoint no longer observes its target: the map changed after
        // the search, so there is no observation to carry the trajectory
        // through. Publish nothing; the executing trajectory stays valid and
        // the next cycle searches again (a promoted anchor is dropped by the
        // caller, which then plans from the braking segment).
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[%.*s][VisCell] viewpoint [%.2f, %.2f, %.2f] no longer observes its target; "
                    "publishing nothing this cycle",
                    static_cast<int>(log_prefix.size()), log_prefix.data(),
                    observation_viewpoint.x(), observation_viewpoint.y(), observation_viewpoint.z());
        diagnoseViewpointNotVisible(observation_viewpoint, visibility_target_world);
        result.anchor_cell_unavailable = true;
        return false;
    }

    // The corridor hinges on the witness viewpoint q1: a path to q1, the
    // visibility polytope around q1, then the searched path q1 -> q2. The
    // path to q1 runs from the end of a committed segment: first a receding
    // replan's remainder (to its anchor N), then the braking segment (to S);
    // last, with no commitment, from the lookahead.
    bool have_visibility_opt = false;
    {
        const openvdb::Vec3d witness(visibility_cell.witness.x(), visibility_cell.witness.y(),
                                     visibility_cell.witness.z());
        struct Attempt
        {
            const CommittedSegment *seg;
            openvdb::Vec3d origin;
        };
        CommittedSegment remainder;
        std::string remainder_reason;
        std::vector<Attempt> attempts;
        if (inherit_corridor)
        {
            traj_optimizer::InheritedCorridor witness_corridor;
            if (makeInheritedCorridor(observation_viewpoint, witness_corridor, remainder_reason) &&
                fillCommittedSegment(std::move(witness_corridor), "remainder", remainder, remainder_reason))
            {
                attempts.push_back({&remainder, openvdb::Vec3d(remainder.end.x(), remainder.end.y(),
                                                               remainder.end.z())});
                remainder_reason.clear();
            }
            else
            {
                RCLCPP_WARN(node_handle_->get_logger(), "[%.*s][Committed] no remainder segment: %s",
                            static_cast<int>(log_prefix.size()), log_prefix.data(), remainder_reason.c_str());
            }
        }
        if (committed_.valid)
        {
            attempts.push_back({&committed_, openvdb::Vec3d(committed_.end.x(), committed_.end.y(),
                                                            committed_.end.z())});
        }
        const LookaheadState &la = plan_start_lookahead_;
        attempts.push_back({nullptr, la.valid ? openvdb::Vec3d(la.pos.x(), la.pos.y(), la.pos.z())
                                              : plan_start_world});
        // What this cycle's plan rests on, on the map as it is now: the
        // committed segments (taken again), the searched path and the
        // visibility polytope of the viewpoint.
        const auto recheck = [&]() -> bool
        {
            const bool had_committed = committed_.valid;
            refreshCommittedSegment();
            if (remainder.valid)
            {
                traj_optimizer::InheritedCorridor again;
                std::string why_not;
                if (!makeInheritedCorridor(observation_viewpoint, again, why_not) ||
                    !fillCommittedSegment(std::move(again), "remainder", remainder, why_not))
                {
                    remainder = CommittedSegment{};
                }
            }
            std::string why;
            bool holds = true;
            if (had_committed != committed_.valid)
            {
                why = "the committed segment it starts from is gone";
                holds = false;
            }
            else if (path_prefix.empty() && !pathCertifiedNow(stitched, why))
            {
                holds = false;
            }
            else if (!buildVisibilityAnchorCell(observation_viewpoint, visibility_target_world, visibility_cell))
            {
                result.anchor_cell_unavailable = true;
                why = "the viewpoint no longer observes its target";
                holds = false;
            }
            if (holds)
            {
                RCLCPP_INFO(node_handle_->get_logger(),
                            "[%.*s][Publish] The searched path still holds on the current map: optimizing once more",
                            static_cast<int>(log_prefix.size()), log_prefix.data());
                return true;
            }
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[%.*s][Publish] The searched path is no longer certified on the current map (%s): "
                        "nothing is published, the next cycle searches again",
                        static_cast<int>(log_prefix.size()), log_prefix.data(), why.c_str());
            return false;
        };
        bool redo_used = false;
        for (const Attempt &attempt : attempts)
        {
            bool skipped = false;  // nothing was optimized from this start
            const auto run = [&]() -> PublishResult
            {
                skipped = false;
                if (attempt.seg != nullptr && !attempt.seg->valid)
                {
                    skipped = true;  // gone on the current map
                    return PublishResult();
                }
                // Empty when the origin is q1 itself (a remainder ends at its
                // anchor): the corridor before q1 is then the committed segment
                // alone, and it meets the visibility polytope directly.
                std::vector<openvdb::Vec3d> path_in;
                if ((attempt.origin - witness).length() > 1.0e-3)
                {
                    std::vector<openvdb::Vec3d> in_raw;
                    std::vector<openvdb::Vec3d> in_short;
                    std::string vis_in_reason;
                    if (!buildCertifiedAccessPath(attempt.origin, witness, in_raw, in_short,
                                                  nullptr, &vis_in_reason))
                    {
                        RCLCPP_INFO(node_handle_->get_logger(),
                                    "[%.*s][VisCell] no path to the viewpoint from the %s | in_reason=%s",
                                    static_cast<int>(log_prefix.size()), log_prefix.data(),
                                    attempt.seg ? attempt.seg->kind.c_str() : "lookahead", vis_in_reason.c_str());
                        skipped = true;
                        return PublishResult();
                    }
                    path_in = withExactFront(in_short.empty() ? in_raw : in_short,
                                             Eigen::Vector3d(attempt.origin.x(), attempt.origin.y(),
                                                             attempt.origin.z()));
                }
                // In flight with no committed segment to start from: one was
                // tried above and failed, or the braking segment could not be made.
                if (attempt.seg == nullptr && (attempts.size() > 1 || !committed_missing_reason_.empty()))
                {
                    warnUncommittedStart(log_prefix, remainder_reason);
                }
                return tryPublishOptimizedVisibilityStitchedTrajectory(
                    attempt.origin,
                    path_in,
                    visibility_cell,
                    preview_plan.exec_path,
                    start_yaw,
                    visibility_cell.certified_yaw,
                    preview_plan.target_yaw,
                    attempt.seg ? &attempt.seg->witness : nullptr);
            };
            const PublishResult vis_pub = publishWithOneRedo(run, recheck, redo_used);
            if (vis_pub.stale)
            {
                // Not interpolated either: whatever is in flight stays in
                // flight and the next cycle plans afresh.
                result.search_stale = !result.anchor_cell_unavailable;
                return false;
            }
            if (vis_pub.published)
            {
                have_visibility_opt = true;
                result.used_visibility_optimization = true;
                result.trajectory_stamp = vis_pub.trajectory_stamp;
                result.anchor_time = vis_pub.anchor_time;
                break;
            }
            if (skipped)
            {
                continue;
            }
            if (attempt.seg != nullptr)
            {
                RCLCPP_WARN(node_handle_->get_logger(),
                            "[%.*s][Committed] visibility-cell route with the %s segment failed",
                            static_cast<int>(log_prefix.size()), log_prefix.data(),
                            attempt.seg->kind.c_str());
            }
        }
    }

    if (!have_visibility_opt)
    {
        // Last resort: the searched path itself, interpolated at cruise
        // speed, turning to the observation yaw at the viewpoint. It lies in
        // certified voxels; it carries no dynamic feasibility and no corridor
        // for the next plan to commit to.
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[%.*s][VisCell] no optimized trajectory through the visibility polytope; "
                    "publishing the interpolated path",
                    static_cast<int>(log_prefix.size()), log_prefix.data());
        const PublishResult interp_pub = interpolateAndPublishStitchedTrajectory(
            stitched,
            split_index,
            start_yaw,
            observation_yaw,
            preview_plan.target_yaw);
        if (interp_pub.published)
        {
            result.trajectory_stamp = interp_pub.trajectory_stamp;
            result.anchor_time = interp_pub.anchor_time;
        }
    }

    if (stampIsZero(result.trajectory_stamp) || result.anchor_time < 0.0)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[%.*s][Stitch] preview trajectory published no usable anchor handle "
                    "(stamp=%d.%09u anchor_time=%.3f)",
                    static_cast<int>(log_prefix.size()), log_prefix.data(),
                    result.trajectory_stamp.sec, result.trajectory_stamp.nanosec,
                    result.anchor_time);
        return false;
    }

    result.published = true;
    return true;
}

FFAPlannerNode::PublishResult FFAPlannerNode::publishOptimizedPlanTrajectory(
    const traj_optimizer::OptimizedPlan &plan)
{
    PublishResult result;
    if (!plan.valid || plan.position_traj.getPieceNum() <= 0)
    {
        clearOptimizedTrajectoryVis();
        clearSfcDebugVis();
        return result;
    }

    const double total_duration = plan.getTotalDuration();
    if (total_duration <= 1.0e-6)
    {
        clearOptimizedTrajectoryVis();
        clearSfcDebugVis();
        return result;
    }

    const double sample_dt = publishSampleDt();

    trajectory_msgs::msg::MultiDOFJointTrajectory traj;
    traj.header.stamp = node_handle_->now();
    traj.header.frame_id = world_frame_id_;
    traj.joint_names.push_back(robot_frame_id_);

    std::vector<Eigen::Vector3d> cache_positions;
    std::vector<Eigen::Vector3d> cache_velocities;
    std::vector<Eigen::Vector3d> cache_accelerations;
    std::vector<double> cache_yaws;
    std::vector<double> cache_times;

    auto append_point = [&](double t_eval)
    {
        const Eigen::Vector3d pos = plan.position_traj.getPos(t_eval);
        const Eigen::Vector3d vel = plan.position_traj.getVel(t_eval);
        const Eigen::Vector3d acc = plan.position_traj.getAcc(t_eval);
        const double yaw = plan.sampleYaw(t_eval);
        const double yaw_rate = plan.sampleYawRate(t_eval);

        trajectory_msgs::msg::MultiDOFJointTrajectoryPoint pt;
        geometry_msgs::msg::Transform tf;
        tf.translation.x = pos.x();
        tf.translation.y = pos.y();
        tf.translation.z = pos.z();
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, yaw);
        tf.rotation = tf2::toMsg(q);
        pt.transforms.push_back(tf);

        geometry_msgs::msg::Twist tw;
        tw.linear.x = vel.x();
        tw.linear.y = vel.y();
        tw.linear.z = vel.z();
        tw.angular.z = yaw_rate;
        pt.velocities.push_back(tw);
        pt.time_from_start = rclcpp::Duration::from_seconds(t_eval);
        traj.points.push_back(pt);

        cache_positions.push_back(pos);
        cache_velocities.push_back(vel);
        cache_accelerations.push_back(acc);
        cache_yaws.push_back(yaw);
        cache_times.push_back(t_eval);
    };

    for (double t_eval = 0.0; t_eval < total_duration; t_eval += sample_dt)
    {
        append_point(t_eval);
    }
    append_point(total_duration);

    std::vector<double> cache_arclen;
    cache_arclen.reserve(cache_positions.size());
    double accum_len = 0.0;
    for (size_t i = 0; i < cache_positions.size(); ++i)
    {
        if (i > 0)
        {
            accum_len += (cache_positions[i] - cache_positions[i - 1]).norm();
        }
        cache_arclen.push_back(accum_len);
    }

    if (accum_len < 1.0e-4)
    {
        clearOptimizedTrajectoryVis();
        clearSfcDebugVis();
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Local] Rejecting optimized trajectory with collapsed spatial length "
                    "(len=%.6f m, duration=%.4fs); falling back to non-optimized publisher",
                    accum_len, total_duration);
        return result;
    }

    // The certified check: the whole curve, voxel by voxel, on the map as it
    // is now. A curve that enters an uncertified voxel is not published
    // (traj_opt.strict_traj); the caller decides what is published instead.
    // The head of a plan that continues the executing one is not judged
    // again in the voxels its braking segment was kept through.
    const scope_diag::CertCheck cc = scope_diag::checkCertified(
        *map_manager_, plan.position_traj, total_duration, plan.corridor_snapshot.get(), 0.01, 1.1e-3,
        plan.tolerated.empty() ? nullptr : &plan.tolerated, plan.committed_duration);
    if (cc.verdict != scope_diag::Verdict::CLEAN && traj_optimizer_ && traj_optimizer_->rejectsUncertified())
    {
        const openvdb::Vec3d w = map_manager_->get_grid_transform()->indexToWorld(cc.c_first);
        const int delta = VDBMap::FRONTIER_INFLATION_DELTA;
        const char *when = "";
        if (cc.verdict == scope_diag::Verdict::FLIP ||
            (cc.verdict == scope_diag::Verdict::TOUCH && cc.snap_val <= 0))
        {
            when = ", certified when the corridor was built";
        }
        else if (cc.verdict == scope_diag::Verdict::PLANNED || cc.verdict == scope_diag::Verdict::TOUCH)
        {
            when = ", uncertified when the corridor was built";
        }
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Publish] The optimized trajectory enters an uncertified voxel on the current map: "
                    "t=%.2f/%.2fs at [%.2f, %.2f, %.2f] (occ %d, frontier %d%s), %.4f m outside its corridor: "
                    "not published",
                    cc.t_first, total_duration, w.x(), w.y(), w.z(), cc.now_val % delta, cc.now_val / delta, when,
                    cc.corridor_excess);
        clearOptimizedTrajectoryVis();
        clearSfcDebugVis();
        result.rejected = true;
        return result;
    }
    if (plan.corridor_snapshot)
    {
        const std::string tolerated_note =
            cc.tolerated_voxels > 0
                ? " | " + std::to_string(cc.tolerated_voxels) + " voxel(s) of the kept braking segment not judged"
                : std::string();
        ++cert_diag_counts_[static_cast<int>(cc.verdict)];
        if (cc.verdict == scope_diag::Verdict::CLEAN)
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[CertDiag] CLEAN T=%.2fs start_margin=%d | totals clean=%d flip=%d planned=%d outside=%d touch=%d%s",
                        total_duration, cc.start_margin_voxels,
                        cert_diag_counts_[0], cert_diag_counts_[1], cert_diag_counts_[2], cert_diag_counts_[3],
                        cert_diag_counts_[4], tolerated_note.c_str());
        }
        else
        {
            const openvdb::Vec3d w = map_manager_->get_grid_transform()->indexToWorld(cc.c_first);
            const int delta = VDBMap::FRONTIER_INFLATION_DELTA;
            float logodds = 0.0f;
            const bool has_lo = map_manager_->query_log_odds_at_index(cc.c_first, logodds);
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[CertDiag] %s src=%s t=%.2f/%.2fs (%.0f%%) at [%.2f, %.2f, %.2f] now(occ=%d fr=%d) "
                        "snap(occ=%d fr=%d) center_only=%s(%d) corridor_excess=%+.4f cell_depth=%.4f start_excess=%+.4f start_vout=%+.2f bbox_has_start=%d poly=%d/%zu type=%d logodds=%s%.2f uncert_voxels=%d start_margin=%d | "
                        "totals clean=%d flip=%d planned=%d outside=%d touch=%d",
                        scope_diag::verdictName(cc.verdict), plan.corridor_snapshot->source, cc.t_first,
                        total_duration,
                        100.0 * cc.t_first / std::max(total_duration, 1e-6), w.x(), w.y(), w.z(),
                        cc.now_val % delta, cc.now_val / delta, cc.snap_val % delta, cc.snap_val / delta,
                        cc.first_center_only ? "yes" : "no", cc.center_only_voxels, cc.corridor_excess, cc.cell_depth,
                        cc.start_excess, cc.start_v_out, cc.snap_bbox_has_start ? 1 : 0,
                        cc.poly_index, plan.corridor_snapshot->corridor.size(), cc.poly_type,
                        has_lo ? "" : "(none)", logodds, cc.uncertified_voxels, cc.start_margin_voxels,
                        cert_diag_counts_[0], cert_diag_counts_[1], cert_diag_counts_[2], cert_diag_counts_[3],
                        cert_diag_counts_[4]);
        }
    }

    RCLCPP_INFO(node_handle_->get_logger(),
                "[Local] Publishing optimized trajectory: %zu points, %.1f s, yaw %.2f -> %.2f",
                traj.points.size(), total_duration,
                cache_yaws.front(), cache_yaws.back());
    if (plan_start_lookahead_.valid)
    {
        // The plan starts at the lookahead sampled when its search began; the
        // tracker must not have reached that point yet.
        const double latency = node_handle_->now().seconds() - plan_start_lookahead_.stamp_s;
        const double margin = lookahead_buffer_time_s_ - latency;
        if (plan_start_lookahead_.at_end || plan_start_lookahead_.vel.norm() <= 0.05)
        {
            // The start is where the executing trajectory ends: the robot
            // waits there, so the plan cannot be late.
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[TrajOpt][Start] latency %.0f ms, start at rest", 1.0e3 * latency);
        }
        else if (margin < 0.0)
        {
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[TrajOpt][Start] plan published %.0f ms after its lookahead sample, past the %.0f ms "
                        "lookahead buffer: the tracker is already beyond the start",
                        1.0e3 * latency, 1.0e3 * lookahead_buffer_time_s_);
        }
        else
        {
            RCLCPP_INFO(node_handle_->get_logger(),
                        "[TrajOpt][Start] latency %.0f ms, margin %.0f ms of %.0f ms",
                        1.0e3 * latency, 1.0e3 * margin, 1.0e3 * lookahead_buffer_time_s_);
        }
    }
    const rclcpp::Time t_pub(traj.header.stamp);
    pub_trajectory_->publish(traj);

    const double effective_speed = accum_len / std::max(total_duration, 1.0e-6);
    const uint64_t traj_id = cachePublishedTrajectory(std::move(cache_positions),
                                                      std::move(cache_velocities),
                                                      std::move(cache_accelerations),
                                                      std::move(cache_yaws),
                                                      std::move(cache_arclen),
                                                      std::move(cache_times),
                                                      effective_speed, t_pub);
    if (!plan.corridor.empty() &&
        plan.piece_poly.size() == static_cast<size_t>(plan.position_traj.getPieceNum()))
    {
        published_corridor_ = PublishedCorridor{traj_id,           plan.position_traj, plan.corridor,
                                                plan.piece_poly,   plan.cell_types,    plan.corridor_snapshot};
    }
    else
    {
        published_corridor_ = PublishedCorridor{};
    }
    result.published = true;
    result.traj_id = traj_id;
    result.trajectory_stamp = traj.header.stamp;
    result.total_duration = total_duration;
    result.anchor_time = plan.anchor_time;
    return result;
}

// Trajectory Interpolation & Publishing

bool FFAPlannerNode::pathCertifiedNow(const std::vector<openvdb::Vec3d> &waypoints, std::string &why) const
{
    why.clear();
    const openvdb::math::Transform::ConstPtr tf = map_manager_->get_grid_transform();
    const double growth_m = connect_astar_.corridorCubeGrowth() + path_shorten::kTouchPad;
    const int delta = VDBMap::FRONTIER_INFLATION_DELTA;
    char buf[200];
    openvdb::Coord prev;
    for (size_t i = 0; i < waypoints.size(); ++i)
    {
        const openvdb::Coord c = openvdb::Coord::round(tf->worldToIndex(waypoints[i]));
        int val = 0;
        const bool inflated = map_manager_->query_is_inflated_at_index(c, val) && val > 0;
        if (i == 0)
        {
            if (inflated)
            {
                return true;  // leaving inflation: not judged here
            }
            prev = c;
            continue;
        }
        if (inflated)
        {
            std::snprintf(buf, sizeof(buf),
                          "point %zu of %zu [%.2f, %.2f, %.2f] lies in an inflated voxel (occ %d, frontier %d)",
                          i, waypoints.size(), waypoints[i].x(), waypoints[i].y(), waypoints[i].z(),
                          val % delta, val / delta);
            why = buf;
            return false;
        }
        if (!(c == prev) && !map_manager_->segment_clear_of_grown_inflated_index(prev, c, growth_m))
        {
            std::snprintf(buf, sizeof(buf),
                          "segment %zu of %zu from [%.2f, %.2f, %.2f] to [%.2f, %.2f, %.2f] touches an inflated voxel",
                          i, waypoints.size() - 1, waypoints[i - 1].x(), waypoints[i - 1].y(), waypoints[i - 1].z(),
                          waypoints[i].x(), waypoints[i].y(), waypoints[i].z());
            why = buf;
            return false;
        }
        prev = c;
    }
    return true;
}

FFAPlannerNode::PublishResult FFAPlannerNode::interpolateAndPublishTrajectory(
    const std::vector<openvdb::Vec3d> &waypoints_in,
    double start_yaw, double final_yaw,
    bool allow_optimization,
    bool verify_certified)
{
    PublishResult result;
    if (waypoints_in.size() < 2)
    {
        clearOptimizedTrajectoryVis();
        clearSfcDebugVis();
        return result;
    }
    if (verify_certified)
    {
        std::string why;
        if (!pathCertifiedNow(waypoints_in, why))
        {
            clearOptimizedTrajectoryVis();
            clearSfcDebugVis();
            RCLCPP_WARN(node_handle_->get_logger(),
                        "[Publish] The searched path is no longer certified on the current map (%s): nothing "
                        "is published, the next cycle searches again",
                        why.c_str());
            return result;
        }
    }
    const bool optimization_wanted = allow_optimization && !disable_traj_opt_;
    allow_optimization = optimization_wanted;
    if (allow_optimization)
    {
        PublishResult opt_result =
            tryPublishOptimizedTrajectory(waypoints_in, start_yaw, final_yaw, verify_certified);
        if (opt_result.published)
        {
            return opt_result;
        }
        if (opt_result.stale)
        {
            // The path this cycle searched no longer holds: not interpolated
            // either. Whatever is in flight stays in flight.
            clearOptimizedTrajectoryVis();
            clearSfcDebugVis();
            return result;
        }
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Publish] No optimized trajectory for a path of %zu points%s; publishing it interpolated "
                    "(no dynamic feasibility, no corridor)",
                    waypoints_in.size(), verify_certified ? " that passes the certified check" : "");
    }
    // A path from the committed end runs through the committed curve first.
    const std::vector<openvdb::Vec3d> waypoints = withCommittedPrefix(waypoints_in);
    if (!allow_optimization)
    {
        clearOptimizedTrajectoryVis();
        clearSfcDebugVis();
    }
    if (interpolate_step_ <= 0.0 || cruise_speed_ <= 0.0)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Local] interpolate_step or cruise_speed <= 0, skipping");
        return result;
    }

    // Compute total path length for yaw interpolation fraction
    double total_len = 0.0;
    for (size_t i = 0; i + 1 < waypoints.size(); ++i)
    {
        Eigen::Vector3d a(waypoints[i].x(), waypoints[i].y(), waypoints[i].z());
        Eigen::Vector3d b(waypoints[i + 1].x(), waypoints[i + 1].y(), waypoints[i + 1].z());
        total_len += (b - a).norm();
    }

    // Normalize yaw difference to (-pi, pi].
    double yaw_diff = wrapToPi(final_yaw - start_yaw);

    // Degenerate input: path collapsed to a single point in position. Publish
    // a yaw-only trajectory (mostly relevant when the optimizer above failed
    // on the same degenerate path). Without this, we'd silently return and
    // leave the controller chasing the previous trajectory while planner
    // state machine believes a fresh one was published.
    if (total_len < 1e-6)
    {
        const Eigen::Vector3d pos(waypoints.front().x(),
                                  waypoints.front().y(),
                                  waypoints.front().z());
        return publishYawOnlyDegenerateTrajectory(pos, start_yaw, start_yaw + yaw_diff);
    }

    trajectory_msgs::msg::MultiDOFJointTrajectory traj;
    traj.header.stamp = node_handle_->now();
    traj.header.frame_id = world_frame_id_;
    traj.joint_names.push_back(robot_frame_id_);

    auto make_point = [](const Eigen::Vector3d &pos, double yaw,
                         const Eigen::Vector3d &vel,
                         double t) -> trajectory_msgs::msg::MultiDOFJointTrajectoryPoint
    {
        trajectory_msgs::msg::MultiDOFJointTrajectoryPoint pt;

        geometry_msgs::msg::Transform tf;
        tf.translation.x = pos.x();
        tf.translation.y = pos.y();
        tf.translation.z = pos.z();
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, yaw);
        tf.rotation = tf2::toMsg(q);
        pt.transforms.push_back(tf);

        geometry_msgs::msg::Twist tw;
        tw.linear.x = vel.x();
        tw.linear.y = vel.y();
        tw.linear.z = vel.z();
        pt.velocities.push_back(tw);

        pt.time_from_start = rclcpp::Duration::from_seconds(t);
        return pt;
    };

    double t = 0.0;
    double cum_len = 0.0;
    Eigen::Vector3d last_pos(waypoints[0].x(), waypoints[0].y(), waypoints[0].z());

    for (size_t i = 0; i + 1 < waypoints.size(); ++i)
    {
        Eigen::Vector3d p0(waypoints[i].x(), waypoints[i].y(), waypoints[i].z());
        Eigen::Vector3d p1(waypoints[i + 1].x(), waypoints[i + 1].y(), waypoints[i + 1].z());
        Eigen::Vector3d seg = p1 - p0;
        double seg_len = seg.norm();
        if (seg_len < 1e-6)
        {
            continue;
        }

        Eigen::Vector3d dir = seg / seg_len;
        Eigen::Vector3d vel = dir * cruise_speed_;

        if (i == 0)
        {
            double frac = cum_len / total_len;
            traj.points.push_back(make_point(p0, start_yaw + yaw_diff * frac, vel, t));
        }

        double dt_step = publishSampleDt();
        for (double d = interpolate_step_; d < seg_len; d += interpolate_step_)
        {
            t += dt_step;
            double frac = (cum_len + d) / total_len;
            Eigen::Vector3d pos = p0 + dir * d;
            traj.points.push_back(make_point(pos, start_yaw + yaw_diff * frac, vel, t));
            last_pos = pos;
        }

        double ds = (p1 - last_pos).norm();
        t += ds / cruise_speed_;
        cum_len += seg_len;
        last_pos = p1;

        bool is_last = (i + 2 >= waypoints.size());
        double frac = cum_len / total_len;
        Eigen::Vector3d end_vel = is_last ? Eigen::Vector3d::Zero() : vel;
        traj.points.push_back(make_point(p1, start_yaw + yaw_diff * frac, end_vel, t));
    }

    RCLCPP_INFO(node_handle_->get_logger(),
                "[Local] Publishing trajectory: %zu points, %.1f s, yaw %.2f -> %.2f",
                traj.points.size(), t, start_yaw, final_yaw);
    const rclcpp::Time t_pub(traj.header.stamp);
    pub_trajectory_->publish(traj);

    // Build a sparse snapshot matching what the controller just received.
    // Dense message is piecewise-linear between these waypoints, so linear
    // interpolation here reproduces the published traj exactly.
    std::vector<Eigen::Vector3d> cache_positions;
    std::vector<Eigen::Vector3d> cache_velocities;
    std::vector<Eigen::Vector3d> cache_accelerations;
    std::vector<double> cache_yaws, cache_arclen, cache_times;
    cache_positions.reserve(waypoints.size());
    cache_velocities.reserve(waypoints.size());
    cache_accelerations.reserve(waypoints.size());
    cache_yaws.reserve(waypoints.size());
    cache_arclen.reserve(waypoints.size());
    cache_times.reserve(waypoints.size());
    double acc_len = 0.0;
    for (size_t i = 0; i < waypoints.size(); ++i)
    {
        Eigen::Vector3d p(waypoints[i].x(), waypoints[i].y(), waypoints[i].z());
        if (i > 0)
        {
            Eigen::Vector3d prev(waypoints[i - 1].x(), waypoints[i - 1].y(), waypoints[i - 1].z());
            acc_len += (p - prev).norm();
        }
        cache_positions.push_back(p);
        if (i + 1 < waypoints.size())
        {
            Eigen::Vector3d next(waypoints[i + 1].x(), waypoints[i + 1].y(), waypoints[i + 1].z());
            const Eigen::Vector3d delta = next - p;
            const Eigen::Vector3d dir = delta.norm() > 1.0e-6 ? (delta / delta.norm()).eval() : Eigen::Vector3d::Zero();
            cache_velocities.push_back(dir * cruise_speed_);
        }
        else
        {
            cache_velocities.push_back(Eigen::Vector3d::Zero());
        }
        cache_accelerations.push_back(Eigen::Vector3d::Zero());
        cache_arclen.push_back(acc_len);
        cache_times.push_back(acc_len / cruise_speed_);
        const double frac = total_len > 1e-6 ? (acc_len / total_len) : 0.0;
        cache_yaws.push_back(start_yaw + yaw_diff * frac);
    }
    const uint64_t traj_id = cachePublishedTrajectory(std::move(cache_positions),
                                                      std::move(cache_velocities),
                                                      std::move(cache_accelerations),
                                                      std::move(cache_yaws),
                                                      std::move(cache_arclen),
                                                      std::move(cache_times),
                                                      cruise_speed_, t_pub);
    result.published = true;
    result.traj_id = traj_id;
    result.trajectory_stamp = traj.header.stamp;
    result.total_duration = t;
    // Single-stage trajectory has no anchor.
    return result;
}

FFAPlannerNode::PublishResult FFAPlannerNode::interpolateAndPublishStitchedTrajectory(
    const std::vector<openvdb::Vec3d> &waypoints_in,
    size_t split_index,
    double start_yaw,
    double split_yaw,
    double final_yaw)
{
    PublishResult result;
    // An interpolated path has no committed polytopes: a path from the
    // committed end runs through the committed curve first.
    const std::vector<openvdb::Vec3d> waypoints = withCommittedPrefix(waypoints_in, &split_index);
    clearOptimizedTrajectoryVis();
    clearSfcDebugVis();
    if (waypoints.size() < 2 || split_index >= waypoints.size())
    {
        return result;
    }
    if (interpolate_step_ <= 0.0 || cruise_speed_ <= 0.0)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Local] interpolate_step or cruise_speed <= 0, skipping stitched traj");
        return result;
    }

    std::vector<double> prefix_len(waypoints.size(), 0.0);
    for (size_t i = 0; i + 1 < waypoints.size(); ++i)
    {
        const Eigen::Vector3d a(waypoints[i].x(), waypoints[i].y(), waypoints[i].z());
        const Eigen::Vector3d b(waypoints[i + 1].x(), waypoints[i + 1].y(), waypoints[i + 1].z());
        prefix_len[i + 1] = prefix_len[i] + (b - a).norm();
    }

    const double total_len = prefix_len.back();
    const double split_len = prefix_len[split_index];
    if (total_len < 1e-6 || split_len < 1e-6)
    {
        // Nothing before the viewpoint: the path starts there, at time 0.
        result = interpolateAndPublishTrajectory(waypoints, start_yaw, final_yaw, false, false);
        if (result.published)
        {
            result.anchor_time = 0.0;
        }
        return result;
    }

    // Unwrap the split and final yaws relative to start_yaw so the yaw
    // schedule below is a single monotonic function of arclength. Without this
    // unwrap, the second segment would restart from the wrapped split_yaw and
    // create a ~2pi discontinuity at the seam whenever |split_yaw - start_yaw|
    // crosses +/-pi, which makes the lookahead vis arrow appear to spin a full
    // turn on the segment containing the seam.
    const double yaw_diff_1 = wrapToPi(split_yaw - start_yaw);
    const double split_yaw_unwrapped = start_yaw + yaw_diff_1;
    const double yaw_diff_2 = wrapToPi(final_yaw - split_yaw_unwrapped);

    trajectory_msgs::msg::MultiDOFJointTrajectory traj;
    traj.header.stamp = node_handle_->now();
    traj.header.frame_id = world_frame_id_;
    traj.joint_names.push_back(robot_frame_id_);

    auto yaw_at_progress = [&](double s)
    {
        if (s <= split_len)
        {
            const double frac = split_len > 1e-6 ? (s / split_len) : 1.0;
            return start_yaw + yaw_diff_1 * frac;
        }

        const double tail = std::max(total_len - split_len, 1e-6);
        const double frac = (s - split_len) / tail;
        return split_yaw_unwrapped + yaw_diff_2 * frac;
    };

    auto make_point = [&](const Eigen::Vector3d &pos, double yaw,
                          const Eigen::Vector3d &vel,
                          double t) -> trajectory_msgs::msg::MultiDOFJointTrajectoryPoint
    {
        trajectory_msgs::msg::MultiDOFJointTrajectoryPoint pt;

        geometry_msgs::msg::Transform tf;
        tf.translation.x = pos.x();
        tf.translation.y = pos.y();
        tf.translation.z = pos.z();
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, yaw);
        tf.rotation = tf2::toMsg(q);
        pt.transforms.push_back(tf);

        geometry_msgs::msg::Twist tw;
        tw.linear.x = vel.x();
        tw.linear.y = vel.y();
        tw.linear.z = vel.z();
        pt.velocities.push_back(tw);

        pt.time_from_start = rclcpp::Duration::from_seconds(t);
        return pt;
    };

    double t = 0.0;
    double last_s = 0.0;
    Eigen::Vector3d last_pos(waypoints.front().x(), waypoints.front().y(), waypoints.front().z());

    for (size_t i = 0; i + 1 < waypoints.size(); ++i)
    {
        const Eigen::Vector3d p0(waypoints[i].x(), waypoints[i].y(), waypoints[i].z());
        const Eigen::Vector3d p1(waypoints[i + 1].x(), waypoints[i + 1].y(), waypoints[i + 1].z());
        const Eigen::Vector3d seg = p1 - p0;
        const double seg_len = seg.norm();
        if (seg_len < 1e-6)
        {
            continue;
        }

        const Eigen::Vector3d dir = seg / seg_len;
        const Eigen::Vector3d vel = dir * cruise_speed_;

        if (i == 0)
        {
            traj.points.push_back(make_point(p0, yaw_at_progress(0.0), vel, t));
        }

        const double dt_step = publishSampleDt();
        for (double d = interpolate_step_; d < seg_len; d += interpolate_step_)
        {
            t += dt_step;
            const Eigen::Vector3d pos = p0 + dir * d;
            const double s = prefix_len[i] + d;
            traj.points.push_back(make_point(pos, yaw_at_progress(s), vel, t));
            last_pos = pos;
            last_s = s;
        }

        const double ds = (p1 - last_pos).norm();
        t += ds / cruise_speed_;
        last_pos = p1;
        last_s = prefix_len[i + 1];

        const bool is_last = (i + 2 >= waypoints.size());
        const Eigen::Vector3d end_vel = is_last ? Eigen::Vector3d::Zero() : vel;
        traj.points.push_back(make_point(p1, yaw_at_progress(last_s), end_vel, t));
    }

    RCLCPP_INFO(node_handle_->get_logger(),
                "[Local] Publishing stitched trajectory: %zu points, %.1f s, yaw %.2f -> %.2f -> %.2f",
                traj.points.size(), t, start_yaw, split_yaw, final_yaw);
    const rclcpp::Time t_pub(traj.header.stamp);
    pub_trajectory_->publish(traj);

    // Sparse snapshot: per-waypoint (pos, yaw, arclen, time). Yaw uses the
    // same piecewise-linear law as yaw_at_progress() so lookahead sampling
    // matches the published stitched profile exactly.
    std::vector<Eigen::Vector3d> cache_positions;
    std::vector<Eigen::Vector3d> cache_velocities;
    std::vector<Eigen::Vector3d> cache_accelerations;
    std::vector<double> cache_yaws, cache_arclen, cache_times;
    cache_positions.reserve(waypoints.size());
    cache_velocities.reserve(waypoints.size());
    cache_accelerations.reserve(waypoints.size());
    cache_yaws.reserve(waypoints.size());
    cache_arclen.reserve(waypoints.size());
    cache_times.reserve(waypoints.size());
    for (size_t i = 0; i < waypoints.size(); ++i)
    {
        Eigen::Vector3d p(waypoints[i].x(), waypoints[i].y(), waypoints[i].z());
        const double s = prefix_len[i];
        cache_positions.push_back(p);
        if (i + 1 < waypoints.size())
        {
            Eigen::Vector3d next(waypoints[i + 1].x(), waypoints[i + 1].y(), waypoints[i + 1].z());
            const Eigen::Vector3d delta = next - p;
            const Eigen::Vector3d dir = delta.norm() > 1.0e-6 ? (delta / delta.norm()).eval() : Eigen::Vector3d::Zero();
            cache_velocities.push_back(dir * cruise_speed_);
        }
        else
        {
            cache_velocities.push_back(Eigen::Vector3d::Zero());
        }
        cache_accelerations.push_back(Eigen::Vector3d::Zero());
        cache_arclen.push_back(s);
        cache_times.push_back(s / cruise_speed_);
        cache_yaws.push_back(yaw_at_progress(s));
    }
    const uint64_t traj_id = cachePublishedTrajectory(std::move(cache_positions),
                                                      std::move(cache_velocities),
                                                      std::move(cache_accelerations),
                                                      std::move(cache_yaws),
                                                      std::move(cache_arclen),
                                                      std::move(cache_times),
                                                      cruise_speed_, t_pub);
    // Anchor time on the linearly-interpolated profile equals the seam's
    // arclength divided by the (constant) cruise speed -- by construction
    // it is exactly the time_from_start value cached at index split_index.
    result.published = true;
    result.traj_id = traj_id;
    result.trajectory_stamp = traj.header.stamp;
    result.total_duration = t;
    result.anchor_time = split_len / cruise_speed_;
    return result;
}

// Degenerate-input fallback: publish a stationary, yaw-only trajectory at
// `pos`. Called from interpolateAndPublishTrajectory when total path length
// collapses to zero (start ≈ goal in position). Not a planner-level branch:
// reach decisions are still driven by the standard optimizer-published cache
// + TF-based viewpoint checks elsewhere. Keeping this purely as a
// "something must be published so the controller does not chase stale
// trajectory" safety net.
FFAPlannerNode::PublishResult FFAPlannerNode::publishYawOnlyDegenerateTrajectory(
    const Eigen::Vector3d &pos,
    double start_yaw,
    double target_yaw)
{
    clearOptimizedTrajectoryVis();
    clearSfcDebugVis();

    double yaw_diff = wrapToPi(target_yaw - start_yaw);
    double yaw_rate = 1.0; // rad/s
    double duration = std::fabs(yaw_diff) / yaw_rate;
    duration = std::max(duration, 0.1);

    trajectory_msgs::msg::MultiDOFJointTrajectory traj;
    traj.header.stamp = node_handle_->now();
    traj.header.frame_id = world_frame_id_;
    traj.joint_names.push_back(robot_frame_id_);

    auto make_pt = [&](double yaw, double t)
    {
        trajectory_msgs::msg::MultiDOFJointTrajectoryPoint pt;
        geometry_msgs::msg::Transform tf;
        tf.translation.x = pos.x();
        tf.translation.y = pos.y();
        tf.translation.z = pos.z();
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, yaw);
        tf.rotation = tf2::toMsg(q);
        pt.transforms.push_back(tf);

        geometry_msgs::msg::Twist tw; // zero velocity
        pt.velocities.push_back(tw);
        pt.time_from_start = rclcpp::Duration::from_seconds(t);
        return pt;
    };

    int n_steps = std::max(static_cast<int>(duration / 0.1), 2);
    for (int i = 0; i <= n_steps; ++i)
    {
        double frac = static_cast<double>(i) / n_steps;
        double yaw = start_yaw + yaw_diff * frac;
        double t = duration * frac;
        traj.points.push_back(make_pt(yaw, t));
    }

    RCLCPP_WARN(node_handle_->get_logger(),
                "[Local] Publishing yaw-only degenerate trajectory (path collapsed in position): "
                "pos [%.2f, %.2f, %.2f] yaw %.2f -> %.2f (%.1fs)",
                pos.x(), pos.y(), pos.z(), start_yaw, target_yaw, duration);
    const rclcpp::Time t_pub(traj.header.stamp);
    pub_trajectory_->publish(traj);

    // Stationary cache: two identical positions with linearly interpolated
    // yaw over [0, duration]. cruise_speed=0 flags this as yaw-only so that
    // lookahead sampling interpolates via time rather than arclength.
    std::vector<Eigen::Vector3d> cache_positions{pos, pos};
    std::vector<Eigen::Vector3d> cache_velocities{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    std::vector<Eigen::Vector3d> cache_accelerations{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    std::vector<double> cache_yaws{start_yaw, start_yaw + yaw_diff};
    std::vector<double> cache_arclen{0.0, 0.0};
    std::vector<double> cache_times{0.0, duration};
    const uint64_t traj_id = cachePublishedTrajectory(std::move(cache_positions),
                                                      std::move(cache_velocities),
                                                      std::move(cache_accelerations),
                                                      std::move(cache_yaws),
                                                      std::move(cache_arclen),
                                                      std::move(cache_times),
                                                      0.0, t_pub);
    PublishResult result;
    result.published = true;
    result.traj_id = traj_id;
    result.trajectory_stamp = traj.header.stamp;
    result.total_duration = duration;
    // No anchor on a degenerate yaw-only fallback.
    return result;
}

// Cache the sparse trajectory we just handed to the controller so the
// lookahead-point sampler (to be added) can reproduce (pos, yaw, vel, acc)
// at arbitrary wall-clock times without touching the dense controller-facing
// MultiDOFJointTrajectory.  Writers call this under no other lock; readers
// take last_traj_mtx_ in shared mode.
uint64_t FFAPlannerNode::cachePublishedTrajectory(
    std::vector<Eigen::Vector3d> positions,
    std::vector<Eigen::Vector3d> velocities,
    std::vector<Eigen::Vector3d> accelerations,
    std::vector<double> yaws,
    std::vector<double> cum_arclen,
    std::vector<double> times_from_start,
    double cruise_speed,
    const rclcpp::Time &t_published)
{
    if (positions.size() < 2 ||
        positions.size() != velocities.size() ||
        positions.size() != accelerations.size() ||
        positions.size() != yaws.size() ||
        positions.size() != cum_arclen.size() ||
        positions.size() != times_from_start.size())
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[LookaheadCache] skipping cache update: inconsistent sizes "
                    "(pos=%zu vel=%zu acc=%zu yaws=%zu arclen=%zu times=%zu)",
                    positions.size(), velocities.size(), accelerations.size(),
                    yaws.size(), cum_arclen.size(), times_from_start.size());
        return 0;
    }

    // Defensive unwrap: ensure the cached yaw sequence is continuous so that
    // sampleLastPublishedTrajectory's plain lerp does not synthesize a
    // ~2*pi sweep across any seam. Each adjacent pair is brought within
    // [-pi, pi] of its predecessor; the absolute value drifts but the
    // published quaternions and the lookahead arrow remain consistent.
    for (size_t i = 1; i < yaws.size(); ++i)
    {
        const double delta = wrapToPi(yaws[i] - yaws[i - 1]);
        yaws[i] = yaws[i - 1] + delta;
    }

    const uint64_t traj_id = next_traj_id_.fetch_add(1, std::memory_order_relaxed);
    const double duration = times_from_start.back();
    const double length = cum_arclen.back();

    {
        std::unique_lock<std::shared_mutex> lk(last_traj_mtx_);
        last_published_traj_.traj_id = traj_id;
        last_published_traj_.t_published = t_published;
        last_published_traj_.positions = std::move(positions);
        last_published_traj_.velocities = std::move(velocities);
        last_published_traj_.accelerations = std::move(accelerations);
        last_published_traj_.yaws = std::move(yaws);
        last_published_traj_.cum_arclen = std::move(cum_arclen);
        last_published_traj_.times_from_start = std::move(times_from_start);
        last_published_traj_.cruise_speed = cruise_speed;
        last_published_traj_.valid = true;
    }

    RCLCPP_DEBUG(node_handle_->get_logger(),
                 "[LookaheadCache] updated id=%lu stamp=%.3f dur=%.2fs len=%.2fm cruise=%.2f",
                 static_cast<unsigned long>(traj_id),
                 t_published.seconds(), duration, length, cruise_speed);
    return traj_id;
}

void FFAPlannerNode::invalidateLastPublishedTrajectory()
{
    {
        std::unique_lock<std::shared_mutex> lk(last_traj_mtx_);
        if (last_published_traj_.valid)
        {
            last_published_traj_.valid = false;
            last_published_traj_.positions.clear();
            last_published_traj_.velocities.clear();
            last_published_traj_.accelerations.clear();
            last_published_traj_.yaws.clear();
            last_published_traj_.cum_arclen.clear();
            last_published_traj_.times_from_start.clear();
            RCLCPP_DEBUG(node_handle_->get_logger(),
                         "[LookaheadCache] invalidated (prev id=%lu)",
                         static_cast<unsigned long>(last_published_traj_.traj_id));
        }
    }
    {
        std::unique_lock<std::shared_mutex> lk(lookahead_mtx_);
        cached_lookahead_ = LookaheadState{};
    }
    tp_divergent_.store(false, std::memory_order_relaxed);
    clearLookaheadVis();
}

double FFAPlannerNode::publishSampleDt() const
{
    return (cruise_speed_ > 1.0e-6 && interpolate_step_ > 1.0e-6) ? (interpolate_step_ / cruise_speed_) : 0.1;
}

bool FFAPlannerNode::sampleLastPublishedTrajectory(double t_eval,
                                                   Eigen::Vector3d &pos,
                                                   Eigen::Vector3d &vel,
                                                   Eigen::Vector3d &acc,
                                                   double &yaw,
                                                   bool &at_end,
                                                   uint64_t &traj_id_out) const
{
    std::shared_lock<std::shared_mutex> lk(last_traj_mtx_);
    const PublishedTrajectory &c = last_published_traj_;
    if (!c.valid || c.positions.size() < 2)
    {
        return false;
    }

    traj_id_out = c.traj_id;
    at_end = false;

    const auto &times = c.times_from_start;
    const auto &P = c.positions;
    const auto &V = c.velocities;
    const auto &A = c.accelerations;
    const auto &Y = c.yaws;
    const double t_end = times.back();

    if (t_eval <= times.front())
    {
        pos = P.front();
        yaw = Y.front();
        vel = V.front();
        acc = A.front();
        return true;
    }
    if (t_eval >= t_end)
    {
        pos = P.back();
        yaw = Y.back();
        vel = V.back();
        acc = A.back();
        at_end = true;
        return true;
    }

    // Segment [i, i+1] with times[i] <= t_eval < times[i+1].
    auto it = std::upper_bound(times.begin(), times.end(), t_eval);
    const size_t i1 = static_cast<size_t>(it - times.begin());
    const size_t i0 = i1 - 1;
    const double t0 = times[i0];
    const double t1 = times[i1];
    const double dt = std::max(t1 - t0, 1e-9);
    const double frac = (t_eval - t0) / dt;

    pos = P[i0] + frac * (P[i1] - P[i0]);
    // Yaws stored as the pre-unwrapped monotonic sweep, so plain lerp is fine.
    yaw = Y[i0] + frac * (Y[i1] - Y[i0]);
    if (c.cruise_speed <= 0.0)
    {
        // Yaw-in-place cache: stationary, zero velocity.
        vel = V[i0] + frac * (V[i1] - V[i0]);
        acc = A[i0] + frac * (A[i1] - A[i0]);
    }
    else
    {
        vel = V[i0] + frac * (V[i1] - V[i0]);
        acc = A[i0] + frac * (A[i1] - A[i0]);
    }
    return true;
}

bool FFAPlannerNode::projectPointOntoLastPublishedTrajectory(const Eigen::Vector3d &query_pos,
                                                             double &time_from_start,
                                                             double &arclen,
                                                             uint64_t &traj_id_out,
                                                             double *distance_to_traj_out) const
{
    std::shared_lock<std::shared_mutex> lk(last_traj_mtx_);
    const PublishedTrajectory &c = last_published_traj_;
    if (!c.valid || c.positions.size() < 2 ||
        c.positions.size() != c.times_from_start.size() ||
        c.positions.size() != c.cum_arclen.size())
    {
        return false;
    }

    const auto &P = c.positions;
    const auto &times = c.times_from_start;
    const auto &S = c.cum_arclen;

    double best_dist_sq = std::numeric_limits<double>::infinity();
    double best_time = 0.0;
    double best_s = 0.0;
    bool found = false;

    for (size_t i = 0; i + 1 < P.size(); ++i)
    {
        const Eigen::Vector3d seg = P[i + 1] - P[i];
        const double seg_len_sq = seg.squaredNorm();
        if (seg_len_sq < 1.0e-12)
        {
            continue;
        }

        const double frac = std::clamp((query_pos - P[i]).dot(seg) / seg_len_sq, 0.0, 1.0);
        const Eigen::Vector3d proj = P[i] + frac * seg;
        const double dist_sq = (query_pos - proj).squaredNorm();
        if (dist_sq < best_dist_sq)
        {
            best_dist_sq = dist_sq;
            best_time = times[i] + frac * (times[i + 1] - times[i]);
            best_s = S[i] + frac * (S[i + 1] - S[i]);
            found = true;
        }
    }

    if (!found)
    {
        return false;
    }

    time_from_start = best_time;
    arclen = best_s;
    traj_id_out = c.traj_id;
    if (distance_to_traj_out)
    {
        *distance_to_traj_out = std::sqrt(best_dist_sq);
    }
    return true;
}

void FFAPlannerNode::refreshLookaheadFromTracking(const rclcpp::Time &now,
                                                  const Eigen::Vector3d &tp_pos,
                                                  double tp_time,
                                                  const builtin_interfaces::msg::Time &trajectory_stamp)
{
    // Snapshot cache metadata we need outside the shared lock scope.
    rclcpp::Time t_published;
    bool cache_valid = false;
    uint64_t cache_id = 0;
    {
        std::shared_lock<std::shared_mutex> lk(last_traj_mtx_);
        cache_valid = last_published_traj_.valid;
        cache_id = last_published_traj_.traj_id;
        if (cache_valid)
        {
            t_published = last_published_traj_.t_published;
        }
    }

    if (!cache_valid)
    {
        {
            std::unique_lock<std::shared_mutex> lk(lookahead_mtx_);
            cached_lookahead_ = LookaheadState{};
        }
        tp_divergent_.store(false, std::memory_order_relaxed);
        clearLookaheadVis();
        return;
    }

    const double t_elapsed = std::max(0.0, (now - t_published).seconds());
    double t_eval = t_elapsed + lookahead_buffer_time_s_;
    if (lookahead_progress_driven_)
    {
        // Progress-driven lookahead (real-robot semantics): anchor t_eval to
        // the tracker-reported time_from_start so the reference never runs
        // open-loop ahead of a lagging controller. Only trust tp_time when
        // it refers to the trajectory we cached. A brief mismatch right
        // after each publish is expected (the tracker echoes the old stamp
        // for a tick or two, and the previous lookahead stays valid); a
        // persistent mismatch means the tracker never received the new
        // trajectory.
        if (!stampsEqual(trajectory_stamp, t_published))
        {
            if ((now - t_published).seconds() > 0.5)
            {
                RCLCPP_WARN_THROTTLE(node_handle_->get_logger(), *node_handle_->get_clock(), 2000,
                                     "[Lookahead] tracker still executing traj stamp %d.%09u but cache "
                                     "was published at %.3f; skipping lookahead refresh",
                                     trajectory_stamp.sec, trajectory_stamp.nanosec,
                                     t_published.seconds());
            }
            return;
        }
        t_eval = std::max(0.0, tp_time) + lookahead_buffer_time_s_;
    }
    // else: wall-clock schedule (benchmark-era semantics) — the reference
    // advances with published-trajectory time regardless of tracker progress.

    // Sample once at t_elapsed (where the wall-clock schedule says the
    // controller should be, used only as a lag indicator) and once at t_eval
    // (tracker progress + buffer) for the lookahead output.
    Eigen::Vector3d now_pos, now_vel, now_acc, la_pos, la_vel, la_acc;
    double now_yaw = 0.0, la_yaw = 0.0;
    bool now_at_end = false, la_at_end = false;
    uint64_t id_check = 0, id_check2 = 0;
    const bool ok_now = sampleLastPublishedTrajectory(t_elapsed, now_pos, now_vel, now_acc,
                                                      now_yaw, now_at_end, id_check);
    bool ok_la = sampleLastPublishedTrajectory(t_eval, la_pos, la_vel, la_acc,
                                               la_yaw, la_at_end, id_check2);
    if (ok_la && !la_at_end)
    {
        // Less than one published sample before the end, the lookahead is the
        // end: the trajectory is handed over at that resolution, and what is
        // left of it is too short to plan with.
        Eigen::Vector3d end_pos, end_vel, end_acc;
        double end_yaw = 0.0;
        bool next_at_end = false;
        uint64_t id_check3 = 0;
        const double t_next = t_eval + publishSampleDt();
        ok_la = sampleLastPublishedTrajectory(t_next, end_pos, end_vel, end_acc, end_yaw, next_at_end,
                                              id_check3) &&
                id_check3 == id_check2;
        if (ok_la && next_at_end)
        {
            la_pos = end_pos;
            la_vel = end_vel;
            la_acc = end_acc;
            la_yaw = end_yaw;
            la_at_end = true;
            t_eval = t_next;
        }
    }

    if (!ok_now || !ok_la || id_check != cache_id || id_check2 != cache_id)
    {
        // Cache got invalidated between snapshots; skip this update.
        return;
    }

    const double div = (tp_pos - now_pos).norm();
    const bool divergent = div > tp_divergence_threshold_m_;
    const bool prev_divergent = tp_divergent_.exchange(divergent, std::memory_order_relaxed);
    if (divergent && !prev_divergent)
    {
        RCLCPP_WARN(node_handle_->get_logger(),
                    "[Lookahead] tp lags wall-clock schedule: |tp - scheduled|=%.3fm, "
                    "time lag %.2fs (threshold %.2fm, id=%lu)",
                    div, t_elapsed - tp_time, tp_divergence_threshold_m_,
                    static_cast<unsigned long>(cache_id));
    }

    LookaheadState st;
    st.pos = la_pos;
    st.vel = la_vel;
    st.acc = la_acc;
    st.yaw = la_yaw;
    st.t_eval = t_eval;
    st.traj_id = cache_id;
    st.valid = true;
    st.at_end = la_at_end;
    st.stamp_s = now.seconds();

    {
        std::unique_lock<std::shared_mutex> lk(lookahead_mtx_);
        cached_lookahead_ = st;
    }

    publishLookaheadVis(st, tp_pos);
}

FFAPlannerNode::LookaheadState FFAPlannerNode::getLookaheadState() const
{
    std::shared_lock<std::shared_mutex> lk(lookahead_mtx_);
    return cached_lookahead_;
}

void FFAPlannerNode::publishLookaheadVis(const LookaheadState &state,
                                         const Eigen::Vector3d &tp_pos)
{
    if (!pub_lookahead_vis_)
    {
        return;
    }
    visualization_msgs::msg::MarkerArray arr;
    const auto stamp = node_handle_->now();
    const bool divergent = tp_divergent_.load(std::memory_order_relaxed);

    // Colors: yellow = healthy lookahead, red = divergent, magenta = at_end.
    std_msgs::msg::ColorRGBA col;
    col.a = 1.0;
    if (divergent)
    {
        col.r = 1.0; col.g = 0.2; col.b = 0.2;
    }
    else if (state.at_end)
    {
        col.r = 1.0; col.g = 0.0; col.b = 1.0;
    }
    else
    {
        col.r = 1.0; col.g = 0.9; col.b = 0.1;
    }

    // 1) sphere at lookahead position
    visualization_msgs::msg::Marker sphere;
    sphere.header.stamp = stamp;
    sphere.header.frame_id = world_frame_id_;
    sphere.ns = "lookahead";
    sphere.id = 0;
    sphere.type = visualization_msgs::msg::Marker::SPHERE;
    sphere.action = visualization_msgs::msg::Marker::ADD;
    sphere.pose.position.x = state.pos.x();
    sphere.pose.position.y = state.pos.y();
    sphere.pose.position.z = state.pos.z();
    sphere.pose.orientation.w = 1.0;
    sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.25;
    sphere.color = col;
    arr.markers.push_back(sphere);

    // 2) arrow showing lookahead yaw
    visualization_msgs::msg::Marker yaw_arrow;
    yaw_arrow.header.stamp = stamp;
    yaw_arrow.header.frame_id = world_frame_id_;
    yaw_arrow.ns = "lookahead";
    yaw_arrow.id = 1;
    yaw_arrow.type = visualization_msgs::msg::Marker::ARROW;
    yaw_arrow.action = visualization_msgs::msg::Marker::ADD;
    yaw_arrow.pose.position.x = state.pos.x();
    yaw_arrow.pose.position.y = state.pos.y();
    yaw_arrow.pose.position.z = state.pos.z();
    tf2::Quaternion q;
    q.setRPY(0.0, 0.0, state.yaw);
    yaw_arrow.pose.orientation = tf2::toMsg(q);
    yaw_arrow.scale.x = 0.6;   // length
    yaw_arrow.scale.y = 0.06;  // shaft diameter
    yaw_arrow.scale.z = 0.06;  // head diameter
    yaw_arrow.color = col;
    arr.markers.push_back(yaw_arrow);

    // 3) thin line from tracking_point to lookahead (shows buffer length)
    visualization_msgs::msg::Marker line;
    line.header.stamp = stamp;
    line.header.frame_id = world_frame_id_;
    line.ns = "lookahead";
    line.id = 2;
    line.type = visualization_msgs::msg::Marker::LINE_STRIP;
    line.action = visualization_msgs::msg::Marker::ADD;
    line.pose.orientation.w = 1.0;
    line.scale.x = 0.04;
    line.color = col;
    geometry_msgs::msg::Point p0;
    p0.x = tp_pos.x(); p0.y = tp_pos.y(); p0.z = tp_pos.z();
    geometry_msgs::msg::Point p1;
    p1.x = state.pos.x(); p1.y = state.pos.y(); p1.z = state.pos.z();
    line.points.push_back(p0);
    line.points.push_back(p1);
    arr.markers.push_back(line);

    pub_lookahead_vis_->publish(arr);
}

void FFAPlannerNode::clearLookaheadVis()
{
    if (!pub_lookahead_vis_)
    {
        return;
    }
    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker del;
    del.header.stamp = node_handle_->now();
    del.header.frame_id = world_frame_id_;
    del.ns = "lookahead";
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(del);
    pub_lookahead_vis_->publish(arr);
}

// Frontier Intersection Detection
// Walk the guidance path from its front and return the first inflated cube
// it meets (frontier inflation: the hit; occupancy inflation: the path is
// blocked), plus the last voxel on the path before it. The path up to that
// voxel passes the line of sight of the strict shortener.

FFAPlannerNode::SafeEdgeHitResult
FFAPlannerNode::findFirstSafeEdgeHit(const std::vector<openvdb::Vec3d> &path_copy) const
{
    SafeEdgeHitResult result;
    if (path_copy.empty())
    {
        return result;
    }

    openvdb::math::Transform::ConstPtr grid_tf = map_manager_->get_grid_transform();

    std::shared_lock<std::shared_mutex> map_lk(map_manager_->get_map_mutex());
    openvdb::Int32Grid::ConstAccessor inf_acc = map_manager_->get_inflated_accessor();

    // The path as voxels; consecutive duplicates stay, so a segment index
    // here is a segment index of path_copy.
    std::vector<openvdb::Coord> polyline;
    polyline.reserve(path_copy.size());
    for (const openvdb::Vec3d &p : path_copy)
    {
        polyline.push_back(openvdb::Coord::round(grid_tf->worldToIndex(p)));
    }

    const double growth =
        (connect_astar_.corridorCubeGrowth() + path_shorten::kTouchPad) / grid_tf->voxelSize()[0];
    const auto inflation_of = [&](const openvdb::Coord &c)
    {
        int inflate_val = 0;
        const bool active = map_manager_->query_is_inflated_at_index(c, inflate_val, inf_acc);
        return active ? inflate_val : 0;
    };
    const auto inflated = [&](const openvdb::Coord &c)
    {
        return inflation_of(c) > 0;
    };
    const auto occ_inflated = [&](const openvdb::Coord &c)
    {
        return (inflation_of(c) % VDBMap::FRONTIER_INFLATION_DELTA) > 0;
    };

    // The first inflated cube the polyline meets, with the line of sight of
    // the strict shortener (guidance_hit.hpp): a segment through an edge or
    // a vertex of an inflated cube meets it.
    const guidance_hit::Result first = guidance_hit::firstHit(polyline, growth, inflated);
    if (!first.hit)
    {
        return result;
    }

    openvdb::Coord cube = first.cube;
    if (!occ_inflated(cube))
    {
        // An occupancy-inflated cube met at the same point as this
        // frontier-inflated one decides: the path is blocked there.
        openvdb::Coord frontier_cube, occ_cube;
        double t_any = 0.0, t_occ = 0.0;
        const openvdb::Coord &c0 = polyline[first.seg];
        const openvdb::Coord &c1 = polyline[first.seg + 1];
        if (ffa::firstGrownCubeOnSegment(c0, c1, growth, inflated, frontier_cube, t_any) &&
            ffa::firstGrownCubeOnSegment(c0, c1, growth, occ_inflated, occ_cube, t_occ) &&
            t_occ <= t_any)
        {
            cube = occ_cube;
        }
    }

    const int cube_val = inflation_of(cube);
    result.hit_idx = first.seg;
    result.hit_pt = grid_tf->indexToWorld(cube);
    result.hit_ijk = cube;
    result.hit_inflate_val = cube_val;
    result.below_inflate_val = inflation_of(cube.offsetBy(0, 0, -1));
    if (first.has_last_clear)
    {
        result.has_search_start = true;
        result.search_start_ijk = first.last_clear;
        result.search_start_world = grid_tf->indexToWorld(first.last_clear);
    }
    if ((cube_val % VDBMap::FRONTIER_INFLATION_DELTA) > 0)
    {
        result.path_blocked = true;
    }
    else
    {
        result.safe_edge_reached = true;
    }
    return result;
}


// main

#include <rclcpp/executors/multi_threaded_executor.hpp>

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    auto planner = std::make_shared<FFAPlannerNode>();
    auto node = planner->get_node_handle();
    rclcpp::executors::MultiThreadedExecutor exec;
    exec.add_node(node);
    exec.spin();
    rclcpp::shutdown();
    return 0;
}

"""
Direct RL Environment for Object Camera Pose Tracking with UR5 Robot

This implements a multi-observation space environment compatible with skrl.
"""

from __future__ import annotations

import torch
import numpy as np
import math
import csv
import os
from datetime import datetime
import random
from typing import Dict, Any, Tuple, Optional, Sequence
import gymnasium as gym

# IsaacLab imports
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg, FrameTransformer, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
import isaaclab.utils.math as math_utils
from isaaclab.utils.math import sample_uniform

# Visualization imports
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backendself._collect_predictor_dataset_step()
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
import glob
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
matplotlib.use('Agg')
# Robot configuration
from .assets.ur5 import UR5_GRIPPER_CFG
# Custom utilities - with fallback
try:
    from .thresholds import *
except ImportError:
    # Define minimal thresholds if file not found
    TABLE_HEIGHT = 0.72
    CUBE_HEIGHT = 0.0382
    CUBE_WIDTH = 0.0286
    CUBE_LENGTH = 0.0635
    CUBE_START_HEIGHT = TABLE_HEIGHT + (CUBE_HEIGHT / 2)
    PLACEMENT_POS_THRESHOLD = 0.05
    GRIPPER_OPEN_THRESHOLD = 5.0
    GRIPPER_CLOSED_THRESHOLD = 25.0
    GRIPPER_CLOSING_THRESHOLD = 15.0
    POSITION_THRESHOLD = 0.05
    ORIENTATION_THRESHOLD = 0.9
    CUBE_HOVER_HEIGHT = 0.3
    PRE_GRASP_HEIGHT = 0.1
    VELOCITY_THRESHOLD = 0.05
    TORQUE_THRESHOLD = 1.0
    CUBE_MAX_HEIGHT = 1.0
    DISTANCE_SCALE = 0.1


##
# Environment Configuration
##
class ObstaclePredictorLSTM(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, num_layers=1, pred_len=3):
        super().__init__()
        self.pred_len = pred_len
        self.input_dim = input_dim

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, pred_len * input_dim),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last_h = out[:, -1, :]
        pred = self.head(last_h)
        pred = pred.view(-1, self.pred_len, self.input_dim)
        return pred
@configclass
class ObjCameraPoseTrackingDirectEnvCfg(DirectRLEnvCfg):
    """Configuration for the direct RL environment."""
    
    # Visualization settings - MOVED TO TOP to fix reference issue
    debug_vis = False # Enable/disable debug visualization
    
    marker_cfg = FRAME_MARKER_CFG.copy()
    marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    marker_cfg.prim_path = "/Visuals/FrameTransformer"
    
    # UR5 Robot
    robot_cfg: ArticulationCfg = UR5_GRIPPER_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # Table configuration
    table_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/table",
        spawn=sim_utils.UsdFileCfg(
            usd_path="source/RL_UR5/RL_UR5/tasks/direct/rl_ur5/assets/table.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.6, 0.0, -0.0234), 
            rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )

    # Arm configuration - dynamic object for collision avoidance
    arm_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/arm",
        spawn=sim_utils.UsdFileCfg(
            usd_path="source/RL_UR5/RL_UR5/tasks/direct/rl_ur5/assets/arm.usd",
            scale=(0.01, 0.01, 0.01),  # Ensure no scaling
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=5.0),  # Give it some mass
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True  # Enable collision
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(1.0, 0.0, 0.9), 
            rot=(0.70711, 0.0,0.70711, 0.0)
        ),
    )
    white_plane_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/white_plane",
        spawn=sim_utils.CuboidCfg(
            size=(0.762, 2.5, 0.01),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 1.0, 1.0),
                metallic=0.0,
                roughness=0.1,
                opacity=1.0
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.2, 0.0, 0.74),
            rot=(0.70711, 0.0, 0.70711, 0.0)
        ),
    )
    # Frame transformer for end-effector
    ee_frame_cfg: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        debug_vis=True,  # Now this works since enable_debug_vis is defined above
        visualizer_cfg=marker_cfg,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="/World/envs/env_.*/Robot/ee_link",
                name="end_effector",
                offset=OffsetCfg(
                    pos=[0.1226, 0.0, 0.0],
                ),
            ),
        ],
    )
    use_obstacle_predictor = True
    predictor_model_path = "/home/xwen/RL_UR5_IsaacLab/predictor_train_outputs_8_10/best_predictor.pt"

    predictor_input_dim = 3
    predictor_hidden_dim = 64
    predictor_num_layers = 1

    predictor_use_relative_future = True
    
    # Basic environment settings
    episode_length_s = 6.0
    decimation = 4
    action_scale = 0.02  # Reduced for smoother movements
    state_dim = 49  # 25+24(3*8)

    # Observation and action spaces
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(6,))
    state_space = 0
    ## For PPO
    observation_space = gym.spaces.Box(
    low=-float("inf"),
    high=float("inf"),
    shape=(state_dim,),
    dtype=np.float32,
    )
    
    # Simulation settings
    sim: SimulationCfg = SimulationCfg(
        dt=1.0/120.0,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    
    # Scene settings
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8, 
        env_spacing=4.0,
        replicate_physics=True,
    )
    
    # Viewer settings
    viewer = ViewerCfg(eye=(7.5, 7.5, 7.5), origin_type="world", env_index=0)
    
    # Curriculum learning settings
    curriculum_enabled = True
    curriculum_level_start_steps = [0, 50000, 150000, 250000] # Steps at which to increase difficulty
    curriculum_arm_speeds = [0.0, 0.1, 0.2, 1.5]  # Progressive arm movement speeds
    curriculum_target_ranges = [
        {"x": (0.55, 0.65), "y": (0.45, 0.5), "z": (-0.1, 0.1)},   # Easy
        {"x": (0.5, 0.7), "y": (0.4, 0.5), "z": (-0.15, 0.15)},    # Medium
        {"x": (0.5, 0.7), "y": (0.35, 0.55), "z": (-0.2, 0.2)},    # Hard
        {"x": (0.45, 0.75), "y": (0.3, 0.6), "z": (-0.2, 0.2)},    # Expert
    ]
    
    # Success tracking for adaptive curriculum
    success_window_size = 100  # Number of recent episodes to track for success rate
    curriculum_advance_threshold = 0.2  # Advance when success rate > 70%

    # Command/target pose settings
    target_pose_range = {
        "x": (0.5, 0.7),
        "y": (0.45, 0.55),
        "z": (-0.2, 0.2),  # wrt base link of robot [-80mm to +320mm] irl
        "roll": (0.0, 0.0),
        "pitch": (1.57, 1.57),
        "yaw": (0.0, 0.0),
    }

    target_ee_bounds = {
        "x": (0.35, 0.85),
        "y": (-0.6, 0.6),
        "z": (-0.4, 0.4),  # wrt base link of robot [-80mm to +320mm] irl
    }

    command_resampling_time = 6.0
    
    # Human arm movement settings
    arm_position_bounds = {
        "x": (1.0, 1.2),
        "y": (-0.5, 0.5),
        "z": (0.80, 1.2),
    }
    # -------- Obstacle motion mode --------
    obstacle_mode = "rl"          # "rl" or "data_gen"
    collect_predictor_data = False
    predictor_hist_len = 10
    predictor_pred_len = 8
    predictor_sample_stride = 2          # 每隔多少个控制步采一个样本，建议先 1，后面可改 2
    predictor_save_dir = "./predictor_dataset_8_10"
    predictor_save_format = "pt"         # "pt" 或 "csv"
    predictor_chunk_size = 5000     
    # richer motion families for data generation
    motion_family_count = 5       # 0:x-sin 1:y-sin 2:ellipse 3:lissajous 4:xyz-mixed

    # per-episode randomized parameter ranges
    arm_center_x_range = (1.02, 1.18)
    arm_center_y_range = (-0.35, 0.35)
    arm_center_z_range = (0.88, 1.12)

    arm_freq_range = (0.15, 0.80)
    arm_amp_x_range = (0.03, 0.08)
    arm_amp_y_range = (0.03, 0.15)
    arm_amp_z_range = (0.00, 0.04)
    arm_phase_range = (0.0, 2.0 * math.pi)

    # optional pause
    arm_pause_enable = True
    arm_pause_prob_per_sec = 0.12
    arm_pause_duration_range = (0.10, 0.45)   # second
    # Reward settings
    reward_distance_tanh_std = 1.0
    reward_torque_weight = -0.003  # Replaced torque with action penalty
    reward_table_collision_weight = -3.0
    reward_arm_avoidance_weight = 1.2 # Changed from obstacle
    # Artificial Potential Field parameters
    apf_critical_distance = 0.15  # db - critical distance for obstacle avoidance
    apf_smoothness = 0.1  # ko - smoothness parameter for beta transition
    energy_reward_weight = 1.0  # Weight for energy component

    # ---------------- Three-layer reward design ----------------
    # Layer 1: process reward
    process_pos_progress_weight = 1.5
    process_ori_progress_weight = 2.0
    process_pos_dense_weight = 2.0
    process_ori_dense_weight = 3.0
    process_safe_progress_weight = 0.5

    # Layer 2: constraint reward
    arm_soft_margin = 0.15
    arm_hard_margin = 0.08
    arm_success_margin = 0.10
    arm_collision_threshold = 0.02
    # hard penalty
    constraint_arm_hard_penalty = 5.5
    constraint_table_penalty = 3.0
    constraint_out_of_bounds_penalty = 3.0
    constraint_too_high_penalty = 1.5
    # soft penalty
    constraint_arm_soft_penalty_weight = 0.5
    constraint_action_l2_weight = 0.1
    constraint_action_smooth_weight = 0.02
    constraint_joint_vel_weight = 0.002

    # Layer 3: target guidance
    goal_pos_bonus_threshold = 0.08
    goal_pose_bonus_position_threshold = 0.1
    goal_pose_bonus_orientation_threshold = 0.25
    success_position_threshold = 0.035
    success_orientation_threshold = 0.12
    goal_position_bonus = 2.0
    goal_pose_bonus = 4.0
    goal_success_bonus = 12.0
    goal_stable_bonus = 3.0
    orientation_reward_gate_sharpness = 2.0
    goal_fine_pose_bonus_position_threshold = 0.06
    goal_fine_pose_bonus_orientation_threshold = 0.18
    goal_fine_pose_bonus = 3.0

    # Huber loss parameters
    huber_delta = 0.08  # Delta parameter for Huber loss
    
    # Action filter settings
    action_filter_order = 2
    action_filter_cutoff_freq = 8.0
    action_filter_damping_ratio = 0.707
    
    # Termination settings
    position_threshold = 0.035
    orientation_threshold = 0.12
    velocity_threshold = 0.08
    torque_threshold = 1.0
    bounds_safety_margin = 0.1  # 0.1m margin for bounds checking
    # -------- success curve plotting --------
    plot_compare_curve = False
    baseline_episode_metrics_csv = ""   # 如果要画红线，把 SAC 基线的 episode_metrics.csv 路径填这里
    current_curve_label = "SAC+LSTM"
    baseline_curve_label = "SAC "
    success_curve_ema_alpha = 0.03
 
    # visualization_save_path = "./visualize_camera_images"  # Path to save visualizations
    # Debug print settings
    debug_print = True
    debug_print_interval = 1000    # 每 1000 个 step 打印一次
    debug_print_env_id = 0          # 默认打印第 0 个环境
    debug_print_actions = True
    debug_print_rewards = True
    debug_print_arm = True
    debug_print_target = True
    debug_print_obs = False         # 观测维度多，默认关掉
    debug_print_reset = True
    # Noise settings
    joint_pos_noise_min = -0.01
    joint_pos_noise_max = 0.01
    joint_vel_noise_min = -0.001
    joint_vel_noise_max = 0.001
    
    # Reset settings
    robot_base_pose = [-0.568, -0.858,  1.402, -2.185, -1.6060665,  1.64142667]
    robot_reset_noise_range = 0.05


class ObjCameraPoseTrackingDirectEnv(DirectRLEnv):
    """Direct RL environment for object camera pose tracking with multi-observation space."""
    
    cfg: ObjCameraPoseTrackingDirectEnvCfg
    
    def __init__(self, cfg: ObjCameraPoseTrackingDirectEnvCfg, render_mode: str | None = None, **kwargs):
        # Store config
        self.cfg = cfg
        # === episode / logging bookkeeping ===
        self._episode_counter = 0

        # file handles, writers, directories (initialized on first save)
        self._state_obs_file    = None
        self._state_csv_writer  = None
        self._image_obs_dir     = None
        # Initialize parent
        super().__init__(cfg, render_mode, **kwargs)
        
        # Initialize extras dictionary for logging
        self.extras = {"log": {}}
        
        # Joint names and indices
        self._joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]
        self._joint_indices, _ = self._robot.find_joints(self._joint_names)
        # Get DOF limits
        self._robot_dof_lower_limits = self._robot.data.soft_joint_pos_limits[0, self._joint_indices, 0].to(self.device)
        self._robot_dof_upper_limits = self._robot.data.soft_joint_pos_limits[0, self._joint_indices, 1].to(self.device)
        self._prev_position_error = torch.zeros(self.num_envs, device=self.device)
        self._prev_position_error_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_orientation_error = torch.zeros(self.num_envs, device=self.device)
        self._prev_orientation_error_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_actions = torch.zeros((self.num_envs, self.cfg.action_space.shape[0]), device=self.device)
        # Initialize buffers
        self._robot_dof_targets = torch.zeros(
            (self.num_envs, len(self._joint_indices)), device=self.device
        )
        self._target_poses = torch.zeros((self.num_envs, 7), device=self.device)
        self._command_time_left = torch.zeros(self.num_envs, device=self.device)
        self._arm_motion_time = torch.zeros(self.num_envs, device=self.device)
        self._arm_motion_pattern = torch.randint(0, 3, (self.num_envs,), device=self.device)
        # Arm movement state
        # richer obstacle motion params for data generation
        self._arm_motion_type = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self._arm_center = torch.zeros((self.num_envs, 3), device=self.device)
        self._arm_amp = torch.zeros((self.num_envs, 3), device=self.device)

        self._arm_freq = torch.zeros(self.num_envs, device=self.device)
        self._arm_phase0 = torch.zeros(self.num_envs, device=self.device)

        # for lissajous / mixed motion
        self._arm_ratio_xy = torch.ones((self.num_envs, 2), device=self.device)

        # pause state
        self._arm_pause_time_left = torch.zeros(self.num_envs, device=self.device)
        self._arm_target_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._prev_min_dist_to_arm = torch.zeros(self.num_envs, device=self.device)
        self._prev_min_dist_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
       # 在 __init__ 里
        self._normalized_actions = torch.zeros(
            (self.num_envs, len(self._joint_indices)), device=self.device
        )
        # -------- predictor dataset buffers --------
        self._predict_total_len = self.cfg.predictor_hist_len + self.cfg.predictor_pred_len

        # 每个 env 保存最近 8 帧 arm_pos_b（如果 hist=5, pred=3）
        self._predict_seq_buf = torch.zeros(
            (self.num_envs, self._predict_total_len, 3), device=self.device
        )
        self._predict_valid_len = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        # dataset IO
        self._predictor_csv_file = None
        self._predictor_csv_writer = None

        self._predictor_pt_X = []
        self._predictor_pt_Y = []
        self._predictor_pt_env_ids = []
        self._predictor_pt_steps = []
        self._predictor_chunk_id = 0
        # Initialize action filter
        self._setup_action_filter()
        #LSTM predictor states
        self._pred_future_b = torch.zeros(
            (self.num_envs, self.cfg.predictor_pred_len, 3), device=self.device
        )
        self._predict_obs_step = -1

        self._predictor = None
        self._predictor_mean = None
        self._predictor_std = None

        if self.cfg.use_obstacle_predictor:
            self._load_obstacle_predictor()
        # Curriculum learning state
        self._curriculum_level = 3  # Start at highest level for testing; change to 0 for actual curriculum
        self._success_buffer = torch.zeros(self.cfg.success_window_size, device=self.device)
        self._success_buffer_idx = 0
        self._episode_metrics_file = None
        self._episode_metrics_writer = None
        self._episode_log_counter = 0
        # Apply initial curriculum settings
        self._update_curriculum_settings()
        self._success_history = []
        self._collision_history = []
        self._curriculum_history = []
        self._episode_index_history = []
        # Performance tracking
        self._episode_sums = {
        "position_error": torch.zeros(self.num_envs, device=self.device),
        "total_reward": torch.zeros(self.num_envs, device=self.device),
        "success_count": torch.zeros(self.num_envs, device=self.device),
        "collision_count": torch.zeros(self.num_envs, device=self.device),
        "table_collision_count": torch.zeros(self.num_envs, device=self.device),
        "min_arm_distance": torch.ones(self.num_envs, device=self.device) * float('inf'),
        }
        
        # Log initial information
        print(f"[INFO] Environment initialized with {self.num_envs} environments")
        # print(f"[INFO] Action scale: {self.cfg.action_scale}")
        print(f"[INFO] Target pose range X: {self.cfg.target_pose_range['x']}")
        print(f"[INFO] Target pose range Y: {self.cfg.target_pose_range['y']}")
        print(f"[INFO] Target pose range Z: {self.cfg.target_pose_range['z']}")
        print(f"[INFO] Arm bounds X: {self.cfg.arm_position_bounds['x']}")
        print(f"[INFO] Arm bounds Y: {self.cfg.arm_position_bounds['y']}")
        print(f"[INFO] Arm bounds Z: {self.cfg.arm_position_bounds['z']}")
        
        # Setup debug visualization if enabled
        self.set_debug_vis(self.cfg.debug_vis)
        
        # Initialize visualization counter
        self._vis_counter = 0


    def close(self):
        """Cleanup for the environment."""
        if getattr(self.cfg, "collect_predictor_data", False):
            if self.cfg.predictor_save_format == "pt":
                self._flush_predictor_pt_chunk()
            elif self._predictor_csv_file is not None:
                self._predictor_csv_file.flush()
                self._predictor_csv_file.close()
                self._predictor_csv_file = None

        super().close()
        
    def _setup_scene(self):
        """Set up the scene with robots, table, obstacles, cameras, etc."""
        # --- spawn all prims in the source environment only ---
        self._robot = Articulation(self.cfg.robot_cfg)
        # self._tiled_camera = TiledCamera(self.cfg.tiled_camera)
        self._ee_frame = FrameTransformer(self.cfg.ee_frame_cfg)
        self._arm = RigidObject(self.cfg.arm_cfg)
        
        # Create static assets
        self._table = RigidObject(self.cfg.table_cfg)
        self._white_plane = RigidObject(self.cfg.white_plane_cfg)

        # --- clone source  env_1&env_N (env_0 keeps its prims) ---
        self.scene.clone_environments(copy_from_source=False)

        # --- register handles in IsaacLab's scene registry ---
        self.scene.articulations["robot"] = self._robot
        # self.scene.sensors["tiled_camera"] = self._tiled_camera
        self.scene.sensors["ee_frame"] = self._ee_frame
        self.scene.rigid_objects["arm"] = self._arm
        
        # Add static assets to scene registry
        self.scene.rigid_objects["table"] = self._table
        self.scene.rigid_objects["white_plane"] = self._white_plane

        # --- add static geometry and lighting ---
        # Ground plane
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/ground", ground_cfg)

        # Multiple lights for better scene illumination
        # Main dome light
        light_cfg = sim_utils.DomeLightCfg(intensity=1600.0, color=(0.9, 0.9, 0.9))
        light_cfg.func("/World/DomeLight", light_cfg)
        
        # Additional directional light for shadows
        dir_light_cfg = sim_utils.DistantLightCfg(intensity=1000.0, color=(1.0, 1.0, 0.9), angle=0.53)
        dir_light_cfg.func("/World/DirectionalLight", dir_light_cfg)

        
    def _setup_action_filter(self):
        """Initialize action filter states and coefficients."""
        num_joints = len(self._joint_indices)
        self._action_filter_x1 = torch.zeros((self.num_envs, num_joints), device=self.device)
        self._action_filter_x2 = torch.zeros((self.num_envs, num_joints), device=self.device)
        self._action_filter_y1 = torch.zeros((self.num_envs, num_joints), device=self.device)
        self._action_filter_y2 = torch.zeros((self.num_envs, num_joints), device=self.device)
        
        # Calculate filter coefficients
        if self.cfg.action_filter_order == 2:
            omega = 2.0 * math.pi * self.cfg.action_filter_cutoff_freq
            dt = self.cfg.sim.dt
            k = omega * dt
            a1 = k * k
            a2 = k * 2.0 * self.cfg.action_filter_damping_ratio
            a3 = a1 + a2 + 1.0
            
            self._filter_b0 = a1 / a3
            self._filter_b1 = 2.0 * a1 / a3
            self._filter_b2 = a1 / a3
            self._filter_a1 = (2.0 * a1 - 2.0) / a3
            self._filter_a2 = (a1 - a2 + 1.0) / a3
    #获取 base frame 下的障碍物位置
    def _get_arm_pos_b(self) -> torch.Tensor:
        """Return obstacle position in robot base frame: (num_envs, 3)."""
        robot_pos = self._robot.data.root_state_w[:, :3]
        robot_quat = self._robot.data.root_state_w[:, 3:7]
        inv_robot_quat = math_utils.quat_inv(robot_quat)

        arm_pos_w = self._arm.data.root_pos_w[:, :3]
        arm_pos_b = math_utils.quat_apply(inv_robot_quat, arm_pos_w - robot_pos)
        return arm_pos_b
    def _load_obstacle_predictor(self):
        ckpt = torch.load(self.cfg.predictor_model_path, map_location=self.device)

        self._predictor = ObstaclePredictorLSTM(
            input_dim=self.cfg.predictor_input_dim,
            hidden_dim=self.cfg.predictor_hidden_dim,
            num_layers=self.cfg.predictor_num_layers,
            pred_len=self.cfg.predictor_pred_len,
        ).to(self.device)

        self._predictor.load_state_dict(ckpt["model_state_dict"])
        self._predictor.eval()

        self._predictor_mean = ckpt["mean"].to(self.device).float()   # (3,)
        self._predictor_std = ckpt["std"].to(self.device).float()     # (3,)
    #3.2 初始化数据集输出
    def _init_predictor_dataset_io(self) -> None:
        os.makedirs(self.cfg.predictor_save_dir, exist_ok=True)

        if self.cfg.predictor_save_format == "csv" and self._predictor_csv_file is None:
            fname = datetime.now().strftime("predictor_dataset_%Y%m%d_%H%M%S.csv")
            path = os.path.join(self.cfg.predictor_save_dir, fname)
            self._predictor_csv_file = open(path, "w", newline="")
            self._predictor_csv_writer = csv.writer(self._predictor_csv_file)

            header = ["env_id", "step"]
            for i in range(self.cfg.predictor_hist_len):
                header += [f"past_{i}_x", f"past_{i}_y", f"past_{i}_z"]
            for i in range(self.cfg.predictor_pred_len):
                header += [f"future_{i}_x", f"future_{i}_y", f"future_{i}_z"]

            self._predictor_csv_writer.writerow(header)
    def _flush_predictor_pt_chunk(self) -> None:
        if len(self._predictor_pt_X) == 0:
            return

        os.makedirs(self.cfg.predictor_save_dir, exist_ok=True)

        payload = {
            "X": torch.stack(self._predictor_pt_X, dim=0),           # (N, 5, 3)
            "Y": torch.stack(self._predictor_pt_Y, dim=0),           # (N, 3, 3)
            "env_id": torch.tensor(self._predictor_pt_env_ids, dtype=torch.long),
            "step": torch.tensor(self._predictor_pt_steps, dtype=torch.long),
        }

        path = os.path.join(
            self.cfg.predictor_save_dir,
            f"predictor_chunk_{self._predictor_chunk_id:05d}.pt"
        )
        torch.save(payload, path)

        self._predictor_pt_X.clear()
        self._predictor_pt_Y.clear()
        self._predictor_pt_env_ids.clear()
        self._predictor_pt_steps.clear()
        self._predictor_chunk_id += 1
    def _collect_predictor_dataset_step(self) -> None:
        """Collect one step of predictor data using arm_pos_b sequence windows."""
        if not self.cfg.collect_predictor_data:
            return

        stride = max(int(self.cfg.predictor_sample_stride), 1)
        if int(self.common_step_counter) % stride != 0:
            return

        arm_pos_b = self._get_arm_pos_b().detach()   # (num_envs, 3)

        # 滑动窗口更新: 保留最近 total_len 帧
        self._predict_seq_buf[:, :-1, :] = self._predict_seq_buf[:, 1:, :].clone()
        self._predict_seq_buf[:, -1, :] = arm_pos_b

        self._predict_valid_len = torch.clamp(
            self._predict_valid_len + 1, max=self._predict_total_len
        )

        ready_envs = torch.nonzero(
            self._predict_valid_len >= self._predict_total_len, as_tuple=False
        ).squeeze(-1)

        if ready_envs.numel() == 0:
            return

        X = self._predict_seq_buf[ready_envs, :self.cfg.predictor_hist_len, :].detach().cpu()
        Y = self._predict_seq_buf[ready_envs, self.cfg.predictor_hist_len:, :].detach().cpu()

        if self.cfg.predictor_save_format == "csv":
            self._init_predictor_dataset_io()
            for j, env_id in enumerate(ready_envs.tolist()):
                row = [env_id, int(self.common_step_counter)]
                row += X[j].reshape(-1).tolist()
                row += Y[j].reshape(-1).tolist()
                self._predictor_csv_writer.writerow(row)

            if int(self.common_step_counter) % 200 == 0:
                self._predictor_csv_file.flush()

        else:
            for j, env_id in enumerate(ready_envs.tolist()):
                self._predictor_pt_X.append(X[j].clone())
                self._predictor_pt_Y.append(Y[j].clone())
                self._predictor_pt_env_ids.append(int(env_id))
                self._predictor_pt_steps.append(int(self.common_step_counter))

            if len(self._predictor_pt_X) >= int(self.cfg.predictor_chunk_size):
                self._flush_predictor_pt_chunk()
    #新增一个函数，专门在每个 episode reset 时随机采样运动参数
    def _sample_arm_motion_params(self, env_ids: Sequence[int]) -> None:
        if len(env_ids) == 0:
            return

        n = len(env_ids)

        # 统一使用 richer motion families，不再区分 rl / data_gen
        self._arm_motion_type[env_ids] = torch.randint(
            0, self.cfg.motion_family_count, (n,), device=self.device
        )

        # 中心点
        cx = sample_uniform(*self.cfg.arm_center_x_range, (n,), self.device)
        cy = sample_uniform(*self.cfg.arm_center_y_range, (n,), self.device)
        cz = sample_uniform(*self.cfg.arm_center_z_range, (n,), self.device)
        self._arm_center[env_ids, 0] = cx
        self._arm_center[env_ids, 1] = cy
        self._arm_center[env_ids, 2] = cz

        # 振幅
        ax = sample_uniform(*self.cfg.arm_amp_x_range, (n,), self.device)
        ay = sample_uniform(*self.cfg.arm_amp_y_range, (n,), self.device)
        az = sample_uniform(*self.cfg.arm_amp_z_range, (n,), self.device)
        self._arm_amp[env_ids, 0] = ax
        self._arm_amp[env_ids, 1] = ay
        self._arm_amp[env_ids, 2] = az

        # 频率和初相
        self._arm_freq[env_ids] = sample_uniform(*self.cfg.arm_freq_range, (n,), self.device)
        self._arm_phase0[env_ids] = sample_uniform(*self.cfg.arm_phase_range, (n,), self.device)

        # lissajous 的频率比
        self._arm_ratio_xy[env_ids, 0] = torch.randint(1, 3, (n,), device=self.device).float()
        self._arm_ratio_xy[env_ids, 1] = torch.randint(1, 4, (n,), device=self.device).float()

        # 重置 pause
        self._arm_pause_time_left[env_ids] = 0.0
        self._arm_motion_time[env_ids] = 0.0
    def _save_episode_metrics(self, env_ids: Sequence[int]):
        """Save per-episode metrics for finished environments."""
        if self._episode_metrics_file is None:
            os.makedirs("./episode_metrics", exist_ok=True)
            fname = datetime.now().strftime("episode_metrics_%Y%m%d_%H%M%S.csv")
            path = os.path.join("./episode_metrics", fname)
            self._episode_metrics_file = open(path, "w", newline="")
            self._episode_metrics_writer = csv.writer(self._episode_metrics_file)
            self._episode_metrics_writer.writerow([
                "log_index",
                "step",
                "env_id",
                "curriculum_level",
                "episode_reward",
                "success",
                "arm_collision",
                "table_collision",
                "position_error",
                "min_arm_distance",
            ])

        for env_id in env_ids:
            env_id_int = int(env_id)

            episode_reward = float(self._episode_sums["total_reward"][env_id_int].item())
            position_error = float(self._episode_sums["position_error"][env_id_int].item())
            min_arm_distance = float(self._episode_sums["min_arm_distance"][env_id_int].item())

            arm_collision = 1 if self._episode_sums["collision_count"][env_id_int].item() > 0 else 0
            table_collision = 1 if self._episode_sums["table_collision_count"][env_id_int].item() > 0 else 0
            success = 1 if self._episode_sums["success_count"][env_id_int].item() > 0 else 0

            self._episode_index_history.append(self._episode_log_counter)
            self._success_history.append(success)
            self._collision_history.append(arm_collision)
            self._curriculum_history.append(int(self._curriculum_level))

            self._episode_metrics_writer.writerow([
                self._episode_log_counter,
                int(self.common_step_counter),
                env_id_int,
                int(self._curriculum_level),
                episode_reward,
                success,
                arm_collision,
                table_collision,
                position_error,
                min_arm_distance,
            ])
            self._episode_log_counter += 1

        self._episode_metrics_file.flush()
        if self._episode_log_counter % 50 == 0:
            self._save_training_curves()
    #把成功率曲线改成“浅色 raw + 深色 EMA”，并支持红蓝双曲线
    def _compute_ema(self, values, alpha: float):
        import numpy as np

        values = np.asarray(values, dtype=np.float32)
        if len(values) == 0:
            return values

        ema = np.zeros_like(values, dtype=np.float32)
        ema[0] = values[0]
        for i in range(1, len(values)):
            ema[i] = alpha * values[i] + (1.0 - alpha) * ema[i - 1]
        return ema


    def _load_success_curve_from_episode_csv(self, csv_path: str):
        import csv
        import numpy as np

        if not csv_path or (not os.path.exists(csv_path)):
            return None, None

        x = []
        success = []
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "log_index" not in row or "success" not in row:
                    continue
                x.append(int(row["log_index"]))
                success.append(float(row["success"]))

        if len(x) == 0:
            return None, None

        x = np.asarray(x, dtype=np.int32)
        success = np.asarray(success, dtype=np.float32)
        return x, success
    def _save_training_curves(self):
        if len(self._success_history) < 10:
            return

        os.makedirs("./training_curves", exist_ok=True)

        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter

        # 当前 run
        x_cur = np.array(self._episode_index_history, dtype=np.int32)
        success_cur = np.array(self._success_history, dtype=np.float32)
        curriculum = np.array(self._curriculum_history, dtype=np.int32)

        alpha = float(self.cfg.success_curve_ema_alpha)
        success_cur_ema = self._compute_ema(success_cur, alpha)

        plt.figure(figsize=(10, 6))

        # 当前 run：蓝色
        plt.plot(
            x_cur,
            success_cur * 100.0,
            color="blue",
            alpha=0.12,
            linewidth=2.0
        )
        plt.plot(
            x_cur,
            success_cur_ema * 100.0,
            color="blue",
            linewidth=2.2,
            label=self.cfg.current_curve_label
        )

        # 可选：基线 run，红色
        if getattr(self.cfg, "plot_compare_curve", False):
            x_base, success_base = self._load_success_curve_from_episode_csv(
                self.cfg.baseline_episode_metrics_csv
            )
            if x_base is not None and success_base is not None:
                success_base_ema = self._compute_ema(success_base, alpha)

                plt.plot(
                    x_base,
                    success_base * 100.0,
                    color="red",
                    alpha=0.10,
                    linewidth=2.0
                )
                plt.plot(
                    x_base,
                    success_base_ema * 100.0,
                    color="red",
                    linewidth=2.2,
                    label=self.cfg.baseline_curve_label
                )

        plt.xlabel("Episode")
        plt.ylabel("Success rate")
        plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=100))
        plt.ylim(-5, 105)
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig("./training_curves/success_rate_compare_curve.png", dpi=200)
        plt.close()

        # curriculum 仍然单独保存
        plt.figure(figsize=(10, 4))
        plt.plot(x_cur, curriculum, label="Curriculum level")
        plt.xlabel("Episode")
        plt.ylabel("Level")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("./training_curves/curriculum_level_curve.png", dpi=200)
        plt.close()
    def _push_episode_successes(self, env_ids: Sequence[int]) -> None:
        """Push finished-episode success flags into curriculum success buffer."""
        if len(env_ids) == 0:
            return

        # 当前代码里 success_count 是按步累计的
        # 所以这一回合只要 > 0，就认为这个 episode 成功
        episode_success = (
            self._episode_sums["success_count"][env_ids] > 0
        ).float()

        for i in range(len(env_ids)):
            self._success_buffer[self._success_buffer_idx] = episode_success[i]
            self._success_buffer_idx = (self._success_buffer_idx + 1) % self.cfg.success_window_size
    def _update_curriculum_settings(self):
        """Update environment settings based on curriculum level."""
        if not self.cfg.curriculum_enabled:
            return       
        level = self._curriculum_level       
        # Update arm movement speed
        if level < len(self.cfg.curriculum_arm_speeds):
            self.cfg.arm_movement_speed = self.cfg.curriculum_arm_speeds[level]        
        # Update target pose ranges
        if level < len(self.cfg.curriculum_target_ranges):
            self.cfg.target_pose_range.update(self.cfg.curriculum_target_ranges[level])       
        print(f"[CURRICULUM] Level {level}: arm_speed={self.cfg.arm_movement_speed:.2f}, "
              f"target_x={self.cfg.target_pose_range['x']}, "
              f"target_y={self.cfg.target_pose_range['y']}")   
    def _check_curriculum_advancement(self) -> None:
        """Advance curriculum when both step and recent episode success rate are sufficient."""
        if not self.cfg.curriculum_enabled:
            return

        # 已经到最高 level 就不再升级
        max_level = min(
            len(self.cfg.curriculum_level_start_steps),
            len(self.cfg.curriculum_arm_speeds),
            len(self.cfg.curriculum_target_ranges),
        ) - 1

        if self._curriculum_level >= max_level:
            return

        success_rate = self._success_buffer.mean().item()

        next_level = self._curriculum_level + 1
        next_level_start_step = self.cfg.curriculum_level_start_steps[next_level]

        if (
            self.common_step_counter >= next_level_start_step
            and success_rate >= self.cfg.curriculum_advance_threshold
        ):
            self._curriculum_level = next_level
            self._update_curriculum_settings()
            self._success_buffer.zero_()

            print(
                f"[CURRICULUM] Advanced to level {self._curriculum_level} "
                f"at step {self.common_step_counter}, "
                f"recent_success_rate={success_rate:.3f}"
            )
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        raw_actions = actions.clone()

        bad_action_envs = ~torch.isfinite(raw_actions).all(dim=1)
        if torch.any(bad_action_envs):
            bad_env_ids = torch.nonzero(bad_action_envs, as_tuple=False).squeeze(-1)
            print(f"[WARN] NaN/Inf actions detected. Reset envs: {bad_env_ids.detach().cpu().tolist()}")
            self._reset_idx(bad_env_ids)
            raw_actions[bad_action_envs] = 0.0

        raw_actions = torch.nan_to_num(raw_actions, nan=0.0, posinf=1.0, neginf=-1.0)
        raw_actions = raw_actions.clamp(-1.0, 1.0)

        # 先不要滤波，直接用归一化动作
        filtered_actions = raw_actions

        self.actions = filtered_actions
        self._normalized_actions = filtered_actions.clone()

        self._command_time_left -= self.physics_dt

        expired_mask = self._command_time_left <= 0.0
        if torch.any(expired_mask):
            expired_ids = torch.nonzero(expired_mask, as_tuple=False).squeeze(-1)
            self._sample_commands(expired_ids.cpu().tolist())
            self._command_time_left[expired_mask] = self.cfg.command_resampling_time

        if self.cfg.debug_print and (int(self.common_step_counter) % self.cfg.debug_print_interval == 0):
            env_id = min(int(self.cfg.debug_print_env_id), self.num_envs - 1)
            print(f"  raw_action[{env_id}] = {raw_actions[env_id].detach().cpu().tolist()}")
            print(f"  raw_action_abs_mean = {raw_actions.abs().mean().item():.4f}")

        self._update_arm_position()
        # self._collect_predictor_dataset_step()
    def _apply_action(self) -> None:
        current_joint_pos = self._robot.data.joint_pos[:, self._joint_indices]

        bad_state_envs = ~torch.isfinite(current_joint_pos).all(dim=1)
        bad_action_envs = ~torch.isfinite(self.actions).all(dim=1)
        bad_envs = bad_state_envs | bad_action_envs

        if torch.any(bad_envs):
            bad_env_ids = torch.nonzero(bad_envs, as_tuple=False).squeeze(-1)
            print(f"[WARN] Invalid joint state/action before apply. Reset envs: {bad_env_ids.detach().cpu().tolist()}")
            self._reset_idx(bad_env_ids)

            current_joint_pos = self._robot.data.joint_pos[:, self._joint_indices]
            self.actions = torch.nan_to_num(self.actions, nan=0.0, posinf=0.0, neginf=0.0)

        safety_margin = 0.05

        # 增量控制：policy 输出 [-1, 1]，映射为每步关节增量 delta_q
        delta_q = self.cfg.action_scale * self.actions

        # 目标 = 当前关节角 + 增量
        target_from_policy = current_joint_pos + delta_q

        # joint limit clamp
        self._robot_dof_targets = torch.clamp(
            target_from_policy,
            self._robot_dof_lower_limits + safety_margin,
            self._robot_dof_upper_limits - safety_margin
        )

        self._robot_dof_targets = torch.nan_to_num(
            self._robot_dof_targets, nan=0.0, posinf=0.0, neginf=0.0
        )

        self._robot.set_joint_position_target(
            self._robot_dof_targets, joint_ids=self._joint_indices
        )
    def _apply_action_filter(self, actions: torch.Tensor) -> torch.Tensor:
        """Apply second-order Butterworth filter to actions."""
        if self.cfg.action_filter_order == 2:
            filtered_actions = (
                self._filter_b0 * actions +
                self._filter_b1 * self._action_filter_x1 +
                self._filter_b2 * self._action_filter_x2 -
                self._filter_a1 * self._action_filter_y1 -
                self._filter_a2 * self._action_filter_y2
            )
            
            # Update filter memory
            self._action_filter_x2 = self._action_filter_x1.clone()
            self._action_filter_x1 = actions.clone()
            self._action_filter_y2 = self._action_filter_y1.clone()
            self._action_filter_y1 = filtered_actions.clone()
            
            return filtered_actions
        else:
            return actions

    def _sample_commands(self, env_ids: Sequence[int]) -> None:
        """Randomize the target poses for the given env indices."""
        num = len(env_ids)
        if num == 0:
            return

        # sample positions within configured ranges
        x = sample_uniform(
            self.cfg.target_pose_range["x"][0],
            self.cfg.target_pose_range["x"][1],
            (num,), self.device
        )
        y = sample_uniform(
            self.cfg.target_pose_range["y"][0],
            self.cfg.target_pose_range["y"][1],
            (num,), self.device
        )
        z = sample_uniform(
            self.cfg.target_pose_range["z"][0],
            self.cfg.target_pose_range["z"][1],
            (num,), self.device
        )

        # sample orientations (roll, pitch, yaw)
        roll = sample_uniform(
            self.cfg.target_pose_range["roll"][0],
            self.cfg.target_pose_range["roll"][1],
            (num,), self.device
        )
        pitch = sample_uniform(
            self.cfg.target_pose_range["pitch"][0],
            self.cfg.target_pose_range["pitch"][1],
            (num,), self.device
        )
        yaw = sample_uniform(
            self.cfg.target_pose_range["yaw"][0],
            self.cfg.target_pose_range["yaw"][1],
            (num,), self.device
        )
        quat = math_utils.quat_from_euler_xyz(roll, pitch, yaw)

        # write into the buffer
        self._target_poses[env_ids, :3] = torch.stack([x, y, z], dim=-1)
        self._target_poses[env_ids, 3:7] = quat
        
        # Debug print for first environment
        if 0 in env_ids and len(env_ids) <= 4:  # Only log for small resets
            idx = env_ids.index(0)
            print(f"[DEBUG] New target for env 0: pos=[{x[idx].item():.3f}, {y[idx].item():.3f}, {z[idx].item():.3f}]")

    def _update_arm_position(self):
        """Update obstacle motion using only richer randomized motion families."""
        arm_positions = self._arm.data.root_pos_w.clone()
        arm_quats = self._arm.data.root_quat_w.clone()

        for i in range(self.num_envs):
            # ----- pause logic -----
            if self.cfg.arm_pause_enable:
                if self._arm_pause_time_left[i] > 0.0:
                    self._arm_pause_time_left[i] -= self.physics_dt
                else:
                    p_step = float(self.cfg.arm_pause_prob_per_sec) * float(self.physics_dt)
                    if torch.rand(1, device=self.device).item() < p_step:
                        dur = sample_uniform(
                            self.cfg.arm_pause_duration_range[0],
                            self.cfg.arm_pause_duration_range[1],
                            (1,), self.device
                        )[0]
                        self._arm_pause_time_left[i] = dur
                    else:
                        self._arm_motion_time[i] += self.physics_dt
            else:
                self._arm_motion_time[i] += self.physics_dt

            t = self._arm_motion_time[i]
            cx, cy, cz = self._arm_center[i]
            ax, ay, az = self._arm_amp[i]
            f = self._arm_freq[i]
            p0 = self._arm_phase0[i]
            rx, ry = self._arm_ratio_xy[i]

            w = 2.0 * math.pi * f
            motion_type = int(self._arm_motion_type[i].item())

            if motion_type == 0:
                # x 正弦
                new_x = cx + ax * torch.sin(w * t + p0)
                new_y = cy
                new_z = cz

            elif motion_type == 1:
                # y 正弦
                new_x = cx
                new_y = cy + ay * torch.sin(w * t + p0)
                new_z = cz

            elif motion_type == 2:
                # 椭圆
                new_x = cx + ax * torch.sin(w * t + p0)
                new_y = cy + ay * torch.cos(w * t + p0)
                new_z = cz

            elif motion_type == 3:
                # Lissajous
                new_x = cx + ax * torch.sin(rx * w * t + p0)
                new_y = cy + ay * torch.sin(ry * w * t + 0.5 * p0)
                new_z = cz

            else:
                # xyz mixed
                new_x = cx + ax * torch.sin(1.0 * w * t + p0)
                new_y = cy + ay * torch.sin(1.5 * w * t + 0.3 * p0)
                new_z = cz + az * torch.sin(0.7 * w * t + 0.8 * p0)

            new_x = torch.clamp(new_x, self.cfg.arm_position_bounds["x"][0], self.cfg.arm_position_bounds["x"][1])
            new_y = torch.clamp(new_y, self.cfg.arm_position_bounds["y"][0], self.cfg.arm_position_bounds["y"][1])
            new_z = torch.clamp(new_z, self.cfg.arm_position_bounds["z"][0], self.cfg.arm_position_bounds["z"][1])

            arm_positions[i, 0] = new_x + self.scene.env_origins[i, 0]
            arm_positions[i, 1] = new_y + self.scene.env_origins[i, 1]
            arm_positions[i, 2] = new_z + self.scene.env_origins[i, 2]

        self._arm.write_root_pose_to_sim(torch.cat([arm_positions, arm_quats], dim=-1))
        self._arm.write_root_velocity_to_sim(torch.zeros((self.num_envs, 6), device=self.device))
            
    def _get_observations(self) -> dict:
        """Compute and return observations as a dictionary."""
        # Get state observations
        state_obs = self._get_state_observations().to(torch.float32)
        
        # Get camera observations
        # camera_obs = self._get_camera_observations()
        
        return {"policy": state_obs}

    def _get_state_observations(self) -> torch.Tensor:
        """Get state-based observations."""
        # Get joint positions with noise
        joint_pos = self._robot.data.joint_pos[:, self._joint_indices]
        if self.cfg.joint_pos_noise_max > 0:
            joint_pos_noise = torch.rand_like(joint_pos) * (
                self.cfg.joint_pos_noise_max - self.cfg.joint_pos_noise_min
            ) + self.cfg.joint_pos_noise_min
            joint_pos_noisy = joint_pos + joint_pos_noise
        else:
            joint_pos_noisy = joint_pos
        
        # Get joint velocities with noise
        joint_vel = self._robot.data.joint_vel[:, self._joint_indices]
        if self.cfg.joint_vel_noise_max > 0:
            joint_vel_noise = torch.rand_like(joint_vel) * (
                self.cfg.joint_vel_noise_max - self.cfg.joint_vel_noise_min
            ) + self.cfg.joint_vel_noise_min
            joint_vel_noisy = joint_vel + joint_vel_noise
        else:
            joint_vel_noisy = joint_vel
        
        # Get target pose (already in robot base frame)
        target_pose = self._target_poses  # already base frame

        robot_pos = self._robot.data.root_state_w[:, :3]
        robot_quat = self._robot.data.root_state_w[:, 3:7]
        inv_robot_quat = math_utils.quat_inv(robot_quat)

        arm_pos_w = self._arm.data.root_pos_w[:, :3]
        ee_pos_w = self._ee_frame.data.target_pos_w[..., 0, :]

        arm_pos_b = math_utils.quat_apply(inv_robot_quat, arm_pos_w - robot_pos)
        ee_pos_b = math_utils.quat_apply(inv_robot_quat, ee_pos_w - robot_pos)
        rel_arm_b = arm_pos_b - ee_pos_b
        if self.cfg.use_obstacle_predictor:
            self._update_obstacle_prediction()

            if self.cfg.predictor_use_relative_future:
                pred_future_rel_b = self._pred_future_b - ee_pos_b.unsqueeze(1)   # (N, 8, 3)
                pred_obs = pred_future_rel_b.reshape(self.num_envs, -1)           # (N, 24)
            else:
                pred_obs = self._pred_future_b.reshape(self.num_envs, -1)         # (N, 24)
        else:
            pred_obs = torch.zeros(
                (self.num_envs, self.cfg.predictor_pred_len * 3), device=self.device
            )
        # Concatenate all state observations
        state_obs = torch.cat([
            joint_pos_noisy,   # 6
            joint_vel_noisy,   # 6
            target_pose,       # 7
            arm_pos_b,         # 3
            rel_arm_b,         # 3
            pred_obs,          # 24
        ], dim=-1)
        
        return state_obs
    #LSTM prediction
    def _update_obstacle_prediction(self):
        if not self.cfg.use_obstacle_predictor:
            return

        if int(self.common_step_counter) == self._predict_obs_step:
            return
        self._predict_obs_step = int(self.common_step_counter)

        arm_pos_b = self._get_arm_pos_b().detach()  # (N, 3)

        # 滑动窗口：保存最近 10 帧
        self._predict_seq_buf[:, :-1, :] = self._predict_seq_buf[:, 1:, :].clone()
        self._predict_seq_buf[:, -1, :] = arm_pos_b

        self._predict_valid_len = torch.clamp(
            self._predict_valid_len + 1, max=self.cfg.predictor_hist_len
        )

        # 默认：历史不足时，用当前值重复填满未来
        self._pred_future_b[:] = arm_pos_b.unsqueeze(1).repeat(1, self.cfg.predictor_pred_len, 1)

        ready_mask = self._predict_valid_len >= self.cfg.predictor_hist_len
        if not torch.any(ready_mask):
            return

        ready_ids = torch.nonzero(ready_mask, as_tuple=False).squeeze(-1)
        x = self._predict_seq_buf[ready_ids, -self.cfg.predictor_hist_len:, :]   # (M, 10, 3)

        # 归一化
        x_norm = (x - self._predictor_mean.view(1, 1, 3)) / self._predictor_std.view(1, 1, 3)

        with torch.no_grad():
            pred_norm = self._predictor(x_norm)   # (M, 8, 3)

        # 反归一化
        pred = pred_norm * self._predictor_std.view(1, 1, 3) + self._predictor_mean.view(1, 1, 3)

        self._pred_future_b[ready_ids] = pred
    def _huber_loss(self, x: torch.Tensor, delta: float) -> torch.Tensor:
        """Compute Huber loss for robust distance penalty."""
        abs_x = torch.abs(x)
        return torch.where(
            abs_x <= delta,
            0.5 * x * x,
            delta * (abs_x - 0.5 * delta)
        )
    
    def _compute_beta_transition(self, min_distances: torch.Tensor) -> torch.Tensor:
        """Compute smooth transition factor ² for adaptive reward mixing."""
        x = (min_distances - self.cfg.apf_critical_distance) / self.cfg.apf_smoothness
        beta = (torch.tanh(x) + 1.0) / 2.0
        return beta
    
    def _compute_energy_reward(self) -> torch.Tensor:
        """Compute energy-based reward from joint velocities."""
        joint_velocities = self._robot.data.joint_vel[:, self._joint_indices]
        # Compute norm squared for each joint
        velocity_norms_squared = joint_velocities ** 2
        # Sum tanh over all 6 joints for each environment
        energy_reward = -torch.sum(torch.tanh(velocity_norms_squared), dim=1)
        return energy_reward
    
    def _get_rewards(self) -> torch.Tensor:
        """Three-layer reward: process reward + constraint reward + target guidance."""
        ee_position = self._ee_frame.data.target_pos_w[..., 0, :]
        ee_quat = self._ee_frame.data.target_quat_w[..., 0, :]

        robot_pos = self._robot.data.root_state_w[:, :3]
        robot_quat = self._robot.data.root_state_w[:, 3:7]
        inv_robot_quat = math_utils.quat_inv(robot_quat)
        ee_position_b = math_utils.quat_apply(inv_robot_quat, ee_position - robot_pos)

        des_pos_b = self._target_poses[:, :3]
        des_quat_b = self._target_poses[:, 3:7]
        des_pos_w, _ = math_utils.combine_frame_transforms(robot_pos, robot_quat, des_pos_b)
        des_quat_w = math_utils.quat_mul(robot_quat, des_quat_b)

        arm_half_extents = torch.tensor([0.25, 0.1, 0.06], device=self.device)
        arm_position = self._arm.data.root_pos_w[:, :3]
        arm_quat = self._arm.data.root_quat_w
        min_distances_to_arm = self._point_to_box_distance(
            ee_position, arm_position, arm_quat, arm_half_extents
        )

        position_error = torch.norm(ee_position - des_pos_w, dim=-1)
        orientation_error = math_utils.quat_error_magnitude(ee_quat, des_quat_w)
        joint_vel_norm = torch.norm(self._robot.data.joint_vel[:, self._joint_indices], dim=-1)

        # ---------- Layer 1: process reward ----------
        new_pos_mask = ~self._prev_position_error_valid
        if torch.any(new_pos_mask):
            self._prev_position_error[new_pos_mask] = position_error[new_pos_mask].detach()
            self._prev_position_error_valid[new_pos_mask] = True
        pos_progress = (self._prev_position_error - position_error) / 0.01   # 1 cm 标准化
        pos_progress = torch.clamp(pos_progress, -1.0, 1.0)
        self._prev_position_error[:] = position_error.detach()

        new_ori_mask = ~self._prev_orientation_error_valid
        if torch.any(new_ori_mask):
            self._prev_orientation_error[new_ori_mask] = orientation_error[new_ori_mask].detach()
            self._prev_orientation_error_valid[new_ori_mask] = True
        ori_progress = (self._prev_orientation_error - orientation_error) / 0.05 
        ori_progress = torch.clamp(ori_progress, -1.0, 1.0)
        self._prev_orientation_error[:] = orientation_error.detach()

        new_dist_mask = ~self._prev_min_dist_valid
        if torch.any(new_dist_mask):
            self._prev_min_dist_to_arm[new_dist_mask] = min_distances_to_arm[new_dist_mask].detach()
            self._prev_min_dist_valid[new_dist_mask] = True
        safe_progress = torch.clamp(min_distances_to_arm - self._prev_min_dist_to_arm, -0.05, 0.05)
        safe_progress = safe_progress * (min_distances_to_arm < self.cfg.arm_soft_margin).float()
        self._prev_min_dist_to_arm[:] = min_distances_to_arm.detach()

        pos_dense_reward = torch.exp(-2.5 * position_error)
        ori_gate = 0.2 + 0.8 * torch.exp(-self.cfg.orientation_reward_gate_sharpness * position_error)
        ori_dense_reward = ori_gate * torch.exp(-orientation_error / 0.08)
        process_reward = (
            self.cfg.process_pos_progress_weight * pos_progress
            + self.cfg.process_ori_progress_weight * ori_progress
            + self.cfg.process_pos_dense_weight * pos_dense_reward
            + self.cfg.process_ori_dense_weight * ori_dense_reward
            + self.cfg.process_safe_progress_weight * safe_progress
        )

        # ---------- Layer 2: constraint reward ----------
        below_table = ee_position[:, 2] < (TABLE_HEIGHT + 0.05)
        out_of_bounds = (
            (ee_position_b[:, 0] < self.cfg.target_ee_bounds["x"][0]) |
            (ee_position_b[:, 0] > self.cfg.target_ee_bounds["x"][1]) |
            (ee_position_b[:, 1] < self.cfg.target_ee_bounds["y"][0]) |
            (ee_position_b[:, 1] > self.cfg.target_ee_bounds["y"][1]) |
            (ee_position_b[:, 2] < self.cfg.target_ee_bounds["z"][0]) |
            (ee_position_b[:, 2] > self.cfg.target_ee_bounds["z"][1])
        )
        too_high = ee_position[:, 2] > (TABLE_HEIGHT + 0.8)

        soft_penetration = torch.clamp(self.cfg.arm_soft_margin - min_distances_to_arm, min=0.0)
        arm_soft_penalty = -((soft_penetration / max(self.cfg.arm_soft_margin, 1e-6)) ** 2)
        arm_hard_penalty = -(min_distances_to_arm < self.cfg.arm_hard_margin).float()

        # 关键：再次强制保证 reward 里看到的是 [-1, 1] 的归一化动作
        normalized_actions = torch.clamp(
            torch.nan_to_num(self._normalized_actions, nan=0.0, posinf=0.0, neginf=0.0),
            -1.0, 1.0
        )
        prev_actions = torch.clamp(
            torch.nan_to_num(self._prev_actions, nan=0.0, posinf=0.0, neginf=0.0),
            -1.0, 1.0
        )

        # 原始项：都保持在可控量级
        action_l2_raw = torch.mean(normalized_actions.square(), dim=1)
        action_delta = normalized_actions - prev_actions
        action_smooth_raw = torch.mean(action_delta.square(), dim=1)
        boundary_raw = torch.mean(torch.relu(torch.abs(normalized_actions) - 0.8).square(), dim=1)
        joint_vel_raw = joint_vel_norm.square()

        # 加权后的真实惩罚项
        action_l2_penalty = -self.cfg.constraint_action_l2_weight * action_l2_raw
        action_smooth_penalty = -self.cfg.constraint_action_smooth_weight * action_smooth_raw
        boundary_action_penalty = -0.10 * boundary_raw
        joint_vel_penalty = -self.cfg.constraint_joint_vel_weight * joint_vel_raw

        constraint_reward = (
            self.cfg.constraint_arm_soft_penalty_weight * arm_soft_penalty
            + self.cfg.constraint_arm_hard_penalty * arm_hard_penalty
            + action_l2_penalty
            + action_smooth_penalty
            + boundary_action_penalty
            + joint_vel_penalty
            - self.cfg.constraint_table_penalty * below_table.float()
            - self.cfg.constraint_out_of_bounds_penalty * out_of_bounds.float()
            - self.cfg.constraint_too_high_penalty * too_high.float()
        )

        # 只在这里更新一次历史动作
        self._prev_actions[:] = normalized_actions.detach()

        # ---------- Layer 3: target guidance ----------
        clearance_ok = min_distances_to_arm > self.cfg.arm_success_margin
        position_bonus_mask = (position_error < self.cfg.goal_pos_bonus_threshold) & clearance_ok
        pose_bonus_mask = (
            (position_error < self.cfg.goal_pose_bonus_position_threshold)
            & (orientation_error < self.cfg.goal_pose_bonus_orientation_threshold)
            & clearance_ok
        )
        strict_success = (
            (position_error < self.cfg.success_position_threshold)
            & (orientation_error < self.cfg.success_orientation_threshold)
            & clearance_ok
        )
        fine_pose_bonus_mask = (
            (position_error < self.cfg.goal_fine_pose_bonus_position_threshold)
            & (orientation_error < self.cfg.goal_fine_pose_bonus_orientation_threshold)
            & clearance_ok
        )
        curriculum_success = (
            (position_error < self.cfg.goal_pose_bonus_position_threshold)
            & (orientation_error < self.cfg.goal_pose_bonus_orientation_threshold)
            & clearance_ok
        )
        # strict_success = (
        #     (position_error < self.cfg.success_position_threshold)
        #     & clearance_ok
        # )
        stable_success = strict_success & (joint_vel_norm < self.cfg.velocity_threshold)

        target_guidance_reward = (
            self.cfg.goal_position_bonus * position_bonus_mask.float()
            + self.cfg.goal_pose_bonus * pose_bonus_mask.float()
            + self.cfg.goal_fine_pose_bonus * fine_pose_bonus_mask.float()
            + self.cfg.goal_success_bonus * strict_success.float()
            + self.cfg.goal_stable_bonus * stable_success.float()
        )

        rewards = process_reward + constraint_reward + target_guidance_reward

        # episode stats
        arm_collision_event = min_distances_to_arm < self.cfg.arm_collision_threshold
        table_collision_event = below_table

        if hasattr(self, "_episode_sums"):
            self._episode_sums["position_error"][:] = position_error.detach()
            self._episode_sums["total_reward"] += rewards.detach()
            self._episode_sums["success_count"] += curriculum_success.float()
            self._episode_sums["collision_count"] += arm_collision_event.float()
            self._episode_sums["table_collision_count"] += table_collision_event.float()
            self._episode_sums["min_arm_distance"] = torch.minimum(
                self._episode_sums["min_arm_distance"], min_distances_to_arm.detach()
            )

        if self.cfg.debug_print and (int(self.common_step_counter) % self.cfg.debug_print_interval == 0):
            env_id = min(int(self.cfg.debug_print_env_id), self.num_envs - 1)
            print(f"  pos_progress              = {pos_progress[env_id].item():.4f}")
            print(f"  ori_progress              = {ori_progress[env_id].item():.4f}")
            print(f"  pos_dense_reward          = {pos_dense_reward[env_id].item():.4f}")
            print(f"  ori_dense_reward          = {ori_dense_reward[env_id].item():.4f}")
            print(f"  safe_progress             = {safe_progress[env_id].item():.4f}")
            print(f"  arm_soft_penalty          = {arm_soft_penalty[env_id].item():.4f}")

            print(f"  action_l2_penalty         = {action_l2_penalty[env_id].item():.4f}")
            print(f"  action_smooth_penalty     = {action_smooth_penalty[env_id].item():.4f}")
            print(f"  boundary_action_penalty   = {boundary_action_penalty[env_id].item():.4f}")
            print(f"  joint_vel_penalty         = {joint_vel_penalty[env_id].item():.4f}")

            print(f"  strict_success            = {bool(strict_success[env_id].item())}")
        self._print_debug_info(
            rewards=rewards,
            beta_values=None,
            min_distances=min_distances_to_arm,
        )
        return rewards

    def _compute_arm_avoidance_rewards(self) -> torch.Tensor:
        arm_half_extents = torch.tensor([0.25, 0.1, 0.06], device=self.device)
        arm_position = self._arm.data.root_pos_w[:, :3]
        arm_quat = self._arm.data.root_quat_w
        ee_position = self._ee_frame.data.target_pos_w[..., 0, :]

        min_distances = self._point_to_box_distance(
            ee_position, arm_position, arm_quat, arm_half_extents
        )

        margin = self.cfg.arm_soft_margin
        penetration = torch.clamp(margin - min_distances, min=0.0)

        rewards = -((penetration / max(margin, 1e-6)) ** 2)
        return rewards

    def _point_to_box_distance(self, points: torch.Tensor, box_pos: torch.Tensor, 
                            box_quat: torch.Tensor, half_extents: torch.Tensor) -> torch.Tensor:
        # Transform points to box local frame
        relative_pos = points - box_pos
        
        # Convert quaternion to rotation matrix for inverse transform
        # Using math_utils to handle quaternion operations
        inv_box_quat = math_utils.quat_inv(box_quat)
        
        # Rotate points to box local frame
        local_points = math_utils.quat_apply(inv_box_quat, relative_pos)
        
        # Find closest point on box surface
        # Clamp to box bounds
        closest_point_local = torch.clamp(
            local_points, 
            -half_extents.unsqueeze(0), 
            half_extents.unsqueeze(0)
        )
        
        # Check if point is inside the box
        inside_box = torch.all(
            torch.abs(local_points) <= half_extents.unsqueeze(0), 
            dim=-1
        )
        
        # For points inside the box, find distance to nearest face
        # For points outside, use standard distance
        distances = torch.zeros(self.num_envs, device=self.device)
        
        for i in range(self.num_envs):
            if inside_box[i]:
                # Find distance to each face and take minimum
                distances_to_faces = torch.zeros(6, device=self.device)
                distances_to_faces[0] = half_extents[0] - local_points[i, 0]  # +X face
                distances_to_faces[1] = local_points[i, 0] + half_extents[0]  # -X face
                distances_to_faces[2] = half_extents[1] - local_points[i, 1]  # +Y face
                distances_to_faces[3] = local_points[i, 1] + half_extents[1]  # -Y face
                distances_to_faces[4] = half_extents[2] - local_points[i, 2]  # +Z face
                distances_to_faces[5] = local_points[i, 2] + half_extents[2]  # -Z face
                
                # Minimum distance to any face (negative to indicate inside)
                distances[i] = -torch.min(distances_to_faces)
            else:
                # Standard distance calculation for outside points
                distances[i] = torch.norm(local_points[i] - closest_point_local[i])
        
        return distances


    def _reset_robot_when_stuck_at_table(self):
        """Reset robot to a safe position when it gets stuck at the table."""
        # Default safe poses (well above table)
        safe_poses = [
            [-0.71055204, -1.3046993, 1.9, -2.23, -1.59000665, 1.76992667],
            [-0.568, -0.658, 1.602, -2.585, -1.6060665, -1.64142667],  # Alternative safe pose
        ]
        
        # Get end-effector position
        ee_position = self._ee_frame.data.target_pos_w[..., 0, :]
        ee_height = ee_position[:, 2]
        
        # Check which environments have robots stuck at table
        table_height = TABLE_HEIGHT
        safety_margin = 0.05
        stuck_at_table = ee_height < (table_height + safety_margin)
        
        # Get environment IDs that are stuck
        stuck_env_ids = torch.nonzero(stuck_at_table, as_tuple=False).squeeze(-1)
        
        if len(stuck_env_ids) == 0:
            return
        
        # Reset stuck robots to safe positions
        for env_id in stuck_env_ids:
            # Choose a random safe pose
            import random
            base_pose = random.choice(safe_poses)
            
            # Convert pose to tensor and add noise
            joint_pos_base = torch.tensor(base_pose, device=self.device, dtype=torch.float32)
            noise_range = 0.02
            noise = torch.rand(len(base_pose), device=self.device) * 2 * noise_range - noise_range
            joint_pos = joint_pos_base + noise
            joint_vel = torch.zeros_like(joint_pos)
            
            # Clamp to joint limits
            joint_pos = torch.clamp(
                joint_pos,
                self._robot_dof_lower_limits,
                self._robot_dof_upper_limits
            )
            
            # Convert env_id to tensor
            env_id_tensor = torch.tensor([env_id], device=self.device, dtype=torch.long)
            
            # Reset robot to safe position
            self._robot.set_joint_position_target(
                joint_pos.unsqueeze(0), 
                joint_ids=self._joint_indices, 
                env_ids=env_id_tensor
            )
            self._robot.write_joint_state_to_sim(
                joint_pos.unsqueeze(0), 
                joint_vel.unsqueeze(0), 
                joint_ids=self._joint_indices, 
                env_ids=env_id_tensor
            )
            
            # Update target to prevent immediate re-collision
            self._robot_dof_targets[env_id] = joint_pos
            
            # Log the reset
            if len(stuck_env_ids) <= 2:  # Avoid spam
                print(f"[INFO] Reset stuck robot in environment {env_id.item()}")

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Terminate only when pose is truly reached or safety is violated."""
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        ee_position_w = self._ee_frame.data.target_pos_w[..., 0, :]
        ee_quat = self._ee_frame.data.target_quat_w[..., 0, :]

        robot_pos = self._robot.data.root_state_w[:, :3]
        robot_quat = self._robot.data.root_state_w[:, 3:7]
        inv_robot_quat = math_utils.quat_inv(robot_quat)
        ee_position_b = math_utils.quat_apply(inv_robot_quat, ee_position_w - robot_pos)
        joint_pos = self._robot.data.joint_pos[:, self._joint_indices]
        joint_vel = self._robot.data.joint_vel[:, self._joint_indices]
        des_pos_b = self._target_poses[:, :3]
        des_quat_b = self._target_poses[:, 3:7]
        des_pos_w, _ = math_utils.combine_frame_transforms(robot_pos, robot_quat, des_pos_b)
        des_quat_w = math_utils.quat_mul(robot_quat, des_quat_b)

        position_error = torch.norm(ee_position_w - des_pos_w, p=2, dim=-1)
        orientation_error = math_utils.quat_error_magnitude(ee_quat, des_quat_w)
        joint_velocities = torch.norm(self._robot.data.joint_vel[:, self._joint_indices], p=2, dim=-1)

        arm_half_extents = torch.tensor([0.25, 0.1, 0.06], device=self.device)
        arm_position = self._arm.data.root_pos_w[:, :3]
        arm_quat = self._arm.data.root_quat_w
        min_dist_to_arm = self._point_to_box_distance(
            ee_position_w, arm_position, arm_quat, arm_half_extents
        )

        position_success = position_error < self.cfg.success_position_threshold
        orientation_success = orientation_error < self.cfg.success_orientation_threshold
        clearance_success = min_dist_to_arm > self.cfg.arm_success_margin

        # 如需更严格静止成功，可改成 & (joint_velocities < self.cfg.velocity_threshold)
        # task_success = position_success & clearance_success
        task_success = position_success & orientation_success & clearance_success
        bad_numeric = (
        ~torch.isfinite(ee_position_w).all(dim=1) |
        ~torch.isfinite(ee_quat).all(dim=1) |
        ~torch.isfinite(robot_pos).all(dim=1) |
        ~torch.isfinite(robot_quat).all(dim=1) |
        ~torch.isfinite(joint_pos).all(dim=1) |
        ~torch.isfinite(joint_vel).all(dim=1)
    )
        out_of_bounds = (
            (ee_position_b[:, 0] < self.cfg.target_ee_bounds["x"][0]) |
            (ee_position_b[:, 0] > self.cfg.target_ee_bounds["x"][1]) |
            (ee_position_b[:, 1] < self.cfg.target_ee_bounds["y"][0]) |
            (ee_position_b[:, 1] > self.cfg.target_ee_bounds["y"][1]) |
            (ee_position_b[:, 2] < self.cfg.target_ee_bounds["z"][0]) |
            (ee_position_b[:, 2] > self.cfg.target_ee_bounds["z"][1])
        )
        below_table = ee_position_w[:, 2] < (TABLE_HEIGHT + 0.03)
        arm_collision = min_dist_to_arm < self.cfg.arm_collision_threshold
        unstable_explosion = joint_velocities > 6.0

        early_termination = time_out | below_table | arm_collision | out_of_bounds | unstable_explosion | bad_numeric
        return task_success, early_termination

    def _reset_idx(self, env_ids: Sequence[int] | None):
        """Reset specified environments."""
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES

        super()._reset_idx(env_ids)

        # 先记录上一回合结果
        if len(env_ids) > 0 and hasattr(self, "_episode_sums"):
            self._save_episode_metrics(env_ids)
            self._push_episode_successes(env_ids)

        # 再检查 curriculum 是否升级
        self._check_curriculum_advancement()

        # 清零 episode 累计量
        if hasattr(self, "_episode_sums"):
            for key in self._episode_sums:
                self._episode_sums[key][env_ids] = 0.0

        # reset robot joint positions
        num_resets = len(env_ids)

        base_pose = torch.tensor(
            self.cfg.robot_base_pose,
            device=self.device,
            dtype=torch.float32
        )

        joint_pos = base_pose.unsqueeze(0).repeat(num_resets, 1)
        if self.cfg.robot_reset_noise_range > 0:
            joint_pos += sample_uniform(
                -self.cfg.robot_reset_noise_range,
                self.cfg.robot_reset_noise_range,
                joint_pos.shape,
                self.device
            )
        joint_vel = torch.zeros_like(joint_pos)

        self._robot.write_joint_state_to_sim(
            joint_pos, joint_vel,
            joint_ids=self._joint_indices,
            env_ids=env_ids
        )

        # reset arm target
        for env_id in env_ids:
            self._arm_target_pos[env_id, 0] = torch.rand(1, device=self.device) * (
                self.cfg.arm_position_bounds["x"][1] - self.cfg.arm_position_bounds["x"][0]
            ) + self.cfg.arm_position_bounds["x"][0]

            self._arm_target_pos[env_id, 1] = torch.rand(1, device=self.device) * (
                self.cfg.arm_position_bounds["y"][1] - self.cfg.arm_position_bounds["y"][0]
            ) + self.cfg.arm_position_bounds["y"][0]

            self._arm_target_pos[env_id, 2] = torch.rand(1, device=self.device) * (
                self.cfg.arm_position_bounds["z"][1] - self.cfg.arm_position_bounds["z"][0]
            ) + self.cfg.arm_position_bounds["z"][0]

        new_positions = self._arm_target_pos[env_ids] + self.scene.env_origins[env_ids, :3]
        default_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], device=self.device)
        new_quats = default_quat.unsqueeze(0).repeat(len(env_ids), 1)
        new_poses = torch.cat([new_positions, new_quats], dim=-1)

        self._arm.write_root_pose_to_sim(new_poses, env_ids=env_ids)
        self._arm.write_root_velocity_to_sim(
            torch.zeros((num_resets, 6), device=self.device),
            env_ids=env_ids
        )

        self._sample_arm_motion_params(env_ids)

        self._sample_target_poses_for_reset(env_ids)

        self._action_filter_x1[env_ids] = 0.0
        self._action_filter_x2[env_ids] = 0.0
        self._action_filter_y1[env_ids] = 0.0
        self._action_filter_y2[env_ids] = 0.0
        self._prev_position_error[env_ids] = 0.0
        self._prev_position_error_valid[env_ids] = False
        self._prev_orientation_error[env_ids] = 0.0
        self._prev_orientation_error_valid[env_ids] = False
        self._prev_min_dist_to_arm[env_ids] = 0.0
        self._prev_min_dist_valid[env_ids] = False
        self._prev_actions[env_ids] = 0.0
        self._predict_seq_buf[env_ids] = 0.0
        self._predict_valid_len[env_ids] = 0
        self._normalized_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        joint_pos_now = self._robot.data.joint_pos[env_ids][:, self._joint_indices]
        self._robot_dof_targets[env_ids] = joint_pos_now.clone()

    def _sample_target_poses_for_reset(self, env_ids: Sequence[int]):
        """Sample new target poses for reset environments."""
        num_resets = len(env_ids)
        
        # Sample target poses
        x = torch.rand(num_resets, device=self.device) * (
            self.cfg.target_pose_range["x"][1] - self.cfg.target_pose_range["x"][0]
        ) + self.cfg.target_pose_range["x"][0]
        
        y = torch.rand(num_resets, device=self.device) * (
            self.cfg.target_pose_range["y"][1] - self.cfg.target_pose_range["y"][0]
        ) + self.cfg.target_pose_range["y"][0]
        
        z = torch.rand(num_resets, device=self.device) * (
            self.cfg.target_pose_range["z"][1] - self.cfg.target_pose_range["z"][0]
        ) + self.cfg.target_pose_range["z"][0]
        
        # Fixed orientation for now
        roll = torch.full((num_resets,), self.cfg.target_pose_range["roll"][0], device=self.device)
        pitch = torch.full((num_resets,), self.cfg.target_pose_range["pitch"][0], device=self.device)
        yaw = torch.full((num_resets,), self.cfg.target_pose_range["yaw"][0], device=self.device)
        
        # Convert euler to quaternion
        target_quat = math_utils.quat_from_euler_xyz(roll, pitch, yaw)
        
        # Update buffers
        self._target_poses[env_ids, :3] = torch.stack([x, y, z], dim=-1)
        self._target_poses[env_ids, 3:7] = target_quat

    def _set_debug_vis_impl(self, debug_vis:bool):
        # Create markers for visualizing the goal poses
        if debug_vis:
            if not hasattr(self, "target_pos_visualizer"):
                # Create a separate marker config for target visualization with different color
                target_marker_cfg = FRAME_MARKER_CFG.copy()
                target_marker_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)  # Slightly larger
                target_marker_cfg.prim_path = "/Visuals/Command/target_position"
                self.target_pos_visualizer = VisualizationMarkers(target_marker_cfg)
            # Set target visibility to true
            self.target_pos_visualizer.set_visibility(True)
        else:
            if hasattr(self, "target_pos_visualizer"):
                self.target_pos_visualizer.set_visibility(False)

    def _print_debug_info(
        self,
        rewards: torch.Tensor | None = None,
        beta_values: torch.Tensor | None = None,
        min_distances: torch.Tensor | None = None,
    ) -> None:
            """Unified low-frequency debug printing."""
            if not getattr(self.cfg, "debug_print", False):
                return

            interval = max(int(getattr(self.cfg, "debug_print_interval", 1000)), 1)
            if int(self.common_step_counter) % interval != 0:
                return

            env_id = int(getattr(self.cfg, "debug_print_env_id", 0))
            env_id = max(0, min(env_id, self.num_envs - 1))

            # current EE pose
            ee_pos_w = self._ee_frame.data.target_pos_w[env_id, 0, :]
            ee_quat_w = self._ee_frame.data.target_quat_w[env_id, 0, :]

            # robot root
            robot_pos = self._robot.data.root_state_w[env_id:env_id+1, :3]
            robot_quat = self._robot.data.root_state_w[env_id:env_id+1, 3:7]

            # target pose in world
            des_pos_b = self._target_poses[env_id:env_id+1, :3]
            des_quat_b = self._target_poses[env_id:env_id+1, 3:7]
            des_pos_w, _ = math_utils.combine_frame_transforms(robot_pos, robot_quat, des_pos_b)
            des_quat_w = math_utils.quat_mul(robot_quat, des_quat_b)

            # errors
            pos_err = torch.norm(ee_pos_w - des_pos_w[0]).item()
            quat_err = math_utils.quat_error_magnitude(
                ee_quat_w.unsqueeze(0), des_quat_w
            )[0].item()

            # arm info
            arm_pos_w = self._arm.data.root_pos_w[env_id, :3]
            joint_pos = self._robot.data.joint_pos[env_id, self._joint_indices]
            joint_vel = self._robot.data.joint_vel[env_id, self._joint_indices]

            print(
                f"\n[DBG step={int(self.common_step_counter)} env={env_id}]",
                flush=True,
            )
            print(
                f"  curriculum_level={self._curriculum_level}, "
                f"arm_speed={self.cfg.arm_movement_speed:.3f}",
                flush=True,
            )

            if getattr(self.cfg, "debug_print_target", True):
                print(
                    f"  ee_pos_w     = {ee_pos_w.detach().cpu().tolist()}",
                    flush=True,
                )
                print(
                    f"  target_pos_w = {des_pos_w[0].detach().cpu().tolist()}",
                    flush=True,
                )
                print(
                    f"  pos_err={pos_err:.4f}, quat_err={quat_err:.4f}",
                    flush=True,
                )

            if getattr(self.cfg, "debug_print_actions", True):
                if hasattr(self, "actions"):
                    print(
                        f"  action[{env_id}]       = {self.actions[env_id].detach().cpu().tolist()}",
                        flush=True,
                    )
                if hasattr(self, "_robot_dof_targets"):
                    print(
                        f"  joint_target[{env_id}] = {self._robot_dof_targets[env_id].detach().cpu().tolist()}",
                        flush=True,
                    )
                print(
                    f"  joint_pos[{env_id}]    = {joint_pos.detach().cpu().tolist()}",
                    flush=True,
                )
                print(
                    f"  joint_vel[{env_id}]    = {joint_vel.detach().cpu().tolist()}",
                    flush=True,
                )

            if getattr(self.cfg, "debug_print_arm", True):
                print(
                    f"  arm_pos_w[{env_id}]    = {arm_pos_w.detach().cpu().tolist()}",
                    flush=True,
                )
                if min_distances is not None:
                    print(
                        f"  min_dist_to_arm[{env_id}] = {float(min_distances[env_id].item()):.4f}",
                        flush=True,
                    )
                if beta_values is not None:
                    print(
                        f"  beta[{env_id}] = {float(beta_values[env_id].item()):.4f}",
                        flush=True,
                    )
            if getattr(self.cfg, "debug_print_rewards", True) and rewards is not None:
                print(
                    f"  reward[{env_id}]={float(rewards[env_id].item()):.4f}, "
                    f"reward_mean={float(rewards.mean().item()):.4f}",
                    flush=True,
                )

            if getattr(self.cfg, "debug_print_obs", False):
                obs = self._get_state_observations()
                print(
                    f"  obs[{env_id}][:12] = {obs[env_id, :12].detach().cpu().tolist()}",
                    flush=True,
                )
def create_obj_camera_pose_tracking_env(
    cfg: ObjCameraPoseTrackingDirectEnvCfg = None,
    render_mode: str = None,
    **kwargs
) -> ObjCameraPoseTrackingDirectEnv:
    """Factory function to create the environment with default config if none provided."""
    if cfg is None:
        cfg = ObjCameraPoseTrackingDirectEnvCfg()
    
    return ObjCameraPoseTrackingDirectEnv(cfg, render_mode=render_mode, **kwargs)
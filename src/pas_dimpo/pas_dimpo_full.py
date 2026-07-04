# -*- coding: utf-8 -*-
"""
PAS-DIMPO 论文实验设计对齐版单文件脚本

本版本按 PDF 中的实验设计与方法描述进行统一：
1) 状态空间严格采用 s_t=[s_ego, s_nbr, s_gap, s_geo, s_dens]，维度为 83；
2) 奖励函数严格拆分为 r_col+r_spd+r_head+r_merge+r_lane+r_smooth+r_back；
3) 模型采用 off-policy twin-critic diffusion actor-critic；
4) 三个核心模块默认开启：多准则联合优先回放、密度自适应 DDIM、软硬结合动作掩码；
5) 实验设置对齐：road length≈450 m、ramp entrance≈250 m、effective merge segment≈100 m，
   traffic density: low=1--8 HDVs, medium=9--12 HDVs, high=13--15 HDVs。
"""

import os
import math
import time
import json
import copy
import random
import argparse
import datetime
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gym
from gym.envs.registration import register
from gym.wrappers import RecordVideo
from tensorboardX import SummaryWriter

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from highway_env import utils
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.lane import LineType, StraightLane, SineLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.road.objects import Obstacle
from highway_env.vehicle.kinematics import Vehicle
from scipy.spatial import KDTree


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def current_time_str() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def flatten_obs(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(tp.data * (1.0 - tau) + sp.data * tau)


def build_mlp(in_dim: int, hidden_dims: List[int], out_dim: int, activation=nn.ReLU, out_act=None) -> nn.Sequential:
    layers = []
    last = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(last, h))
        layers.append(activation())
        last = h
    layers.append(nn.Linear(last, out_dim))
    if out_act is not None:
        layers.append(out_act())
    return nn.Sequential(*layers)


def linear_schedule(start: float, end: float, ratio: float) -> float:
    ratio = float(np.clip(ratio, 0.0, 1.0))
    return start + (end - start) * ratio


def compute_ttc(distance: float, rel_speed: float, eps: float = 1e-6) -> float:
    if rel_speed <= eps:
        return 1e6
    return max(distance / (rel_speed + eps), 0.0)


FIXED_INITIAL_ACTIONS = [
    np.array([0.20, -0.12], dtype=np.float32),
    np.array([0.10,  0.00], dtype=np.float32),
    np.array([0.10,  0.00], dtype=np.float32),
]


def get_forced_initial_action(step_index: int) -> Optional[np.ndarray]:
    if 0 <= int(step_index) < len(FIXED_INITIAL_ACTIONS):
        return FIXED_INITIAL_ACTIONS[int(step_index)].copy()
    return None


class MergeEnvPro(AbstractEnv):
    # Paper-aligned structured state: s_t = [s_ego, s_nbr, s_gap, s_geo, s_dens]
    # s_ego: 6; s_nbr: 14 * 5; s_gap: 4; s_geo: 2; s_dens: 1 => 83 dimensions.
    PAPER_MAX_NEIGHBORS = 14
    PAPER_OBS_DIM = 6 + PAPER_MAX_NEIGHBORS * 5 + 4 + 2 + 1
    DENSITY_RADIUS = 60.0

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 15,
                "features": ["presence", "x", "y", "vx", "vy", "heading"],
                "normalize": False,
                "absolute": False,
                "clip": False,
            },
            "action": {
                "type": "ContinuousAction",
                "longitudinal": True,
                "lateral": True,
                "dynamical": False,
            },
            "controlled_vehicles": 1,
            "screen_width": 900,
            "screen_height": 180,
            "centering_position": [0.3, 0.5],
            "scaling": 4,
            "simulation_frequency": 15,
            "duration": 50,
            "policy_frequency": 5,
            "reward_speed_range": [5, 20],
            "COLLISION_REWARD": 15,
            "HIGH_SPEED_REWARD": 4,
            "HEADWAY_COST": 4,
            "HEADWAY_TIME": 1.2,
            "MERGING_LANE_COST": 5,
            "traffic_density": 3,
            "show_trajectories": True,
            "render_agent_indicators": True,
            "obs_noise_std": 0.0,
            "aggressive_hdv": False,
            "aggressive_speed_bonus": 2.0,
            "ttc_safe_threshold": 2.0,
            "min_gap_safe_threshold": 8.0,

            # ===== Paper experimental geometry =====
            "road_length": 450.0,
            "ramp_entrance_x": 250.0,
            "effective_merge_length": 100.0,
            "completion_x": 450.0,

            # ===== Paper reward decomposition =====
            # r_t = r_col + r_spd + r_head + r_merge + r_lane + r_smooth + r_back
            "success_reward": 25.0,
            "collision_penalty": 15.0,
            "out_of_bounds_penalty": 10.0,
            "speed_reward_weight": 1.5,
            "ttc_reward_weight": 1.5,       # default setting w_ttc=1.5 in reward-sensitivity study
            "duration_penalty_weight": 0.7, # default setting w_d=0.7 in reward-sensitivity study
            "mainline_stability_weight": 1.0, # default setting w_f=1.0 in reward-sensitivity study
            "lane_center_weight": 4.0,
            "heading_weight": 1.0,
            "lateral_velocity_weight": 0.5,
            "steering_weight": 0.2,
            "action_delta_weight": 0.2,
            "backward_penalty": 2.0,
            "progress_reward_weight": 0.05,
        })
        return config

    def define_spaces(self) -> None:
        """Use a flat structured observation space consistent with the paper state.

        The original highway-env Kinematics observation space is not used directly
        because the paper defines s_t as [s_ego, s_nbr, s_gap, s_geo, s_dens].
        The action space is still created by highway-env's ContinuousAction type.
        """
        super().define_spaces()
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.PAPER_OBS_DIM,),
            dtype=np.float32,
        )

    def _reward(self, action) -> float:
        return self._agent_reward(action, self.controlled_vehicles[0])

    def _compute_headway_distance(self, vehicle: Vehicle) -> float:
        positions = np.array([v.position for v in self.road.vehicles])
        if len(positions) == 0:
            return 150.0
        kdtree = KDTree(positions)
        neighbors = kdtree.query_ball_point(vehicle.position, 100)
        min_distance = 150.0
        target_lanes = []
        if vehicle.lane_index == ("b", "c", 1):
            target_lanes = [("b", "c", 0), ("c", "d", 0)]

        for idx in neighbors:
            v = self.road.vehicles[idx]
            if v is vehicle or not hasattr(v, "lane_index"):
                continue
            same_target = (target_lanes and v.lane_index in target_lanes) or (not target_lanes and v.lane_index == vehicle.lane_index)
            if same_target and v.position[0] > vehicle.position[0]:
                min_distance = min(min_distance, float(v.position[0] - vehicle.position[0]))
        return min_distance

    def _find_front_rear_on_merge_target(self, vehicle: Vehicle):
        candidates = []
        for v in self.road.vehicles:
            if v is vehicle or not hasattr(v, "lane_index"):
                continue
            if v.lane_index in [("a", "b", 0), ("b", "c", 0), ("c", "d", 0)]:
                candidates.append(v)
        front_v, rear_v = None, None
        min_front = 1e9
        min_rear = 1e9
        for v in candidates:
            dx = float(v.position[0] - vehicle.position[0])
            if dx >= 0 and dx < min_front:
                min_front = dx
                front_v = v
            if dx < 0 and abs(dx) < min_rear:
                min_rear = abs(dx)
                rear_v = v
        return front_v, rear_v, min_front if front_v is not None else 1e6, min_rear if rear_v is not None else 1e6

    def _compute_local_density(self, vehicle: Vehicle, radius: float = None) -> float:
        """Paper-aligned local density: rho_t = sum_i exp(-||p_i - p_e||_2 / R)."""
        if radius is None:
            radius = self.DENSITY_RADIUS
        rho = 0.0
        for v in self.road.vehicles:
            if v is vehicle or not hasattr(v, "position"):
                continue
            dist = float(np.linalg.norm(v.position - vehicle.position))
            rho += math.exp(-dist / max(float(radius), 1e-6))
        return float(rho)

    def get_density_level(self) -> int:
        ego = self.controlled_vehicles[0]
        rho = self._compute_local_density(ego)
        if rho < 3.5:
            return 0
        elif rho < 7.0:
            return 1
        return 2

    def get_state_dependent_bounds(self, action_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        ego = self.controlled_vehicles[0]
        front_v, rear_v, front_gap, rear_gap = self._find_front_rear_on_merge_target(ego)
        speed = float(ego.speed)
        remaining = max(float(self.config.get("completion_x", 450.0)) - float(ego.position[0]), 0.0)
        lane_idx = ego.lane_index

        a_min = -1.0
        a_max = 1.0
        if front_gap < max(8.0, 0.8 * speed):
            a_max = min(a_max, -0.15)
        elif front_gap < max(14.0, 1.2 * speed):
            a_max = min(a_max, 0.15)
        if rear_gap < max(6.0, 0.5 * speed):
            a_min = max(a_min, -0.2)
        if remaining < 60.0 and lane_idx in [("k", "b", 0), ("b", "c", 1)]:
            a_min = max(a_min, 0.05)

        s_min = -1.0
        s_max = 1.0
        if lane_idx == ("k", "b", 0):
            s_min, s_max = -0.8, 0.25
        elif lane_idx == ("b", "c", 1):
            s_min, s_max = -0.7, 0.15
        elif lane_idx in [("b", "c", 0), ("c", "d", 0)]:
            s_min, s_max = -0.15, 0.15

        info = {
            "front_gap": float(front_gap),
            "rear_gap": float(rear_gap),
            "remaining_distance": float(remaining),
            "ego_speed": float(speed),
        }
        amin = np.array([a_min, s_min], dtype=np.float32)
        amax = np.array([a_max, s_max], dtype=np.float32)
        return amin, amax, info

    def safety_filter(self, action_raw: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        amin, amax, extra = self.get_state_dependent_bounds(action_raw)
        action_safe = np.clip(np.asarray(action_raw, dtype=np.float32), amin, amax)
        diff = action_safe - action_raw
        info = {
            "raw_violation": float(np.any((action_raw < amin) | (action_raw > amax))),
            "correction_norm": float(np.linalg.norm(diff)),
            "amin_0": float(amin[0]),
            "amin_1": float(amin[1]),
            "amax_0": float(amax[0]),
            "amax_1": float(amax[1]),
        }
        info.update(extra)
        return action_safe.astype(np.float32), info

    def _agent_reward(self, action, vehicle: Vehicle) -> float:
        """Paper-aligned reward decomposition.

        PDF Section 4.5 defines the reward as:
            r_t = r_col + r_spd + r_head + r_merge + r_lane + r_smooth + r_back.

        This implementation keeps each term explicit and stores the latest term values
        in self.last_reward_terms so that TensorBoard/evaluation can inspect the
        same reward components used by the environment.
        """
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] < 2:
            action = np.pad(action, (0, 2 - action.shape[0]), constant_values=0.0)

        cfg = self.config
        completion_x = float(cfg.get("completion_x", 450.0))
        speed_min, speed_max = cfg.get("reward_speed_range", [5, 20])
        speed = float(vehicle.speed)
        ego_x = float(vehicle.position[0])
        lane_idx = getattr(vehicle, "lane_index", None)
        in_mainline = lane_idx in [("b", "c", 0), ("c", "d", 0), ("a", "b", 0)]
        in_merge_phase = lane_idx in [("k", "b", 0), ("b", "c", 1)]

        front_gap, rear_gap, ttc_front, ttc_rear = self._compute_gap_ttc_features(vehicle)
        min_ttc = min(ttc_front, ttc_rear)
        min_gap = min(front_gap, rear_gap)
        d_lc = self._safe_lane_deviation(vehicle)
        remaining = max(completion_x - ego_x, 0.0)

        # r_col: collision and boundary failure penalty
        r_col = 0.0
        if bool(getattr(vehicle, "crashed", False)):
            r_col -= float(cfg.get("collision_penalty", 15.0))

        # r_spd: speed adaptation reward, normalized within the paper speed range
        speed_norm = utils.lmap(speed, [speed_min, speed_max], [0.0, 1.0])
        speed_norm = float(np.clip(speed_norm, 0.0, 1.0))
        r_spd = float(cfg.get("speed_reward_weight", 1.5)) * speed_norm

        # r_head: front/rear gap and TTC safety-margin shaping
        ttc_thr = float(cfg.get("ttc_safe_threshold", 2.0))
        gap_thr = float(cfg.get("min_gap_safe_threshold", 8.0))
        ttc_margin = min(min_ttc, 10.0) / max(ttc_thr, 1e-6)
        gap_margin = min(min_gap, 30.0) / max(gap_thr, 1e-6)
        if min_ttc < ttc_thr:
            ttc_score = -((ttc_thr - min_ttc) / max(ttc_thr, 1e-6))
        else:
            ttc_score = min(ttc_margin - 1.0, 1.0)
        if min_gap < gap_thr:
            gap_score = -((gap_thr - min_gap) / max(gap_thr, 1e-6))
        else:
            gap_score = 0.25 * min(gap_margin - 1.0, 1.0)
        r_head = float(cfg.get("ttc_reward_weight", 1.5)) * (ttc_score + gap_score)

        # r_merge: completion reward + forward progress + merge-duration penalty
        merge_finished = bool(ego_x >= completion_x and in_mainline)
        r_merge = float(cfg.get("success_reward", 25.0)) if merge_finished else 0.0
        last_x = float(getattr(vehicle, "last_x_position", ego_x))
        progress = ego_x - last_x
        r_merge += float(cfg.get("progress_reward_weight", 0.05)) * max(progress, 0.0)
        if not merge_finished:
            # w_d default is 0.7 in the PDF reward-sensitivity study.
            r_merge -= float(cfg.get("duration_penalty_weight", 0.7)) / max(float(cfg.get("policy_frequency", 5)), 1.0)

        # r_lane: post-merge mainline stability, including lane center, heading, and lateral motion
        veh_vy = float(speed * np.sin(float(vehicle.heading)))
        r_lane = 0.0
        if in_mainline:
            r_lane = -float(cfg.get("mainline_stability_weight", 1.0)) * (
                float(cfg.get("lane_center_weight", 4.0)) * abs(d_lc)
                + float(cfg.get("heading_weight", 1.0)) * abs(float(vehicle.heading))
                + float(cfg.get("lateral_velocity_weight", 0.5)) * abs(veh_vy)
            )
        elif in_merge_phase:
            # Mild lateral regularization during ramp/transition phases.
            r_lane = -0.25 * float(cfg.get("lane_center_weight", 4.0)) * abs(d_lc)

        # r_smooth: steering and action-change penalty
        prev_action = np.asarray(getattr(self, "last_executed_action", np.zeros(2, dtype=np.float32)), dtype=np.float32)
        delta_a = float(np.linalg.norm(action[:2] - prev_action[:2]))
        r_smooth = -float(cfg.get("steering_weight", 0.2)) * abs(float(action[1])) \
                   -float(cfg.get("action_delta_weight", 0.2)) * delta_a

        # r_back: backward-motion penalty
        r_back = -float(cfg.get("backward_penalty", 2.0)) if progress < -1e-3 else 0.0

        reward = r_col + r_spd + r_head + r_merge + r_lane + r_smooth + r_back
        self.last_reward_terms = {
            "r_col": float(r_col),
            "r_spd": float(r_spd),
            "r_head": float(r_head),
            "r_merge": float(r_merge),
            "r_lane": float(r_lane),
            "r_smooth": float(r_smooth),
            "r_back": float(r_back),
            "min_ttc_reward": float(min_ttc),
            "min_gap_reward": float(min_gap),
            "remaining_distance_reward": float(remaining),
        }
        self.last_executed_action = action[:2].copy()
        return float(reward)

    def _vehicle_to_obs_row(self, vehicle: Vehicle, ego: Vehicle, is_ego: bool = False):
        features = self.config["observation"].get(
            "features", ["presence", "x", "y", "vx", "vy", "heading"]
        )
        row = []

        ego_vx = float(ego.speed * np.cos(ego.heading))
        ego_vy = float(ego.speed * np.sin(ego.heading))

        for f in features:
            if f == "presence":
                row.append(1.0)
            elif vehicle is None:
                row.append(0.0)
            elif is_ego:
                if f == "x":
                    row.append(0.0)
                elif f == "y":
                    row.append(0.0)
                elif f == "vx":
                    row.append(ego_vx)
                elif f == "vy":
                    row.append(ego_vy)
                elif f == "heading":
                    row.append(float(ego.heading))
                else:
                    row.append(float(getattr(ego, f, 0.0)))
            else:
                veh_vx = float(vehicle.speed * np.cos(vehicle.heading))
                veh_vy = float(vehicle.speed * np.sin(vehicle.heading))

                if f == "x":
                    row.append(float(vehicle.position[0] - ego.position[0]))
                elif f == "y":
                    row.append(float(vehicle.position[1] - ego.position[1]))
                elif f == "vx":
                    row.append(float(veh_vx - ego_vx))
                elif f == "vy":
                    row.append(float(veh_vy - ego_vy))
                elif f == "heading":
                    row.append(float(vehicle.heading - ego.heading))
                else:
                    row.append(float(getattr(vehicle, f, 0.0)))
        return row

    def _lane_role_scalar(self, lane_idx) -> float:
        """Encode roadway role for s_geo.

        0: ramp lane, 1: merge transition lane, 2: mainline lane, -1: other/unknown.
        """
        if lane_idx == ("k", "b", 0):
            return 0.0
        if lane_idx == ("b", "c", 1):
            return 1.0
        if lane_idx in [("a", "b", 0), ("a", "b", 1), ("b", "c", 0), ("c", "d", 0), ("c", "d", 1)]:
            return 2.0
        return -1.0

    def _safe_lane_deviation(self, vehicle: Vehicle) -> float:
        try:
            lane = self.road.network.get_lane(vehicle.lane_index)
            _, lat = lane.local_coordinates(vehicle.position)
            return float(lat)
        except Exception:
            return 0.0

    def _compute_gap_ttc_features(self, vehicle: Vehicle) -> Tuple[float, float, float, float]:
        front_v, rear_v, front_gap, rear_gap = self._find_front_rear_on_merge_target(vehicle)
        front_rel_speed = max(float(vehicle.speed - getattr(front_v, "speed", vehicle.speed)), 0.0) if front_v is not None else 0.0
        rear_rel_speed = max(float(getattr(rear_v, "speed", vehicle.speed) - vehicle.speed), 0.0) if rear_v is not None else 0.0
        ttc_front = compute_ttc(front_gap, front_rel_speed)
        ttc_rear = compute_ttc(rear_gap, rear_rel_speed)
        return float(front_gap), float(rear_gap), float(ttc_front), float(ttc_rear)

    def _get_closest_10_vehicle_observation(self) -> np.ndarray:
        """Return the paper-aligned structured state vector.

        PDF Section 4.3 defines:
            s_t = [s_ego, s_nbr, s_gap, s_geo, s_dens]

        This implementation keeps the original function name to avoid changing the
        rest of the training/evaluation pipeline, but the returned state is now:
            s_ego  = [v_e, a_e, psi_e, d_lc, d_rem, chi_merge]                 -> 6
            s_nbr  = 14 nearest vehicles * [dx, dy, dvx, dvy, dpsi]            -> 70
            s_gap  = [front_gap, rear_gap, TTC_front, TTC_rear]                -> 4
            s_geo  = [lane_role, remaining_merge_distance]                    -> 2
            s_dens = [rho_t] with rho_t=sum_i exp(-||p_i-p_e||/R)              -> 1
        Total dimension: 83.
        """
        ego = self.controlled_vehicles[0]
        max_neighbors = self.PAPER_MAX_NEIGHBORS

        ego_vx = float(ego.speed * np.cos(ego.heading))
        ego_vy = float(ego.speed * np.sin(ego.heading))
        prev_speed = float(getattr(ego, "last_speed_for_state", ego.speed))
        policy_frequency = float(self.config.get("policy_frequency", 5))
        ego_acc = float((float(ego.speed) - prev_speed) * policy_frequency)
        d_lc = self._safe_lane_deviation(ego)
        remaining = max(float(self.config.get("completion_x", 450.0)) - float(ego.position[0]), 0.0)
        chi_merge = float(ego.lane_index in [("k", "b", 0), ("b", "c", 1)])

        s_ego = np.array([
            float(ego.speed),
            ego_acc,
            float(ego.heading),
            float(d_lc),
            float(remaining),
            float(chi_merge),
        ], dtype=np.float32)

        other_vehicles = [
            v for v in self.road.vehicles
            if v is not ego and hasattr(v, "position")
        ]
        other_vehicles.sort(key=lambda v: np.linalg.norm(v.position - ego.position))
        nearest_vehicles = other_vehicles[:max_neighbors]

        nbr_rows = []
        for v in nearest_vehicles:
            veh_vx = float(v.speed * np.cos(v.heading))
            veh_vy = float(v.speed * np.sin(v.heading))
            nbr_rows.append([
                float(v.position[0] - ego.position[0]),
                float(v.position[1] - ego.position[1]),
                float(veh_vx - ego_vx),
                float(veh_vy - ego_vy),
                float(v.heading - ego.heading),
            ])
        while len(nbr_rows) < max_neighbors:
            nbr_rows.append([0.0, 0.0, 0.0, 0.0, 0.0])
        s_nbr = np.asarray(nbr_rows, dtype=np.float32).reshape(-1)

        front_gap, rear_gap, ttc_front, ttc_rear = self._compute_gap_ttc_features(ego)
        s_gap = np.array([front_gap, rear_gap, ttc_front, ttc_rear], dtype=np.float32)

        lane_role = self._lane_role_scalar(ego.lane_index)
        s_geo = np.array([lane_role, remaining], dtype=np.float32)

        rho = self._compute_local_density(ego, radius=self.DENSITY_RADIUS)
        s_dens = np.array([rho], dtype=np.float32)

        obs = np.concatenate([s_ego, s_nbr, s_gap, s_geo, s_dens]).astype(np.float32)
        if obs.shape[0] != self.PAPER_OBS_DIM:
            raise RuntimeError(f"Paper observation dimension mismatch: got {obs.shape[0]}, expected {self.PAPER_OBS_DIM}")
        return obs

    def _build_metrics(self, info: dict) -> dict:
        ego = self.controlled_vehicles[0]
        front_v, rear_v, front_gap, rear_gap = self._find_front_rear_on_merge_target(ego)
        front_rel_speed = max(float(ego.speed - getattr(front_v, 'speed', ego.speed)), 0.0) if front_v is not None else 0.0
        rear_rel_speed = max(float(getattr(rear_v, 'speed', ego.speed) - ego.speed), 0.0) if rear_v is not None else 0.0
        ttc_front = compute_ttc(front_gap, front_rel_speed)
        ttc_rear = compute_ttc(rear_gap, rear_rel_speed)
        min_ttc = min(ttc_front, ttc_rear)
        min_gap = min(front_gap, rear_gap)
        merged = int(ego.lane_index in [("b", "c", 0), ("c", "d", 0)])
        merge_finished = int(ego.position[0] >= float(self.config.get("completion_x", 450.0)) and merged == 1)
        reward_terms = getattr(self, "last_reward_terms", {})
        metrics = {
            "ego_speed": float(ego.speed),
            "ego_x": float(ego.position[0]),
            "ego_y": float(ego.position[1]),
            "local_density": float(self._compute_local_density(ego)),
            "min_ttc": float(min_ttc),
            "min_gap": float(min_gap),
            "front_gap": float(front_gap),
            "rear_gap": float(rear_gap),
            "merged": merged,
            "merge_finished": merge_finished,
            "collision": int(ego.crashed),
            "out_of_bounds": int(info.get("out_of_bounds", False)),
        }
        metrics.update({k: float(v) for k, v in reward_terms.items()})
        return metrics

    def step(self, action):
        _, reward, done, info = super().step(action)
        vehicle = self.controlled_vehicles[0]
        lane = self.road.network.get_lane(vehicle.lane_index)

        if not lane.on_lane(vehicle.position):
            info["out_of_bounds"] = True
            done = True
        if vehicle.crashed:
            info["collision"] = True
            done = True

        info.update(self._build_metrics(info))
        obs = self._get_closest_10_vehicle_observation()
        vehicle.last_speed_for_state = float(vehicle.speed)
        return self._apply_obs_noise(obs), reward, done, info

    def _apply_obs_noise(self, obs: np.ndarray) -> np.ndarray:
        std = float(self.config.get("obs_noise_std", 0.0))
        obs = np.asarray(obs, dtype=np.float32)
        if std <= 0:
            return obs
        noise = np.random.normal(0.0, std, size=obs.shape).astype(np.float32)
        return obs + noise

    def _is_terminal(self) -> bool:
        vehicle = self.controlled_vehicles[0]
        return vehicle.crashed or self.steps > 200 or vehicle.position[0] >= float(self.config.get("completion_x", 450.0))

    def _reset(self, num_CAV=0) -> None:
        self._make_road()
        if num_CAV == 0:
            num_CAV = 1
        # PDF Section 7.1: low=1--8 HDVs, medium=9--12 HDVs, high=13--15 HDVs.
        hdv_ranges = {1: (1, 8), 2: (9, 12), 3: (13, 15), 4: (13, 15)}
        low, high = hdv_ranges.get(int(self.config["traffic_density"]), (13, 15))
        num_HDV = int(self.np_random.randint(low, high + 1))
        self._make_vehicles(num_CAV, num_HDV)
        self.action_is_safe = True
        self.T = int(self.config["duration"] * self.config["policy_frequency"])
        vehicle = self.controlled_vehicles[0]
        vehicle.last_x_position = vehicle.position[0]
        vehicle.last_speed_for_state = float(vehicle.speed)

    def _make_road(self) -> None:
        net = RoadNetwork()
        self.ends = [150, 80, 80, 150]
        c, s, n = LineType.CONTINUOUS_LINE, LineType.STRIPED, LineType.NONE
        y = [0, StraightLane.DEFAULT_WIDTH]
        line_type = [[c, s], [n, c]]
        line_type_merge = [[c, s], [n, s]]

        for i in range(2):
            net.add_lane("a", "b", StraightLane([0, y[i]], [sum(self.ends[:2]), y[i]], line_types=line_type[i]))
            net.add_lane("b", "c", StraightLane([sum(self.ends[:2]), y[i]], [sum(self.ends[:3]), y[i]], line_types=line_type_merge[i]))
            net.add_lane("c", "d", StraightLane([sum(self.ends[:3]), y[i]], [sum(self.ends), y[i]], line_types=line_type[i]))

        amplitude = 3.25
        ljk = StraightLane([0, 6.5 + 4 + 4], [self.ends[0], 6.5 + 4 + 4], line_types=[c, c], forbidden=True)
        lkb = SineLane(
            ljk.position(self.ends[0], -amplitude),
            ljk.position(sum(self.ends[:2]), -amplitude),
            amplitude,
            2 * np.pi / (2 * self.ends[1]),
            np.pi / 2,
            line_types=[c, c],
            forbidden=True,
        )
        lbc = StraightLane(
            lkb.position(self.ends[1], 0),
            lkb.position(self.ends[1], 0) + [self.ends[2], 0],
            line_types=[n, c],
            forbidden=True,
        )
        net.add_lane("j", "k", ljk)
        net.add_lane("k", "b", lkb)
        net.add_lane("b", "c", lbc)
        road = Road(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"])
        road.objects.append(Obstacle(road, lbc.position(self.ends[2], 0)))
        self.road = road

    def _make_vehicles(self, num_CAV=1, num_HDV=10) -> None:
        road = self.road
        other_vehicles_type = utils.class_from_path(self.config["other_vehicles_type"])
        self.controlled_vehicles = []

        ramp_lane = road.network.get_lane(("k", "b", 0))
        av_position = ramp_lane.position(40, 0.5)
        ego_vehicle = self.action_type.vehicle_class(road, av_position, speed=25)
        self.controlled_vehicles.append(ego_vehicle)
        road.vehicles.append(ego_vehicle)

        spawn_points = np.arange(100, 350, 12).tolist()
        np.random.shuffle(spawn_points)
        selected = np.random.choice(spawn_points, num_HDV, replace=False).tolist()

        speed_high = 23 if not self.config.get("aggressive_hdv", False) else 23 + self.config.get("aggressive_speed_bonus", 2.0)
        speeds = (np.random.rand(num_HDV) * 3 + 20).tolist()
        speeds = [min(v, speed_high) for v in speeds]
        if self.config.get("aggressive_hdv", False):
            speeds = [v + np.random.uniform(0.5, self.config.get("aggressive_speed_bonus", 2.0)) for v in speeds]

        half = num_HDV // 2
        for _ in range(half):
            pos = selected.pop(0)
            v = other_vehicles_type(road, road.network.get_lane(("a", "b", 0)).position(pos, 0), speed=speeds.pop(0))
            road.vehicles.append(v)
        for _ in range(num_HDV - half):
            pos = selected.pop(0)
            v = other_vehicles_type(road, road.network.get_lane(("a", "b", 1)).position(pos, 0), speed=speeds.pop(0))
            road.vehicles.append(v)

    def reset(self):
        super().reset()
        obs = self._get_closest_10_vehicle_observation()
        self.controlled_vehicles[0].last_speed_for_state = float(self.controlled_vehicles[0].speed)
        return self._apply_obs_noise(obs)


try:
    register(id="merge-pro-v0", entry_point=__name__ + ":MergeEnvPro")
except Exception:
    pass


class SafePenaltyWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, lambda_cost: float = 1.0):
        super().__init__(env)
        self.lambda_cost = lambda_cost

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        cost = 0.0
        cost += 1.0 * float(info.get("collision", 0))
        cost += 1.0 * float(info.get("out_of_bounds", 0))
        if info.get("min_ttc", 1e6) < self.env.config.get("ttc_safe_threshold", 2.0):
            cost += 0.5
        if info.get("min_gap", 1e6) < self.env.config.get("min_gap_safe_threshold", 8.0):
            cost += 0.5
        info["cost"] = float(cost)
        reward = float(reward - self.lambda_cost * cost)
        return obs, reward, done, info


class FixedInitialActionWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.episode_step = 0

    def reset(self, **kwargs):
        self.episode_step = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        forced_action = get_forced_initial_action(self.episode_step)
        exec_action = forced_action if forced_action is not None else np.asarray(action, dtype=np.float32)
        obs, reward, done, info = self.env.step(exec_action)
        if isinstance(info, dict):
            info["forced_initial_action"] = float(forced_action is not None)
            info["forced_action_step"] = float(self.episode_step + 1) if forced_action is not None else 0.0
        self.episode_step += 1
        return obs, reward, done, info


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, action_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.not_dones = np.zeros((capacity, 1), dtype=np.float32)

        self.td_errors = np.ones((capacity,), dtype=np.float32)
        self.reward_extremes = np.ones((capacity,), dtype=np.float32)
        self.action_volatility = np.ones((capacity,), dtype=np.float32)
        self.priorities = np.ones((capacity,), dtype=np.float32)
        self.replay_count = np.zeros((capacity,), dtype=np.float32)
        self.episode_step_index = np.zeros((capacity,), dtype=np.int32)
        # 为了让软掩码损失与论文完全一致，这里直接存储每条样本对应的精确动作上下界。
        self.bounds_min = np.full((capacity, action_dim), -1.0, dtype=np.float32)
        self.bounds_max = np.full((capacity, action_dim), 1.0, dtype=np.float32)

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        not_done: float,
        episode_step: int,
        bounds_min: Optional[np.ndarray] = None,
        bounds_max: Optional[np.ndarray] = None,
        td_init: float = 1.0,
        reward_extreme_init: float = 1.0,
        action_vol_init: float = 1.0,
    ) -> None:
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.not_dones[self.ptr] = not_done
        self.episode_step_index[self.ptr] = int(episode_step)
        if bounds_min is not None:
            self.bounds_min[self.ptr] = np.asarray(bounds_min, dtype=np.float32)
        else:
            self.bounds_min[self.ptr] = -1.0
        if bounds_max is not None:
            self.bounds_max[self.ptr] = np.asarray(bounds_max, dtype=np.float32)
        else:
            self.bounds_max[self.ptr] = 1.0
        self.td_errors[self.ptr] = max(float(td_init), 1e-6)
        self.reward_extremes[self.ptr] = max(float(reward_extreme_init), 1e-6)
        self.action_volatility[self.ptr] = max(float(action_vol_init), 1e-6)
        self.priorities[self.ptr] = max(max(td_init, reward_extreme_init, action_vol_init), 1e-6)
        self.replay_count[self.ptr] = 0.0

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _normalize_metric(self, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """
        使用论文中更一致的“稳健归一化”思想：
        先取当前有效样本的中位数和 MAD（median absolute deviation），
        再将偏离程度映射为非负分数。
        这样比简单的 min-max 归一化更不容易被极端值主导。
        """
        out = np.zeros_like(arr, dtype=np.float32)
        if self.size == 0:
            return out
        valid = np.abs(arr[: self.size]).astype(np.float32)
        med = float(np.median(valid))
        mad = float(np.median(np.abs(valid - med)))
        if mad < eps:
            out[: self.size] = 1.0
            return out
        out[: self.size] = np.abs(valid - med) / (mad + eps)
        return out

    def recompute_joint_priorities(self, scheme: str, alpha: float, progress: float, use_count_penalty: bool = False,
                                   w_td: float = 0.50, w_re: float = 0.20, w_av: float = 0.30,
                                   eps_priority: float = 1e-6, count_penalty_xi: float = 0.5) -> None:
        if self.size == 0:
            return
        if scheme == "uniform":
            self.priorities[: self.size] = 1.0
            return

        td_norm = self._normalize_metric(np.abs(self.td_errors))[: self.size]
        re_norm = self._normalize_metric(np.abs(self.reward_extremes))[: self.size]
        av_norm = self._normalize_metric(np.abs(self.action_volatility))[: self.size]

        if scheme == "per":
            joint = td_norm + eps_priority
        elif scheme == "joint":
            joint = w_td * td_norm + w_re * re_norm + w_av * av_norm + eps_priority
        else:
            raise ValueError(f"Unknown sampling scheme: {scheme}")

        if use_count_penalty:
            penalty = 1.0 / np.power(1.0 + self.replay_count[: self.size], count_penalty_xi)
            joint = joint * penalty

        self.priorities[: self.size] = np.power(joint, alpha).astype(np.float32)

    def sample(self, batch_size: int, beta: float, scheme: str) -> Dict[str, torch.Tensor]:
        assert self.size > 0, "Replay buffer is empty."
        batch_size = min(batch_size, self.size)
        if scheme == "uniform":
            probs = np.ones((self.size,), dtype=np.float32) / self.size
        else:
            pri = self.priorities[: self.size].copy()
            pri = np.maximum(pri, 1e-6)
            probs = pri / np.sum(pri)

        indices = np.random.choice(self.size, batch_size, p=probs, replace=False if self.size >= batch_size else True)
        weights = np.power(self.size * probs[indices], -beta)
        weights = weights / (weights.max() + 1e-6)
        self.replay_count[indices] += 1.0

        batch = {
            "states": torch.tensor(self.states[indices], dtype=torch.float32, device=self.device),
            "actions": torch.tensor(self.actions[indices], dtype=torch.float32, device=self.device),
            "rewards": torch.tensor(self.rewards[indices], dtype=torch.float32, device=self.device),
            "next_states": torch.tensor(self.next_states[indices], dtype=torch.float32, device=self.device),
            "not_dones": torch.tensor(self.not_dones[indices], dtype=torch.float32, device=self.device),
            "bounds_min": torch.tensor(self.bounds_min[indices], dtype=torch.float32, device=self.device),
            "bounds_max": torch.tensor(self.bounds_max[indices], dtype=torch.float32, device=self.device),
            "weights": torch.tensor(weights.reshape(-1, 1), dtype=torch.float32, device=self.device),
            "indices": indices,
        }
        return batch

    def update_td_errors(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        self.td_errors[indices] = np.abs(td_errors).astype(np.float32) + 1e-6

    def update_reward_extremes(self, center_index: int, reward: float, radius: int = 3) -> None:
        if self.size <= 0:
            return
        magnitude = abs(float(reward))
        if magnitude < 1.0:
            magnitude *= 0.2
        for offset in range(-radius, radius + 1):
            idx = (center_index + offset) % self.capacity
            decay = math.exp(-abs(offset))
            self.reward_extremes[idx] = max(self.reward_extremes[idx], magnitude * decay + 1e-6)

    def update_action_volatility(self, index: int, action: np.ndarray, prev_action: Optional[np.ndarray],
                                 correction_norm: float = 0.0, correction_kappa: float = 1.0) -> float:
        if prev_action is None:
            delta = float(np.linalg.norm(action))
        else:
            delta = float(np.linalg.norm(np.asarray(action) - np.asarray(prev_action)))
        # Paper action mutation intensity: ||a_i-a_{i-1}||_2 + kappa ||a_raw-a_safe||_2.
        vol = delta + float(correction_kappa) * float(correction_norm)
        self.action_volatility[index] = max(vol, 1e-6)
        return vol

    def periodic_refresh(self, refresh_size: int, scheme: str, alpha: float, progress: float,
                         w_td: float = 0.50, w_re: float = 0.20, w_av: float = 0.30,
                         eps_priority: float = 1e-6) -> None:
        """
        周期性刷新部分样本优先级。
        注意：这里也使用与主优先级计算一致的稳健归一化，避免与论文设定不一致。
        """
        if self.size == 0 or scheme == "uniform":
            return
        refresh_size = min(refresh_size, self.size)
        idx = np.random.choice(self.size, refresh_size, replace=False)

        td = np.abs(self.td_errors[idx]).astype(np.float32)
        re = np.abs(self.reward_extremes[idx]).astype(np.float32)
        av = np.abs(self.action_volatility[idx]).astype(np.float32)

        def robust_norm(x: np.ndarray) -> np.ndarray:
            med = float(np.median(x))
            mad = float(np.median(np.abs(x - med)))
            if mad < 1e-6:
                return np.ones_like(x, dtype=np.float32)
            return np.abs(x - med) / (mad + 1e-6)

        td = robust_norm(td)
        re = robust_norm(re)
        av = robust_norm(av)

        if scheme == "per":
            joint = td + eps_priority
        else:
            joint = w_td * td + w_re * re + w_av * av + eps_priority
        self.priorities[idx] = np.power(joint, alpha).astype(np.float32)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        device = t.device
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=device).float() / max(half - 1, 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.proj(emb)


class DiffusionActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, time_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.action_dim = action_dim
        self.time_emb = TimeEmbedding(time_dim)
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor, action_noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        x = torch.cat([state, action_noisy, te], dim=-1)
        return self.net(x)


class TwinQCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q1 = build_mlp(state_dim + action_dim, [hidden_dim, hidden_dim], 1, activation=nn.ReLU)
        self.q2 = build_mlp(state_dim + action_dim, [hidden_dim, hidden_dim], 1, activation=nn.ReLU)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)

    def q_min(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


class DiffusionScheduler:
    def __init__(self, n_timesteps: int, device: torch.device, beta_schedule: str = "cosine"):
        self.n_timesteps = int(n_timesteps)
        self.device = device
        if beta_schedule == "linear":
            betas = torch.linspace(1e-4, 2e-2, n_timesteps, device=device)
        else:
            steps = n_timesteps + 1
            x = torch.linspace(0, n_timesteps, steps, device=device)
            alphas_cumprod = torch.cos(((x / n_timesteps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clip(betas, 1e-5, 0.999)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a_bar = self.alpha_bars[t].view(-1, 1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise

    def ddim_step(self, xt: torch.Tensor, t: int, t_prev: int, eps_theta: torch.Tensor, eta: float = 0.0) -> torch.Tensor:
        a_bar_t = self.alpha_bars[t]
        if t_prev < 0:
            a_bar_prev = torch.tensor(1.0, device=xt.device)
        else:
            a_bar_prev = self.alpha_bars[t_prev]

        x0_pred = (xt - torch.sqrt(1.0 - a_bar_t) * eps_theta) / (torch.sqrt(a_bar_t) + 1e-8)
        x0_pred = torch.clamp(x0_pred, -1.5, 1.5)

        sigma = eta * torch.sqrt((1 - a_bar_prev) / (1 - a_bar_t) * (1 - a_bar_t / (a_bar_prev + 1e-8)))
        dir_xt = torch.sqrt(torch.clamp(1.0 - a_bar_prev - sigma ** 2, min=0.0)) * eps_theta
        noise = torch.randn_like(xt) if eta > 0 else torch.zeros_like(xt)
        x_prev = torch.sqrt(a_bar_prev) * x0_pred + dir_xt + sigma * noise
        return x_prev


@dataclass
class AgentConfig:
    state_dim: int
    action_dim: int
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 1_000_000
    n_timesteps: int = 100
    eta: float = 0.03
    beta_schedule: str = "cosine"
    device: str = "cuda:0"

    # ===== 论文中的三大模块总开关 =====
    sampling_scheme: str = "joint"
    use_adaptive_diffusion: bool = True
    use_soft_mask: bool = True
    use_hard_mask: bool = True
    use_count_penalty: bool = True

    # ===== DDIM 步数配置 =====
    ddim_k_fixed: int = 10
    ddim_k_sparse: int = 2
    ddim_k_moderate: int = 6
    ddim_k_dense: int = 12

    # ===== 优化相关 =====
    policy_update_delay: int = 2
    actor_q_weight: float = 0.10
    soft_mask_weight: float = 5.0

    # ===== 论文里的“双驱动软掩码”附加参数 =====
    safe_bce_weight: float = 1.0
    safe_gap_weight: float = 1.0
    safe_kappa: float = 10.0
    dual_lr: float = 1e-3
    dual_target: float = 0.10
    dual_init: float = 1.0

    # ===== 与论文中的联合优先级公式保持一致：使用固定权重 =====
    replay_w_td: float = 0.50
    replay_w_re: float = 0.20
    replay_w_av: float = 0.30
    replay_eps: float = 1e-6
    replay_xi: float = 0.50
    replay_correction_kappa: float = 1.0

    # ===== 多准则优先回放 =====
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    refresh_interval: int = 1000
    refresh_size: int = 1024
    target_noise_clip: float = 0.0


class PASDIMPOAgent:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.scheduler = DiffusionScheduler(cfg.n_timesteps, self.device, cfg.beta_schedule)

        self.actor = DiffusionActor(cfg.state_dim, cfg.action_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic = TwinQCritic(cfg.state_dim, cfg.action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.replay = PrioritizedReplayBuffer(cfg.buffer_size, cfg.state_dim, cfg.action_dim, self.device)
        self.total_updates = 0
        # 对偶变量：用于按照论文中的方式自适应调节安全损失强度
        self.lambda_safe = float(cfg.dual_init)

    def _choose_ddim_steps(self, env: MergeEnvPro) -> int:
        if not self.cfg.use_adaptive_diffusion:
            return self.cfg.ddim_k_fixed
        level = env.get_density_level()
        if level == 0:
            return self.cfg.ddim_k_sparse
        elif level == 1:
            return self.cfg.ddim_k_moderate
        return self.cfg.ddim_k_dense

    def _build_ddim_schedule(self, k_steps: int) -> List[int]:
        k_steps = max(1, min(k_steps, self.cfg.n_timesteps))
        timesteps = np.linspace(self.cfg.n_timesteps - 1, 0, num=k_steps, dtype=np.int64).tolist()
        return timesteps

    @torch.no_grad()
    def sample_raw_action(self, state_np: np.ndarray, env: MergeEnvPro, eval_mode: bool = False) -> Tuple[np.ndarray, Dict[str, float]]:
        state = torch.tensor(state_np.reshape(1, -1), dtype=torch.float32, device=self.device)
        x = torch.randn((1, self.cfg.action_dim), device=self.device)
        k_steps = self._choose_ddim_steps(env)
        schedule = self._build_ddim_schedule(k_steps)

        for i, t in enumerate(schedule):
            t_tensor = torch.tensor([t], dtype=torch.long, device=self.device)
            eps = self.actor(state, x, t_tensor)
            t_prev = schedule[i + 1] if i + 1 < len(schedule) else -1
            x = self.scheduler.ddim_step(x, t, t_prev, eps, eta=self.cfg.eta)

        action_raw = torch.tanh(x).detach().cpu().numpy().reshape(-1).astype(np.float32)
        info = {"ddim_steps": float(k_steps)}
        return action_raw, info

    @torch.no_grad()
    def select_action(self, state_np: np.ndarray, env: MergeEnvPro, eval_mode: bool = False) -> Tuple[np.ndarray, Dict[str, float]]:
        raw, info = self.sample_raw_action(state_np, env, eval_mode=eval_mode)
        info["raw_action_0"] = float(raw[0])
        info["raw_action_1"] = float(raw[1])

        if self.cfg.use_hard_mask:
            action, mask_info = env.safety_filter(raw)
            info.update(mask_info)
        else:
            action = raw.copy().astype(np.float32)
            info.update({
                "raw_violation": 0.0,
                "correction_norm": 0.0,
                "front_gap": 0.0,
                "rear_gap": 0.0,
                "remaining_distance": 0.0,
                "ego_speed": 0.0,
            })
        action = np.clip(action, -1.0, 1.0).astype(np.float32)
        return action, info

    def append_transition(self, state, action, reward, next_state, done, episode_step, prev_action=None,
                          bounds_min=None, bounds_max=None, correction_norm: float = 0.0):
        state = flatten_obs(state)
        next_state = flatten_obs(next_state)
        not_done = 0.0 if done else 1.0
        reward_extreme_init = abs(float(reward))
        action_delta = np.linalg.norm(action - prev_action) if prev_action is not None else np.linalg.norm(action)
        # Paper action mutation: ||a_i-a_{i-1}||_2 + kappa ||a_raw-a_safe||_2
        action_vol_init = float(action_delta + self.cfg.replay_correction_kappa * float(correction_norm))
        self.replay.add(
            state=state,
            action=np.asarray(action, dtype=np.float32),
            reward=float(reward),
            next_state=next_state,
            not_done=float(not_done),
            episode_step=episode_step,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            td_init=1.0,
            reward_extreme_init=reward_extreme_init,
            action_vol_init=action_vol_init,
        )
        center_index = (self.replay.ptr - 1) % self.replay.capacity
        self.replay.update_reward_extremes(center_index, reward, radius=3)
        self.replay.update_action_volatility(center_index, np.asarray(action), prev_action, correction_norm=correction_norm,
                                             correction_kappa=self.cfg.replay_correction_kappa)


    def _compute_soft_safe_loss(self, a_gen: torch.Tensor, bounds_min: torch.Tensor, bounds_max: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        严格按论文中的软约束双驱动动作掩码实现：
        1. 运行时安全动作：a_safe = Pi_A_s(a_raw)，在盒约束下就是 clip；
        2. 训练时安全损失：L_safe = lambda_bce * L_bce + lambda_gap * ||a_raw - a_safe||_2^2；
        3. BCE 项逐维定义为 -log(1 - p^-_j) - log(1 - p^+_j)；
        4. 对偶变量按 lambda_{t+1} = [lambda_t + eta_lambda (g_t - g_bar)]_+ 更新；
        5. g_t 采用当前 batch 的真实坐标违约率均值。

        这里直接使用交互时存入回放池的精确边界，不再从扁平观测近似恢复。
        """
        amin = bounds_min
        amax = bounds_max
        kappa = float(self.cfg.safe_kappa)

        lower_prob = torch.sigmoid(kappa * (amin - a_gen))
        upper_prob = torch.sigmoid(kappa * (a_gen - amax))
        bce_per_coord = -torch.log(1.0 - lower_prob + 1e-6) - torch.log(1.0 - upper_prob + 1e-6)
        bce_term = bce_per_coord.sum(dim=1).mean()

        a_safe = torch.clamp(a_gen, min=amin, max=amax)
        gap_term = ((a_gen - a_safe) ** 2).sum(dim=1).mean()

        raw_violation = ((a_gen < amin) | (a_gen > amax)).float()
        violation_intensity = raw_violation.mean().detach()
        self.lambda_safe = max(0.0, float(self.lambda_safe + self.cfg.dual_lr * (float(violation_intensity) - self.cfg.dual_target)))

        total_safe = self.lambda_safe * (
            self.cfg.safe_bce_weight * bce_term + self.cfg.safe_gap_weight * gap_term
        )
        aux = {
            "safe_bce_loss": float(bce_term.detach().item()),
            "safe_gap_loss": float(gap_term.detach().item()),
            "lambda_safe": float(self.lambda_safe),
            "violation_intensity": float(violation_intensity.item()),
        }
        return total_safe, aux

    def train_step(self, global_step: int, max_steps: int, writer: Optional[SummaryWriter] = None) -> Dict[str, float]:
        if self.replay.size < self.cfg.batch_size:
            return {}

        progress = float(global_step) / max(float(max_steps), 1.0)
        beta = linear_schedule(self.cfg.per_beta_start, self.cfg.per_beta_end, progress)
        self.replay.recompute_joint_priorities(
            scheme=self.cfg.sampling_scheme,
            alpha=self.cfg.per_alpha,
            progress=progress,
            use_count_penalty=self.cfg.use_count_penalty,
            w_td=self.cfg.replay_w_td,
            w_re=self.cfg.replay_w_re,
            w_av=self.cfg.replay_w_av,
            eps_priority=self.cfg.replay_eps,
            count_penalty_xi=self.cfg.replay_xi,
        )
        batch = self.replay.sample(self.cfg.batch_size, beta, self.cfg.sampling_scheme)
        s = batch["states"]
        a = batch["actions"]
        r = batch["rewards"]
        ns = batch["next_states"]
        nd = batch["not_dones"]
        bounds_min = batch["bounds_min"]
        bounds_max = batch["bounds_max"]
        w = batch["weights"]
        indices = batch["indices"]

        with torch.no_grad():
            noise = torch.randn_like(a)
            t0 = torch.zeros((a.shape[0],), dtype=torch.long, device=self.device)
            a_next = torch.tanh(self.actor_target(ns, noise, t0))
            target_q = self.critic_target.q_min(ns, a_next)
            y = r + self.cfg.gamma * nd * target_q

        q1, q2 = self.critic(s, a)
        td1 = y - q1
        td2 = y - q2
        critic_loss = (w * (td1.pow(2) + td2.pow(2))).mean()

        self.critic_optim.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.critic_optim.step()

        td_errors_np = 0.5 * (torch.abs(td1) + torch.abs(td2)).detach().cpu().numpy().reshape(-1)
        self.replay.update_td_errors(indices, td_errors_np)

        actor_loss = torch.tensor(0.0, device=self.device)
        q_guidance = torch.tensor(0.0, device=self.device)
        diffusion_loss = torch.tensor(0.0, device=self.device)
        soft_mask_loss = torch.tensor(0.0, device=self.device)

        if self.total_updates % self.cfg.policy_update_delay == 0:
            bs = s.shape[0]
            t = torch.randint(0, self.cfg.n_timesteps, (bs,), device=self.device)
            noise = torch.randn_like(a)
            a_noisy = self.scheduler.q_sample(a, t, noise)
            eps_pred = self.actor(s, a_noisy, t)
            diffusion_loss = (w * (eps_pred - noise).pow(2).mean(dim=-1, keepdim=True)).mean()

            zero_t = torch.zeros((bs,), dtype=torch.long, device=self.device)
            a_gen = torch.tanh(self.actor(s, torch.randn_like(a), zero_t))
            q_guidance = -self.critic.q_min(s, a_gen).mean()

            safe_aux_logs = {
                "safe_bce_loss": 0.0,
                "safe_gap_loss": 0.0,
                "lambda_safe": float(self.lambda_safe),
                "violation_intensity": 0.0,
            }
            if self.cfg.use_soft_mask:
                soft_mask_loss, safe_aux_logs = self._compute_soft_safe_loss(a_gen, bounds_min, bounds_max)

            actor_loss = diffusion_loss + self.cfg.actor_q_weight * q_guidance + self.cfg.soft_mask_weight * soft_mask_loss

            self.actor_optim.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
            self.actor_optim.step()

            soft_update(self.actor_target, self.actor, self.cfg.tau)

        soft_update(self.critic_target, self.critic, self.cfg.tau)
        self.total_updates += 1

        if self.cfg.sampling_scheme != "uniform" and global_step % self.cfg.refresh_interval == 0:
            self.replay.periodic_refresh(
                self.cfg.refresh_size, self.cfg.sampling_scheme, self.cfg.per_alpha, progress,
                w_td=self.cfg.replay_w_td, w_re=self.cfg.replay_w_re, w_av=self.cfg.replay_w_av,
                eps_priority=self.cfg.replay_eps,
            )

        logs = {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()) if torch.is_tensor(actor_loss) else 0.0,
            "diffusion_loss": float(diffusion_loss.item()) if torch.is_tensor(diffusion_loss) else 0.0,
            "q_guidance": float(q_guidance.item()) if torch.is_tensor(q_guidance) else 0.0,
            "soft_mask_loss": float(soft_mask_loss.item()) if torch.is_tensor(soft_mask_loss) else 0.0,
            "avg_td_error": float(td_errors_np.mean()),
            "per_beta": float(beta),
            "lambda_safe": float(self.lambda_safe),
        }
        if 'safe_aux_logs' in locals():
            logs.update(safe_aux_logs)

        if writer is not None:
            for k, v in logs.items():
                writer.add_scalar(f"train/{k}", v, global_step)
        return logs

    def save(self, path: str) -> None:
        ckpt = {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "cfg": self.cfg.__dict__,
            "total_updates": self.total_updates,
        }
        torch.save(ckpt, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.actor_target.load_state_dict(ckpt["actor_target"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_optim.load_state_dict(ckpt["actor_optim"])
        self.critic_optim.load_state_dict(ckpt["critic_optim"])
        self.total_updates = ckpt.get("total_updates", 0)


# Backward-compatible alias for older command lines/checkpoints.
AMDIMPOProAgent = PASDIMPOAgent

def build_agent_config(algo: str, state_dim: int, action_dim: int, args) -> AgentConfig:
    algo = algo.lower()
    cfg = AgentConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        gamma=args.gamma,
        tau=args.tau,
        actor_lr=args.diffusion_lr,
        critic_lr=args.critic_lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        n_timesteps=args.n_timesteps,
        eta=args.eta,
        beta_schedule=args.beta_schedule,
        device=args.device,
        ddim_k_fixed=args.ddim_k_fixed,
        ddim_k_sparse=args.ddim_k_sparse,
        ddim_k_moderate=args.ddim_k_moderate,
        ddim_k_dense=args.ddim_k_dense,
        actor_q_weight=args.actor_q_weight,
        soft_mask_weight=args.soft_mask_weight,
        per_alpha=args.per_alpha,
        per_beta_start=args.per_beta_start,
        per_beta_end=args.per_beta_end,
        refresh_interval=args.refresh_interval,
        refresh_size=args.refresh_size,
        use_count_penalty=args.use_count_penalty,
        safe_bce_weight=args.safe_bce_weight,
        safe_gap_weight=args.safe_gap_weight,
        safe_kappa=args.safe_kappa,
        dual_lr=args.dual_lr,
        dual_target=args.dual_target,
        dual_init=args.dual_init,
        replay_w_td=args.replay_w_td,
        replay_w_re=args.replay_w_re,
        replay_w_av=args.replay_w_av,
        replay_eps=args.replay_eps,
        replay_xi=args.replay_xi,
        replay_correction_kappa=args.replay_correction_kappa,
    )

    if algo == "dipo":
        cfg.sampling_scheme = "uniform"
        cfg.use_adaptive_diffusion = False
        cfg.use_soft_mask = False
        cfg.use_hard_mask = False
    elif algo == "am_dimpo":
        cfg.sampling_scheme = "uniform"
        cfg.use_adaptive_diffusion = False
        cfg.use_soft_mask = False
        cfg.use_hard_mask = True
    elif algo in ["am_dimpo_pro", "pas_dimpo"]:
        cfg.sampling_scheme = "joint"
        cfg.use_adaptive_diffusion = True
        cfg.use_soft_mask = True
        cfg.use_hard_mask = True
    else:
        cfg.sampling_scheme = "joint"
        cfg.use_adaptive_diffusion = True
        cfg.use_soft_mask = True
        cfg.use_hard_mask = True
    return cfg


class EpisodeMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.rewards = []
        self.min_ttc = 1e6
        self.min_gap = 1e6
        self.decision_times = []
        self.mask_corrections = []
        self.raw_violations = []
        self.raw_actions = []
        self.safe_actions = []
        self.success = 0
        self.collision = 0
        self.out_of_bounds = 0
        self.merge_time = 0

    def update(self, reward, info, raw_action=None, safe_action=None, decision_time_ms=None):
        self.rewards.append(float(reward))
        self.min_ttc = min(self.min_ttc, float(info.get("min_ttc", 1e6)))
        self.min_gap = min(self.min_gap, float(info.get("min_gap", 1e6)))
        self.success = max(self.success, int(info.get("merge_finished", 0)))
        self.collision = max(self.collision, int(info.get("collision", 0)))
        self.out_of_bounds = max(self.out_of_bounds, int(info.get("out_of_bounds", 0)))
        if decision_time_ms is not None:
            self.decision_times.append(float(decision_time_ms))
        self.mask_corrections.append(float(info.get("correction_norm", 0.0)))
        self.raw_violations.append(float(info.get("raw_violation", 0.0)))
        if raw_action is not None:
            self.raw_actions.append(np.asarray(raw_action, dtype=np.float32))
        if safe_action is not None:
            self.safe_actions.append(np.asarray(safe_action, dtype=np.float32))

    def finalize(self, episode_steps: int) -> Dict[str, float]:
        self.merge_time = episode_steps
        jerk = 0.0
        steer_rate = 0.0
        if len(self.safe_actions) >= 3:
            safe = np.stack(self.safe_actions, axis=0)
            jerk = float(np.mean(np.abs(np.diff(safe[:, 0], n=2)))) if safe.shape[0] >= 3 else 0.0
            steer_rate = float(np.mean(np.abs(np.diff(safe[:, 1])))) if safe.shape[0] >= 2 else 0.0
        return {
            "episode_reward": float(np.sum(self.rewards)),
            "success": float(self.success),
            "collision": float(self.collision),
            "out_of_bounds": float(self.out_of_bounds),
            "min_ttc": float(self.min_ttc),
            "min_gap": float(self.min_gap),
            "avg_decision_time_ms": float(np.mean(self.decision_times)) if self.decision_times else 0.0,
            "merge_time_steps": float(self.merge_time),
            "avg_correction_norm": float(np.mean(self.mask_corrections)) if self.mask_corrections else 0.0,
            "raw_action_violation_rate": float(np.mean(self.raw_violations)) if self.raw_violations else 0.0,
            "jerk": jerk,
            "steering_rate": steer_rate,
        }


def aggregate_eval(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    keys = metrics_list[0].keys()
    return {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}


class PPOInfoWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        if done:
            info["episode_success"] = info.get("merge_finished", 0)
            info["episode_collision"] = info.get("collision", 0)
        return obs, reward, done, info


def make_env_for_sb3(args, traffic_density: int, obs_noise_std: float, aggressive_hdv: bool, safe_wrapper: bool = False):
    def _thunk():
        env = gym.make("merge-pro-v0")
        env.configure({
            "traffic_density": traffic_density,
            "obs_noise_std": obs_noise_std,
            "aggressive_hdv": aggressive_hdv,
            "completion_x": args.completion_x,
            "ttc_reward_weight": args.ttc_reward_weight,
            "duration_penalty_weight": args.duration_penalty_weight,
            "mainline_stability_weight": args.mainline_stability_weight,
        })
        env = FixedInitialActionWrapper(env)
        env = PPOInfoWrapper(env)
        if safe_wrapper:
            env = SafePenaltyWrapper(env, lambda_cost=args.safe_ppo_lambda)
        env = Monitor(env)
        return env
    return _thunk


class PeriodicSaveAndVideoCallback(BaseCallback):
    def __init__(self, args, algo_name: str, safe_flag: bool, verbose: int = 1):
        super().__init__(verbose)
        self.args = args
        self.algo_name = algo_name
        self.safe_flag = safe_flag
        self.base_dir = os.path.join(args.base_dir, args.experiment_name)
        self.models_dir = os.path.join(self.base_dir, "models")
        self.videos_dir = os.path.join(self.base_dir, "videos")
        ensure_dir(self.models_dir)
        ensure_dir(self.videos_dir)

    def _on_step(self) -> bool:
        if self.args.save_interval > 0 and self.num_timesteps > 0 and self.num_timesteps % self.args.save_interval == 0:
            save_path = os.path.join(self.models_dir, f"{self.algo_name}_step{self.num_timesteps}.zip")
            self.model.save(save_path)
            print(f"[{self.algo_name}] 已按步保存权重: {save_path}")

        if (self.args.record_training_video and self.args.video_interval > 0 and self.num_timesteps > 0
                and self.num_timesteps % self.args.video_interval == 0):
            self._record_eval_videos()
        return True

    def _record_eval_videos(self) -> None:
        video_dir = os.path.join(self.videos_dir, f"train_step_{self.num_timesteps}")
        ensure_dir(video_dir)

        env = gym.make("merge-pro-v0")
        env.configure({
            "traffic_density": self.args.traffic_density,
            "obs_noise_std": self.args.obs_noise_std,
            "aggressive_hdv": self.args.aggressive_hdv,
            "completion_x": self.args.completion_x,
            "ttc_reward_weight": self.args.ttc_reward_weight,
            "duration_penalty_weight": self.args.duration_penalty_weight,
            "mainline_stability_weight": self.args.mainline_stability_weight,
            "show_trajectories": True,
            "render_agent_indicators": True,
        })
        if self.safe_flag:
            env = SafePenaltyWrapper(env, lambda_cost=self.args.safe_ppo_lambda)
        env = RecordVideo(
            env,
            video_folder=video_dir,
            episode_trigger=lambda episode_id: True,
            name_prefix=f"{self.algo_name}_train_step_{self.num_timesteps}"
        )

        for _ in range(self.args.video_episodes):
            obs = env.reset()
            done = False
            step_idx = 0
            while not done and step_idx < self.args.max_steps_per_episode:
                action, _ = self.model.predict(obs, deterministic=True)
                forced_action = get_forced_initial_action(step_idx)
                exec_action = forced_action if forced_action is not None else np.asarray(action, dtype=np.float32)
                obs, _, done, _ = env.step(exec_action)
                step_idx += 1
        env.close()
        print(f"[{self.algo_name}] 已录制 {self.args.video_episodes} 回合训练视频: {video_dir}")


def run_ppo_train(args, algo_name: str):
    safe_flag = (algo_name == "safe_ppo")
    base_dir = os.path.join(args.base_dir, args.experiment_name)
    ensure_dir(base_dir)
    ensure_dir(os.path.join(base_dir, "models"))
    ensure_dir(os.path.join(base_dir, "logs"))
    ensure_dir(os.path.join(base_dir, "videos"))

    env = DummyVecEnv([
        make_env_for_sb3(args, args.traffic_density, args.obs_noise_std, args.aggressive_hdv, safe_wrapper=safe_flag)
    ])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.ppo_lr,
        n_steps=args.ppo_n_steps,
        batch_size=args.ppo_batch_size,
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=os.path.join(base_dir, "logs"),
        verbose=1,
        seed=args.seed,
        device=args.device if torch.cuda.is_available() else "cpu",
    )
    callback = PeriodicSaveAndVideoCallback(args=args, algo_name=algo_name, safe_flag=safe_flag, verbose=1)
    model.learn(total_timesteps=args.num_steps, tb_log_name=algo_name, callback=callback)
    save_path = os.path.join(base_dir, "models", f"{algo_name}_final.zip")
    model.save(save_path)
    print(f"[{algo_name}] 模型已保存: {save_path}")


def run_ppo_eval(args, algo_name: str):
    safe_flag = (algo_name == "safe_ppo")
    base_dir = os.path.join(args.base_dir, args.experiment_name)
    model_path = os.path.join(base_dir, "models", f"{algo_name}_final.zip")
    env = gym.make("merge-pro-v0")
    env.configure({
        "traffic_density": args.traffic_density,
        "obs_noise_std": args.obs_noise_std,
        "aggressive_hdv": args.aggressive_hdv,
        "completion_x": args.completion_x,
        "ttc_reward_weight": args.ttc_reward_weight,
        "duration_penalty_weight": args.duration_penalty_weight,
        "mainline_stability_weight": args.mainline_stability_weight,
    })
    if safe_flag:
        env = SafePenaltyWrapper(env, lambda_cost=args.safe_ppo_lambda)
    if args.record_video:
        video_dir = os.path.join(base_dir, "videos", f"eval_{current_time_str()}")
        ensure_dir(video_dir)
        env = RecordVideo(env, video_folder=video_dir, episode_trigger=lambda episode_id: True, name_prefix=f"{algo_name}_eval")
    model = PPO.load(model_path, device=args.device if torch.cuda.is_available() else "cpu")

    results = []
    eval_episodes = args.video_episodes if args.record_video else args.eval_episodes
    for _ in range(eval_episodes):
        obs = env.reset()
        done = False
        metrics = EpisodeMetrics()
        step_idx = 0
        while not done and step_idx < args.max_steps_per_episode:
            t0 = time.perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            dt = (time.perf_counter() - t0) * 1000.0
            forced_action = get_forced_initial_action(step_idx)
            exec_action = forced_action if forced_action is not None else np.asarray(action, dtype=np.float32)
            next_obs, reward, done, info = env.step(exec_action)
            metrics.update(reward, info, raw_action=np.asarray(exec_action), safe_action=np.asarray(exec_action), decision_time_ms=dt)
            obs = next_obs
            step_idx += 1
        results.append(metrics.finalize(step_idx))
    out = aggregate_eval(results)
    print(json.dumps(out, indent=2, ensure_ascii=False))


def create_run_dirs(base_dir: str, experiment_name: str) -> Dict[str, str]:
    run_dir = os.path.join(base_dir, experiment_name)
    dirs = {
        "base": run_dir,
        "logs": os.path.join(run_dir, "logs"),
        "models": os.path.join(run_dir, "models"),
        "videos": os.path.join(run_dir, "videos"),
        "results": os.path.join(run_dir, "results"),
    }
    for p in dirs.values():
        ensure_dir(p)
    return dirs


def train_diffusion_algo(args):
    dirs = create_run_dirs(args.base_dir, args.experiment_name)
    writer = SummaryWriter(dirs["logs"])

    def maybe_record_training_video(current_step: int):
        if not args.record_training_video:
            return
        if args.video_interval <= 0:
            return
        if current_step <= 0 or current_step % args.video_interval != 0:
            return
        video_stats = evaluate_diffusion_algo(
            args,
            agent,
            env_config={
                "traffic_density": args.traffic_density,
                "obs_noise_std": args.obs_noise_std,
                "aggressive_hdv": args.aggressive_hdv,
                "completion_x": args.completion_x,
                "ttc_reward_weight": args.ttc_reward_weight,
                "duration_penalty_weight": args.duration_penalty_weight,
                "mainline_stability_weight": args.mainline_stability_weight,
            },
            record_video=True,
            eval_episodes=args.video_episodes,
            video_tag=f"train_step_{current_step}"
        )
        print(f"[TrainVideo @ {current_step}] {json.dumps(video_stats, ensure_ascii=False)}")
        for k, v in video_stats.items():
            writer.add_scalar(f"train_video/{k}", v, current_step)

    env = gym.make("merge-pro-v0")
    env.configure({
        "traffic_density": args.traffic_density,
        "obs_noise_std": args.obs_noise_std,
        "aggressive_hdv": args.aggressive_hdv,
        "completion_x": args.completion_x,
        "ttc_reward_weight": args.ttc_reward_weight,
        "duration_penalty_weight": args.duration_penalty_weight,
        "mainline_stability_weight": args.mainline_stability_weight,
        "show_trajectories": True,
        "render_agent_indicators": True,
    })

    state_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    cfg = build_agent_config(args.algo, state_dim, action_dim, args)
    agent = PASDIMPOAgent(cfg)

    total_steps = 0
    total_episodes = 0
    best_eval_score = -1e18

    if args.resume and args.resume_path:
        agent.load(args.resume_path)
        print(f"已从检查点恢复: {args.resume_path}")

    while total_steps < args.num_steps:
        obs = env.reset()
        obs = flatten_obs(obs)
        done = False
        episode_steps = 0
        prev_action = None
        metrics = EpisodeMetrics()

        while not done and episode_steps < args.max_steps_per_episode and total_steps < args.num_steps:
            forced_action = get_forced_initial_action(episode_steps)
            if forced_action is not None:
                action = forced_action.astype(np.float32)
                raw_action = forced_action.astype(np.float32)
                decision_ms = 0.0
                info_action = {
                    "ddim_steps": 0.0,
                    "forced_initial_action": 1.0,
                    "forced_action_step": float(episode_steps + 1),
                    "raw_action_0": float(raw_action[0]),
                    "raw_action_1": float(raw_action[1]),
                }
                if cfg.use_hard_mask:
                    action, mask_info = env.safety_filter(raw_action)
                else:
                    mask_info = {"raw_violation": 0.0, "correction_norm": 0.0,
                                 "amin_0": -1.0, "amin_1": -1.0, "amax_0": 1.0, "amax_1": 1.0}
                mask_info.update({
                    "forced_initial_action": 1.0,
                    "forced_action_step": float(episode_steps + 1),
                })
            elif total_steps < args.start_steps:
                raw_action = env.action_space.sample().astype(np.float32)
                if cfg.use_hard_mask:
                    action, mask_info = env.safety_filter(raw_action)
                else:
                    action = raw_action.copy()
                    mask_info = {"raw_violation": 0.0, "correction_norm": 0.0, "amin_0": -1.0, "amin_1": -1.0, "amax_0": 1.0, "amax_1": 1.0}
                decision_ms = 0.0
                info_action = {"ddim_steps": 0.0}
            else:
                t0 = time.perf_counter()
                action, info_action = agent.select_action(obs, env, eval_mode=False)
                decision_ms = (time.perf_counter() - t0) * 1000.0
                raw_action = np.array([info_action.get("raw_action_0", action[0]), info_action.get("raw_action_1", action[1])], dtype=np.float32)
                mask_info = info_action

            next_obs, reward, done, info = env.step(action)
            next_obs = flatten_obs(next_obs)

            merged_info = {}
            merged_info.update(info)
            merged_info.update(mask_info)
            metrics.update(reward, merged_info, raw_action=raw_action, safe_action=action, decision_time_ms=decision_ms)

            bounds_min = np.array([mask_info.get("amin_0", -1.0), mask_info.get("amin_1", -1.0)], dtype=np.float32)
            bounds_max = np.array([mask_info.get("amax_0", 1.0), mask_info.get("amax_1", 1.0)], dtype=np.float32)
            agent.append_transition(
                obs, action, reward, next_obs, done, episode_steps, prev_action=prev_action,
                bounds_min=bounds_min, bounds_max=bounds_max,
                correction_norm=float(mask_info.get("correction_norm", 0.0))
            )
            prev_action = action.copy()
            obs = next_obs
            total_steps += 1
            episode_steps += 1

            agent.train_step(total_steps, args.num_steps, writer=writer)

            if args.render and not args.record_video:
                env.render()

            if total_steps % args.eval_interval == 0:
                eval_stats = evaluate_diffusion_algo(args, agent, env_config={
                    "traffic_density": args.traffic_density,
                    "obs_noise_std": args.obs_noise_std,
                    "aggressive_hdv": args.aggressive_hdv,
                    "completion_x": args.completion_x,
                    "ttc_reward_weight": args.ttc_reward_weight,
                    "duration_penalty_weight": args.duration_penalty_weight,
                    "mainline_stability_weight": args.mainline_stability_weight,
                })
                print(f"[Eval @ {total_steps}] {json.dumps(eval_stats, ensure_ascii=False)}")
                for k, v in eval_stats.items():
                    writer.add_scalar(f"eval/{k}", v, total_steps)
                eval_score = eval_stats["success"] - eval_stats["collision"] * 2.0 + 0.01 * eval_stats["episode_reward"]
                if eval_score > best_eval_score:
                    best_eval_score = eval_score
                    best_path = os.path.join(dirs["models"], f"{args.algo}_best.pth")
                    agent.save(best_path)

            if args.save_interval > 0 and total_steps % args.save_interval == 0:
                save_path = os.path.join(dirs["models"], f"{args.algo}_step{total_steps}.pth")
                agent.save(save_path)
                print(f"[Checkpoint] 已按步保存权重: {save_path}")

            if args.record_training_video and args.video_interval > 0 and total_steps % args.video_interval == 0:
                maybe_record_training_video(total_steps)

        total_episodes += 1
        ep_stats = metrics.finalize(episode_steps)
        writer.add_scalar("episode/reward", ep_stats["episode_reward"], total_steps)
        writer.add_scalar("episode/success", ep_stats["success"], total_steps)
        writer.add_scalar("episode/collision", ep_stats["collision"], total_steps)
        writer.add_scalar("episode/min_ttc", ep_stats["min_ttc"], total_steps)
        writer.add_scalar("episode/min_gap", ep_stats["min_gap"], total_steps)
        writer.add_scalar("episode/raw_action_violation_rate", ep_stats["raw_action_violation_rate"], total_steps)
        writer.add_scalar("episode/avg_correction_norm", ep_stats["avg_correction_norm"], total_steps)

        print(
            f"Episode={total_episodes} Steps={total_steps} Reward={ep_stats['episode_reward']:.2f} "
            f"Success={ep_stats['success']:.0f} Collision={ep_stats['collision']:.0f} "
            f"MinTTC={ep_stats['min_ttc']:.3f} RawViolRate={ep_stats['raw_action_violation_rate']:.3f}"
        )

    final_path = os.path.join(dirs["models"], f"{args.algo}_final.pth")
    agent.save(final_path)
    writer.close()
    print(f"训练完成，最终模型已保存到: {final_path}")


def evaluate_diffusion_algo(args, agent: PASDIMPOAgent, env_config: Dict, record_video: bool = False,
                            eval_episodes: Optional[int] = None, video_tag: str = "eval") -> Dict[str, float]:
    env = gym.make("merge-pro-v0")
    env.configure(env_config)

    eval_episodes = eval_episodes if eval_episodes is not None else args.eval_episodes

    if record_video:
        video_dir = os.path.join(args.base_dir, args.experiment_name, "videos", video_tag)
        ensure_dir(video_dir)
        env = RecordVideo(
            env,
            video_folder=video_dir,
            episode_trigger=lambda episode_id: True,
            name_prefix=f"{args.algo}_{video_tag}_{current_time_str()}"
        )

    results = []
    for _ in range(eval_episodes):
        obs = env.reset()
        obs = flatten_obs(obs)
        done = False
        metrics = EpisodeMetrics()
        step_idx = 0
        while not done and step_idx < args.max_steps_per_episode:
            forced_action = get_forced_initial_action(step_idx)
            if forced_action is not None:
                action = forced_action.astype(np.float32)
                info_action = {
                    "ddim_steps": 0.0,
                    "forced_initial_action": 1.0,
                    "forced_action_step": float(step_idx + 1),
                    "raw_action_0": float(action[0]),
                    "raw_action_1": float(action[1]),
                    "raw_violation": 0.0,
                    "correction_norm": 0.0,
                }
                decision_ms = 0.0
            else:
                t0 = time.perf_counter()
                action, info_action = agent.select_action(obs, env, eval_mode=True)
                decision_ms = (time.perf_counter() - t0) * 1000.0
            raw_action = np.array([info_action.get("raw_action_0", action[0]), info_action.get("raw_action_1", action[1])], dtype=np.float32)
            next_obs, reward, done, info = env.step(action)
            merged_info = {}
            merged_info.update(info)
            merged_info.update(info_action)
            metrics.update(reward, merged_info, raw_action=raw_action, safe_action=action, decision_time_ms=decision_ms)
            obs = flatten_obs(next_obs)
            step_idx += 1
        results.append(metrics.finalize(step_idx))
    out = aggregate_eval(results)
    env.close()
    return out


def test_diffusion_algo(args):
    env = gym.make("merge-pro-v0")
    state_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    cfg = build_agent_config(args.algo, state_dim, action_dim, args)
    agent = PASDIMPOAgent(cfg)
    agent.load(args.model_path)
    stats = evaluate_diffusion_algo(args, agent, env_config={
        "traffic_density": args.traffic_density,
        "obs_noise_std": args.obs_noise_std,
        "aggressive_hdv": args.aggressive_hdv,
        "completion_x": args.completion_x,
        "ttc_reward_weight": args.ttc_reward_weight,
        "duration_penalty_weight": args.duration_penalty_weight,
        "mainline_stability_weight": args.mainline_stability_weight,
    }, record_video=args.record_video)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def build_parser():
    parser = argparse.ArgumentParser(description="PAS-DIMPO Single File Project")

    parser.add_argument("--phase", type=str, default="train", choices=["train", "eval", "train_and_eval"])
    parser.add_argument("--algo", type=str, default="pas_dimpo",
                        choices=["ppo", "safe_ppo", "dipo", "am_dimpo", "am_dimpo_pro", "pas_dimpo"])

    parser.add_argument("--env_name", type=str, default="merge-pro-v0")
    parser.add_argument("--traffic_density", type=int, default=3)
    parser.add_argument("--obs_noise_std", type=float, default=0.0)
    parser.add_argument("--aggressive_hdv", action="store_true")
    parser.add_argument("--completion_x", type=float, default=450.0)
    parser.add_argument("--ttc_reward_weight", type=float, default=1.5)
    parser.add_argument("--duration_penalty_weight", type=float, default=0.7)
    parser.add_argument("--mainline_stability_weight", type=float, default=1.0)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_steps", type=int, default=600000)
    parser.add_argument("--start_steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--buffer_size", type=int, default=1000000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--eval_interval", type=int, default=5000)
    parser.add_argument("--save_interval", type=int, default=10000)
    parser.add_argument("--video_interval", type=int, default=20000)
    parser.add_argument("--video_episodes", type=int, default=3)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--max_steps_per_episode", type=int, default=200)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--record_training_video", action="store_true")

    parser.add_argument("--diffusion_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--n_timesteps", type=int, default=100)
    parser.add_argument("--eta", type=float, default=0.03)
    parser.add_argument("--beta_schedule", type=str, default="cosine", choices=["cosine", "linear"])
    parser.add_argument("--ddim_k_fixed", type=int, default=8)
    parser.add_argument("--ddim_k_sparse", type=int, default=2)
    parser.add_argument("--ddim_k_moderate", type=int, default=6)
    parser.add_argument("--ddim_k_dense", type=int, default=12)
    parser.add_argument("--actor_q_weight", type=float, default=0.10)
    parser.add_argument("--soft_mask_weight", type=float, default=5.0)
    # ===== PAS-DIMPO：双驱动软掩码 / 对偶变量 =====
    parser.add_argument("--safe_bce_weight", type=float, default=1.0)
    parser.add_argument("--safe_gap_weight", type=float, default=1.0)
    parser.add_argument("--safe_kappa", type=float, default=10.0)
    parser.add_argument("--dual_lr", type=float, default=1e-3)
    parser.add_argument("--dual_target", type=float, default=0.10)
    parser.add_argument("--dual_init", type=float, default=1.0)

    parser.add_argument("--replay_w_td", type=float, default=0.50)
    parser.add_argument("--replay_w_re", type=float, default=0.20)
    parser.add_argument("--replay_w_av", type=float, default=0.30)
    parser.add_argument("--replay_eps", type=float, default=1e-6)
    parser.add_argument("--replay_xi", type=float, default=0.50)
    parser.add_argument("--replay_correction_kappa", type=float, default=1.0)
    parser.add_argument("--per_alpha", type=float, default=0.6)
    parser.add_argument("--per_beta_start", type=float, default=0.4)
    parser.add_argument("--per_beta_end", type=float, default=1.0)
    parser.add_argument("--refresh_interval", type=int, default=1000)
    parser.add_argument("--refresh_size", type=int, default=1024)
    parser.add_argument("--use_count_penalty", action="store_true", default=True)

    parser.add_argument("--ppo_lr", type=float, default=7e-4)
    parser.add_argument("--ppo_n_steps", type=int, default=2048)
    parser.add_argument("--ppo_batch_size", type=int, default=256)
    parser.add_argument("--safe_ppo_lambda", type=float, default=1.0)

    parser.add_argument("--base_dir", type=str, default="./experiments1")
    parser.add_argument("--experiment_name", type=str, default="pas_dimpo_run")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume_path", type=str, default="")
    parser.add_argument("--model_path", type=str, default="")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    set_seed(args.seed)

    print("=" * 80)
    print("PAS-DIMPO 单文件项目启动")
    print(f"phase={args.phase}, algo={args.algo}, device={args.device}, seed={args.seed}")
    print("=" * 80)

    if args.algo in ["ppo", "safe_ppo"]:
        if args.phase == "train":
            run_ppo_train(args, args.algo)
        elif args.phase == "eval":
            run_ppo_eval(args, args.algo)
        else:
            run_ppo_train(args, args.algo)
            run_ppo_eval(args, args.algo)
        return

    if args.phase == "train":
        train_diffusion_algo(args)
    elif args.phase == "eval":
        if not args.model_path:
            raise ValueError("评估模式下必须提供 --model_path")
        test_diffusion_algo(args)
    elif args.phase == "train_and_eval":
        train_diffusion_algo(args)
        args.model_path = os.path.join(args.base_dir, args.experiment_name, "models", f"{args.algo}_final.pth")
        test_diffusion_algo(args)


if __name__ == "__main__":
    main()
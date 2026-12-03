"""E11: MuJoCo 含障碍二维 PointMass 导航环境。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "assets" / "mujoco" / "pointmass_obstacle.xml"


@dataclass(frozen=True)
class PointMassConfig:
    world_size: float = 2.0
    robot_radius: float = 0.10
    obstacle_radius: float = 0.28
    n_obstacles: int = 3
    frame_skip: int = 10
    max_steps: int = 120
    success_radius: float = 0.15
    success_hold_steps: int = 3
    action_limit: float = 1.0
    velocity_obs_scale: float = 2.0
    lidar_beams: int = 16
    lidar_range: float = 1.5
    min_start_goal_dist: float = 1.6
    initial_velocity_scale: float = 0.03


class PointMassObstacleEnv:
    """具有惯性、接触碰撞和激光观测的二维导航任务。"""

    obs_dim = 20
    action_dim = 2

    def __init__(
        self,
        cfg: PointMassConfig | None = None,
        *,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.cfg = cfg or PointMassConfig()
        if self.cfg.n_obstacles != 3:
            raise ValueError("当前XML固定声明3个障碍物，n_obstacles必须为3")
        self.model_path = Path(model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        self.agent_geom_id = self.model.geom("agent_geom").id
        self.collision_geom_ids = {
            self.model.geom(name).id
            for name in (
                "wall_left",
                "wall_right",
                "wall_bottom",
                "wall_top",
                "obstacle0_geom",
                "obstacle1_geom",
                "obstacle2_geom",
            )
        }
        self.target_mocap_id = self._mocap_id("target")
        self.obstacle_mocap_ids = [
            self._mocap_id(f"obstacle{i}") for i in range(self.cfg.n_obstacles)
        ]
        self.beam_angles = np.linspace(
            0.0, 2.0 * np.pi, self.cfg.lidar_beams, endpoint=False
        )
        self.beam_dirs = np.stack(
            [np.cos(self.beam_angles), np.sin(self.beam_angles)], axis=1
        )

        self.start = np.zeros(2, dtype=np.float64)
        self.goal = np.zeros(2, dtype=np.float64)
        self.obstacles = np.zeros((self.cfg.n_obstacles, 3), dtype=np.float64)
        self.steps = 0
        self.success_streak = 0
        self.path_length = 0.0
        self.min_distance = float("inf")
        self.min_clearance_seen = float("inf")
        self.last_action = np.zeros(2, dtype=np.float64)
        self.scene_id = 0

    def _mocap_id(self, body_name: str) -> int:
        mocap_id = int(self.model.body(body_name).mocapid[0])
        if mocap_id < 0:
            raise RuntimeError(f"{body_name}必须是mocap body")
        return mocap_id

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep * self.cfg.frame_skip)

    @property
    def pos(self) -> np.ndarray:
        return self.data.qpos[:2]

    @property
    def vel(self) -> np.ndarray:
        return self.data.qvel[:2]

    def _free_point(
        self,
        rng: np.random.Generator,
        obstacles: np.ndarray,
        clearance: float,
    ) -> np.ndarray | None:
        bound = self.cfg.world_size - self.cfg.robot_radius - 0.08
        for _ in range(800):
            point = rng.uniform(-bound, bound, size=2)
            if len(obstacles):
                gap = (
                    np.linalg.norm(obstacles[:, :2] - point, axis=1)
                    - obstacles[:, 2]
                )
                if float(gap.min()) <= clearance:
                    continue
            return point
        return None

    def _sample_scene(
        self, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obstacle_bound = self.cfg.world_size - self.cfg.obstacle_radius - 0.25
        for _ in range(300):
            centers: list[np.ndarray] = []
            for _obstacle_idx in range(self.cfg.n_obstacles):
                accepted = False
                for _ in range(1000):
                    center = rng.uniform(-obstacle_bound, obstacle_bound, size=2)
                    if all(
                        np.linalg.norm(center - old)
                        >= 2.0 * self.cfg.obstacle_radius + 0.55
                        for old in centers
                    ):
                        centers.append(center)
                        accepted = True
                        break
                if not accepted:
                    break
            if len(centers) != self.cfg.n_obstacles:
                continue
            obstacles = np.column_stack(
                [
                    np.asarray(centers),
                    np.full(self.cfg.n_obstacles, self.cfg.obstacle_radius),
                ]
            )
            start = self._free_point(
                rng, obstacles, self.cfg.robot_radius + 0.14
            )
            goal = self._free_point(
                rng, obstacles, self.cfg.robot_radius + 0.20
            )
            if start is None or goal is None:
                continue
            if np.linalg.norm(start - goal) >= self.cfg.min_start_goal_dist:
                return start, goal, obstacles
        raise RuntimeError("无法采样满足间隙与起终点距离约束的E11场景")

    def _apply_scene(self) -> None:
        self.data.qpos[:2] = self.start
        for mocap_id, obstacle in zip(self.obstacle_mocap_ids, self.obstacles):
            self.data.mocap_pos[mocap_id] = np.array(
                [obstacle[0], obstacle[1], 0.10], dtype=np.float64
            )
        self.data.mocap_pos[self.target_mocap_id] = np.array(
            [self.goal[0], self.goal[1], 0.06], dtype=np.float64
        )

    def reset(self, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.start, self.goal, self.obstacles = self._sample_scene(rng)
        self._apply_scene()
        self.data.qvel[:2] = rng.uniform(
            -self.cfg.initial_velocity_scale,
            self.cfg.initial_velocity_scale,
            size=2,
        )
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.success_streak = 0
        self.path_length = 0.0
        self.min_distance = self.distance_to_goal()
        self.min_clearance_seen = self.minimum_clearance()
        self.last_action.fill(0.0)
        self.scene_id += 1
        return self._obs()

    def distance_to_goal(self) -> float:
        return float(np.linalg.norm(self.goal - self.pos))

    def minimum_clearance(self, pos: np.ndarray | None = None) -> float:
        point = self.pos if pos is None else np.asarray(pos, dtype=np.float64)
        wall_gap = self.cfg.world_size - self.cfg.robot_radius - np.max(
            np.abs(point)
        )
        obstacle_gap = (
            np.linalg.norm(self.obstacles[:, :2] - point, axis=1)
            - self.obstacles[:, 2]
            - self.cfg.robot_radius
        )
        return float(min(wall_gap, float(obstacle_gap.min())))

    def occupied(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        clearance = self.cfg.robot_radius + margin
        blocked = np.any(
            np.abs(pts) > self.cfg.world_size - clearance, axis=1
        )
        distances = (
            np.linalg.norm(
                pts[:, None, :] - self.obstacles[None, :, :2], axis=-1
            )
            - self.obstacles[None, :, 2]
        )
        blocked |= distances.min(axis=1) < clearance
        return blocked

    def _lidar(self) -> np.ndarray:
        cfg = self.cfg
        distances = np.full(cfg.lidar_beams, cfg.lidar_range, dtype=np.float64)
        inflated_radius = cfg.obstacle_radius + cfg.robot_radius
        for center in self.obstacles[:, :2]:
            origin_to_center = self.pos - center
            b = self.beam_dirs @ origin_to_center
            c = float(origin_to_center @ origin_to_center) - inflated_radius**2
            discriminant = b * b - c
            hit = discriminant > 0.0
            if not np.any(hit):
                continue
            t_hit = -b[hit] - np.sqrt(discriminant[hit])
            valid = t_hit > 1e-8
            hit_indices = np.flatnonzero(hit)[valid]
            distances[hit_indices] = np.minimum(
                distances[hit_indices], t_hit[valid]
            )

        wall_limit = cfg.world_size - cfg.robot_radius
        for axis in (0, 1):
            direction = self.beam_dirs[:, axis]
            for sign in (-1.0, 1.0):
                mask = sign * direction > 1e-9
                wall = sign * wall_limit
                t_wall = (wall - self.pos[axis]) / direction[mask]
                distances[mask] = np.minimum(distances[mask], t_wall)
        return np.clip(distances / cfg.lidar_range, 0.0, 1.0)

    def _obs(self) -> np.ndarray:
        goal_rel = (self.goal - self.pos) / self.cfg.world_size
        velocity = self.vel / self.cfg.velocity_obs_scale
        return np.concatenate([goal_rel, self._lidar(), velocity]).astype(
            np.float32
        )

    def _contact_collision(self) -> bool:
        for contact in self.data.contact:
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if self.agent_geom_id in (geom1, geom2):
                other = geom2 if geom1 == self.agent_geom_id else geom1
                if other in self.collision_geom_ids:
                    return True
        return False

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"action应为形状{(self.action_dim,)}，实际为{action.shape}"
            )
        action = np.clip(action, -self.cfg.action_limit, self.cfg.action_limit)
        previous_pos = self.pos.copy()
        self.data.ctrl[:] = action
        self.last_action = action.copy()
        for _ in range(self.cfg.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.steps += 1
        self.path_length += float(np.linalg.norm(self.pos - previous_pos))
        distance = self.distance_to_goal()
        clearance = self.minimum_clearance()
        self.min_distance = min(self.min_distance, distance)
        self.min_clearance_seen = min(self.min_clearance_seen, clearance)
        collision = self._contact_collision() or clearance < -1e-4

        if not collision and distance < self.cfg.success_radius:
            self.success_streak += 1
        else:
            self.success_streak = 0
        success = self.success_streak >= self.cfg.success_hold_steps
        timeout = self.steps >= self.cfg.max_steps and not (success or collision)
        done = collision or success or timeout

        reward = -distance - 0.01 * float(np.square(action).sum())
        if success:
            reward += 10.0
        if collision:
            reward -= 10.0
        info = {
            "success": bool(success),
            "collision": bool(collision),
            "timeout": bool(timeout),
            "distance": distance,
            "min_distance": float(self.min_distance),
            "clearance": clearance,
            "min_clearance": float(self.min_clearance_seen),
            "steps": int(self.steps),
            "path_length": float(self.path_length),
            "speed": float(np.linalg.norm(self.vel)),
            "action_norm": float(np.linalg.norm(action)),
        }
        return self._obs(), float(reward), bool(done), info

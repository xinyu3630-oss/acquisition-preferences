"""二维连续空间导航环境（PointNav）。

设计目标：只用 numpy，复刻具身智能研究中一个"环境"应有的全部要素：

    1. 观测（observation）——机器人能感知到什么
    2. 动作（action）      ——机器人能控制什么
    3. 动力学与碰撞        ——动作如何改变世界
    4. 终止条件与成功判据  ——一个 episode 何时结束、算不算成功

真机（移动机器人 / 无人机 / 机械臂）上的差别只是动力学更复杂，
"状态-动作-奖励-终止"这套接口是完全一样的。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EnvConfig:
    """环境超参数。改这里 = 改实验设置，所以把它单独抽出来。"""

    world_size: float = 2.0        # 房间为 [-2, 2]^2（单位：米）
    robot_radius: float = 0.10     # 机器人半径
    dt: float = 0.1                # 控制周期
    v_max: float = 1.0             # 最大速度
    max_steps: int = 150           # 超时步数（150 步 = 15 秒）
    goal_radius: float = 0.15      # 进入该半径算到达
    n_obstacles: int = 3           # 圆形障碍物数量
    obs_r_min: float = 0.20
    obs_r_max: float = 0.32
    lidar_beams: int = 16          # 激光雷达光束数量
    lidar_range: float = 1.5
    min_start_goal_dist: float = 1.6
    sensor_noise: float = 0.0      # 雷达噪声强度（0 = 无噪声）


class PointNavEnv:
    """点质量机器人在二维房间里从起点走到目标点。"""

    def __init__(self, config: EnvConfig | None = None, seed: int = 0):
        self.cfg = config or EnvConfig()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.beam_angles = np.linspace(0.0, 2 * np.pi, self.cfg.lidar_beams, endpoint=False)
        self.beam_dirs = np.stack(
            [np.cos(self.beam_angles), np.sin(self.beam_angles)], axis=-1
        )  # (B, 2)
        self.obstacles = np.zeros((0, 3))  # 每行: (x, y, r)
        self.pos = np.zeros(2)
        self.goal = np.zeros(2)
        self.vel = np.zeros(2)
        self.steps = 0
        self.path_length = 0.0
        self.scene_id = 0        # 每 reset 一次 +1，用来判断"规划器缓存的地图是否过期"

    # ------------------------------------------------------------------ #
    # 基本属性
    # ------------------------------------------------------------------ #
    @property
    def obs_dim(self) -> int:
        """观测维度 = 目标相对位置(2) + 雷达(B) + 速度(2)。"""
        return self.cfg.lidar_beams + 4

    @property
    def action_dim(self) -> int:
        return 2

    # ------------------------------------------------------------------ #
    # 场景生成
    # ------------------------------------------------------------------ #
    def _sample_scene(self) -> None:
        cfg = self.cfg
        bound = cfg.world_size - cfg.robot_radius - 0.05
        # 障碍物中心的活动范围：保证障碍物与墙之间始终留出一条可通行的走廊
        obs_bound = cfg.world_size - 0.30
        obstacles = []
        tries = 0
        while len(obstacles) < cfg.n_obstacles and tries < 2000:
            tries += 1
            r = self.rng.uniform(cfg.obs_r_min, cfg.obs_r_max)
            p = self.rng.uniform(-obs_bound + r, obs_bound - r, size=2)
            ok = True
            for q in obstacles:
                # 障碍物之间留出足够宽的通道（0.55 m），保证存在可行解
                if np.linalg.norm(p - q[:2]) < r + q[2] + 0.55:
                    ok = False
                    break
            if ok:
                obstacles.append(np.array([p[0], p[1], r]))
        self.obstacles = np.array(obstacles) if obstacles else np.zeros((0, 3))

        def free_point(min_clearance: float):
            for _ in range(500):
                p = self.rng.uniform(-bound, bound, size=2)
                if self.obstacles.size == 0:
                    return p
                d = np.linalg.norm(self.obstacles[:, :2] - p, axis=1) - self.obstacles[:, 2]
                if d.min() > min_clearance:
                    return p
            return None

        for _ in range(500):
            # 起点/终点都要离障碍物足够远：
            # 终点离障碍物太近时，规划器会把终点吸附到栅格上，
            # 最后一段"吸附线段"可能贴着障碍物擦过去，产生莫名其妙的失败。
            start = free_point(cfg.robot_radius + 0.12)
            goal = free_point(cfg.robot_radius + 0.18)
            if start is None or goal is None:
                continue
            if np.linalg.norm(start - goal) >= cfg.min_start_goal_dist:
                self.pos = start
                self.goal = goal
                return
        self.pos = np.array([-bound, -bound])
        self.goal = np.array([bound, bound])

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def _lidar(self) -> np.ndarray:
        """返回归一化到 [0, 1] 的 B 束测距（1 = 该方向没有障碍物）。"""
        cfg = self.cfg
        t = np.full(cfg.lidar_beams, cfg.lidar_range, dtype=np.float64)
        for cx, cy, r in self.obstacles:
            oc = self.pos - np.array([cx, cy])
            b = self.beam_dirs @ oc
            c = float(oc @ oc) - (r + cfg.robot_radius) ** 2
            disc = b * b - c
            hit = disc > 0
            if not np.any(hit):
                continue
            t_hit = -b[hit] - np.sqrt(disc[hit])
            valid = t_hit > 1e-6
            idx = np.flatnonzero(hit)[valid]
            t[idx] = np.minimum(t[idx], t_hit[valid])

        for axis in (0, 1):
            for sign in (1.0, -1.0):
                d_axis = self.beam_dirs[:, axis]
                # 只看"朝着 sign 这一侧"的光束，即 sign * d_axis > 0
                m = sign * d_axis > 1e-9
                if not np.any(m):
                    continue
                wall = sign * cfg.world_size
                # 射线 p(t) = pos + t * d 与平面 (该轴坐标 = wall) 的交点：
                #     t = (wall - pos_axis) / d_axis
                # 踩坑记录：这里原本除以的是 sign * d_axis，导致指向负方向的那一半
                # 光束算出负数距离，被 clip 成 0 —— 表现为"雷达永远读 0"，
                # 相当于一半的雷达是坏的，而且不会报错，极难发现。
                tw = (wall - self.pos[axis]) / d_axis[m]
                t[m] = np.minimum(t[m], tw)

        t = np.clip(t, 0.0, cfg.lidar_range)
        if cfg.sensor_noise > 0:
            t = t + self.rng.normal(0.0, cfg.sensor_noise, size=t.shape)
        return np.clip(t / cfg.lidar_range, 0.0, 1.0)

    def _obs(self) -> np.ndarray:
        goal_rel = (self.goal - self.pos) / self.cfg.world_size
        return np.concatenate(
            [goal_rel, self._lidar(), self.vel / self.cfg.v_max]
        ).astype(np.float32)

    def obs_without_lidar(self) -> np.ndarray:
        """消融用：去掉雷达，只保留目标方向 + 速度（共 4 维）。"""
        goal_rel = (self.goal - self.pos) / self.cfg.world_size
        return np.concatenate([goal_rel, self.vel / self.cfg.v_max]).astype(np.float32)

    def obs_without_goal(self) -> np.ndarray:
        """消融用：去掉目标相对位置（机器人不知道目标在哪）。"""
        return np.concatenate([self._lidar(), self.vel / self.cfg.v_max]).astype(np.float32)

    # ------------------------------------------------------------------ #
    # 核心接口 reset / step
    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.scene_id += 1
        self._sample_scene()
        self.vel = np.zeros(2)
        self.steps = 0
        self.path_length = 0.0
        return self._obs()

    def is_collision(self, pos: np.ndarray | None = None) -> bool:
        p = self.pos if pos is None else pos
        if np.any(np.abs(p) > self.cfg.world_size - self.cfg.robot_radius):
            return True
        if self.obstacles.size == 0:
            return False
        d = np.linalg.norm(self.obstacles[:, :2] - p, axis=1) - self.obstacles[:, 2]
        return bool(d.min() < self.cfg.robot_radius)

    def step(self, action: np.ndarray):
        cfg = self.cfg
        action = np.asarray(action, dtype=np.float64).reshape(2)
        # 动作裁剪：真机上同样存在速度上限，论文里常写作 action clipping
        speed = np.linalg.norm(action)
        if speed > cfg.v_max:
            action = action / speed * cfg.v_max
        prev_dist = float(np.linalg.norm(self.goal - self.pos))
        self.vel = action
        new_pos = self.pos + self.vel * cfg.dt

        if self.is_collision(new_pos):
            self.steps += 1
            info = {"success": False, "collision": True, "timeout": False}
            return self._obs(), -10.0, True, info

        self.pos = new_pos
        self.path_length += float(np.linalg.norm(self.vel * cfg.dt))
        self.steps += 1
        dist = float(np.linalg.norm(self.goal - self.pos))

        done = False
        info = {"success": False, "collision": False, "timeout": False}
        if dist < cfg.goal_radius:
            done, info["success"] = True, True
        elif self.steps >= cfg.max_steps:
            done, info["timeout"] = True, True

        # 稠密奖励：向目标靠近给正奖励，撞墙/超时给惩罚。
        # 纯模仿学习用不到奖励，但留着方便之后把项目扩展到强化学习。
        reward = (prev_dist - dist) + (10.0 if info["success"] else 0.0)
        if info["timeout"]:
            reward -= 5.0
        return self._obs(), float(reward), done, info

    # ------------------------------------------------------------------ #
    # 辅助：给专家规划器用的几何接口
    # ------------------------------------------------------------------ #
    def occupied(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """判断一批点是否被障碍物或墙占据。points: (N,2) -> (N,) bool

        margin 是"安全余量"：规划时留一点余量，轨迹才不会贴着障碍物擦过去。
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        clearance = self.cfg.robot_radius + margin
        bad = np.any(np.abs(pts) > self.cfg.world_size - clearance, axis=1)
        if self.obstacles.size:
            d = np.linalg.norm(
                pts[:, None, :] - self.obstacles[None, :, :2], axis=-1
            ) - self.obstacles[None, :, 2]
            bad |= d.min(axis=1) < clearance
        return bad

"""E11 PointMass 的 A* 路径规划与惯性 PD 专家。"""

from __future__ import annotations

from dataclasses import dataclass
import heapq

import numpy as np

from .pointmass_env import PointMassObstacleEnv


class PointMassAStar:
    def __init__(
        self,
        env: PointMassObstacleEnv,
        resolution: float = 0.08,
        safety_margin: float = 0.10,
    ) -> None:
        self.env = env
        self.resolution = resolution
        self.safety_margin = safety_margin
        self.n = int(round(2 * env.cfg.world_size / resolution)) + 1
        axis = np.linspace(-env.cfg.world_size, env.cfg.world_size, self.n)
        gx, gy = np.meshgrid(axis, axis, indexing="ij")
        self.grid_points = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.moves = (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, np.sqrt(2.0)),
            (-1, 1, np.sqrt(2.0)),
            (1, -1, np.sqrt(2.0)),
            (1, 1, np.sqrt(2.0)),
        )

    def to_index(self, point: np.ndarray) -> tuple[int, int]:
        index = np.round(
            (np.asarray(point) + self.env.cfg.world_size) / self.resolution
        ).astype(int)
        return tuple(int(np.clip(v, 0, self.n - 1)) for v in index)

    def to_point(self, i: int, j: int) -> np.ndarray:
        return np.array(
            [
                -self.env.cfg.world_size + i * self.resolution,
                -self.env.cfg.world_size + j * self.resolution,
            ],
            dtype=np.float64,
        )

    def _nearest_free(
        self, index: tuple[int, int], blocked: np.ndarray
    ) -> tuple[int, int]:
        if not blocked[index]:
            return index
        for radius in range(1, 10):
            for di in range(-radius, radius + 1):
                for dj in range(-radius, radius + 1):
                    i, j = index[0] + di, index[1] + dj
                    if (
                        0 <= i < self.n
                        and 0 <= j < self.n
                        and not blocked[i, j]
                    ):
                        return i, j
        return index

    def plan(
        self, start: np.ndarray, goal: np.ndarray
    ) -> list[np.ndarray] | None:
        blocked = self.env.occupied(
            self.grid_points, margin=self.safety_margin
        ).reshape(self.n, self.n)
        source = self._nearest_free(self.to_index(start), blocked)
        target = self._nearest_free(self.to_index(goal), blocked)
        if source == target:
            return [np.asarray(start).copy(), np.asarray(goal).copy()]

        heuristic = lambda a: np.hypot(a[0] - target[0], a[1] - target[1])
        queue = [(heuristic(source), 0.0, source)]
        parent: dict[tuple[int, int], tuple[int, int] | None] = {source: None}
        cost = {source: 0.0}
        closed: set[tuple[int, int]] = set()
        while queue:
            _priority, current_cost, current = heapq.heappop(queue)
            if current in closed:
                continue
            closed.add(current)
            if current == target:
                break
            for di, dj, move_cost in self.moves:
                i, j = current[0] + di, current[1] + dj
                if not (0 <= i < self.n and 0 <= j < self.n):
                    continue
                if blocked[i, j]:
                    continue
                neighbor = (i, j)
                new_cost = current_cost + move_cost
                if new_cost < cost.get(neighbor, np.inf):
                    cost[neighbor] = new_cost
                    parent[neighbor] = current
                    heapq.heappush(
                        queue,
                        (new_cost + heuristic(neighbor), new_cost, neighbor),
                    )
        if target not in parent:
            return None
        path: list[np.ndarray] = []
        node: tuple[int, int] | None = target
        while node is not None:
            path.append(self.to_point(*node))
            node = parent[node]
        path.reverse()
        path[0] = np.asarray(start, dtype=np.float64).copy()
        path.append(np.asarray(goal, dtype=np.float64).copy())
        return path


def shortcut_path(
    env: PointMassObstacleEnv,
    path: list[np.ndarray],
    *,
    margin: float = 0.05,
) -> list[np.ndarray]:
    if len(path) <= 2:
        return path
    output = [path[0]]
    source = 0
    while source < len(path) - 1:
        target = len(path) - 1
        while target > source + 1:
            count = max(
                30,
                int(np.linalg.norm(path[target] - path[source]) / 0.02) + 1,
            )
            points = np.linspace(path[source], path[target], count)
            if not env.occupied(points, margin=margin).any():
                break
            target -= 1
        output.append(path[target])
        source = target
    return output


def resample_path(path: list[np.ndarray], spacing: float = 0.04) -> np.ndarray:
    points = np.asarray(path, dtype=np.float64)
    if len(points) < 2:
        return points
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = cumulative[-1]
    count = max(2, int(np.ceil(total / spacing)) + 1)
    samples = np.linspace(0.0, total, count)
    return np.column_stack(
        [
            np.interp(samples, cumulative, points[:, 0]),
            np.interp(samples, cumulative, points[:, 1]),
        ]
    )


@dataclass(frozen=True)
class PointMassExpertConfig:
    lookahead: float = 0.30
    max_speed: float = 1.35
    kp_position: float = 4.5
    kd_velocity: float = 2.2
    replan_distance: float = 0.28
    replan_every: int = 4


class PointMassExpert:
    def __init__(
        self,
        env: PointMassObstacleEnv,
        cfg: PointMassExpertConfig | None = None,
    ) -> None:
        self.env = env
        self.cfg = cfg or PointMassExpertConfig()
        self.planner = PointMassAStar(env)
        self.path: np.ndarray | None = None
        self.progress = 0
        self.steps = 0
        self.planned_goal: np.ndarray | None = None

    def _plan(self) -> None:
        raw = self.planner.plan(self.env.pos, self.env.goal)
        self.path = (
            None
            if raw is None
            else resample_path(shortcut_path(self.env, raw))
        )
        self.progress = 0
        self.planned_goal = self.env.goal.copy()

    def reset(self) -> None:
        self.steps = 0
        self._plan()

    def _deviated(self) -> bool:
        if self.path is None:
            return True
        low = self.progress
        high = min(len(self.path), self.progress + 50)
        return bool(
            np.linalg.norm(self.path[low:high] - self.env.pos, axis=1).min()
            > self.cfg.replan_distance
        )

    def _tracking_target(self) -> np.ndarray:
        assert self.path is not None
        low = self.progress
        high = min(len(self.path), self.progress + 70)
        window = self.path[low:high]
        self.progress = low + int(
            np.argmin(np.linalg.norm(window - self.env.pos, axis=1))
        )
        for idx in range(self.progress, len(self.path)):
            if (
                np.linalg.norm(self.path[idx] - self.env.pos)
                >= self.cfg.lookahead
            ):
                return self.path[idx]
        return self.path[-1]

    def act(self) -> np.ndarray:
        self.steps += 1
        if self.planned_goal is None or not np.allclose(
            self.planned_goal, self.env.goal
        ):
            self._plan()
        elif self._deviated() or (
            self.cfg.replan_every > 0
            and self.steps % self.cfg.replan_every == 0
        ):
            self._plan()

        if self.path is None:
            target = self.env.goal
        else:
            target = self._tracking_target()
        delta = target - self.env.pos
        distance = float(np.linalg.norm(delta))
        if distance < 1e-8:
            desired_velocity = np.zeros(2, dtype=np.float64)
        else:
            clearance_scale = float(
                np.clip(self.env.minimum_clearance() / 0.35, 0.25, 1.0)
            )
            goal_scale = float(
                np.clip(self.env.distance_to_goal() / 0.35, 0.15, 1.0)
            )
            speed = min(
                self.cfg.max_speed * clearance_scale * goal_scale,
                2.2 * distance,
            )
            desired_velocity = delta / distance * speed
        action = (
            self.cfg.kp_position * delta
            + self.cfg.kd_velocity * (desired_velocity - self.env.vel)
        )
        norm = float(np.linalg.norm(action))
        if norm > self.env.cfg.action_limit:
            action = action / norm * self.env.cfg.action_limit
        return action.astype(np.float32)

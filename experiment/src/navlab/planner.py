"""专家策略（expert）：A* 全局规划 + 纯跟踪（pure pursuit）局部控制。

在模仿学习论文里，专家就是"给你标注正确答案的老师"。
这里用最经典的机器人导航方案，好处是：

  * 不需要训练，随时可以调用（DAgger 需要专家在线标注）
  * 成功率高，可以当作性能上界（upper bound）
  * 它的缺点（依赖已知地图、逐点重规划慢）正是"学出来的策略"要解决的问题
"""

from __future__ import annotations

import heapq

import numpy as np

from .env import PointNavEnv


class AStarPlanner:
    """在栅格地图上做 A* 搜索，得到一条折线路径。"""

    def __init__(self, env: PointNavEnv, resolution: float = 0.1, safety_margin: float = 0.12):
        self.env = env
        self.res = resolution
        self.safety_margin = safety_margin
        n = int(round(2 * env.cfg.world_size / resolution)) + 1
        self.n = n
        axis = np.linspace(-env.cfg.world_size, env.cfg.world_size, n)
        gx, gy = np.meshgrid(axis, axis, indexing="ij")
        self.grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        self.blocked = None
        self._grid_scene_id = -1
        # 预计算 8 邻域移动代价
        self.moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                      (-1, -1, np.sqrt(2)), (-1, 1, np.sqrt(2)),
                      (1, -1, np.sqrt(2)), (1, 1, np.sqrt(2))]

    def build_grid(self) -> None:
        """按**当前**场景重建占据栅格。

        踩坑记录：最初把这一步放在 __init__ 里，结果换了场景以后
        规划器还在用旧地图，专家成功率莫名其妙掉到 2/3。
        凡是"缓存了环境状态的成员变量"，都要小心它什么时候过期。

        这里用 scene_id 当缓存键：换场景时重建，同场景内复用。
        因为逐步重规划要反复调用它，不缓存会明显变慢。
        """
        if self._grid_scene_id == self.env.scene_id and self.blocked is not None:
            return
        self.blocked = self.env.occupied(
            self.grid_pts, margin=self.safety_margin
        ).reshape(self.n, self.n)
        self._grid_scene_id = self.env.scene_id

    def to_idx(self, p: np.ndarray) -> tuple[int, int]:
        idx = np.round((np.asarray(p) + self.env.cfg.world_size) / self.res).astype(int)
        return int(np.clip(idx[0], 0, self.n - 1)), int(np.clip(idx[1], 0, self.n - 1))

    def to_xy(self, i: int, j: int) -> np.ndarray:
        return np.array([-self.env.cfg.world_size + i * self.res,
                         -self.env.cfg.world_size + j * self.res])

    def _nearest_free(self, ij: tuple[int, int]) -> tuple[int, int]:
        if not self.blocked[ij]:
            return ij
        for radius in range(1, 8):
            for di in range(-radius, radius + 1):
                for dj in range(-radius, radius + 1):
                    i, j = ij[0] + di, ij[1] + dj
                    if 0 <= i < self.n and 0 <= j < self.n and not self.blocked[i, j]:
                        return i, j
        return ij

    def plan(self, start: np.ndarray, goal: np.ndarray) -> list[np.ndarray] | None:
        self.build_grid()
        self.last_expanded = []   # 记录被"展开"过的栅格，供调试和教学可视化使用
        s = self._nearest_free(self.to_idx(start))
        g = self._nearest_free(self.to_idx(goal))
        if s == g:
            return [np.asarray(goal, dtype=float)]

        h = lambda a, b: np.hypot(a[0] - b[0], a[1] - b[1])  # noqa: E731
        open_heap = [(h(s, g), 0.0, s)]
        came: dict[tuple[int, int], tuple[int, int] | None] = {s: None}
        cost: dict[tuple[int, int], float] = {s: 0.0}
        closed = set()

        while open_heap:
            _, gcost, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            self.last_expanded.append(cur)
            if cur == g:
                break
            for di, dj, c in self.moves:
                ni, nj = cur[0] + di, cur[1] + dj
                if not (0 <= ni < self.n and 0 <= nj < self.n) or self.blocked[ni, nj]:
                    continue
                nxt = (ni, nj)
                ng = gcost + c
                if ng < cost.get(nxt, np.inf):
                    cost[nxt] = ng
                    came[nxt] = cur
                    heapq.heappush(open_heap, (ng + h(nxt, g), ng, nxt))

        if g not in came:
            return None
        path = []
        node: tuple[int, int] | None = g
        while node is not None:
            path.append(self.to_xy(*node))
            node = came[node]
        path.reverse()
        path[0] = np.asarray(start, dtype=float)
        path.append(np.asarray(goal, dtype=float))
        return path


def shortcut_path(
    env: PointNavEnv, path: list[np.ndarray], n_samples: int = 40, margin: float = 0.02
) -> list[np.ndarray]:
    """路径平滑：能直连就直连。A* 的锯齿路径会带坏纯跟踪控制器。"""
    if path is None or len(path) <= 2:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            # 采样点数量随段长自适应，避免长段出现"采样漏检"
            npts = max(n_samples, int(np.linalg.norm(path[j] - path[i]) / 0.02) + 1)
            seg = np.linspace(path[i], path[j], npts)
            if not env.occupied(seg, margin=margin).any():
                break
            j -= 1
        out.append(path[j])
        i = j
    return out


def resample_path(path: list[np.ndarray], spacing: float = 0.05) -> np.ndarray:
    """把折线路径按固定弧长重采样成密集点列。

    纯跟踪（pure pursuit）必须基于密集点列才能正确"沿弧长前进"，
    否则会出现"切内角"的经典 bug：机器人为了追下一个拐点，
    直接从障碍物上切过去。
    """
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    n = max(2, int(np.ceil(total / spacing)) + 1)
    si = np.linspace(0.0, total, n)
    x = np.interp(si, s, pts[:, 0])
    y = np.interp(si, s, pts[:, 1])
    return np.stack([x, y], axis=-1)


class ExpertPolicy:
    """专家策略：每个 episode 规划一次，之后用纯跟踪跟随路径。

    调用方式与神经网络策略完全一致（都吃 observation、吐 action），
    这样 DAgger 里就可以无缝地把两者换着用。
    """

    def __init__(
        self,
        env: PointNavEnv,
        resolution: float = 0.1,
        lookahead: float = 0.25,
        slow_near_obstacles: bool = True,
        replan_dist: float = 0.35,
        replan_every: int = 3,
    ):
        self.env = env
        self.planner = AStarPlanner(env, resolution=resolution)
        self.lookahead = lookahead
        self.slow_near_obstacles = slow_near_obstacles
        self.replan_dist = replan_dist
        self.replan_every = replan_every
        self.path: np.ndarray | None = None      # 密集点列 (N, 2)
        self.progress: int = 0                   # 已走到路径上的第几个点
        self.goal: np.ndarray | None = None
        self.n_replans = 0
        self.n_steps = 0

    def _clearance(self) -> float:
        """当前位置到最近障碍物/墙面的距离（专家是"全知"的，可以直接算）。"""
        cfg = self.env.cfg
        c = cfg.world_size - np.max(np.abs(self.env.pos))
        if self.env.obstacles.size:
            d = np.linalg.norm(self.env.obstacles[:, :2] - self.env.pos, axis=1) - self.env.obstacles[:, 2]
            c = min(c, float(d.min()))
        return float(c)

    def _plan(self) -> None:
        raw = self.planner.plan(self.env.pos, self.env.goal)
        self.path = None if raw is None else resample_path(shortcut_path(self.env, raw))
        self.progress = 0
        self.goal = self.env.goal.copy()
        self.n_replans += 1

    def reset(self) -> None:
        self.n_replans = 0
        self.n_steps = 0
        self._plan()

    def _deviate(self) -> bool:
        """当前是否偏离了规划路径。

        这一步对 DAgger 很关键：策略把机器人开到路径外时，
        专家必须**重新规划**才能给出正确的标注；
        如果专家只是继续跟着旧路径走，它给出的动作本身就是错的。
        """
        if self.path is None:
            return True
        lo = self.progress
        hi = min(self.progress + 40, len(self.path))
        d = np.linalg.norm(self.path[lo:hi] - self.env.pos, axis=1).min()
        return bool(d > self.replan_dist)

    def act(self) -> np.ndarray:
        cfg = self.env.cfg
        self.n_steps += 1
        if self.goal is None or not np.allclose(self.goal, self.env.goal):
            self._plan()
        elif self.replan_every > 0 and self.n_steps % self.replan_every == 0:
            self._plan()
        elif self._deviate():
            self._plan()
        if self.path is None:
            d = self.env.goal - self.env.pos  # 规划失败：退化为直线朝目标走
            return np.clip(d, -cfg.v_max, cfg.v_max)

        pos = self.env.pos
        # 1) 更新进度：只在当前位置附近向前搜索最近点，保证单调前进、不会倒退
        lo = self.progress
        hi = min(self.progress + 60, len(self.path))
        window = self.path[lo:hi]
        self.progress = lo + int(np.argmin(np.linalg.norm(window - pos, axis=1)))
        # 2) 从当前进度沿弧长前进 lookahead，得到"胡萝卜点"（carrot）
        target = self.path[-1]
        for k in range(self.progress, len(self.path)):
            if np.linalg.norm(self.path[k] - pos) >= self.lookahead:
                target = self.path[k]
                break
        self.last_carrot = target.copy()   # 供可视化/调试查看当前追踪目标
        d = target - pos
        n = np.linalg.norm(d)
        if n < 1e-6:
            return np.zeros(2)
        v_lim = cfg.v_max
        if self.slow_near_obstacles:
            # 离障碍物越近开得越慢：这是很朴素的"安全减速"策略，
            # 顺带说明为什么人类专家示范里常常自带减速——学模型时也会学到。
            margin = max(self._clearance() - cfg.robot_radius, 0.0)
            v_lim = cfg.v_max * float(np.clip(margin / 0.25, 0.25, 1.0))
        speed = min(v_lim, 1.5 * n)
        return d / n * speed

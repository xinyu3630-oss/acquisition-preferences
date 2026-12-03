"""运行E9 MuJoCo SpeedCap阈值敏感性实验。

基线只运行一次；每个SpeedCap分位数单独写入子目录，避免长实验中断后
丢失全部结果。各子实验共享训练种子、候选场景种子和固定测试场景。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "scripts" / "15_mujoco_budget_transfer.py"
ANALYZER = ROOT / "scripts" / "20_analyze_mujoco_speedcap_sensitivity.py"
REQUIRED_OUTPUTS = (
    "config.json",
    "rows.csv",
    "episodes.csv",
    "selection_log.csv",
    "summary.csv",
)


def parse_quantiles(value: str) -> tuple[float, ...]:
    try:
        parsed = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"阈值格式错误: {exc}") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("阈值列表不能为空")
    if any(not 0.0 < item < 1.0 for item in parsed):
        raise argparse.ArgumentTypeError("SpeedCap分位数必须在(0, 1)内")
    if len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError("SpeedCap分位数不能重复")
    return tuple(sorted(parsed))


def quantile_tag(value: float) -> str:
    return f"q{value:.2f}".replace(".", "p")


def is_complete(path: Path) -> bool:
    if not path.is_dir() or not all((path / name).is_file() for name in REQUIRED_OUTPUTS):
        return False
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(config.get("seeds")) and bool(config.get("budgets"))


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_one(
    out_dir: Path,
    *,
    methods: str,
    quantile: float,
    args: argparse.Namespace,
) -> None:
    if out_dir.exists():
        if args.skip_existing and is_complete(out_dir):
            print(f"跳过已完成子实验: {out_dir}", flush=True)
            return
        if out_dir.is_dir() and not any(out_dir.iterdir()):
            out_dir.rmdir()
        else:
            raise FileExistsError(
                f"输出目录已存在但未被安全跳过: {out_dir}。"
                "如确认其中结果完整，请增加--skip-existing；"
                "不完整目录请人工改名保留后再重跑。"
            )

    cmd = [
        sys.executable,
        str(TRAINER),
        "--out",
        str(out_dir),
        "--methods",
        methods,
        "--seeds",
        args.seeds,
        "--budgets",
        args.budgets,
        "--query-batch",
        str(args.query_batch),
        "--candidate-episodes",
        str(args.candidate_episodes),
        "--epochs",
        str(args.epochs),
        "--eval-episodes",
        str(args.eval_episodes),
        "--difficulty-quantile",
        f"{quantile:.8g}",
    ]
    run(cmd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "e9_mujoco_speedcap_threshold_5seed_20261106",
    )
    parser.add_argument("--quantiles", type=parse_quantiles, default=parse_quantiles("0.60,0.70,0.80,0.90"))
    parser.add_argument("--seeds", default="10,11,12,13,14")
    parser.add_argument("--budgets", default="1000,2000,3000")
    parser.add_argument("--query-batch", type=int, default=100)
    parser.add_argument("--candidate-episodes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--n-boot", type=int, default=20_000)
    args = parser.parse_args()

    for name in ("query_batch", "candidate_episodes", "epochs", "eval_episodes", "n_boot"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')}必须大于0")
    if args.out.exists() and not args.out.is_dir():
        raise FileExistsError(f"输出路径不是目录: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    run_one(
        args.out / "baseline_random_coverage",
        methods="random,coverage",
        quantile=0.80,
        args=args,
    )
    for quantile in args.quantiles:
        run_one(
            args.out / f"speedcap_{quantile_tag(quantile)}",
            methods="coverage_speed_cap",
            quantile=quantile,
            args=args,
        )

    if not args.skip_analysis:
        run(
            [
                sys.executable,
                str(ANALYZER),
                "--results",
                str(args.out),
                "--n-boot",
                str(args.n_boot),
            ]
        )


if __name__ == "__main__":
    main()

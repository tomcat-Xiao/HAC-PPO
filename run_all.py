"""One-click reproducible experiment pipeline."""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd, **kwargs):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, **kwargs)
    print(f"exit={r.returncode} wall={time.time()-t0:.0f}s", flush=True)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["quick", "standard", "full"], default="standard")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "hac_ppo",
            "ppo",
            "ppo_shield",
            "ppo_shield_pred",
            "no_shield",
            "no_smooth",
            "no_weather",
            "no_lagrangian",
            "small",
            "no_cvar",
            "no_predictor",
            "no_dr",
        ],
    )
    args = parser.parse_args()

    timesteps = {"quick": 20000, "standard": 80000, "full": 200000}[args.profile]
    print(f"Profile={args.profile}, timesteps={timesteps}, workers={args.workers}")
    print("Python", sys.version.replace("\n", " "), "| platform", platform.platform())
    try:
        import torch

        print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
    except Exception as e:
        print("torch import failed", e)

    default_methods = [
        "hac_ppo",
        "ppo",
        "ppo_shield",
        "ppo_shield_pred",
        "no_shield",
        "no_smooth",
        "no_weather",
        "no_lagrangian",
        "small",
        "no_cvar",
        "no_predictor",
        "no_dr",
    ]
    main_seeds = ["101", "202", "303", "404", "505", "606", "707", "808", "909", "1010"]
    abl_seeds = ["101", "202", "303", "404", "505"]
    if not args.skip_train:
        if set(args.methods) == set(default_methods):
            # Main methods get 10 seeds; ablations keep 5 seeds (reported protocol).
            run(
                [
                    sys.executable, "scripts/train_all.py",
                    "--methods", "hac_ppo", "ppo", "ppo_shield", "ppo_shield_pred",
                    "--seeds", *main_seeds,
                    "--timesteps", str(timesteps),
                    "--workers", str(args.workers),
                ]
            )
            run(
                [
                    sys.executable, "scripts/train_all.py",
                    "--methods", "no_shield", "no_smooth", "no_weather", "no_lagrangian", "small",
                    "no_cvar", "no_predictor", "no_dr",
                    "--seeds", *abl_seeds,
                    "--timesteps", str(timesteps),
                    "--workers", str(args.workers),
                ]
            )
        else:
            run(
                [
                    sys.executable, "scripts/train_all.py",
                    "--methods", *args.methods,
                    "--timesteps", str(timesteps),
                    "--workers", str(args.workers),
                ]
            )
    if not args.skip_eval:
        stages = ["main", "ablation", "generalization", "robustness", "realtime", "edge", "trajectories"]
        if args.profile == "quick":
            stages = ["main", "ablation", "trajectories"]
        run([sys.executable, "scripts/evaluate_all.py", "--workers", str(args.workers), "--stages", *stages])
    run([sys.executable, "scripts/make_figures_tables.py"])
    run([sys.executable, "scripts/make_report.py"])
    print("\nAll done. See results_report.md and outputs/.")


if __name__ == "__main__":
    main()

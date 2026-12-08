"""Build a reproducible 3-D demo of a real HAC-PPO episode.

Stages
------
data    run HAC-PPO and PPO on the same paired scenario, save episode_data.json
render  render MP4 / GIF / key-frame PNGs from that JSON
html    build the self-contained interactive Three.js page

Nothing here touches training code or the saved evaluation artefacts.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from uav_rl.algorithms.ppo import VARIANTS, load_policy, make_variant_config, predict_action
from uav_rl.config import PROJECT_ROOT, load_config
from uav_rl.env import UAVLocalCorrectionEnv
from uav_rl.evaluation import scenario_seed_for

ROOT = PROJECT_ROOT
CKPT = ROOT / "outputs" / "checkpoints"
DEMO = ROOT / "demo"
DATA_JSON = DEMO / "interactive" / "episode_data.json"
VIDEO = DEMO / "video"
FRAMES = DEMO / "frames"

# Representative paired episode selected from outputs/raw/main_eval.csv:
# high LWC peak (2.70 g/m^3), strong shear (6.02 m/s), HAC succeeds with a
# 0.44 km minimum clearance while PPO penetrates the cloud (-0.49 km).
SEED = 101
EPISODE = 2
SPLIT = "test_id"
METHODS = ["hac_ppo", "ppo"]


def _round_list(a, nd=3):
    return [round(float(v), nd) for v in np.asarray(a).ravel()]


def collect_method(method: str, cfg: Dict[str, Any], first_atm) -> Dict[str, Any]:
    variant = VARIANTS[method]
    vcfg = make_variant_config(cfg, variant)
    path = CKPT / f"model_{method}_seed{SEED}.pt"
    model, ckpt = load_policy(path, device="cpu")
    env = UAVLocalCorrectionEnv(
        vcfg,
        split=SPLIT,
        seed=SEED,
        use_shield=variant.use_shield,
        domain_randomization=False,
    )
    if first_atm is not None:
        env.scenario = first_atm
    obs, info = env.reset(seed=SEED, scenario_seed=scenario_seed_for(SEED, EPISODE, SPLIT), split=SPLIT)

    traj, psi, gamma, speed = [], [], [], []
    policy_act, applied_act, hazard, clearance = [], [], [], []
    shield_flag, shield_risk, times = [], [], []
    sensor_frames: List[Dict[str, Any]] = []

    def snapshot_scan(t: float):
        sc = env.scan
        if sc is None:
            return
        h = np.asarray(sc.hazard).reshape(-1)
        p = np.asarray(sc.points).reshape(-1, 3)
        sensor_frames.append(
            {
                "t": round(float(t), 2),
                "p": [round(float(v), 3) for v in p.ravel()],
                "h": [round(float(v), 3) for v in h],
            }
        )

    snapshot_scan(0.0)
    done = False
    ep: Dict[str, Any] = {}
    while not done:
        action = predict_action(model, obs, ckpt_device(model), deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        done = bool(term or trunc)
        traj.append(env.state.p.copy())
        psi.append(env.state.psi)
        gamma.append(env.state.gamma)
        speed.append(env.state.V)
        policy_act.append(np.asarray(info["policy_action"], dtype=float))
        applied_act.append(np.asarray(info["applied_action"], dtype=float))
        hazard.append(float(info["severity"]))
        clearance.append(float(info["clearance"]))
        shield_flag.append(float(info["shield_intervened"]))
        shield_risk.append(float(info["shield_risk"]))
        times.append(float(info["time"]))
        if env.step_idx % 5 == 0 or done:
            snapshot_scan(env.t)
        if "episode" in info:
            ep = dict(info["episode"])

    # Longest contiguous correction window.  Prefer the safety-layer run;
    # otherwise use the intrusion interval; otherwise the strongest residual.
    active = np.asarray(shield_flag) > 0.5
    if not active.any():
        intr = np.where(np.asarray(hazard) > 0.5)[0]
        if len(intr):
            s, e = int(intr[0]), int(intr[-1])
            active = np.zeros(len(times), dtype=bool)
            active[s : e + 1] = True
        else:
            residual = np.abs(np.asarray(policy_act))
            active = (residual[:, 0] > 0.25) | (residual[:, 1] > 0.25)
    runs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(active) - 1))
    if runs:
        s, e = max(runs, key=lambda r: r[1] - r[0])
    else:
        s = int(np.argmax(np.abs(np.asarray(policy_act))[:, :2].max(axis=1)))
        e = min(s + 20, len(active) - 1)

    # Salient geometry for annotations / delivery notes.
    pa = np.asarray(traj)
    direction = np.asarray(env.goal) - np.asarray(env.start)
    direction_h = direction.copy()
    direction_h[2] = 0.0
    direction_h /= max(np.linalg.norm(direction_h), 1e-9)
    right = np.array([-direction_h[1], direction_h[0], 0.0])
    lateral = (pa - np.asarray(env.start)) @ right
    i_lat = int(np.argmax(np.abs(lateral)))
    hz = np.asarray(hazard)
    clr = np.asarray(clearance)
    intr = np.where(hz > 0.5)[0]
    salient = {
        "max_lateral_t": float(times[i_lat]),
        "max_lateral_km": float(lateral[i_lat]),
        "max_lateral_point": _round_list(pa[i_lat]),
        "first_intrusion_t": float(times[intr[0]]) if len(intr) else None,
        "last_intrusion_t": float(times[intr[-1]]) if len(intr) else None,
        "intrusion_steps": int(len(intr)),
        "max_hazard_t": float(times[int(np.argmax(hz))]),
        "max_hazard": float(hz.max()),
        "min_clearance_t": float(times[int(np.argmin(clr))]),
    }

    return {
        "label": "HAC-PPO v3" if method == "hac_ppo" else "PPO",
        "checkpoint": str(path.relative_to(ROOT)).replace("\\", "/"),
        "use_shield": bool(variant.use_shield),
        "t": [round(v, 2) for v in times],
        "p": [_round_list(p) for p in traj],
        "psi": [round(float(v), 4) for v in psi],
        "gamma": [round(float(v), 4) for v in gamma],
        "speed": [round(float(v), 2) for v in speed],
        "policy_action": [_round_list(a) for a in policy_act],
        "applied_action": [_round_list(a) for a in applied_act],
        "hazard": [round(v, 4) for v in hazard],
        "clearance": [round(v, 4) for v in clearance],
        "shield": [round(v, 2) for v in shield_flag],
        "shield_risk": [round(v, 3) for v in shield_risk],
        "sensor": sensor_frames,
        "correction_window": [float(times[s]), float(times[e])],
        "salient": salient,
        "metrics": {
            "success": float(ep.get("success", np.nan)),
            "intrusion_rate": float(ep.get("intrusion_rate", np.nan)),
            "min_clearance_km": float(ep.get("min_clearance_km", np.nan)),
            "cvar_hazard": float(ep.get("cvar_hazard", np.nan)),
            "worst5_clearance_km": float(ep.get("worst5_clearance_km", np.nan)),
            "energy_wh": float(ep.get("energy_wh", np.nan)),
            "duration": float(ep.get("duration", np.nan)),
            "corrections": float(ep.get("corrections", np.nan)),
            "shield_interventions": float(ep.get("shield_interventions", np.nan)),
            "path_length_km": float(ep.get("path_length_km", np.nan)),
        },
    }


def ckpt_device(model):
    import torch

    return torch.device("cpu")


def build_supercooled(atm) -> Dict[str, Any]:
    """Isosurface of the model's own icing component (a term inside h)."""
    from skimage import measure

    nx, ny, nz = 72, 64, 20
    xs = np.linspace(0.2, 17.8, nx)
    ys = np.linspace(-7.8, 7.8, ny)
    zs = np.linspace(0.25, 4.6, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    icing = atm.hazard_components(pts)["icing"].reshape(nx, ny, nz)
    level = 0.35
    verts, faces, _, _ = measure.marching_cubes(
        icing, level=level, spacing=(xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0])
    )
    verts[:, 0] += xs[0]
    verts[:, 1] += ys[0]
    verts[:, 2] += zs[0]
    return {
        "level": level,
        "vertices": [round(float(v), 3) for v in verts.ravel()],
        "faces": [int(v) for v in faces.ravel()],
        "max": round(float(icing.max()), 4),
        "fraction_above_level": round(float((icing > level).mean()), 4),
        "definition": (
            "icing = clip((LWC-0.10)/1.0,0,1) * exp(-0.5*((T+10)/8)^2) "
            "* clip((z-0.15)/0.25,0,1)"
        ),
        "definition_note": (
            "模式内的过冷水/结冰潜势：LWC>0.1 g/m3 且温度以 -10 C 为中心加权，"
            "低空 0.15 km 以下衰减。该分量已包含在 severity h=max(...,icing,...) 中。"
        ),
        "enters_hazard": True,
        "training_note": (
            "结冰分量参与 reward/cost 与机载标量 hazard 观测，因此会影响训练与决策；"
            "本等值面只是该分量的诊断渲染，不是额外观测通道，也没有额外代价项。"
        ),
    }


def build_data() -> Dict[str, Any]:
    cfg = load_config()
    hac = collect_method("hac_ppo", cfg, None)
    ppo = collect_method("ppo", cfg, None)
    # Both runs re-sample the same scenario_seed, so cloud cells, wind, terrain
    # and initial condition are identical (common random numbers).
    env = UAVLocalCorrectionEnv(
        make_variant_config(cfg, VARIANTS["ppo"]), split=SPLIT, seed=SEED, use_shield=False
    )
    env.reset(seed=SEED, scenario_seed=scenario_seed_for(SEED, EPISODE, SPLIT), split=SPLIT)
    atm = env.atm
    p = atm.p
    clouds = []
    for i in range(len(p.lwc_peak)):
        if p.lwc_peak[i] <= 0.45:
            continue
        clouds.append(
            {
                "c": _round_list(p.centers[i]),
                "r": _round_list(p.radii[i]),
                "lwc": round(float(p.lwc_peak[i]), 3),
                "edr": round(float(p.edr_peak[i]), 3),
            }
        )

    nx, ny = 61, 41
    xs = np.linspace(0.0, 18.0, nx)
    ys = np.linspace(-8.0, 8.0, ny)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    H = atm.terrain_height(np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)).reshape(X.shape)

    wind_slices = []
    wx = np.linspace(0.8, 17.2, 12)
    wy = np.linspace(-7.0, 7.0, 8)
    WX, WY = np.meshgrid(wx, wy, indexing="xy")
    for z in (1.2, 1.9, 2.6):
        pts = np.stack([WX.ravel(), WY.ravel(), np.full(WX.size, z)], axis=1)
        w = atm.wind(pts, 0.0)
        wind_slices.append(
            {
                "z": z,
                "p": [round(float(v), 3) for v in pts.ravel()],
                "w": [round(float(v), 3) for v in w.ravel()],
            }
        )

    dome = env.domain
    start = env.start.tolist()
    goal = env.goal.tolist()
    nominal = np.linspace(start, goal, 64)

    data = {
        "meta": {
            "seed": SEED,
            "episode": EPISODE,
            "split": SPLIT,
            "scenario_id": atm.summary().get("scenario_id", ""),
            "scenario_summary": atm.summary(),
            "methods": METHODS,
            "note": "real closed-loop rollout; no hand-drawn trajectory",
        },
        "scene": {
            "domain": {"x": dome["x"], "y": dome["y"], "z": dome["z"]},
            "start": start,
            "goal": goal,
            "terrain": {"nx": nx, "ny": ny, "x": _round_list(xs), "y": _round_list(ys), "h": _round_list(H)},
            "clouds": clouds,
            "wind": wind_slices,
            "supercooled": build_supercooled(atm),
        },
        "nominal_path": [[round(float(v), 3) for v in q] for q in nominal],
        "methods": {"hac_ppo": hac, "ppo": ppo},
    }
    DATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    DATA_JSON.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {DATA_JSON} ({DATA_JSON.stat().st_size/1024:.0f} KB)")
    for m in METHODS:
        mm = data["methods"][m]["metrics"]
        print(
            f"  {m:8s} success={mm['success']:.0f} intrusion={mm['intrusion_rate']:.3f} "
            f"min_clear={mm['min_clearance_km']:.3f} energy={mm['energy_wh']:.1f} "
            f"duration={mm['duration']:.0f}s shield={mm['shield_interventions']:.0f} "
            f"window={data['methods'][m]['correction_window']}"
        )
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "render", "html", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("data", "all"):
        build_data()
    if args.stage in ("render", "all"):
        from demo.render_web import main as render_main

        render_main()
    if args.stage in ("html", "all"):
        from demo.build_html import main as html_main

        html_main()


if __name__ == "__main__":
    main()

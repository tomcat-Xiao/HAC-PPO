"""Build 3-D LWC / icing volumes for the volumetric demo (v2).

The fields are sampled from the same simulator atmosphere used for the episode
(seed 101 / episode 2).  Nothing here changes training or evaluation data.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uav_rl.config import load_config
from uav_rl.env import UAVLocalCorrectionEnv
from uav_rl.evaluation import scenario_seed_for

SEED, EPISODE, SPLIT = 101, 2, "test_id"
NX, NY, NZ = 192, 128, 64
BOUNDS = {"x": [0.0, 18.0], "y": [-8.0, 8.0], "z": [0.2, 4.9]}
LWC_REF = 2.8


def main():
    cfg = load_config()
    env = UAVLocalCorrectionEnv(cfg, split=SPLIT, seed=SEED, use_shield=False,
                                domain_randomization=False)
    env.reset(seed=SEED, scenario_seed=scenario_seed_for(SEED, EPISODE, SPLIT), split=SPLIT)
    atm = env.atm
    xs = np.linspace(*BOUNDS["x"], NX)
    ys = np.linspace(*BOUNDS["y"], NY)
    zs = np.linspace(*BOUNDS["z"], NZ)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    comps = atm.hazard_components(pts)
    lwc = np.clip(comps["lwc"].reshape(NX, NY, NZ) / LWC_REF, 0.0, 1.0)
    icing = np.clip(comps["icing"].reshape(NX, NY, NZ), 0.0, 1.0)
    # Mild smoothing only for the diagnostic volume: removes single-voxel
    # speckles without changing the simulator field used by the policy.
    icing = gaussian_filter(icing, sigma=1.0, mode="nearest")
    cloud_u8 = np.round(lwc * 255).astype(np.uint8)
    ice_u8 = np.round(icing * 255).astype(np.uint8)
    # WebGL 3-D textures are x-fastest; numpy (x,y,z) C-order is z-fastest.
    cloud_u8 = np.ascontiguousarray(np.transpose(cloud_u8, (2, 1, 0)))
    ice_u8 = np.ascontiguousarray(np.transpose(ice_u8, (2, 1, 0)))

    mask = icing > 0.2
    if mask.any():
        cx = float(X[mask].mean()); cy = float(Y[mask].mean()); cz = float(Z[mask].mean())
    else:
        cx = cy = cz = 0.0

    # Isosurface of the icing component (diagnostic shell only).
    verts, faces, _, _ = measure.marching_cubes(
        icing, level=0.45, spacing=(xs[1]-xs[0], ys[1]-ys[0], zs[1]-zs[0]),
        step_size=2, allow_degenerate=False)
    verts[:, 0] += BOUNDS["x"][0]
    verts[:, 1] += BOUNDS["y"][0]
    verts[:, 2] += BOUNDS["z"][0]
    verts = np.ascontiguousarray(verts.astype("<f4"))
    faces = np.ascontiguousarray(faces.astype("<u4"))

    out = {
        "nx": NX, "ny": NY, "nz": NZ,
        "bounds": BOUNDS,
        "cloud": base64.b64encode(cloud_u8.tobytes()).decode("ascii"),
        "icing": base64.b64encode(ice_u8.tobytes()).decode("ascii"),
        "ice_vertices": base64.b64encode(verts.tobytes()).decode("ascii"),
        "ice_indices": base64.b64encode(faces.ravel().tobytes()).decode("ascii"),
        "ice_vertex_count": int(verts.shape[0]),
        "ice_index_count": int(faces.size),
        "ice_mesh_centroid": [round(float(v), 3) for v in verts.mean(axis=0)],
        "cloud_max": round(float(lwc.max()), 4),
        "icing_max": round(float(icing.max()), 4),
        "icing_fraction": round(float(mask.mean()), 4),
        "icing_centroid": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "definition": (
            "icing = clip((LWC-0.10)/1.0,0,1) * exp(-0.5*((T+10)/8)^2) "
            "* clip((z-0.15)/0.25,0,1)"
        ),
        "note": (
            "icing is one component of h=max(...,icing,...), so it participates "
            "in reward/cost and the scalar hazard observation. The volume rendering "
            "is diagnostic only: no extra input channel and no extra cost term."
        ),
    }
    dst = ROOT / "demo" / "interactive_v2" / "volumes.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {dst} ({dst.stat().st_size/1024:.0f} KB) "
          f"cloud_max={lwc.max():.3f} icing_max={icing.max():.3f} "
          f"icing_frac={mask.mean():.4f} centroid={out['icing_centroid']}")


if __name__ == "__main__":
    main()

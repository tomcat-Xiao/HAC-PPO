"""Render the Three.js demo with headless Chromium + ffmpeg.

The web scene is the single rendering source: every frame is a screenshot of
exactly the same page (same camera, colours, clouds, layer order and legend).
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import websocket

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "demo" / "interactive" / "index.html"
VIDEO = ROOT / "demo" / "video"
FRAMES = ROOT / "demo" / "frames"
SHOTS = ROOT / "demo" / "interactive"
TMP = VIDEO / "_web_frames"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]

FPS = 30
DURATION_FRAMES = 360


def _edge() -> str:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return str(p)
    raise SystemExit("No Chromium/Edge executable found")


class Session:
    def __init__(self, width: int, height: int, query: str = "", html: Path = HTML):
        self.width, self.height = width, height
        self.html = html
        self.events = []
        self.profile = tempfile.mkdtemp(prefix="hacdemo_")
        self.port = 9333
        url = html.as_uri() + ("?" + query if query else "")
        self.proc = subprocess.Popen(
            [
                _edge(),
                "--headless=new",
                "--disable-gpu",
                "--enable-unsafe-swiftshader",
                "--allow-file-access-from-files",
                "--hide-scrollbars",
                "--no-first-run",
                "--no-default-browser-check",
                "--force-device-scale-factor=1",
                "--remote-allow-origins=*",
                f"--window-size={width},{height}",
                f"--remote-debugging-port={self.port}",
                f"--user-data-dir={self.profile}",
                url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ws_url = self._wait_ws()
        self.ws = websocket.create_connection(ws_url, timeout=20, max_size=None)
        self.msg_id = 0
        self.send("Page.enable")
        self.send("Runtime.enable")
        self.send(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
        )
        self.eval("window.dispatchEvent(new Event('resize'))")
        self._wait_ready()

    def _wait_ws(self) -> str:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                pages = requests.get(f"http://127.0.0.1:{self.port}/json/list", timeout=1).json()
                for p in pages:
                    if p.get("type") == "page" and "index.html" in p.get("url", ""):
                        return p["webSocketDebuggerUrl"]
            except Exception:
                pass
            time.sleep(0.15)
        raise SystemExit("headless browser did not expose a debug target")

    def _wait_ready(self):
        for _ in range(150):
            try:
                if self.eval("window.__demoReady === true"):
                    return
            except Exception:
                pass
            time.sleep(0.1)
        raise SystemExit("demo page did not become ready")

    def send(self, method: str, params: Optional[Dict[str, Any]] = None):
        self.msg_id += 1
        self.ws.send(json.dumps({"id": self.msg_id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.msg_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            self.events.append(msg)

    def eval(self, expr: str):
        r = self.send(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": False},
        )
        return r.get("result", {}).get("value")

    def shot(self, path: Path):
        data = self.send(
            "Page.captureScreenshot",
            {"format": "png", "fromSurface": True, "captureBeyondViewport": False},
        )["data"]
        path.write_bytes(base64.b64decode(data))

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def render_video(data: Dict[str, Any]):
    TMP.mkdir(parents=True, exist_ok=True)
    for f in TMP.glob("frame_*.png"):
        f.unlink()
    max_t = max(float(data["methods"][m]["t"][-1]) for m in ("hac_ppo", "ppo"))
    sess = Session(1280, 720, "capture=1&paused=1&t=0")
    try:
        for i in range(DURATION_FRAMES):
            t = max_t * i / (DURATION_FRAMES - 1)
            sess.eval(f"window.__demoSet({t:.3f})")
            time.sleep(0.02)
            sess.shot(TMP / f"frame_{i:04d}.png")
            if i % 60 == 0:
                print(f"  web frame {i}/{DURATION_FRAMES}", flush=True)
    finally:
        sess.close()

    VIDEO.mkdir(parents=True, exist_ok=True)
    mp4 = VIDEO / "hac_ppo_vs_ppo_episode.mp4"
    ff = _ffmpeg()
    subprocess.run(
        [
            ff, "-y", "-framerate", str(FPS), "-i", str(TMP / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-preset", "medium", "-movflags", "+faststart", str(mp4),
        ],
        check=True,
    )
    print(f"wrote {mp4} ({mp4.stat().st_size/1024/1024:.1f} MB)")

    gif = VIDEO / "hac_ppo_vs_ppo_episode.gif"
    vf = (
        "fps=15,scale=800:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
    )
    subprocess.run([ff, "-y", "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)], check=True)
    print(f"wrote {gif} ({gif.stat().st_size/1024/1024:.1f} MB)")
    shutil.rmtree(TMP, ignore_errors=True)


def render_stills(data: Dict[str, Any]):
    FRAMES.mkdir(parents=True, exist_ok=True)
    h = data["methods"]["hac_ppo"]
    p = data["methods"]["ppo"]
    picks = [
        ("01_start", "hac_ppo", 0.0, "t = 0 s · 起飞，沿标称航线飞行"),
        ("02_hac_detour", "hac_ppo", h["salient"]["max_lateral_t"],
         "HAC-PPO 最大横向修正 4.35 km（绕行高 LWC 云团）"),
        ("03_hac_safety", "hac_ppo", 720.0, "HAC-PPO 安全层介入（t = 699–768 s）"),
        ("04_ppo_penetration", "ppo", p["salient"]["max_hazard_t"],
         "PPO 穿云：h = 0.95，最小净距 −0.49 km"),
        ("05_end", "hac_ppo", min(h["t"][-1], p["t"][-1]), "回合结束：HAC 6.2% vs PPO 26.3% 侵入率"),
    ]
    sess = Session(1920, 1080, "capture=1&paused=1&t=0")
    try:
        for name, method, t, caption in picks:
            sess.eval(f"window.__demoSetMethod('{method}')")
            sess.eval(f"window.__demoSet({t:.2f})")
            sess.eval(f"window.__demoCaption({json.dumps(caption, ensure_ascii=False)})")
            time.sleep(0.05)
            out = FRAMES / f"frame_{name}.png"
            sess.shot(out)
            print(f"wrote {out}")
    finally:
        sess.close()


def render_ui_shots(data: Dict[str, Any]):
    SHOTS.mkdir(parents=True, exist_ok=True)
    picks = [
        ("screenshot_01.png", "hac_ppo", 470.0),
        ("screenshot_02.png", "ppo", 300.0),
        ("screenshot_03.png", "hac_ppo", 720.0),
    ]
    sess = Session(1600, 900, "paused=1&t=0")
    try:
        for name, method, t in picks:
            sess.eval(f"window.__demoSetMethod('{method}')")
            sess.eval(f"window.__demoSet({t:.2f})")
            time.sleep(0.05)
            out = SHOTS / name
            sess.shot(out)
            print(f"wrote {out}")
    finally:
        sess.close()


def main():
    data = json.loads((ROOT / "demo" / "interactive" / "episode_data.json").read_text(encoding="utf-8"))
    render_video(data)
    render_stills(data)
    render_ui_shots(data)


if __name__ == "__main__":
    main()

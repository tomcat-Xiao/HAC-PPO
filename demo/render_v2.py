"""Render the v2 raymarched scene to MP4/GIF from the same page.

All frames come from demo/interactive_v2/index.html using a GPU-backed
headless Edge session, so the video and the web page share camera, colours,
volumetric clouds and legends.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import requests
import websocket
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
PORT = 9447


class GpuSession:
    def __init__(self, width: int, height: int, query: str, html: Path):
        self.width, self.height = width, height
        self.profile = tempfile.mkdtemp(prefix="hacv2_")
        url = html.resolve().as_uri() + "?" + query
        self.proc = subprocess.Popen([
            EDGE, "--headless=new", "--allow-file-access-from-files",
            "--hide-scrollbars", "--no-first-run", "--remote-allow-origins=*",
            f"--window-size={width},{height}", f"--remote-debugging-port={PORT}",
            f"--user-data-dir={self.profile}", url,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws_url = None
        for _ in range(120):
            try:
                pages = requests.get(f"http://127.0.0.1:{PORT}/json/list", timeout=1).json()
                for pg in pages:
                    if "index.html" in pg.get("url", ""):
                        ws_url = pg["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if not ws_url:
            raise RuntimeError("cannot attach to headless Edge")
        self.ws = websocket.create_connection(ws_url, timeout=60, max_size=None)
        self._id = 0
        self.send("Page.enable")
        self.send("Emulation.setDeviceMetricsOverride", {
            "width": width, "height": height, "deviceScaleFactor": 1, "mobile": False,
        })

    def send(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self._id:
                return msg.get("result", {})

    def eval(self, expr: str):
        return self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})

    def shot(self, path: Path) -> None:
        data = self.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        Path(path).write_bytes(__import__("base64").b64decode(data["data"]))

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=8)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)


def main() -> None:
    out_dir = ROOT / "demo" / "video_v2"
    frames_dir = out_dir / "_frames"
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    html = ROOT / "demo" / "interactive_v2" / "index.html"
    p = GpuSession(1280, 720, "capture=1&paused=1&t=0", html=html)
    time.sleep(1.2)
    p.eval("window.__demoSetMethod('hac_ppo');"
           "window.__demoCaption('HAC-PPO v3 vs PPO · seed 101 / episode 2 · 实时闭环轨迹');")
    max_t = 821.0
    n = 360
    t0 = time.time()
    for i in range(n):
        t = max_t * i / (n - 1)
        p.eval(f"window.__demoSet({t:.3f})")
        p.shot(frames_dir / f"f_{i:04d}.png")
        if i % 60 == 0:
            print(f"frame {i}/{n}  {time.time()-t0:.1f}s", flush=True)
    p.close()
    print("captured", n, "frames in", round(time.time() - t0, 1), "s")

    mp4 = out_dir / "hac_ppo_vs_ppo_episode_v2.mp4"
    gif = out_dir / "hac_ppo_vs_ppo_episode_v2.gif"
    subprocess.run([
        FFMPEG, "-y", "-framerate", "30", "-i", str(frames_dir / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart", str(mp4),
    ], check=True)
    subprocess.run([
        FFMPEG, "-y", "-i", str(mp4), "-vf",
        "fps=15,scale=800:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse",
        "-loop", "0", str(gif),
    ], check=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    print("wrote", mp4, mp4.stat().st_size)
    print("wrote", gif, gif.stat().st_size)


if __name__ == "__main__":
    main()

"""Assemble demo/interactive_v2/index.html from the v1 page + volumetric patch."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "demo" / "interactive" / "index.html"
PATCH = ROOT / "demo" / "v2_patch.js"
VOL = ROOT / "demo" / "interactive_v2" / "volumes.json"
OUT = ROOT / "demo" / "interactive_v2" / "index.html"


def main():
    html = V1.read_text(encoding="utf-8")
    volumes = VOL.read_text(encoding="utf-8")
    patch = PATCH.read_text(encoding="utf-8").replace("__VOLUMES__", volumes)
    assert "</body>" in html
    html = html.replace("</body>", "<script>\n" + patch + "\n</script>\n</body>", 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()

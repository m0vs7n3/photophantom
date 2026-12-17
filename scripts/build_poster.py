#!/usr/bin/env python3
"""Build the PhotoPhantom A0 dark poster: inline renders -> HTML -> PDF (Chromium)."""
import base64
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
DELIV = ROOT / "deliverables"
TEMPLATE = Path(__file__).resolve().parent / "poster_template.html"
OUT_HTML = DELIV / "PhotoPhantom_A0_Poster.html"
OUT_PDF = DELIV / "PhotoPhantom_A0_Poster.pdf"

CHROME_CANDIDATES = [
    Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-1254/chrome-headless-shell-mac-arm64/chrome-headless-shell",
    Path.home() / "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
]


def data_uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode("ascii")


def main() -> None:
    html = TEMPLATE.read_text().replace("/*__CSS__*/", (Path(__file__).resolve().parent / "poster.css").read_text())
    for key, fn in {"__HERO_ROOM__": "hero_room.png", "__HERO_FLOOR__": "hero_floor.png",
                    "__HERO_DESK__": "hero_desk.png", "__HERO_OBJ__": "hero_object.png"}.items():
        html = html.replace(key, data_uri(fn))
    DELIV.mkdir(exist_ok=True)
    OUT_HTML.write_text(html)
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size // 1024} KB)")

    chrome = next((p for p in CHROME_CANDIDATES if p.exists()), None) or shutil.which("chrome-headless-shell")
    if not chrome:
        sys.exit("No Chromium binary found for PDF rendering")
    cmd = [str(chrome), "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
           "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not OUT_PDF.exists():
        sys.exit(f"PDF render failed: {r.stderr[-800:]}")
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

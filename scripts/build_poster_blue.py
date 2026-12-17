#!/usr/bin/env python3
"""Build the CAU-blue PhotoPhantom poster (EXERTION-style layout) -> HTML + A0 PDF."""
import base64
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
DELIV = ROOT / "deliverables"
SRC = Path(__file__).resolve().parent / "poster_blue.html"
OUT_HTML = DELIV / "PhotoPhantom_Poster_CAU_Blue.html"
OUT_PDF = DELIV / "PhotoPhantom_Poster_CAU_Blue.pdf"

CHROME = [
    Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-1254/chrome-headless-shell-mac-arm64/chrome-headless-shell",
    Path.home() / "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
]


def uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode("ascii")


def main() -> None:
    html = (SRC.read_text().replace("__ROOM__", uri("hero_room.png"))
           .replace("__OBJ__", uri("hero_object.png"))
           .replace("__DESK__", uri("hero_desk.png")))
    DELIV.mkdir(exist_ok=True)
    OUT_HTML.write_text(html)
    chrome = next((p for p in CHROME if p.exists()), None) or shutil.which("chrome-headless-shell")
    if not chrome:
        sys.exit("No Chromium binary found")
    r = subprocess.run([str(chrome), "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()],
                       capture_output=True, text=True, timeout=120)
    if not OUT_PDF.exists():
        sys.exit("PDF render failed: " + r.stderr[-600:])
    print(f"Wrote {OUT_HTML.name} ({OUT_HTML.stat().st_size // 1024} KB) and {OUT_PDF.name} ({OUT_PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

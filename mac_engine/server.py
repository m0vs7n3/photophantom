"""Mac companion server advertising _formline._tcp over Bonjour for HQ LingBot-Map 2.0 upgrades."""

from __future__ import annotations

import json
import shutil
import socket
import tempfile
import uuid
import zipfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from zeroconf import ServiceInfo, Zeroconf

from .lingbot_mps import run_lingbot_session
from .mesh_and_texture import reconstruct_textured_mesh

app = FastAPI(title="Formline Mac Companion (LingBot-Map 2.0)")
WORK_DIR = Path(tempfile.gettempdir()) / "formline_companion_jobs"
WORK_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health():
    return {"status": "ok", "engine": "LingBot-Map 2.0 (Apple Silicon MPS)", "tiers": ["mac_lite", "mac_heavy"]}


@app.post("/reconstruct")
async def reconstruct(
    bundle: UploadFile = File(...),
    tier: str = Form("mac_heavy"),
):
    if tier not in ("mac_lite", "mac_heavy"):
        return JSONResponse({"error": "invalid tier"}, status_code=400)
    job_id = str(uuid.uuid4())[:8]
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    zip_path = job_dir / "session.zip"
    with zip_path.open("wb") as f:
        shutil.copyfileobj(bundle.file, f)

    sess_dir = job_dir / "session"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(sess_dir)
    # Handle nested top-level folder inside zip
    if not (sess_dir / "manifest.json").exists():
        subs = [p for p in sess_dir.iterdir() if p.is_dir() and (p / "manifest.json").exists()]
        if subs:
            sess_dir = subs[0]
        else:
            return JSONResponse({"error": "manifest.json not found in bundle"}, status_code=400)

    lb_out = job_dir / "lingbot"
    mesh_out = job_dir / "mesh"
    lstats = run_lingbot_session(sess_dir, lb_out, tier=tier)
    mstats = reconstruct_textured_mesh(sess_dir, lb_out, mesh_out, tier=tier, use_session_poses_for_fusion=True)

    # Package mesh.glb + mesh.obj + material.mtl + texture.png + stats JSON
    out_zip = job_dir / "hq_result.zip"
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ("mesh.glb", "mesh.obj", "material.mtl", "texture.png", "mesh_stats.json"):
            p = mesh_out / name
            if p.exists():
                zf.write(p, arcname=name)
        (job_dir / "lingbot_stats.json").write_text(json.dumps(lstats, indent=2))
        zf.write(job_dir / "lingbot_stats.json", arcname="lingbot_stats.json")

    return FileResponse(out_zip, media_type="application/zip", filename=f"formline_{tier}_{job_id}.zip")


def main(port: int = 8765):
    zc = Zeroconf()
    hostname = socket.gethostname()
    ip_addr = socket.gethostbyname(hostname)
    info = ServiceInfo(
        "_formline._tcp.local.",
        f"{hostname}._formline._tcp.local.",
        addresses=[socket.inet_aton(ip_addr)],
        port=port,
        properties={"engine": "lingbot-map-v2", "tiers": "mac_lite,mac_heavy"},
    )
    zc.register_service(info)
    print(f"[companion] Advertising _formline._tcp on {ip_addr}:{port}", flush=True)
    try:
        uvicorn.run(app, host="0.0.0.0", port=port)
    finally:
        zc.unregister_service(info)
        zc.close()


if __name__ == "__main__":
    main()

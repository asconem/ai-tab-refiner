"""Python wrapper around songsterr-runner's score-to-audio alignment engine.

Invokes `songsterr-runner/prototype/notation/score-alignment.js` via Node.js to
produce `sync_map.json` (`{"bars": [{"bar_index": 0, "start_sec": ..., "end_sec": ...}, ...]}`)
directly from a `.gp` file and an audio recording.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

ALIGN_SAMPLE_RATE = 44100


def _get_ffmpeg_exe() -> str:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg is not available. Install the [ears] extra (which bundles imageio-ffmpeg):\n"
            '  uv pip install -e ".[ears]"'
        ) from exc


def _cache_key(gp_path: Path, audio_path: Path) -> str:
    gp_stat = gp_path.stat()
    au_stat = audio_path.stat()
    sig = f"{gp_path.name}:{gp_stat.st_size}:{int(gp_stat.st_mtime)}|{audio_path.name}:{au_stat.st_size}:{int(au_stat.st_mtime)}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]


def generate_sync_map_with_songsterr_runner(
    gp_path: str | Path,
    audio_path: str | Path,
    songsterr_runner_dir: str | Path,
    out_sync_map: str | Path | None = None,
    cache_dir: str | Path = ".cache",
) -> tuple[Path, dict[str, Any]]:
    """Run songsterr-runner's alignment engine to build and cache `sync_map.json`."""
    gp = Path(gp_path).resolve()
    audio = Path(audio_path).resolve()
    runner = Path(songsterr_runner_dir).resolve()

    if not gp.exists():
        raise FileNotFoundError(f"GP file not found: {gp}")
    if not audio.exists():
        raise FileNotFoundError(f"Audio file not found: {audio}")

    align_js = runner / "prototype" / "notation" / "score-alignment.js"
    if not align_js.exists():
        raise FileNotFoundError(
            f"songsterr-runner alignment engine not found at {align_js}"
        )

    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js (`node`) is required on PATH to run songsterr-runner's alignment engine.")

    if out_sync_map is None:
        sync_path = Path(cache_dir) / "sync_maps" / f"{gp.stem}_{_cache_key(gp, audio)}_sync_map.json"
    else:
        sync_path = Path(out_sync_map)

    if sync_path.exists() and sync_path.stat().st_size > 0:
        return sync_path, json.loads(sync_path.read_text(encoding="utf-8"))

    ffmpeg = _get_ffmpeg_exe()
    bridge_cjs = Path(__file__).resolve().parent / "songsterr_align_bridge.cjs"

    with tempfile.TemporaryDirectory(prefix="ai_tab_refiner_align_") as tmp_dir:
        pcm_path = Path(tmp_dir) / "audio_44100_stereo.f32"
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(audio),
                "-vn",
                "-ac",
                "2",
                "-ar",
                str(ALIGN_SAMPLE_RATE),
                "-f",
                "f32le",
                str(pcm_path),
            ],
            check=True,
        )

        sync_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                node,
                str(bridge_cjs),
                str(runner),
                str(gp),
                str(pcm_path),
                str(ALIGN_SAMPLE_RATE),
                str(sync_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"songsterr-runner alignment failed (exit {proc.returncode}):\n"
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )

    payload = json.loads(sync_path.read_text(encoding="utf-8"))
    return sync_path, payload

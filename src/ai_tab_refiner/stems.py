"""Moises stem preparation utilities (`prep-stems`).

Takes isolated Moises stems (`lead`, `rhythm`, `bass`, `drums`, etc.) — OR
already-mixed drum-anchored audio files — and produces:
1. Drum-anchored audio mixes (`<part>+drums.wav`, drums mixed at `-6 dB` so
   Songsterr AI locks onto the exact same tempo/bar grid across every run),
2. Fast, compact YouTube-ready `.mp4` videos (`1 fps` static frame + high-bitrate
   AAC audio via bundled `imageio-ffmpeg`) for instant Unlisted upload,
3. A `stems_manifest.json` linking each part to its solo stem WAV (for later
   Demucs-free per-track verification in `audit` / `refine` / `assemble`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import http.server
import importlib.util
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

import numpy as np
import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".webm"}

_PART_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("drums", re.compile(r"\bdrums?\b|\bperc", re.I)),
    ("lead", re.compile(r"\blead\b|\bsolo\b", re.I)),
    ("rhythm", re.compile(r"\brhythm\b|\brhy\b|\bacoustic\b", re.I)),
    ("bass", re.compile(r"\bbass\b", re.I)),
    ("guitar", re.compile(r"\bguitars?\b|\bgtrs?\b", re.I)),
    ("vocals", re.compile(r"\bvocal|\bvoice\b|\bvox\b", re.I)),
    ("keys", re.compile(r"\bpiano\b|\bkeys?\b|\bsynth\b|\borgan\b", re.I)),
    ("other", re.compile(r"\bother\b", re.I)),
    ("metronome", re.compile(r"\bmetronome\b|\bclick[\s_-]*track\b", re.I)),
    ("mix", re.compile(r"\bfull[\s_-]*mix\b|\bmaster[\s_-]*mix\b", re.I)),
]

_MOISES_KHZ_PART_RE = re.compile(r"\b\d+(?:\.\d+)?\s*khz\s*-\s*([^-]+?)(?:\s*-|$)", re.I)
_MOISES_BARE_MIX_KHZ_RE = re.compile(r"-\s*\d+(?:\.\d+)?\s*khz\s*$", re.I)
_PREMIXED_DRUMS_RE = re.compile(
    r"(?:\b(?:lead|solo|rhythm|rhy|acoustic|bass|guitars?|gtrs?|keys|piano|synth|organ)\b"
    r"[\s_+-]*(?:\+|with|and)?[\s_+-]*drums?\b|\+\s*drums?\b)",
    re.I,
)


@dataclass(frozen=True)
class PreparedStemAsset:
    """Outputs generated for a single musical part (e.g. lead, rhythm, bass)."""

    part: str
    solo_wav: str | None
    anchored_wav: str
    youtube_mp4: str
    drum_anchored: bool
    duration_sec: float


@dataclass
class PrepStemsManifest:
    """Manifest saved alongside prepared Moises mixes and YouTube MP4s."""

    input_dir: str
    output_dir: str
    drums_wav: str | None
    drums_gain_db: float
    assets: list[PreparedStemAsset] = field(default_factory=list)
    track_tunings: list[str] = field(default_factory=list)
    separator: dict[str, Any] | None = None
    youtube_uploads: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload: dict[str, Any] = {
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "drums_wav": self.drums_wav,
            "drums_gain_db": self.drums_gain_db,
            "assets": [asdict(a) for a in self.assets],
        }
        if self.track_tunings:
            payload["track_tunings"] = list(self.track_tunings)
        if self.separator:
            payload["separator"] = dict(self.separator)
        if self.youtube_uploads:
            payload["youtube_uploads"] = dict(self.youtube_uploads)
        return payload

    @classmethod
    def load_json(cls, path: str | Path) -> PrepStemsManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        assets = [
            PreparedStemAsset(
                part=str(a.get("part", "")),
                solo_wav=a.get("solo_wav"),
                anchored_wav=str(a.get("anchored_wav") or ""),
                youtube_mp4=str(a.get("youtube_mp4") or ""),
                drum_anchored=bool(a.get("drum_anchored", False)),
                duration_sec=float(a.get("duration_sec", 0.0)),
            )
            for a in raw.get("assets", [])
        ]
        tunings = [str(x).strip() for x in raw.get("track_tunings", []) if str(x).strip()]
        sep = raw.get("separator") if isinstance(raw.get("separator"), dict) else None
        yt_up = (
            {str(k): dict(v) for k, v in raw["youtube_uploads"].items() if isinstance(v, dict)}
            if isinstance(raw.get("youtube_uploads"), dict)
            else {}
        )
        return cls(
            input_dir=str(raw.get("input_dir", "")),
            output_dir=str(raw.get("output_dir", "")),
            drums_wav=raw.get("drums_wav"),
            drums_gain_db=float(raw.get("drums_gain_db", -6.0)),
            assets=assets,
            track_tunings=tunings,
            separator=sep,
            youtube_uploads=yt_up,
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


def sync_manifest_track_tunings(
    stems_dir: str | Path,
    explicit_specs: list[str] | tuple[str, ...] | None = None,
    *,
    clear: bool = False,
) -> list[str]:
    """Load or persist per-song `track_tunings` overrides in `<stems_dir>/prepared/stems_manifest.json`."""
    manifest_p = Path(stems_dir) / "prepared" / "stems_manifest.json"
    data: dict = {}
    if manifest_p.is_file():
        try:
            data = json.loads(manifest_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}

    if clear:
        if "track_tunings" in data and manifest_p.is_file():
            data.pop("track_tunings", None)
            manifest_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return []

    cleaned_explicit = [s.strip() for s in (explicit_specs or []) if s and s.strip()]
    if cleaned_explicit:
        data["track_tunings"] = cleaned_explicit
        manifest_p.parent.mkdir(parents=True, exist_ok=True)
        manifest_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return cleaned_explicit

    saved = data.get("track_tunings")
    if isinstance(saved, list):
        return [str(s).strip() for s in saved if str(s).strip()]
    return []


def get_ffmpeg_exe() -> str:
    """Resolve `ffmpeg` from PATH or bundled `imageio-ffmpeg`."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg is required. Install the [ears] extra (which bundles imageio-ffmpeg):\n"
            '  uv pip install -e ".[ears]"'
        ) from exc


def decode_to_stereo_wav(src_audio: str | Path, out_wav: str | Path, sample_rate: int = 44100) -> Path:
    """Decode any audio format (WAV/MP3/FLAC/M4A) to a 44.1 kHz stereo 16-bit WAV."""
    src = Path(src_audio)
    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ],
        check=True,
    )
    return dst


def mix_stem_with_drums(
    stem_audio: str | Path,
    drums_audio: str | Path,
    out_wav: str | Path,
    *,
    drums_gain_db: float = -6.0,
    sample_rate: int = 44100,
) -> tuple[Path, float]:
    """Mix an isolated instrument stem with drums (attenuated by `drums_gain_db`) without clipping."""
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp_stem = out.with_suffix(".stem_tmp.wav")
    tmp_drums = out.with_suffix(".drums_tmp.wav")
    try:
        decode_to_stereo_wav(stem_audio, tmp_stem, sample_rate=sample_rate)
        decode_to_stereo_wav(drums_audio, tmp_drums, sample_rate=sample_rate)

        y_stem, sr1 = sf.read(str(tmp_stem), dtype="float32", always_2d=True)
        y_drums, sr2 = sf.read(str(tmp_drums), dtype="float32", always_2d=True)
        assert sr1 == sr2 == sample_rate

        n = max(len(y_stem), len(y_drums))
        mixed = np.zeros((n, 2), dtype=np.float32)
        mixed[: len(y_stem)] += y_stem
        drums_scale = float(10.0 ** (drums_gain_db / 20.0))
        mixed[: len(y_drums)] += y_drums * drums_scale

        peak = float(np.max(np.abs(mixed))) if n > 0 else 0.0
        if peak > 0.98:
            mixed *= 0.98 / peak

        sf.write(str(out), mixed, sample_rate, subtype="PCM_16")
        return out, round(n / float(sample_rate), 2)
    finally:
        tmp_stem.unlink(missing_ok=True)
        tmp_drums.unlink(missing_ok=True)


def wrap_audio_to_youtube_mp4(
    audio_path: str | Path,
    out_mp4: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Wrap an audio file into a tiny 1-fps black-screen MP4 suitable for fast Unlisted YouTube upload."""
    src = Path(audio_path)
    dst = Path(out_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=1280x720:r=1",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-tune",
        "stillimage",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
    ]
    if title:
        cmd.extend(["-metadata", f"title={title}"])
    cmd.extend(["-shortest", "-movflags", "+faststart", str(dst)])
    subprocess.run(cmd, check=True)
    return dst


def discover_moises_stems(stems_dir: str | Path) -> tuple[dict[str, Path], Path | None, bool]:
    """Scan a directory of Moises audio files and classify parts + optional drums stem.

    Returns `(part_files, drums_file, already_drum_mixed)`.
    """
    root = Path(stems_dir)
    if not root.exists():
        raise FileNotFoundError(f"Stems directory not found: {root}")

    audio_files = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_files:
        raise FileNotFoundError(f"No audio files ({', '.join(sorted(AUDIO_EXTENSIONS))}) found in {root}")

    # Detect whether the user already pre-mixed `lead+drums` / `rhythm+drums` files
    premixed_files = [p for p in audio_files if _PREMIXED_DRUMS_RE.search(p.stem)]
    if premixed_files and len(premixed_files) == len(audio_files):
        parts: dict[str, Path] = {}
        for p in premixed_files:
            cleaned = re.sub(r"[\s_+&-]*drums?.*$", "", p.stem, flags=re.I).strip(" _-+")
            part_name = _classify_part_name(cleaned or p.stem)
            parts[part_name] = p
        return parts, None, True

    drums_file: Path | None = None
    part_files: dict[str, Path] = {}
    for p in audio_files:
        if _PREMIXED_DRUMS_RE.search(p.stem):
            cleaned = re.sub(r"[\s_+&-]*drums?.*$", "", p.stem, flags=re.I).strip(" _-+")
            part_files[_classify_part_name(cleaned or p.stem)] = p
            continue
        part = _classify_part_name(p.stem)
        if part == "drums":
            drums_file = p
        elif part not in {"vocals", "other", "keys", "mix", "metronome"}:
            # Handle duplicate names safely
            key = part
            suffix = 2
            while key in part_files:
                key = f"{part}_{suffix}"
                suffix += 1
            part_files[key] = p

    return part_files, drums_file, False


def _classify_part_name(stem_name: str) -> str:
    m_khz = _MOISES_KHZ_PART_RE.search(stem_name)
    if m_khz is None and _MOISES_BARE_MIX_KHZ_RE.search(stem_name):
        # Moises full-mix download alongside stems (e.g. `Can't Stop - 8DyziWtkfBw - 48kHz.wav`)
        prefix_only = _MOISES_BARE_MIX_KHZ_RE.sub("", stem_name)
        norm_prefix = re.sub(r"[_\-+]+", " ", prefix_only)
        if not any(pat.search(norm_prefix) for _, pat in _PART_PATTERNS):
            return "mix"
    target = m_khz.group(1) if m_khz is not None else stem_name
    normalized = re.sub(r"[_\-+]+", " ", target)
    for label, pat in _PART_PATTERNS:
        if pat.search(normalized):
            return label
    if m_khz is not None:
        normalized_full = re.sub(r"[_\-+]+", " ", stem_name)
        for label, pat in _PART_PATTERNS:
            if pat.search(normalized_full):
                return label
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", target.strip().lower()).strip("_")
    return safe or "stem"


def prep_moises_stems(
    stems_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    drums_gain_db: float = -6.0,
    explicit_parts: Mapping[str, Path] | None = None,
    drums_path: Path | None = None,
    skip_mp4: bool = False,
) -> PrepStemsManifest:
    """Prepare Moises stems into drum-anchored WAV mixes + YouTube-ready MP4s + manifest."""
    in_dir = Path(stems_dir).resolve()
    out_dir = Path(output_dir).resolve() if output_dir is not None else (in_dir / "prepared")
    mixes_dir = out_dir / "mixes"
    yt_dir = out_dir / "youtube"
    solo_dir = out_dir / "solo_wavs"
    mixes_dir.mkdir(parents=True, exist_ok=True)
    if not skip_mp4:
        yt_dir.mkdir(parents=True, exist_ok=True)

    if explicit_parts is not None:
        part_files = {k: Path(v) for k, v in explicit_parts.items()}
        detected_drums = Path(drums_path) if drums_path is not None else None
        already_mixed = detected_drums is None
    else:
        part_files, detected_drums, already_mixed = discover_moises_stems(in_dir)
        if drums_path is not None:
            detected_drums = Path(drums_path)
            already_mixed = False

    existing_tunings: list[str] = []
    existing_separator: dict[str, Any] | None = None
    existing_yt_uploads: dict[str, dict[str, Any]] = {}
    manifest_file = out_dir / "stems_manifest.json"
    if manifest_file.is_file():
        try:
            old_m = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(old_m.get("track_tunings"), list):
                existing_tunings = [str(x).strip() for x in old_m["track_tunings"] if str(x).strip()]
            if isinstance(old_m.get("separator"), dict):
                existing_separator = dict(old_m["separator"])
            if isinstance(old_m.get("youtube_uploads"), dict):
                existing_yt_uploads = {
                    str(k): dict(v) for k, v in old_m["youtube_uploads"].items() if isinstance(v, dict)
                }
        except (OSError, json.JSONDecodeError):
            pass

    manifest = PrepStemsManifest(
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        drums_wav=str(detected_drums) if detected_drums is not None else None,
        drums_gain_db=drums_gain_db,
        track_tunings=existing_tunings,
        separator=existing_separator,
        youtube_uploads=existing_yt_uploads,
    )

    for part, src_path in sorted(part_files.items()):
        is_premixed_name = bool(_PREMIXED_DRUMS_RE.search(src_path.stem))
        if detected_drums is not None and not already_mixed and not is_premixed_name:
            solo_wav = solo_dir / f"{part}.wav"
            decode_to_stereo_wav(src_path, solo_wav)
            anchored_wav = mixes_dir / f"{part}+drums.wav"
            _, dur_sec = mix_stem_with_drums(
                solo_wav,
                detected_drums,
                anchored_wav,
                drums_gain_db=drums_gain_db,
            )
            drum_anchored = True
            solo_str: str | None = str(solo_wav)
        else:
            anchored_wav = mixes_dir / f"{part}+drums.wav"
            decode_to_stereo_wav(src_path, anchored_wav)
            info = sf.info(str(anchored_wav))
            dur_sec = round(info.frames / float(info.samplerate), 2)
            drum_anchored = is_premixed_name or already_mixed
            solo_str = None if drum_anchored else str(anchored_wav)

        raw_slug = re.sub(r"[^a-zA-Z0-9]+", "-", in_dir.name).strip("-").lower()
        generic_dirs = {"moises", "stems", "in", "input", "audio", "wavs", "raw"}
        slug_prefix = f"{raw_slug}-" if raw_slug and raw_slug not in generic_dirs else ""
        part_upper = part.upper()
        mp4_name = f"{slug_prefix}{part_upper}-drums.mp4"
        mp4_title = f"{raw_slug} {part_upper} drums".strip() if slug_prefix else f"{part_upper} drums"
        mp4_path = yt_dir / mp4_name
        if not skip_mp4:
            wrap_audio_to_youtube_mp4(anchored_wav, mp4_path, title=mp4_title)

        manifest.assets.append(
            PreparedStemAsset(
                part=part,
                solo_wav=solo_str,
                anchored_wav=str(anchored_wav),
                youtube_mp4=str(mp4_path) if not skip_mp4 else "",
                drum_anchored=drum_anchored,
                duration_sec=dur_sec,
            )
        )

    manifest.save_json(out_dir / "stems_manifest.json")
    return manifest


_DERIVED_GP_SUFFIXES = ("-moises-assembled", "-assembled", "-moises-local", "-optimized", "-refined")


def is_derived_gp_stem(stem: str) -> bool:
    """Return True if `stem` is an output/intermediate GP build rather than a raw Master/stem GP."""
    sl = stem.lower()
    return any(sl.endswith(sfx) for sfx in _DERIVED_GP_SUFFIXES)


@dataclass
class StemsCleanupReport:
    """Summary of automatic workspace & Moises stem directory cleanup."""

    removed_files: int = 0
    reclaimed_bytes: int = 0
    relocated_masters: list[str] = field(default_factory=list)
    pruned_paths: list[str] = field(default_factory=list)

    @property
    def reclaimed_mb(self) -> float:
        return self.reclaimed_bytes / (1024.0 * 1024.0)


def relocate_workspace_master_gp(master_gp: str | Path) -> tuple[Path, bool]:
    """If `master_gp` is a raw Master `.gp` sitting at `workspace/` root, move it to `workspace/masters/`."""
    p = Path(master_gp)
    if not p.exists() or not p.is_file() or p.suffix.lower() != ".gp" or is_derived_gp_stem(p.stem):
        return p, False
    parent = p.resolve().parent
    if parent.name.lower() != "workspace":
        return p, False
    if not ((parent / "moises").is_dir() or (parent / "masters").is_dir()):
        return p, False
    masters_dir = parent / "masters"
    masters_dir.mkdir(parents=True, exist_ok=True)
    dest = masters_dir / p.name
    if dest.resolve() == p.resolve():
        return p, False
    shutil.move(str(p), str(dest))
    # Preserve relative path style when caller passed a relative path
    if not p.is_absolute():
        return p.parent / "masters" / p.name, True
    return dest, True


def _infer_needed_mix_parts_from_gps(stems_dir: Path) -> set[str]:
    """Inspect uploaded stem `.gp` files in `stems_dir` to determine which `*+drums.wav` mixes are needed."""
    gps = [
        g
        for g in stems_dir.glob("*.gp")
        if g.is_file() and not is_derived_gp_stem(g.stem)
    ]
    needed: set[str] = set()
    for g in gps:
        sl = g.stem.lower()
        if "lead" in sl or "solo" in sl:
            needed.add("lead")
        elif "rhythm" in sl or "rhy" in sl:
            needed.add("rhythm")
        elif "bass" in sl:
            needed.add("bass")
        elif "guitar" in sl or "gtr" in sl:
            needed.add("guitar")
        else:
            # Unlabeled stem export: keep guitar mixes so CQT classification stays reproducible
            needed.update(("lead", "rhythm", "guitar"))
    return needed


def cleanup_moises_stems_dir(
    stems_dir: str | Path,
    *,
    stage: str = "post_assemble",
    keep_mix_parts: set[str] | None = None,
    master_stem: str | None = None,
) -> StemsCleanupReport:
    """Prune redundant audio/video/intermediate files from a Moises song directory.

    Stages:
    - `post_triage`: Once `prepared/solo_wavs/` and recommended YouTube `.mp4`s are built, deletes
      raw 48 kHz WAVs (`Drums`, `Vocals`, `Other`, `Piano`, `Lead`, `Rhythm`, `Bass`), unused
      `keys`/`vocals`/`other` mixes, and unkept `*+drums.wav` mixes while keeping `youtube/*.mp4`
      and `*-moises-local.gp` intact for the upcoming stem upload.
    - `post_assemble`: Also deletes finished `prepared/youtube/*.mp4` videos, intermediate
      `*-moises-local.gp` previews, and any `*+drums.wav` mixes without a corresponding stem `.gp`,
      keeping `prepared/solo_wavs/` + active stem `prepared/mixes/` + clean `stems_manifest.json`
      for instant future tab regeneration.
    """
    if stage not in {"post_triage", "post_assemble"}:
        raise ValueError(f"Unsupported cleanup stage: {stage!r}")

    root = Path(stems_dir)
    rep = StemsCleanupReport()
    if not root.exists() or not root.is_dir():
        return rep

    prep_dir = root / "prepared"
    solo_dir = prep_dir / "solo_wavs"
    mix_dir = prep_dir / "mixes"
    yt_dir = prep_dir / "youtube"

    def _unlink_tracked(fp: Path) -> None:
        if fp.exists() and fp.is_file():
            sz = fp.stat().st_size
            fp.unlink()
            rep.removed_files += 1
            rep.reclaimed_bytes += sz
            rep.pruned_paths.append(str(fp))

    # 1. Raw top-level WAVs: ONLY delete when every discovered fretted part has a verified solo WAV
    raw_audios = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
    if raw_audios and solo_dir.is_dir():
        fretted_raw_parts: set[str] = set()
        for p in raw_audios:
            part = _classify_part_name(p.stem)
            if part in {"lead", "rhythm", "bass", "guitar"}:
                fretted_raw_parts.add(part)
        solos_ready = bool(fretted_raw_parts) and all(
            (solo_dir / f"{pt}.wav").is_file() and (solo_dir / f"{pt}.wav").stat().st_size > 1024
            for pt in fretted_raw_parts
        )
        if solos_ready:
            for raw_p in raw_audios:
                _unlink_tracked(raw_p)

    # 2. Unused non-fretted prepared WAVs (`keys`, `vocals`, `other`, `mix`, `metronome`)
    for extra in ("keys", "vocals", "other", "mix", "metronome"):
        _unlink_tracked(solo_dir / f"{extra}.wav")
        _unlink_tracked(mix_dir / f"{extra}+drums.wav")

    # 3. Unused `*+drums.wav` mixes
    if keep_mix_parts is not None:
        needed_mixes = {p.lower() for p in keep_mix_parts}
    elif stage == "post_triage":
        needed_mixes = {"lead", "rhythm", "guitar"} | _infer_needed_mix_parts_from_gps(root)
        if yt_dir.is_dir():
            for mp4 in yt_dir.glob("*.mp4"):
                ml = mp4.stem.lower()
                for pt in ("lead", "rhythm", "bass", "guitar"):
                    if pt in ml:
                        needed_mixes.add(pt)
    else:
        needed_mixes = _infer_needed_mix_parts_from_gps(root)

    if mix_dir.is_dir():
        for pt in ("lead", "rhythm", "bass", "guitar"):
            if pt not in needed_mixes:
                _unlink_tracked(mix_dir / f"{pt}+drums.wav")

    # 4. Post-assemble finalization: prune finished YouTube MP4s & obsolete `-moises-local.gp` previews
    if stage == "post_assemble":
        if yt_dir.is_dir():
            for f in list(yt_dir.iterdir()):
                if f.is_file():
                    _unlink_tracked(f)
            if not any(yt_dir.iterdir()):
                yt_dir.rmdir()

        for local_gp in list(root.glob("*-moises-local.gp")):
            _unlink_tracked(local_gp)
        if master_stem:
            for cand_dir in (root.resolve().parent.parent, root.resolve().parent.parent / "masters"):
                if cand_dir.is_dir():
                    _unlink_tracked(cand_dir / f"{master_stem}-moises-local.gp")

    if mix_dir.is_dir() and not any(mix_dir.iterdir()):
        mix_dir.rmdir()

    # 5. Keep `stems_manifest.json` free of dangling file paths
    manifest_p = prep_dir / "stems_manifest.json"
    if manifest_p.is_file():
        try:
            mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
            mdata["input_dir"] = str(root.resolve())
            mdata["output_dir"] = str(prep_dir.resolve())
            if mdata.get("drums_wav") and not Path(mdata["drums_wav"]).exists():
                mdata["drums_wav"] = None
            cleaned_assets = []
            for a in mdata.get("assets", []):
                pk = str(a.get("part", "")).lower()
                if pk not in {"lead", "rhythm", "bass", "guitar"}:
                    continue
                sw = solo_dir / f"{pk}.wav"
                aw = mix_dir / f"{pk}+drums.wav"
                yw_raw = a.get("youtube_mp4")
                yw = (yt_dir / Path(yw_raw).name) if (yw_raw and yt_dir.is_dir()) else None
                a["solo_wav"] = str(sw.resolve()) if sw.is_file() else None
                a["anchored_wav"] = str(aw.resolve()) if aw.is_file() else None
                a["youtube_mp4"] = str(yw.resolve()) if (yw is not None and yw.is_file()) else None
                cleaned_assets.append(a)
            mdata["assets"] = cleaned_assets
            manifest_p.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass

    return rep


def cleanup_workspace(workspace_dir: str | Path = "workspace") -> StemsCleanupReport:
    """Organize `workspace/` (`masters/` + clean `moises/<slug>/` folders) without touching active songs."""
    ws = Path(workspace_dir)
    total = StemsCleanupReport()
    if not ws.is_dir():
        return total

    moises_root = ws / "moises"
    masters_dir = ws / "masters"

    # 1. Relocate any raw Master `.gp` files sitting at `workspace/` root into `workspace/masters/`
    for gp in sorted(ws.glob("*.gp")):
        if is_derived_gp_stem(gp.stem):
            continue
        masters_dir.mkdir(parents=True, exist_ok=True)
        dest = masters_dir / gp.name
        if dest.resolve() != gp.resolve():
            shutil.move(str(gp), str(dest))
            total.relocated_masters.append(str(dest))

    # Collect stems of songs that already have a final `*-assembled.gp` at `workspace/` root
    assembled_base_stems: set[str] = set()
    for gp in ws.glob("*.gp"):
        sl = gp.stem
        for sfx in ("-moises-assembled", "-assembled"):
            if sl.lower().endswith(sfx):
                assembled_base_stems.add(sl[: len(sl) - len(sfx)].lower())
                break

    # Remove stale `*-moises-local.gp` at `workspace/` root or `workspace/masters/` if already assembled
    for check_dir in (ws, masters_dir):
        if not check_dir.is_dir():
            continue
        for local_gp in list(check_dir.glob("*-moises-local.gp")):
            base_s = local_gp.stem[: len(local_gp.stem) - len("-moises-local")].lower()
            if base_s in assembled_base_stems:
                sz = local_gp.stat().st_size
                local_gp.unlink()
                total.removed_files += 1
                total.reclaimed_bytes += sz
                total.pruned_paths.append(str(local_gp))

    if not moises_root.is_dir():
        return total

    def _norm_tokens(text: str) -> set[str]:
        toks = [t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) >= 3 and not t.isdigit()]
        return set(toks)

    assembled_token_sets = [_norm_tokens(s) for s in assembled_base_stems if _norm_tokens(s)]

    for song_dir in sorted(d for d in moises_root.iterdir() if d.is_dir()):
        # Determine whether this Moises folder already has a completed assembled GP at workspace/ root
        local_previews = list(song_dir.glob("*-moises-local.gp"))
        has_pending_mp4 = (song_dir / "prepared" / "youtube").is_dir() and any(
            (song_dir / "prepared" / "youtube").glob("*.mp4")
        )
        is_completed = False
        matched_master_stem: str | None = None
        if local_previews:
            lp_stem = local_previews[0].stem
            base_raw = lp_stem[: len(lp_stem) - len("-moises-local")]
            if base_raw.lower() in assembled_base_stems:
                is_completed = True
                matched_master_stem = base_raw
        else:
            slug_toks = _norm_tokens(song_dir.name)
            if slug_toks and any(slug_toks <= a_toks or a_toks <= slug_toks for a_toks in assembled_token_sets):
                is_completed = True
            elif not has_pending_mp4 and any(
                g for g in song_dir.glob("*.gp") if not is_derived_gp_stem(g.stem)
            ):
                is_completed = True

        stage = "post_assemble" if is_completed else "post_triage"
        sub = cleanup_moises_stems_dir(song_dir, stage=stage, master_stem=matched_master_stem)
        total.removed_files += sub.removed_files
        total.reclaimed_bytes += sub.reclaimed_bytes
        total.pruned_paths.extend(sub.pruned_paths)

    return total


# ---------------------------------------------------------------------------
# Pluggable Automated Stem Separation (`StemSeparator`: Music.ai / Demucs / Local)
# ---------------------------------------------------------------------------

DEFAULT_MUSIC_AI_BASE_URL = "https://api.music.ai/v1"
DEFAULT_MUSIC_AI_WORKFLOW = "ai-tab-refiner-stems"

_NON_AUDIO_SIDE_EXTENSIONS = {".json", ".txt", ".csv", ".lrc", ".srt", ".vtt", ".xml", ".mid", ".midi", ".gp"}

HttpTransportFn = Callable[[str, str, Mapping[str, str], bytes | None], tuple[int, bytes]]


def derive_song_slug(source_name: str) -> str:
    """Derive a clean lowercase directory slug (e.g. `'iron-maiden-the-trooper'`) from a `.gp` or audio filename."""
    stem = Path(source_name).stem
    for sfx in _DERIVED_GP_SUFFIXES:
        if stem.lower().endswith(sfx):
            stem = stem[: len(stem) - len(sfx)]
            break
    # Strip trailing Songsterr export dates like `-12-14-2026` or `(1)`
    stem = re.sub(r"[\s_-]*\(\d+\)\s*$", "", stem)
    stem = re.sub(r"-\d{1,2}-\d{1,2}-\d{4}$", "", stem)
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()
    return slug or "song-stems"


def normalize_separated_part_name(raw_key: str) -> str:
    """Map Music.ai / Moises / Demucs output port names onto canonical `ai-tab-refiner` stem names.

    Examples:
    - `'solo_guitars'` / `'electric_lead'` / `'guitar_solo'` -> `'lead'`
    - `'rhythm_guitars'` / `'acoustic_guitar'` / `'clean_guitar'` -> `'rhythm'`
    - `'guitars'` / `'all_guitars'` -> `'guitar'`
    - `'bass_guitar'` -> `'bass'`, `'drum_kit'` -> `'drums'`
    """
    cleaned = re.sub(r"[_\-+./]+", " ", raw_key.strip().lower())
    if re.search(r"\b(lead|solo)\b", cleaned) and not re.search(r"\bvocal|\bvoice|\bvox", cleaned):
        return "lead"
    if re.search(r"\b(rhythm|rhy|acoustic|clean\s+guitar)\b", cleaned):
        return "rhythm"
    if re.search(r"\bdrums?\b|\bperc|\bdrum\s*kit\b", cleaned):
        return "drums"
    if re.search(r"\bbass\b", cleaned):
        return "bass"
    if re.search(r"\bguitars?\b|\bgtrs?\b", cleaned):
        return "guitar"
    if re.search(r"\bvocal|\bvoice\b|\bvox\b|\bsinger\b", cleaned):
        return "vocals"
    if re.search(r"\bpiano\b|\bkeys?\b|\bkeyboard|\bsynth\b|\borgan\b|\bstrings\b|\bwind\b|\bbrass\b", cleaned):
        return "keys"
    if re.search(r"\bother\b|\baccompaniment\b|\brest\b", cleaned):
        return "other"
    return _classify_part_name(raw_key)


def _sum_stereo_wavs(
    src_paths: Sequence[Path],
    out_wav: Path,
    *,
    sample_rate: int = 44100,
) -> Path:
    """Decode one or more stem files to 44.1 kHz stereo and sum sample-accurately without clipping."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if len(src_paths) == 1:
        return decode_to_stereo_wav(src_paths[0], out_wav, sample_rate=sample_rate)

    decoded_arrays: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix="stem_coalesce_") as tmp_d:
        for idx, sp in enumerate(src_paths):
            tmp_w = Path(tmp_d) / f"part_{idx}.wav"
            decode_to_stereo_wav(sp, tmp_w, sample_rate=sample_rate)
            y, sr = sf.read(str(tmp_w), dtype="float32", always_2d=True)
            assert sr == sample_rate
            decoded_arrays.append(y)

    max_len = max((len(a) for a in decoded_arrays), default=0)
    mixed = np.zeros((max_len, 2), dtype=np.float32)
    for arr in decoded_arrays:
        ch = min(2, arr.shape[1])
        mixed[: len(arr), :ch] += arr[:, :ch]
    peak = float(np.max(np.abs(mixed))) if max_len > 0 else 0.0
    if peak > 0.98:
        mixed *= 0.98 / peak
    sf.write(str(out_wav), mixed, sample_rate, subtype="PCM_16")
    return out_wav


def has_existing_separated_stems(stems_dir: str | Path) -> bool:
    """Return True if `stems_dir` already has prepared solo WAVs or raw stem audio files."""
    root = Path(stems_dir)
    if not root.is_dir():
        return False
    solo_dir = root / "prepared" / "solo_wavs"
    if solo_dir.is_dir():
        for pt in ("lead", "rhythm", "guitar", "bass"):
            sw = solo_dir / f"{pt}.wav"
            if sw.is_file() and sw.stat().st_size > 1024:
                return True
    try:
        parts, _, _ = discover_moises_stems(root)
        return any(k in {"lead", "rhythm", "guitar", "bass"} for k in parts)
    except FileNotFoundError:
        return False


def _collect_cached_separation_result(
    provider: str,
    out_dir: Path,
    *,
    prep: bool,
    skip_mp4: bool,
    drums_gain_db: float,
    workflow: str | None = None,
) -> StemSeparationResult:
    """Build a `StemSeparationResult(cached=True)` from existing stems on disk without re-separating."""
    manifest_p = out_dir / "prepared" / "stems_manifest.json"
    manifest: PrepStemsManifest | None = None
    if prep and not manifest_p.is_file():
        manifest = prep_moises_stems(out_dir, drums_gain_db=drums_gain_db, skip_mp4=skip_mp4)
    elif manifest_p.is_file():
        try:
            manifest = PrepStemsManifest.load_json(manifest_p)
        except (OSError, json.JSONDecodeError):
            manifest = None

    stem_paths: dict[str, str] = {}
    solo_dir = out_dir / "prepared" / "solo_wavs"
    if solo_dir.is_dir():
        for wav in sorted(solo_dir.glob("*.wav")):
            stem_paths[wav.stem.lower()] = str(wav.resolve())
    drums_path: str | None = manifest.drums_wav if (manifest and manifest.drums_wav) else None
    if not stem_paths:
        parts, d_file, _ = discover_moises_stems(out_dir)
        stem_paths = {k: str(v.resolve()) for k, v in parts.items()}
        if d_file is not None:
            drums_path = str(d_file.resolve())
            stem_paths["drums"] = drums_path

    return StemSeparationResult(
        provider=provider,
        output_dir=str(out_dir.resolve()),
        stem_paths=stem_paths,
        drums_path=drums_path,
        manifest=manifest,
        workflow=workflow,
        cached=True,
    )


@dataclass
class StemSeparationResult:
    """Outputs produced by a `StemSeparator.separate(...)` run."""

    provider: str
    output_dir: str
    stem_paths: dict[str, str] = field(default_factory=dict)
    drums_path: str | None = None
    manifest: PrepStemsManifest | None = None
    job_id: str | None = None
    workflow: str | None = None
    cached: bool = False


class StemSeparator(ABC):
    """Pluggable interface for automated multi-stem audio separation."""

    provider_name: str = "base"

    @abstractmethod
    def separate(
        self,
        audio_path: str | Path | None,
        output_dir: str | Path,
        *,
        prep: bool = True,
        skip_mp4: bool = True,
        drums_gain_db: float = -6.0,
        force: bool = False,
    ) -> StemSeparationResult:
        """Separate `audio_path` into isolated stems under `output_dir` and optionally run `prep_moises_stems`."""


class LocalDirStemSeparator(StemSeparator):
    """No-API separator that discovers existing Moises/stem WAVs in `output_dir` and prepares them."""

    provider_name = "local"

    def separate(
        self,
        audio_path: str | Path | None,
        output_dir: str | Path,
        *,
        prep: bool = True,
        skip_mp4: bool = True,
        drums_gain_db: float = -6.0,
        force: bool = False,
    ) -> StemSeparationResult:
        out_dir = Path(output_dir).resolve()
        if not has_existing_separated_stems(out_dir):
            raise FileNotFoundError(
                f"No existing separated stems found in {out_dir}. "
                "Export stem WAVs into that folder or pass `--separator music-ai` / `--separator demucs`."
            )
        if force and prep:
            raw_parts_exist = False
            try:
                pts, _, _ = discover_moises_stems(out_dir)
                raw_parts_exist = bool(pts)
            except FileNotFoundError:
                raw_parts_exist = False
            if raw_parts_exist:
                manifest = prep_moises_stems(
                    out_dir, drums_gain_db=drums_gain_db, skip_mp4=skip_mp4
                )
                stem_paths = {
                    a.part: a.solo_wav
                    for a in manifest.assets
                    if a.solo_wav
                }
                return StemSeparationResult(
                    provider=self.provider_name,
                    output_dir=str(out_dir),
                    stem_paths=stem_paths,
                    drums_path=manifest.drums_wav,
                    manifest=manifest,
                    cached=False,
                )
        return _collect_cached_separation_result(
            self.provider_name,
            out_dir,
            prep=prep,
            skip_mp4=skip_mp4,
            drums_gain_db=drums_gain_db,
        )


class DemucsStemSeparator(StemSeparator):
    """Local `$0` stem separator backed by `demucs -n htdemucs_6s` (`guitar`, `bass`, `drums`)."""

    provider_name = "demucs"

    def __init__(self, model_name: str = "htdemucs_6s") -> None:
        self.model_name = model_name

    def separate(
        self,
        audio_path: str | Path | None,
        output_dir: str | Path,
        *,
        prep: bool = True,
        skip_mp4: bool = True,
        drums_gain_db: float = -6.0,
        force: bool = False,
    ) -> StemSeparationResult:
        out_dir = Path(output_dir).resolve()
        if not force and has_existing_separated_stems(out_dir):
            return _collect_cached_separation_result(
                self.provider_name,
                out_dir,
                prep=prep,
                skip_mp4=skip_mp4,
                drums_gain_db=drums_gain_db,
            )
        if audio_path is None:
            raise ValueError("DemucsStemSeparator requires `audio_path` (or `--youtube` / `--audio`).")
        src = Path(audio_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Input audio file not found: {src}")
        if importlib.util.find_spec("demucs") is None:
            raise RuntimeError(
                "Demucs is not installed. Install the optional [ears] group first:\n"
                '  uv pip install -e ".[ears]"'
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if importlib.util.find_spec("imageio_ffmpeg") is not None:
            import imageio_ffmpeg

            ffmpeg_dir = str(Path(imageio_ffmpeg.get_ffmpeg_exe()).parent)
            env["PATH"] = ffmpeg_dir + os.pathsep + env.get("PATH", "")

        with tempfile.TemporaryDirectory(prefix="demucs_sep_") as tmp_raw:
            cmd = [
                sys.executable,
                "-m",
                "demucs",
                "-n",
                self.model_name,
                "-o",
                tmp_raw,
                str(src),
            ]
            subprocess.run(cmd, check=True, env=env)

            raw_root = Path(tmp_raw)
            stem_paths: dict[str, str] = {}
            drums_dst: Path | None = None
            for demucs_stem, canonical in (
                ("guitar.wav", "guitar"),
                ("bass.wav", "bass"),
                ("drums.wav", "drums"),
            ):
                matches = list(raw_root.rglob(demucs_stem))
                if not matches:
                    continue
                dst = out_dir / f"{canonical}.wav"
                shutil.copy2(matches[0], dst)
                stem_paths[canonical] = str(dst.resolve())
                if canonical == "drums":
                    drums_dst = dst

        if not any(k in stem_paths for k in ("guitar", "bass")):
            raise RuntimeError(f"Demucs ({self.model_name}) did not produce guitar.wav or bass.wav")

        manifest: PrepStemsManifest | None = None
        if prep:
            manifest = prep_moises_stems(
                out_dir, drums_gain_db=drums_gain_db, skip_mp4=skip_mp4
            )
            manifest.separator = {"provider": self.provider_name, "model": self.model_name}
            manifest.save_json(Path(manifest.output_dir) / "stems_manifest.json")

        return StemSeparationResult(
            provider=self.provider_name,
            output_dir=str(out_dir),
            stem_paths=stem_paths,
            drums_path=str(drums_dst.resolve()) if drums_dst is not None else None,
            manifest=manifest,
            cached=False,
        )


def _default_http_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None = None,
) -> tuple[int, bytes]:
    """Stdlib `urllib.request` HTTP transport with clean status/body extraction on HTTP errors."""
    req_headers = dict(headers)
    req_headers.setdefault(
        "User-Agent",
        "ai-tab-refiner/0.1 (+https://github.com/asconem/ai-tab-refiner)",
    )
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        err_body = b""
        try:
            err_body = exc.read()
        except Exception:
            pass
        return int(exc.code), err_body


def _extract_result_download_urls(result_obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Recursively extract `(port_key, https_url)` pairs from a Music.ai `job['result']` payload."""
    pairs: list[tuple[str, str]] = []
    if isinstance(result_obj, Mapping):
        # Handle `{"solo_guitars": {"url": "https://..."}}` or `{"downloadUrl": "https://..."}`
        direct_url = result_obj.get("url") or result_obj.get("downloadUrl") or result_obj.get("download_url")
        if isinstance(direct_url, str) and direct_url.startswith(("http://", "https://")) and prefix:
            parsed_ext = Path(urllib.parse.urlparse(direct_url).path).suffix.lower()
            if parsed_ext not in _NON_AUDIO_SIDE_EXTENSIONS:
                pairs.append((prefix, direct_url))
            return pairs
        for k, v in result_obj.items():
            k_str = str(k).strip()
            sub_key = k_str if k_str not in {"stems", "outputs", "files", "result", "guitar_parts"} else prefix
            pairs.extend(_extract_result_download_urls(v, prefix=sub_key or k_str))
    elif isinstance(result_obj, str) and result_obj.startswith(("http://", "https://")) and prefix:
        parsed_ext = Path(urllib.parse.urlparse(result_obj).path).suffix.lower()
        if parsed_ext not in _NON_AUDIO_SIDE_EXTENSIONS:
            pairs.append((prefix, result_obj))
    elif isinstance(result_obj, Sequence) and not isinstance(result_obj, (str, bytes, bytearray)):
        for idx, item in enumerate(result_obj):
            sub_p = f"{prefix}_{idx}" if prefix else f"stem_{idx}"
            pairs.extend(_extract_result_download_urls(item, prefix=sub_p))
    return pairs


def _guess_audio_content_type(audio_path: Path) -> str:
    ext = audio_path.suffix.lower()
    explicit = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".mp4": "audio/mp4",
        ".ogg": "audio/ogg",
        ".aac": "audio/aac",
        ".webm": "audio/webm",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(str(audio_path))
    return guessed or "application/octet-stream"


class MusicAiStemSeparator(StemSeparator):
    """Automated multi-stem separator backed by Music.ai REST API (`Guitar Parts` + `Stems`).

    Workflow protocol (`https://api.music.ai/v1`):
    1. `GET /upload` -> temporary signed `uploadUrl` + `downloadUrl`
    2. `PUT <uploadUrl>` -> binary audio upload
    3. `POST /job` -> submit workflow (`solo_guitars`, `rhythm_guitars`, `bass`, `drums`)
    4. `GET /job/<id>` -> poll until `SUCCEEDED`, download & normalize stems (coalescing
       multi-rhythm splits such as `acoustic_guitar` + `rhythm_guitars` into `rhythm.wav`),
       run `prep_moises_stems`, and delete the remote job (`DELETE /job/<id>`).
    """

    provider_name = "music-ai"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        workflow: str | None = None,
        base_url: str | None = None,
        input_param_key: str = "inputUrl",
        extra_params: Mapping[str, Any] | None = None,
        poll_interval_sec: float = 4.0,
        timeout_sec: float = 600.0,
        delete_job_after: bool = True,
        http_fn: HttpTransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = (api_key or os.environ.get("MUSIC_AI_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError(
                "Music.ai API key is required. Pass `--music-ai-key <KEY>` or set the "
                "`MUSIC_AI_API_KEY` environment variable."
            )
        self.api_key = resolved_key
        self.workflow = (
            workflow or os.environ.get("MUSIC_AI_WORKFLOW") or DEFAULT_MUSIC_AI_WORKFLOW
        ).strip()
        raw_base = (
            base_url or os.environ.get("MUSIC_AI_BASE_URL") or DEFAULT_MUSIC_AI_BASE_URL
        ).strip()
        self.base_url = raw_base.rstrip("/")
        self.input_param_key = input_param_key
        self.extra_params = dict(extra_params) if extra_params else {}
        self.poll_interval_sec = max(0.0, float(poll_interval_sec))
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.delete_job_after = delete_job_after
        self._http_fn: HttpTransportFn = http_fn or _default_http_transport
        self._sleep_fn = sleep_fn

    def _api_headers(self, *, json_body: bool = False) -> dict[str, str]:
        hdrs = {
            "Authorization": self.api_key,
            "Accept": "application/json",
        }
        if json_body:
            hdrs["Content-Type"] = "application/json"
        return hdrs

    @staticmethod
    def _decode_json_response(status: int, body: bytes, context: str) -> dict[str, Any]:
        text = body.decode("utf-8", errors="replace").strip()
        if status < 200 or status >= 300:
            hint = ""
            if status == 401:
                hint = " (check `MUSIC_AI_API_KEY` / `--music-ai-key`)"
            elif status == 404 and "job" in context.lower():
                hint = (
                    " (verify `--music-ai-workflow` / `MUSIC_AI_WORKFLOW` matches a published "
                    "workflow slug in your Music.ai dashboard)"
                )
            raise RuntimeError(
                f"Music.ai {context} failed with HTTP {status}{hint}: {text[:300]}"
            )
        try:
            parsed = json.loads(text) if text else {}
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Music.ai {context} returned non-JSON response (HTTP {status}): {text[:200]}"
            ) from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Music.ai {context} returned unexpected JSON payload: {type(parsed).__name__}")
        return parsed

    def separate(
        self,
        audio_path: str | Path | None,
        output_dir: str | Path,
        *,
        prep: bool = True,
        skip_mp4: bool = True,
        drums_gain_db: float = -6.0,
        force: bool = False,
    ) -> StemSeparationResult:
        out_dir = Path(output_dir).resolve()
        if not force and has_existing_separated_stems(out_dir):
            return _collect_cached_separation_result(
                self.provider_name,
                out_dir,
                prep=prep,
                skip_mp4=skip_mp4,
                drums_gain_db=drums_gain_db,
                workflow=self.workflow,
            )

        if audio_path is None:
            raise ValueError("MusicAiStemSeparator requires `audio_path` (or `--youtube` / `--audio`).")
        src = Path(audio_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Input audio file not found: {src}")

        # 1. Request temporary signed upload + download URLs
        st_up, body_up = self._http_fn("GET", f"{self.base_url}/upload", self._api_headers(), None)
        up_json = self._decode_json_response(st_up, body_up, "GET /upload")
        upload_url = str(up_json.get("uploadUrl") or "").strip()
        download_url = str(up_json.get("downloadUrl") or "").strip()
        if not upload_url or not download_url:
            raise RuntimeError(f"Music.ai GET /upload missing uploadUrl/downloadUrl: {up_json}")

        # 2. PUT raw audio binary to signed cloud storage URL
        content_type = _guess_audio_content_type(src)
        audio_bytes = src.read_bytes()
        st_put, body_put = self._http_fn(
            "PUT",
            upload_url,
            {"Content-Type": content_type},
            audio_bytes,
        )
        if st_put < 200 or st_put >= 300:
            err_txt = body_put.decode("utf-8", errors="replace").strip()[:300]
            raise RuntimeError(f"Music.ai signed file PUT failed with HTTP {st_put}: {err_txt}")

        # 3. Create asynchronous separation job
        job_params: dict[str, Any] = {self.input_param_key: download_url, **self.extra_params}
        job_payload = {
            "name": f"ai-tab-refiner:{out_dir.name}",
            "workflow": self.workflow,
            "params": job_params,
        }
        st_job, body_job = self._http_fn(
            "POST",
            f"{self.base_url}/job",
            self._api_headers(json_body=True),
            json.dumps(job_payload).encode("utf-8"),
        )
        job_created = self._decode_json_response(st_job, body_job, f"POST /job (workflow={self.workflow!r})")
        job_id = str(job_created.get("id") or "").strip()
        if not job_id:
            raise RuntimeError(f"Music.ai POST /job did not return a job id: {job_created}")

        # 4. Poll job completion until SUCCEEDED or terminal failure
        deadline = time.monotonic() + self.timeout_sec
        job_info: dict[str, Any] = {}
        try:
            while True:
                st_poll, body_poll = self._http_fn(
                    "GET",
                    f"{self.base_url}/job/{job_id}",
                    self._api_headers(),
                    None,
                )
                job_info = self._decode_json_response(st_poll, body_poll, f"GET /job/{job_id}")
                status = str(job_info.get("status") or "").upper()
                if status == "SUCCEEDED":
                    break
                if status in {"FAILED", "REJECTED", "CANCELLED", "CANCELED", "ERROR"}:
                    err_detail = job_info.get("error") or job_info.get("message") or job_info
                    raise RuntimeError(
                        f"Music.ai job {job_id} (workflow={self.workflow!r}) ended with status {status}: {err_detail}"
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Music.ai job {job_id} timed out after {self.timeout_sec:.0f}s (last status={status or 'UNKNOWN'})"
                    )
                self._sleep_fn(self.poll_interval_sec)

            url_pairs = _extract_result_download_urls(job_info.get("result"))
            if not url_pairs:
                raise RuntimeError(
                    f"Music.ai job {job_id} succeeded but returned no downloadable audio URLs in result: "
                    f"{job_info.get('result')!r}"
                )

            out_dir.mkdir(parents=True, exist_ok=True)
            downloaded_by_part: dict[str, list[Path]] = defaultdict(list)
            with tempfile.TemporaryDirectory(prefix="music_ai_dl_") as dl_tmp:
                for idx, (raw_port, file_url) in enumerate(url_pairs):
                    part = normalize_separated_part_name(raw_port)
                    url_ext = Path(urllib.parse.urlparse(file_url).path).suffix.lower()
                    ext = url_ext if url_ext in AUDIO_EXTENSIONS else ".wav"
                    st_dl, body_dl = self._http_fn("GET", file_url, {}, None)
                    if st_dl < 200 or st_dl >= 300 or not body_dl:
                        raise RuntimeError(
                            f"Failed downloading Music.ai stem {raw_port!r} (HTTP {st_dl}) from {file_url}"
                        )
                    tmp_p = Path(dl_tmp) / f"{idx:02d}_{part}{ext}"
                    tmp_p.write_bytes(body_dl)
                    downloaded_by_part[part].append(tmp_p)

                # If workflow emitted both split `lead` + `rhythm` AND a combined `guitar` stem,
                # drop the redundant combined `guitar` stem so 2-guitar Lead/Rhythm routing is used.
                if "lead" in downloaded_by_part and "rhythm" in downloaded_by_part and "guitar" in downloaded_by_part:
                    downloaded_by_part.pop("guitar", None)

                kept_parts = {"lead", "rhythm", "guitar", "bass", "drums"}
                stem_paths: dict[str, str] = {}
                drums_dst: Path | None = None
                for part, src_list in sorted(downloaded_by_part.items()):
                    if part not in kept_parts:
                        continue
                    dst_wav = out_dir / f"{part}.wav"
                    _sum_stereo_wavs(src_list, dst_wav)
                    stem_paths[part] = str(dst_wav.resolve())
                    if part == "drums":
                        drums_dst = dst_wav

            if not any(k in stem_paths for k in ("lead", "rhythm", "guitar", "bass")):
                raise RuntimeError(
                    f"Music.ai job {job_id} completed (ports={[k for k, _ in url_pairs]}), "
                    "but none mapped to fretted stems ('lead', 'rhythm', 'guitar', 'bass')."
                )
        finally:
            if self.delete_job_after and job_id:
                try:
                    self._http_fn(
                        "DELETE",
                        f"{self.base_url}/job/{job_id}",
                        self._api_headers(),
                        None,
                    )
                except Exception:
                    pass

        manifest: PrepStemsManifest | None = None
        if prep:
            manifest = prep_moises_stems(
                out_dir, drums_gain_db=drums_gain_db, skip_mp4=skip_mp4
            )
            manifest.separator = {
                "provider": self.provider_name,
                "workflow": self.workflow,
                "job_id": job_id,
            }
            manifest.save_json(Path(manifest.output_dir) / "stems_manifest.json")

        return StemSeparationResult(
            provider=self.provider_name,
            output_dir=str(out_dir),
            stem_paths=stem_paths,
            drums_path=str(drums_dst.resolve()) if drums_dst is not None else None,
            manifest=manifest,
            job_id=job_id,
            workflow=self.workflow,
            cached=False,
        )


def create_stem_separator(
    provider: str = "auto",
    *,
    stems_dir: str | Path | None = None,
    music_ai_api_key: str | None = None,
    music_ai_workflow: str | None = None,
    music_ai_base_url: str | None = None,
    http_fn: HttpTransportFn | None = None,
) -> StemSeparator:
    """Instantiate a `StemSeparator` (`'auto'`, `'local'`, `'music-ai'`, or `'demucs'`).

    In `'auto'` mode:
    1. Uses `LocalDirStemSeparator` when `stems_dir` already contains separated stems;
    2. Otherwise selects `MusicAiStemSeparator` when `music_ai_api_key` or `MUSIC_AI_API_KEY` is set;
    3. Otherwise raises a clear `ValueError` explaining how to supply stems, set `MUSIC_AI_API_KEY`,
       or opt into `--separator demucs`.
    """
    norm = re.sub(r"[\s_]+", "-", provider.strip().lower())
    if norm in {"local", "moises", "dir"}:
        return LocalDirStemSeparator()
    if norm in {"music-ai", "musicai", "music.ai"}:
        return MusicAiStemSeparator(
            api_key=music_ai_api_key,
            workflow=music_ai_workflow,
            base_url=music_ai_base_url,
            http_fn=http_fn,
        )
    if norm in {"demucs", "htdemucs", "htdemucs-6s"}:
        return DemucsStemSeparator()
    if norm == "auto":
        if stems_dir is not None and has_existing_separated_stems(stems_dir):
            return LocalDirStemSeparator()
        eff_key = (music_ai_api_key or os.environ.get("MUSIC_AI_API_KEY") or "").strip()
        if eff_key:
            return MusicAiStemSeparator(
                api_key=eff_key,
                workflow=music_ai_workflow,
                base_url=music_ai_base_url,
                http_fn=http_fn,
            )
        raise ValueError(
            "No separated stems found and `MUSIC_AI_API_KEY` is not set. "
            "Either place Moises stem WAVs in `--stems-dir`, set `MUSIC_AI_API_KEY` "
            "(with `--separator music-ai`), or pass `--separator demucs` for local 5-stem separation."
        )
    raise ValueError(
        f"Unknown stem separator {provider!r}. Expected one of: 'auto', 'local', 'music-ai', 'demucs'."
    )


# ---------------------------------------------------------------------------
# Zero-Click Unlisted YouTube Upload (YouTube Data API v3 Resumable + OAuth 2.0)
# ---------------------------------------------------------------------------

YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
GOOGLE_OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
YOUTUBE_RESUMABLE_UPLOAD_URL = (
    "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
)
ALLOWED_YOUTUBE_STEM_PRIVACY = {"unlisted", "private"}

HttpHeaderTransportFn = Callable[
    [str, str, Mapping[str, str], bytes | None],
    tuple[int, dict[str, str], bytes],
]


def _default_header_http_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
) -> tuple[int, dict[str, str], bytes]:
    """Execute an HTTPS request returning `(status_code, lowercased_headers, body_bytes)`."""
    req_headers = {"User-Agent": "ai-tab-refiner/0.1 (+https://github.com/asconem/ai-tab-refiner)"}
    req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            resp_headers = {str(k).lower(): str(v) for k, v in resp.headers.items()}
            return int(resp.getcode() or 200), resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        err_headers = {str(k).lower(): str(v) for k, v in exc.headers.items()} if exc.headers else {}
        return int(exc.code), err_headers, exc.read()


def compute_file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file in streaming 64 KiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_youtube_title(raw_title: str, *, fallback: str = "Stem Mix drums") -> str:
    """Sanitize a video title for YouTube Data API v3 (`<= 100` chars, no `+`, `<`, or `>`)."""
    cleaned = raw_title.replace("+", " ").replace("<", "").replace(">", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = fallback
    return cleaned[:100].rstrip()


def load_youtube_client_credentials(
    client_secrets_path: str | Path | None = None,
    *,
    client_id: str | None = None,
    client_secret: str | None = None,
) -> tuple[str, str]:
    """Resolve Google OAuth 2.0 `(client_id, client_secret)` from args, env, or `client_secret*.json`."""
    eff_id = (client_id or os.environ.get("YOUTUBE_CLIENT_ID") or "").strip()
    eff_secret = (client_secret or os.environ.get("YOUTUBE_CLIENT_SECRET") or "").strip()
    if eff_id and eff_secret:
        return eff_id, eff_secret

    candidates: list[Path] = []
    explicit = client_secrets_path or os.environ.get("YOUTUBE_CLIENT_SECRETS")
    if explicit:
        candidates.append(Path(explicit))
    else:
        for default_rel in (
            Path(".cache") / "youtube_client_secret.json",
            Path(".cache") / "youtube_oauth_client.json",
            Path("youtube_client_secret.json"),
        ):
            candidates.append(default_rel)

    for cand in candidates:
        if not cand.is_file():
            continue
        raw = json.loads(cand.read_text(encoding="utf-8"))
        section = raw.get("installed") or raw.get("web") or raw
        if isinstance(section, dict):
            cid = str(section.get("client_id") or "").strip()
            csec = str(section.get("client_secret") or "").strip()
            if cid and csec:
                return cid, csec

    if explicit:
        raise FileNotFoundError(f"YouTube OAuth client secrets file not found or invalid: {explicit}")
    raise ValueError(
        "YouTube OAuth client credentials not configured. Provide a Google Cloud Desktop OAuth "
        "JSON via `--youtube-client-secrets` (or `YOUTUBE_CLIENT_SECRETS` / `.cache/youtube_client_secret.json`) "
        "or set `YOUTUBE_CLIENT_ID` and `YOUTUBE_CLIENT_SECRET`."
    )


def _pkce_pair() -> tuple[str, str]:
    """Generate RFC 7636 PKCE `(code_verifier, s256_code_challenge)`."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii").rstrip("=")
    challenge_digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(challenge_digest).decode("ascii").rstrip("=")
    return verifier, challenge


def authorize_youtube_loopback(
    *,
    client_id: str,
    client_secret: str,
    token_cache_path: str | Path = Path(".cache") / "youtube_oauth_token.json",
    scope: str = YOUTUBE_UPLOAD_SCOPE,
    auth_url: str = GOOGLE_OAUTH_AUTH_URL,
    token_url: str = GOOGLE_OAUTH_TOKEN_URL,
    open_browser_fn: Callable[[str], Any] | None = None,
    http_fn: HttpHeaderTransportFn | None = None,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Run one-time Installed-App Loopback OAuth 2.0 PKCE flow and cache the refresh token."""
    transport = http_fn or _default_header_http_transport
    browser_opener = open_browser_fn or webbrowser.open
    verifier, challenge = _pkce_pair()
    expected_state = secrets.token_urlsafe(16)
    captured: dict[str, str] = {}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "error" in qs:
                captured["error"] = qs["error"][0]
            if "code" in qs:
                captured["code"] = qs["code"][0]
            if "state" in qs:
                captured["state"] = qs["state"][0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            msg = (
                "<html><body><h2>ai-tab-refiner YouTube authorization complete.</h2>"
                "<p>You may close this tab and return to the app.</p></body></html>"
            )
            self.wfile.write(msg.encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    server.timeout = 1.0
    try:
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}"
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": scope,
            "access_type": "offline",
            "prompt": "consent",
            "state": expected_state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        consent_url = f"{auth_url}?{urllib.parse.urlencode(params)}"
        browser_opener(consent_url)

        deadline = time.monotonic() + timeout_sec
        while not captured and time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()

    if "error" in captured:
        raise RuntimeError(f"Google OAuth authorization declined or failed: {captured['error']}")
    code = captured.get("code")
    if not code:
        raise TimeoutError(f"Timed out after {timeout_sec:.0f}s waiting for Google OAuth callback.")
    if captured.get("state") != expected_state:
        raise RuntimeError("Google OAuth callback state mismatch (possible CSRF).")

    form = urllib.parse.urlencode(
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": verifier,
        }
    ).encode("utf-8")
    status, _, resp_bytes = transport(
        "POST",
        token_url,
        {"Content-Type": "application/x-www-form-urlencoded"},
        form,
    )
    if status < 200 or status >= 300:
        detail = resp_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Google OAuth token exchange failed ({status}): {detail}")

    tok = json.loads(resp_bytes.decode("utf-8"))
    now = time.time()
    token_payload = {
        "access_token": str(tok["access_token"]),
        "refresh_token": str(tok.get("refresh_token") or ""),
        "token_type": str(tok.get("token_type") or "Bearer"),
        "scope": str(tok.get("scope") or scope),
        "expires_at": now + float(tok.get("expires_in", 3600)),
    }
    cache_p = Path(token_cache_path)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(token_payload, indent=2), encoding="utf-8")
    return token_payload


def resolve_youtube_access_token(
    *,
    access_token: str | None = None,
    refresh_token: str | None = None,
    client_secrets_path: str | Path | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
    token_cache_path: str | Path | None = None,
    interactive: bool = False,
    token_url: str = GOOGLE_OAUTH_TOKEN_URL,
    open_browser_fn: Callable[[str], Any] | None = None,
    http_fn: HttpHeaderTransportFn | None = None,
) -> str:
    """Resolve a valid YouTube Data API v3 Bearer `access_token` via cache, refresh, or OAuth loopback."""
    direct_access = (access_token or os.environ.get("YOUTUBE_ACCESS_TOKEN") or "").strip()
    if direct_access:
        return direct_access

    transport = http_fn or _default_header_http_transport
    cache_p = Path(
        token_cache_path
        or os.environ.get("YOUTUBE_TOKEN_CACHE")
        or (Path(".cache") / "youtube_oauth_token.json")
    )
    cached: dict[str, Any] = {}
    if cache_p.is_file():
        try:
            loaded = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached = loaded
        except (OSError, json.JSONDecodeError):
            cached = {}

    now = time.time()
    cached_access = str(cached.get("access_token") or "").strip()
    expires_at = float(cached.get("expires_at") or 0.0)
    if cached_access and expires_at > now + 60.0:
        return cached_access

    eff_refresh = (
        refresh_token
        or os.environ.get("YOUTUBE_REFRESH_TOKEN")
        or str(cached.get("refresh_token") or "")
    ).strip()

    if eff_refresh:
        cid, csec = load_youtube_client_credentials(
            client_secrets_path, client_id=client_id, client_secret=client_secret
        )
        form = urllib.parse.urlencode(
            {
                "client_id": cid,
                "client_secret": csec,
                "refresh_token": eff_refresh,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        status, _, resp_bytes = transport(
            "POST",
            token_url,
            {"Content-Type": "application/x-www-form-urlencoded"},
            form,
        )
        if status < 200 or status >= 300:
            detail = resp_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Google OAuth token refresh failed ({status}): {detail}")
        refreshed = json.loads(resp_bytes.decode("utf-8"))
        new_access = str(refreshed.get("access_token") or "").strip()
        if not new_access:
            raise RuntimeError(f"Google OAuth refresh response missing access_token: {refreshed!r}")
        updated = dict(cached)
        updated["access_token"] = new_access
        updated["refresh_token"] = str(refreshed.get("refresh_token") or eff_refresh)
        updated["token_type"] = str(refreshed.get("token_type") or "Bearer")
        updated["expires_at"] = time.time() + float(refreshed.get("expires_in", 3600))
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        return new_access

    if interactive:
        cid, csec = load_youtube_client_credentials(
            client_secrets_path, client_id=client_id, client_secret=client_secret
        )
        tok = authorize_youtube_loopback(
            client_id=cid,
            client_secret=csec,
            token_cache_path=cache_p,
            token_url=token_url,
            open_browser_fn=open_browser_fn,
            http_fn=transport,
        )
        return str(tok["access_token"])

    raise ValueError(
        f"No cached YouTube OAuth token found at {cache_p}. Run one-time authorization via "
        "`ai-tab-refiner upload-youtube --auth-only --client-secrets <client_secret.json>` "
        "(or set `YOUTUBE_REFRESH_TOKEN` / `YOUTUBE_ACCESS_TOKEN`)."
    )


@dataclass(frozen=True)
class YouTubeUploadResult:
    """Outcome of uploading a prepared stem `.mp4` to YouTube as Unlisted."""

    part: str
    video_id: str
    url: str
    title: str
    privacy_status: str
    mp4_path: str
    mp4_sha256: str
    cached: bool = False

    def to_manifest_record(self) -> dict[str, Any]:
        return {
            "part": self.part,
            "video_id": self.video_id,
            "url": self.url,
            "title": self.title,
            "privacy_status": self.privacy_status,
            "mp4_sha256": self.mp4_sha256,
            "uploaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }


class YouTubeStemUploader:
    """Zero-dependency YouTube Data API v3 Resumable Uploader for Unlisted stem `.mp4` videos."""

    def __init__(
        self,
        *,
        access_token: str | None = None,
        refresh_token: str | None = None,
        client_secrets_path: str | Path | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        token_cache_path: str | Path | None = None,
        interactive_auth: bool = False,
        upload_url: str = YOUTUBE_RESUMABLE_UPLOAD_URL,
        category_id: str = "10",
        max_retries: int = 2,
        retry_delay_sec: float = 1.0,
        http_fn: HttpHeaderTransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._access_token = access_token
        self._refresh_token = refresh_token
        self._client_secrets_path = client_secrets_path
        self._client_id = client_id
        self._client_secret = client_secret
        self._token_cache_path = token_cache_path
        self._interactive_auth = interactive_auth
        self.upload_url = upload_url
        self.category_id = category_id
        self.max_retries = max_retries
        self.retry_delay_sec = retry_delay_sec
        self._http_fn: HttpHeaderTransportFn = http_fn or _default_header_http_transport
        self._sleep_fn = sleep_fn

    def _bearer_token(self) -> str:
        return resolve_youtube_access_token(
            access_token=self._access_token,
            refresh_token=self._refresh_token,
            client_secrets_path=self._client_secrets_path,
            client_id=self._client_id,
            client_secret=self._client_secret,
            token_cache_path=self._token_cache_path,
            interactive=self._interactive_auth,
            http_fn=self._http_fn,
        )

    def upload_mp4(
        self,
        mp4_path: str | Path,
        *,
        part: str = "stem",
        title: str | None = None,
        description: str | None = None,
        privacy_status: str = "unlisted",
    ) -> YouTubeUploadResult:
        """Upload `mp4_path` to YouTube via Resumable Upload (`unlisted`, `selfDeclaredMadeForKids=False`)."""
        src = Path(mp4_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"YouTube MP4 file not found: {src}")

        norm_privacy = privacy_status.strip().lower()
        if norm_privacy not in ALLOWED_YOUTUBE_STEM_PRIVACY:
            raise ValueError(
                f"Refusing to upload stem mix with privacy_status={privacy_status!r}; "
                f"only {sorted(ALLOWED_YOUTUBE_STEM_PRIVACY)} are permitted."
            )

        mp4_bytes = src.read_bytes()
        total_size = len(mp4_bytes)
        if total_size == 0:
            raise ValueError(f"Refusing to upload empty 0-byte MP4 file: {src}")
        mp4_sha = hashlib.sha256(mp4_bytes).hexdigest()

        raw_title = title if title is not None else src.stem.replace("-", " ")
        clean_title = sanitize_youtube_title(raw_title, fallback=f"{part.upper()} drums")
        clean_desc = (
            description
            if description is not None
            else "Isolated drum-anchored stem mix prepared by ai-tab-refiner for Songsterr AI transcription."
        )

        token = self._bearer_token()
        meta_payload = {
            "snippet": {
                "title": clean_title,
                "description": clean_desc,
                "categoryId": self.category_id,
            },
            "status": {
                "privacyStatus": norm_privacy,
                "selfDeclaredMadeForKids": False,
            },
        }
        init_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "Accept": "application/json",
            "X-Upload-Content-Length": str(total_size),
            "X-Upload-Content-Type": "video/mp4",
        }
        init_status, init_resp_headers, init_body = self._http_fn(
            "POST",
            self.upload_url,
            init_headers,
            json.dumps(meta_payload).encode("utf-8"),
        )
        if init_status < 200 or init_status >= 300:
            detail = init_body.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"YouTube resumable upload init failed ({init_status}): {detail}")

        session_url = (init_resp_headers.get("location") or "").strip()
        if not session_url:
            raise RuntimeError("YouTube resumable upload init succeeded without a `Location` session URI header.")

        offset = 0
        attempt = 0
        put_body = b""
        put_status = 0
        while True:
            chunk = mp4_bytes[offset:]
            put_headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "video/mp4",
                "Content-Length": str(len(chunk)),
                "Accept": "application/json",
            }
            if offset > 0:
                put_headers["Content-Range"] = f"bytes {offset}-{total_size - 1}/{total_size}"
            put_status, _, put_body = self._http_fn("PUT", session_url, put_headers, chunk)
            if 200 <= put_status < 300:
                break
            if put_status in {308, 500, 502, 503, 504} and attempt < self.max_retries:
                attempt += 1
                self._sleep_fn(self.retry_delay_sec)
                probe_headers = {
                    "Authorization": f"Bearer {token}",
                    "Content-Length": "0",
                    "Content-Range": f"bytes */{total_size}",
                }
                pr_status, pr_resp_headers, pr_body = self._http_fn("PUT", session_url, probe_headers, b"")
                if 200 <= pr_status < 300:
                    put_status = pr_status
                    put_body = pr_body
                    break
                if pr_status == 308:
                    rng = pr_resp_headers.get("range") or ""
                    m_rng = re.search(r"bytes=\d+-(\d+)", rng)
                    offset = (int(m_rng.group(1)) + 1) if m_rng else 0
                    continue
                offset = 0
                continue

            detail = put_body.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"YouTube resumable MP4 upload failed ({put_status}): {detail}")

        resp_json = json.loads(put_body.decode("utf-8"))
        video_id = str(resp_json.get("id") or "").strip()
        if not video_id:
            raise RuntimeError(f"YouTube upload response missing video `id`: {resp_json!r}")

        return YouTubeUploadResult(
            part=part.lower(),
            video_id=video_id,
            url=f"https://youtu.be/{video_id}",
            title=clean_title,
            privacy_status=norm_privacy,
            mp4_path=str(src),
            mp4_sha256=mp4_sha,
            cached=False,
        )


def upload_stem_mp4s_for_dir(
    stems_dir: str | Path,
    mp4_by_part: Mapping[str, str | Path],
    *,
    uploader: YouTubeStemUploader,
    privacy_status: str = "unlisted",
    force: bool = False,
) -> dict[str, YouTubeUploadResult]:
    """Idempotently upload stem `.mp4`s for `stems_dir` and persist URLs in `stems_manifest.json`."""
    root = Path(stems_dir).resolve()
    manifest_p = root / "prepared" / "stems_manifest.json"
    manifest: PrepStemsManifest | None = None
    raw_manifest: dict[str, Any] = {}
    if manifest_p.is_file():
        try:
            manifest = PrepStemsManifest.load_json(manifest_p)
        except Exception:
            try:
                raw_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception:
                raw_manifest = {}

    existing_uploads: dict[str, dict[str, Any]] = {}
    if manifest is not None:
        existing_uploads = dict(manifest.youtube_uploads)
    elif isinstance(raw_manifest.get("youtube_uploads"), dict):
        existing_uploads = {
            str(k): dict(v) for k, v in raw_manifest["youtube_uploads"].items() if isinstance(v, dict)
        }

    def _persist_uploads() -> None:
        if manifest is not None:
            manifest.youtube_uploads = dict(existing_uploads)
            manifest.save_json(manifest_p)
        else:
            manifest_p.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(raw_manifest) if raw_manifest else {
                "input_dir": str(root),
                "output_dir": str(root / "prepared"),
                "drums_wav": None,
                "drums_gain_db": -6.0,
                "assets": [],
            }
            payload["youtube_uploads"] = dict(existing_uploads)
            manifest_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    raw_slug = re.sub(r"[^a-zA-Z0-9]+", "-", root.name).strip("-").lower()
    generic_dirs = {"moises", "stems", "in", "input", "audio", "wavs", "raw"}
    slug_prefix = f"{raw_slug} " if raw_slug and raw_slug not in generic_dirs else ""

    results: dict[str, YouTubeUploadResult] = {}
    for part_raw, mp4_raw in mp4_by_part.items():
        part = part_raw.strip().lower()
        mp4_p = Path(mp4_raw).resolve()
        if not mp4_p.is_file():
            raise FileNotFoundError(f"Recommended stem MP4 for {part!r} does not exist: {mp4_p}")
        sha = compute_file_sha256(mp4_p)
        prev = existing_uploads.get(part)
        if (
            not force
            and isinstance(prev, dict)
            and prev.get("mp4_sha256") == sha
            and str(prev.get("video_id") or "").strip()
        ):
            vid = str(prev["video_id"]).strip()
            results[part] = YouTubeUploadResult(
                part=part,
                video_id=vid,
                url=str(prev.get("url") or f"https://youtu.be/{vid}"),
                title=str(prev.get("title") or f"{slug_prefix}{part.upper()} drums".strip()),
                privacy_status=str(prev.get("privacy_status") or privacy_status),
                mp4_path=str(mp4_p),
                mp4_sha256=sha,
                cached=True,
            )
            continue

        default_title = f"{slug_prefix}{part.upper()} drums".strip()
        res = uploader.upload_mp4(
            mp4_p,
            part=part,
            title=default_title,
            privacy_status=privacy_status,
        )
        results[part] = res
        existing_uploads[part] = res.to_manifest_record()
        _persist_uploads()

    return results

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

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Mapping

import numpy as np
import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".webm"}

_PART_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("drums", re.compile(r"\bdrums?\b|\bperc", re.I)),
    ("lead", re.compile(r"\blead\b|\bsolo\b", re.I)),
    ("rhythm", re.compile(r"\brhythm\b|\brhy\b|\bacoustic\b", re.I)),
    ("bass", re.compile(r"\bbass\b", re.I)),
    ("guitar", re.compile(r"\bguitar\b|\bgtr\b", re.I)),
    ("vocals", re.compile(r"\bvocal|\bvoice\b|\bvox\b", re.I)),
    ("keys", re.compile(r"\bpiano\b|\bkeys?\b|\bsynth\b|\borgan\b", re.I)),
    ("other", re.compile(r"\bother\b", re.I)),
]

_MOISES_KHZ_PART_RE = re.compile(r"\b\d+\s*khz\s*-\s*([^-]+?)(?:\s*-|$)", re.I)
_PREMIXED_DRUMS_RE = re.compile(
    r"(?:\b(?:lead|solo|rhythm|rhy|acoustic|bass|guitar|gtr|keys|piano|synth|organ)\b"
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

    def to_dict(self) -> dict:
        return {
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "drums_wav": self.drums_wav,
            "drums_gain_db": self.drums_gain_db,
            "assets": [asdict(a) for a in self.assets],
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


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
        elif part not in {"vocals", "other"}:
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

    manifest = PrepStemsManifest(
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        drums_wav=str(detected_drums) if detected_drums is not None else None,
        drums_gain_db=drums_gain_db,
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

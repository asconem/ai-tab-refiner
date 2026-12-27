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

    def to_dict(self) -> dict:
        payload = {
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "drums_wav": self.drums_wav,
            "drums_gain_db": self.drums_gain_db,
            "assets": [asdict(a) for a in self.assets],
        }
        if self.track_tunings:
            payload["track_tunings"] = list(self.track_tunings)
        return payload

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
    manifest_file = out_dir / "stems_manifest.json"
    if manifest_file.is_file():
        try:
            old_m = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(old_m.get("track_tunings"), list):
                existing_tunings = [str(x).strip() for x in old_m["track_tunings"] if str(x).strip()]
        except (OSError, json.JSONDecodeError):
            pass

    manifest = PrepStemsManifest(
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        drums_wav=str(detected_drums) if detected_drums is not None else None,
        drums_gain_db=drums_gain_db,
        track_tunings=existing_tunings,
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

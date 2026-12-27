"""Audio-grounded verification pass ("ears") for ai-tab-refiner.

Uses:
1. Demucs (`htdemucs_6s`) to isolate the guitar stem once and cache `guitar.wav`.
2. Basic Pitch (ONNX runtime) to transcribe notes `(start_sec, end_sec, midi,
   confidence, has_pitch_bend)` and cache JSON.
3. A `sync_map.json` integration seam matching `songsterr-runner`:
       {"bars": [{"bar_index": 0, "start_sec": 0.42, "end_sec": 2.41}, ...]}
   with fallback to constant BPM (or GP tempo automations) when absent.
4. Per-bar pitch-class Jaccard agreement auditing to flag missing riffs
   (`empty_tab_active_audio`), hallucinated/bleed tab notes
   (`silent_audio_active_tab`), and pitch mismatches (`pitch_mismatch`).

Optional dependencies (`demucs`, `basic-pitch[onnx]`, `onnxruntime`) are loaded
lazily so deterministic commands (`inspect`, `optimize`) work without `[ears]`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

import librosa
import numpy as np

from ai_tab_refiner.gp_io import BarInfo, GPDocument, NoteRecord, TempoEvent

_PITCH_CLASS_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass(frozen=True)
class TranscribedNote:
    """Single audio-transcribed note event from Basic Pitch."""

    start_sec: float
    end_sec: float
    midi: int
    confidence: float
    has_pitch_bend: bool


@dataclass(frozen=True)
class BarWindow:
    """Audio time window `[start_sec, end_sec]` for a 0-based score bar."""

    bar_index: int
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class BarAudioFeatures:
    """Waveform-level CQT chroma, RMS loudness, percussive attack count, and sibling-stem bleed info."""

    bar_index: int
    chroma_unit: tuple[float, ...]  # 12-element L2-normalized CQT chroma (C=0..B=11)
    rms_db: float                   # bar RMS in dB relative to guitar stem's 95th percentile
    bleed_pcs: frozenset[int] = frozenset()
    waveform_attack_count: int | None = None


@dataclass(frozen=True)
class BarAudit:
    """Per-bar comparison between tab notes and isolated guitar stem audio."""

    bar_index: int
    start_sec: float
    end_sec: float
    tab_note_count: int
    audio_note_count: int
    tab_pitch_classes: list[str]
    audio_pitch_classes: list[str]
    jaccard: float
    flags: list[str]
    audio_has_bends: bool = False
    missing_pitch_classes: list[str] = field(default_factory=list)
    extra_pitch_classes: list[str] = field(default_factory=list)
    audio_mean_confidence: float = 0.0
    track_note_counts: dict[int, int] = field(default_factory=dict)
    chroma_sim: float | None = None
    guitar_db: float | None = None
    bleed_filtered_pcs: list[str] = field(default_factory=list)
    tab_attack_count: int = 0
    audio_attack_count: int = 0
    waveform_attack_count: int | None = None
    tab_chord_attack_count: int = 0
    tab_repeat_chord_count: int = 0
    tab_muted_attack_count: int = 0

    @property
    def is_flagged(self) -> bool:
        return len(self.flags) > 0


@dataclass
class AuditReport:
    """Complete bar-by-bar audio audit report for one or more GP tracks."""

    gp_file: str
    audio_file: str
    track_idx: int
    track_name: str
    sync_source: str
    num_bars: int
    mean_jaccard: float
    flagged_count: int
    flag_counts: dict[str, int] = field(default_factory=dict)
    bars: list[BarAudit] = field(default_factory=list)
    track_indices: list[int] = field(default_factory=list)
    track_names: list[str] = field(default_factory=list)
    youtube_video_id: str | None = None

    def __post_init__(self) -> None:
        if not self.track_indices:
            self.track_indices = [self.track_idx]
        if not self.track_names:
            self.track_names = [self.track_name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gp_file": self.gp_file,
            "audio_file": self.audio_file,
            "track_idx": self.track_idx,
            "track_indices": self.track_indices,
            "track_name": self.track_name,
            "track_names": self.track_names,
            "youtube_video_id": self.youtube_video_id,
            "sync_source": self.sync_source,
            "num_bars": self.num_bars,
            "mean_jaccard": self.mean_jaccard,
            "flagged_count": self.flagged_count,
            "flag_counts": self.flag_counts,
            "bars": [asdict(b) for b in self.bars],
        }

    def save_json(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


def _audio_cache_key(audio_path: Path) -> str:
    stat = audio_path.stat()
    sig = f"{audio_path.name}:{stat.st_size}:{int(stat.st_mtime)}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in audio_path.stem)
    return f"{safe_stem}_{digest}"


def extract_youtube_video_id(url_or_id: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or bare ID."""
    text = url_or_id.strip()
    if re.fullmatch(r"[\w-]{11}", text):
        return text
    parsed = urlparse(text)
    host = parsed.netloc.lower().removeprefix("www.")
    vid: str | None = None
    if host == "youtu.be":
        parts = [p for p in parsed.path.split("/") if p]
        vid = parts[0] if parts else None
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        vid = (parse_qs(parsed.query).get("v") or [None])[0]
        if not vid:
            m = re.match(r"^/(?:embed|shorts|live)/([\w-]{11})", parsed.path)
            if m:
                vid = m.group(1)
    if not vid or not re.fullmatch(r"[\w-]{11}", vid):
        raise ValueError(f"Could not extract a valid YouTube video ID from: {url_or_id!r}")
    return vid


def fetch_youtube_audio(url_or_id: str, output_dir: str | Path = ".cache/youtube") -> Path:
    """Download a YouTube video's audio track and decode it to a cached 44.1 kHz stereo WAV."""
    video_id = extract_youtube_video_id(url_or_id)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cached_wav = out_root / f"{video_id}.wav"
    if cached_wav.exists() and cached_wav.stat().st_size > 0:
        return cached_wav

    if importlib.util.find_spec("yt_dlp") is None or importlib.util.find_spec("imageio_ffmpeg") is None:
        raise RuntimeError(
            "yt-dlp and imageio-ffmpeg are required for YouTube downloads. Install [ears]:\n"
            '  uv pip install -e ".[ears]"'
        )

    import imageio_ffmpeg
    import yt_dlp

    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    deno_exe = shutil.which("deno")
    if not deno_exe and importlib.util.find_spec("deno") is not None:
        from deno import find_deno_bin

        deno_exe = find_deno_bin()

    raw_template = str(out_root / f"{video_id}.raw.%(ext)s")
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": "bestaudio[ext=webm]/bestaudio/best",
        "outtmpl": raw_template,
        "ffmpeg_location": ffmpeg_exe,
    }
    if deno_exe:
        ydl_opts["js_runtimes"] = {"deno": {"path": deno_exe}}
        ydl_opts["remote_components"] = ["ejs:github"]

    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(watch_url, download=True)
        raw_path = Path(ydl.prepare_filename(info))

    if not raw_path.exists():
        matches = list(out_root.glob(f"{video_id}.raw.*"))
        if not matches:
            raise FileNotFoundError(f"yt-dlp finished but downloaded file not found in {out_root}")
        raw_path = matches[0]

    tmp_wav = out_root / f"{video_id}.tmp.wav"
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(raw_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            str(tmp_wav),
        ],
        check=True,
    )
    tmp_wav.replace(cached_wav)
    try:
        raw_path.unlink(missing_ok=True)
    except OSError:
        pass
    return cached_wav


def isolate_guitar_stem(audio_path: str | Path, cache_dir: str | Path) -> Path:
    """Run `demucs -n htdemucs_6s` once on `audio_path` and cache `guitar.wav`."""
    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    cache_root = Path(cache_dir)
    stem_dir = cache_root / "stems" / _audio_cache_key(src)
    cached_wav = stem_dir / "guitar.wav"
    if cached_wav.exists() and cached_wav.stat().st_size > 0:
        return cached_wav

    if importlib.util.find_spec("demucs") is None:
        raise RuntimeError(
            "Demucs is not installed. Install the optional [ears] group first:\n"
            '  uv pip install -e ".[ears]"'
        )

    demucs_out = stem_dir / "_demucs_raw"
    demucs_out.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if importlib.util.find_spec("imageio_ffmpeg") is not None:
        import imageio_ffmpeg

        ffmpeg_dir = str(Path(imageio_ffmpeg.get_ffmpeg_exe()).parent)
        env["PATH"] = ffmpeg_dir + os.pathsep + env.get("PATH", "")

    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        "htdemucs_6s",
        "-o",
        str(demucs_out),
        str(src),
    ]
    subprocess.run(cmd, check=True, env=env)

    expected = demucs_out / "htdemucs_6s" / src.stem / "guitar.wav"
    if not expected.exists():
        candidates = list(demucs_out.rglob("guitar.wav"))
        if not candidates:
            raise FileNotFoundError(
                f"Demucs completed but did not produce guitar.wav under {demucs_out}"
            )
        expected = candidates[0]

    stem_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(expected, cached_wav)
    return cached_wav


_BASIC_PITCH_MEM_CACHE: dict[tuple[str, int, int], list[TranscribedNote]] = {}
_MONO_AUDIO_CACHE: dict[tuple[str, int, int, int], tuple[np.ndarray, int]] = {}
_TRACK_AUDIO_ARRAYS_CACHE: dict[tuple, tuple] = {}


def load_mono_audio_cached(audio_path: str | Path, *, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Load mono waveform at `sr` with in-memory LRU caching across audit & refine passes."""
    wav_p = Path(audio_path).resolve()
    key: tuple[str, int, int, int] | None = None
    try:
        st = wav_p.stat()
        key = (str(wav_p), st.st_mtime_ns, st.st_size, sr)
        cached = _MONO_AUDIO_CACHE.get(key)
        if cached is not None:
            return cached
    except OSError:
        key = None

    y_mono, loaded_sr = librosa.load(str(audio_path), sr=sr, mono=True)
    y_mono.setflags(write=False)
    if key is not None:
        if len(_MONO_AUDIO_CACHE) >= 12:
            _MONO_AUDIO_CACHE.pop(next(iter(_MONO_AUDIO_CACHE)))
        _MONO_AUDIO_CACHE[key] = (y_mono, int(loaded_sr))
    return y_mono, int(loaded_sr)


def transcribe_stem_basic_pitch(
    stem_wav: str | Path,
    cache_json: str | Path,
) -> list[TranscribedNote]:
    """Run Basic Pitch ONNX inference on `stem_wav` and cache extracted note events to JSON."""
    wav_path = Path(stem_wav)
    if not wav_path.exists():
        raise FileNotFoundError(f"Stem WAV not found: {wav_path}")

    json_path = Path(cache_json)
    if json_path.exists() and json_path.stat().st_size > 0:
        try:
            jst = json_path.stat()
            jkey = (str(json_path.resolve()), jst.st_mtime_ns, jst.st_size)
            cached_bp = _BASIC_PITCH_MEM_CACHE.get(jkey)
            if cached_bp is not None:
                return list(cached_bp)
        except OSError:
            jkey = None
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        parsed_bp = [TranscribedNote(**item) for item in payload.get("notes", [])]
        if jkey is not None:
            if len(_BASIC_PITCH_MEM_CACHE) >= 24:
                _BASIC_PITCH_MEM_CACHE.pop(next(iter(_BASIC_PITCH_MEM_CACHE)))
            _BASIC_PITCH_MEM_CACHE[jkey] = parsed_bp
        return list(parsed_bp)

    if importlib.util.find_spec("basic_pitch") is None or importlib.util.find_spec("onnxruntime") is None:
        raise RuntimeError(
            "basic-pitch[onnx] / onnxruntime are not installed. Install the optional [ears] group:\n"
            '  uv pip install -e ".[ears]"'
        )

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    # Prefer the bundled ONNX model path when present in basic-pitch[onnx]
    model_path = Path(str(ICASSP_2022_MODEL_PATH))
    onnx_candidate = model_path.with_suffix(".onnx") if model_path.suffix != ".onnx" else model_path
    if not onnx_candidate.exists():
        onnx_candidate = model_path.parent / "nmp.onnx"
    selected_model = str(onnx_candidate) if onnx_candidate.exists() else str(ICASSP_2022_MODEL_PATH)

    _, _, note_events = predict(str(wav_path), model_or_model_path=selected_model)

    notes: list[TranscribedNote] = []
    for event in note_events:
        start_sec = float(event[0])
        end_sec = float(event[1])
        midi = int(round(float(event[2])))
        confidence = float(event[3])
        pitch_bends = event[4] if len(event) > 4 else None
        has_bend = bool(
            pitch_bends is not None
            and len(pitch_bends) > 0
            and max(abs(float(b)) for b in pitch_bends) > 0.0
        )
        notes.append(
            TranscribedNote(
                start_sec=round(start_sec, 4),
                end_sec=round(end_sec, 4),
                midi=midi,
                confidence=round(confidence, 4),
                has_pitch_bend=has_bend,
            )
        )

    notes.sort(key=lambda n: (n.start_sec, n.midi))

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(
            {
                "stem_wav": str(wav_path),
                "note_count": len(notes),
                "notes": [asdict(n) for n in notes],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return notes


def load_bar_windows(
    sync_map_path: str | Path | None,
    num_bars: int,
    default_bpm: float | None = 120.0,
    master_bars: Sequence[BarInfo] | None = None,
    tempo_events: Sequence[TempoEvent] | None = None,
) -> list[BarWindow]:
    """Load bar audio windows from `songsterr-runner`'s `sync_map.json` or fall back to BPM.

    Expected `sync_map.json` schema:
        {"bars": [{"bar_index": 0, "start_sec": 0.42, "end_sec": 2.41}, ...]}
    """
    if sync_map_path is not None:
        p = Path(sync_map_path)
        if not p.exists():
            raise FileNotFoundError(f"sync_map.json not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_bars = data.get("bars")
        if not isinstance(raw_bars, list):
            raise ValueError(f"Invalid sync_map.json format in {p}: missing 'bars' list")
        raw_windows = [
            BarWindow(
                bar_index=int(entry["bar_index"]),
                start_sec=float(entry["start_sec"]),
                end_sec=float(entry["end_sec"]),
            )
            for entry in raw_bars
        ]
        # Collapse back-to-back single-bar `<Repeat>` loops (`0, 0, 0, 0, 1`) to their final pass
        # so the window abuts `bar_index + 1` at full ensemble level, and keep the first occurrence
        # of any multi-bar section repeats so `windows` maps 1-to-1 to written `MasterBar` indices.
        collapsed: list[BarWindow] = []
        for w in raw_windows:
            if collapsed and collapsed[-1].bar_index == w.bar_index:
                collapsed[-1] = w
            else:
                collapsed.append(w)
        seen_bars: set[int] = set()
        windows = []
        for w in collapsed:
            if w.bar_index not in seen_bars:
                seen_bars.add(w.bar_index)
                windows.append(w)
        windows.sort(key=lambda w: w.bar_index)
        return windows

    # Fallback: use constant `default_bpm` if specified, otherwise follow GP tempo automations
    bar_quarter_lengths = (
        [b.quarter_length for b in master_bars]
        if master_bars and len(master_bars) >= num_bars
        else [4.0] * num_bars
    )

    tempo_by_bar: dict[int, float] = {}
    if default_bpm is None and tempo_events:
        for ev in tempo_events:
            tempo_by_bar[ev.bar_index] = ev.quarter_bpm

    cur_bpm = float(default_bpm) if default_bpm is not None else tempo_by_bar.get(0, 120.0)
    cur_sec = 0.0
    windows = []
    for bar_idx in range(num_bars):
        if default_bpm is None and bar_idx in tempo_by_bar:
            cur_bpm = tempo_by_bar[bar_idx]
        bar_dur = bar_quarter_lengths[bar_idx] * (60.0 / cur_bpm)
        windows.append(
            BarWindow(
                bar_index=bar_idx,
                start_sec=round(cur_sec, 4),
                end_sec=round(cur_sec + bar_dur, 4),
            )
        )
        cur_sec += bar_dur
    return windows


def find_sibling_stem_wavs(guitar_wav: str | Path) -> dict[str, Path]:
    """Locate sibling Demucs stems (`vocals`, `piano`, `other`, `bass`) next to a cached `guitar.wav`."""
    g_path = Path(guitar_wav)
    search_dirs = [g_path.parent]
    raw_root = g_path.parent / "_demucs_raw" / "htdemucs_6s"
    if raw_root.exists():
        for sub in raw_root.iterdir():
            if sub.is_dir():
                search_dirs.append(sub)

    stems: dict[str, Path] = {}
    for name in ("vocals", "piano", "other", "bass"):
        for d in search_dirs:
            cand = d / f"{name}.wav"
            if cand.exists() and cand.stat().st_size > 0:
                stems[name] = cand
                break
    return stems


def _estimate_bar_waveform_attacks(
    y_g: np.ndarray,
    loaded_sr: int,
    ref_rms: float,
    bar_windows: Sequence[BarWindow],
    *,
    attack_hop: int = 256,
    min_sep_frames: int = 5,
) -> dict[int, int]:
    """Estimate true percussive pick/strum attack counts per bar directly from the stem waveform.

    Combines three complementary physical transient cues at ~11.6 ms resolution (`hop=256` @ 22.05 kHz)
    and takes their maximum so genuine strumming (whether clean funk or heavily compressed overdrive)
    is never underestimated, while flat/decaying sustained chords with synth bleed stay low:
    1. Globally calibrated mel spectral-flux onset peaks (`delta=0.45` of track 90th percentile).
    2. Audible (`>= -24 dB`) broadband RMS `+2.0 dB` 2-hop (~23 ms) envelope jumps.
    3. Audible (`>= -24 dB`) `1.8–6.0 kHz` pick-transient spectral-flux peaks (`>= +2.0 dB` over bar median).
    """
    if len(y_g) < 2048:
        return {w.bar_index: 0 for w in bar_windows}

    oenv = librosa.onset.onset_strength(y=y_g, sr=loaded_sr, hop_length=attack_hop)
    pos_o = oenv[oenv > 0.05]
    ref_o90 = float(np.percentile(pos_o, 90)) if len(pos_o) > 0 else 1.0
    ref_o90 = max(ref_o90, 1e-3)
    oenv_norm = oenv / ref_o90

    rms_fine = librosa.feature.rms(y=y_g, frame_length=1024, hop_length=attack_hop)[0]
    rms_rel_db = 20.0 * np.log10(np.maximum(rms_fine, 1e-9) / max(ref_rms, 1e-6))

    S = np.abs(librosa.stft(y_g, n_fft=1024, hop_length=attack_hop))
    freqs = librosa.fft_frequencies(sr=loaded_sr, n_fft=1024)
    hi_mask = (freqs >= 1800.0) & (freqs <= 6000.0)
    if np.any(hi_mask) and S.shape[1] > 1:
        S_hi = S[hi_mask, :]
        hi_ref = max(float(np.max(S_hi)), 1e-9)
        S_hi_db = librosa.amplitude_to_db(S_hi, ref=hi_ref)
        hi_flux = np.mean(np.maximum(0.0, S_hi_db[:, 1:] - S_hi_db[:, :-1]), axis=0)
    else:
        hi_flux = np.zeros(max(1, len(oenv_norm)), dtype=np.float32)

    n_avail = min(len(oenv_norm), len(rms_rel_db), len(hi_flux))
    counts: dict[int, int] = {}
    for win in bar_windows:
        i0 = max(0, int(win.start_sec * loaded_sr / attack_hop))
        i1 = min(n_avail, max(i0 + 1, int(win.end_sec * loaded_sr / attack_hop)))
        if i0 >= n_avail or (i1 - i0) < 4:
            counts[win.bar_index] = 0
            continue

        bo = oenv_norm[i0:i1]
        br = rms_rel_db[i0:i1]
        hf = hi_flux[i0:i1]

        raw_mel = librosa.onset.onset_detect(
            onset_envelope=bo,
            sr=loaded_sr,
            hop_length=attack_hop,
            wait=min_sep_frames,
            pre_avg=5,
            post_avg=5,
            pre_max=3,
            post_max=3,
            delta=0.45,
        )
        mel_peaks = sum(1 for p in raw_mel if int(p) < len(br) and br[int(p)] >= -26.0)

        d_db = br[2:] - br[:-2]
        rms_jumps = 0
        last_j = -999
        for j, val in enumerate(d_db):
            if val >= 2.0 and br[j + 2] >= -24.0 and (j - last_j) >= min_sep_frames:
                rms_jumps += 1
                last_j = j

        hf_med = float(np.median(hf))
        pick_peaks = 0
        last_h = -999
        for j in range(1, len(hf) - 1):
            if (
                hf[j] >= hf[j - 1]
                and hf[j] >= hf[j + 1]
                and (hf[j] - hf_med) >= 2.0
                and br[j] >= -24.0
                and (j - last_h) >= min_sep_frames
            ):
                pick_peaks += 1
                last_h = j

        counts[win.bar_index] = int(max(mel_peaks, rms_jumps, pick_peaks))
    return counts


_BAR_FEATURES_CACHE: dict[tuple, dict[int, BarAudioFeatures]] = {}


def compute_bar_audio_features(
    guitar_wav: str | Path,
    bar_windows: Sequence[BarWindow],
    *,
    sr: int = 22050,
    hop_length: int = 512,
    edge_trim_sec: float = 0.05,
    include_sibling_bleed: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[int, BarAudioFeatures]:
    """Compute per-bar CQT chroma, relative RMS loudness (dB), percussive attack count, and sibling bleed."""
    wav_p = Path(guitar_wav).resolve()
    cache_key: tuple | None = None
    disk_cache_path: Path | None = None
    track_arrays_key: tuple | None = None
    try:
        st = wav_p.stat()
        win_digest = hashlib.sha256(
            "|".join(f"{w.bar_index}:{w.start_sec:.4f}:{w.end_sec:.4f}" for w in bar_windows).encode("utf-8")
        ).hexdigest()[:12]
        sib_paths = (
            {k: v for k, v in find_sibling_stem_wavs(guitar_wav).items() if k in {"vocals", "piano", "other"}}
            if include_sibling_bleed
            else {}
        )
        sib_sig = tuple(
            sorted((k, str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) for k, p in sib_paths.items())
        )
        cache_key = (
            str(wav_p),
            st.st_mtime_ns,
            st.st_size,
            win_digest,
            sr,
            hop_length,
            round(edge_trim_sec, 4),
            include_sibling_bleed,
            sib_sig,
        )
        cached = _BAR_FEATURES_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

        track_arrays_key = (
            str(wav_p),
            st.st_mtime_ns,
            st.st_size,
            sr,
            hop_length,
            include_sibling_bleed,
            sib_sig,
        )
        if cache_dir is not None:
            sib_digest = hashlib.sha256(repr(sib_sig).encode("utf-8")).hexdigest()[:8]
            cfg_tag = f"{win_digest}_{sr}_{hop_length}_{edge_trim_sec:.3f}_{int(include_sibling_bleed)}_{sib_digest}"
            disk_cache_path = Path(cache_dir) / "stems" / _audio_cache_key(wav_p) / f"bar_features_{cfg_tag}.json"
            if disk_cache_path.exists() and disk_cache_path.stat().st_size > 0:
                raw_payload = json.loads(disk_cache_path.read_text(encoding="utf-8"))
                loaded_feats = {
                    int(item["bar_index"]): BarAudioFeatures(
                        bar_index=int(item["bar_index"]),
                        chroma_unit=tuple(float(x) for x in item["chroma_unit"]),
                        rms_db=float(item["rms_db"]),
                        bleed_pcs=frozenset(int(x) for x in item.get("bleed_pcs", [])),
                        waveform_attack_count=(
                            int(item["waveform_attack_count"])
                            if item.get("waveform_attack_count") is not None
                            else None
                        ),
                    )
                    for item in raw_payload.get("bars", [])
                }
                if len(_BAR_FEATURES_CACHE) >= 32:
                    _BAR_FEATURES_CACHE.pop(next(iter(_BAR_FEATURES_CACHE)))
                _BAR_FEATURES_CACHE[cache_key] = dict(loaded_feats)
                return loaded_feats
    except OSError:
        cache_key = None
        disk_cache_path = None
        track_arrays_key = None

    cached_arrays = _TRACK_AUDIO_ARRAYS_CACHE.get(track_arrays_key) if track_arrays_key is not None else None
    if cached_arrays is not None:
        y_g, loaded_sr, chroma_g, rms_g, ref_rms, sibling_data = cached_arrays
    else:
        y_g, loaded_sr = load_mono_audio_cached(guitar_wav, sr=sr)
        if len(y_g) == 0:
            return {}
        chroma_g = librosa.feature.chroma_cqt(y=y_g, sr=loaded_sr, hop_length=hop_length, norm=None)
        rms_g = librosa.feature.rms(y=y_g, hop_length=hop_length)[0]
        ref_rms = float(np.percentile(rms_g, 95)) if len(rms_g) > 0 else 1e-6
        ref_rms = max(ref_rms, 1e-6)
        sibling_data: list[tuple[str, np.ndarray, np.ndarray]] = []
        if include_sibling_bleed:
            for name, path in find_sibling_stem_wavs(guitar_wav).items():
                if name not in {"vocals", "piano", "other"}:
                    continue
                y_s, _ = load_mono_audio_cached(path, sr=loaded_sr)
                if len(y_s) == 0:
                    continue
                s_rms = librosa.feature.rms(y=y_s, hop_length=hop_length)[0]
                s_chroma = librosa.feature.chroma_cqt(y=y_s, sr=loaded_sr, hop_length=hop_length, norm=None)
                sibling_data.append((name, s_rms, s_chroma))
        if track_arrays_key is not None:
            if len(_TRACK_AUDIO_ARRAYS_CACHE) >= 8:
                _TRACK_AUDIO_ARRAYS_CACHE.pop(next(iter(_TRACK_AUDIO_ARRAYS_CACHE)))
            _TRACK_AUDIO_ARRAYS_CACHE[track_arrays_key] = (
                y_g,
                loaded_sr,
                chroma_g,
                rms_g,
                ref_rms,
                sibling_data,
            )

    wav_attacks_by_bar = _estimate_bar_waveform_attacks(y_g, loaded_sr, ref_rms, bar_windows)

    features: dict[int, BarAudioFeatures] = {}
    n_frames = chroma_g.shape[1]

    for win in bar_windows:
        s_in = min(win.end_sec - 0.04, win.start_sec + edge_trim_sec)
        e_in = max(s_in + 0.04, win.end_sec - edge_trim_sec)
        f0 = max(0, int(s_in * loaded_sr / hop_length))
        f1 = min(n_frames, max(f0 + 1, int(e_in * loaded_sr / hop_length)))
        if f0 >= n_frames:
            features[win.bar_index] = BarAudioFeatures(
                bar_index=win.bar_index,
                chroma_unit=(0.0,) * 12,
                rms_db=-96.0,
                waveform_attack_count=0,
            )
            continue

        g_vec = np.mean(chroma_g[:, f0:f1], axis=1)
        g_norm = float(np.linalg.norm(g_vec))
        g_unit = (g_vec / g_norm) if g_norm > 1e-8 else np.zeros(12)
        bar_rms = float(np.mean(rms_g[f0:f1]))
        rms_db = float(20.0 * np.log10(max(bar_rms, 1e-9) / ref_rms))

        bleed_pcs: set[int] = set()
        for _, s_rms, s_chroma in sibling_data:
            sf1 = min(len(s_rms), s_chroma.shape[1], f1)
            if f0 >= sf1:
                continue
            sib_rms = float(np.mean(s_rms[f0:sf1]))
            if bar_rms > 1e-6 and sib_rms >= 0.40 * bar_rms:
                sv = np.mean(s_chroma[:, f0:sf1], axis=1)
                sn = float(np.linalg.norm(sv))
                if sn > 1e-8:
                    su = sv / sn
                    for pc in range(12):
                        if su[pc] >= 0.38:
                            bleed_pcs.add(pc)

        features[win.bar_index] = BarAudioFeatures(
            bar_index=win.bar_index,
            chroma_unit=tuple(round(float(x), 4) for x in g_unit),
            rms_db=round(rms_db, 2),
            bleed_pcs=frozenset(bleed_pcs),
            waveform_attack_count=wav_attacks_by_bar.get(win.bar_index, 0),
        )
    if cache_key is not None:
        if len(_BAR_FEATURES_CACHE) >= 32:
            _BAR_FEATURES_CACHE.pop(next(iter(_BAR_FEATURES_CACHE)))
        _BAR_FEATURES_CACHE[cache_key] = dict(features)
    if disk_cache_path is not None:
        try:
            disk_cache_path.parent.mkdir(parents=True, exist_ok=True)
            disk_cache_path.write_text(
                json.dumps(
                    {
                        "bars": [
                            {
                                "bar_index": f.bar_index,
                                "chroma_unit": list(f.chroma_unit),
                                "rms_db": f.rms_db,
                                "bleed_pcs": sorted(f.bleed_pcs),
                                "waveform_attack_count": f.waveform_attack_count,
                            }
                            for f in features.values()
                        ]
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
    return features


def _effective_tab_pitch_classes_and_chroma(
    tab_notes: Sequence[NoteRecord],
) -> tuple[set[int], np.ndarray, np.ndarray]:
    """Return `(effective_pcs, weighted_chroma_unit, equal_pc_chroma_unit)` including written bends + 5th harmonics."""
    eff_pcs: set[int] = set()
    tv_w = np.zeros(12, dtype=np.float64)
    for n in tab_notes:
        if n.muted:
            continue
        pc = n.midi % 12
        if n.has_bend and n.bend_semitones > 0:
            bpc = int(round(n.midi + n.bend_semitones)) % 12
            eff_pcs.add(pc)
            eff_pcs.add(bpc)
            tv_w[bpc] += 2.0
            tv_w[(bpc + 7) % 12] += 0.50
            tv_w[pc] += 0.50
        else:
            eff_pcs.add(pc)
            tv_w[pc] += 1.0
            tv_w[(pc + 7) % 12] += 0.30

    tv_eq = np.zeros(12, dtype=np.float64)
    for pc in eff_pcs:
        tv_eq[pc] = 1.0
        tv_eq[(pc + 7) % 12] = max(tv_eq[(pc + 7) % 12], 0.30)

    nw = float(np.linalg.norm(tv_w))
    ne = float(np.linalg.norm(tv_eq))
    return (
        eff_pcs,
        (tv_w / nw if nw > 1e-9 else tv_w),
        (tv_eq / ne if ne > 1e-9 else tv_eq),
    )


def compare_tab_and_audio_bars(
    tab_notes_by_bar: Mapping[int, Sequence[NoteRecord]],
    audio_notes: Sequence[TranscribedNote],
    bar_windows: Sequence[BarWindow],
    *,
    min_confidence: float = 0.35,
    mismatch_threshold: float = 0.5,
    min_overlap_sec: float = 0.03,
    track_note_counts_by_bar: Mapping[int, Mapping[int, int]] | None = None,
    bar_features: Mapping[int, BarAudioFeatures] | None = None,
    min_active_rms_db: float = -16.0,
    silent_rms_db: float = -38.0,
    chroma_mismatch_threshold: float = 0.62,
) -> list[BarAudit]:
    """Compare tab pitch classes vs. transcribed audio notes (and optional waveform CQT chroma) bar-by-bar.

    When `bar_features` (CQT chroma + RMS loudness + sibling stem bleed) are supplied,
    flagging is grounded directly in the isolated guitar waveform so written bends,
    distorted 5th harmonics, quiet bass-break bars, and vocal/synth bleed do not produce
    false alarms.
    """
    filtered_audio = [n for n in audio_notes if n.confidence >= min_confidence]

    audits: list[BarAudit] = []
    for win in bar_windows:
        tab_notes = tab_notes_by_bar.get(win.bar_index, ())
        tab_pcs, tv_w, tv_eq = _effective_tab_pitch_classes_and_chroma(tab_notes)

        bar_audio = [
            n
            for n in filtered_audio
            if min(n.end_sec, win.end_sec) - max(n.start_sec, win.start_sec) >= min_overlap_sec
        ]
        audio_pcs = {n.midi % 12 for n in bar_audio}
        audio_has_bends = any(n.has_pitch_bend for n in bar_audio)
        audio_mean_conf = (
            round(sum(n.confidence for n in bar_audio) / len(bar_audio), 4)
            if bar_audio
            else 0.0
        )

        feat = bar_features.get(win.bar_index) if bar_features is not None else None
        chroma_sim: float | None = None
        guitar_db: float | None = None
        bleed_filtered: list[int] = []

        flags: list[str] = []
        if feat is not None:
            g_unit = np.asarray(feat.chroma_unit, dtype=np.float64)
            guitar_db = feat.rms_db

            # Edge-trimmed strong Basic Pitch notes (>= 0.50) to avoid adjacent bar downbeat bleed
            s_in = min(win.end_sec - 0.04, win.start_sec + 0.05)
            e_in = max(s_in + 0.04, win.end_sec - 0.05)
            core_bp = [
                n
                for n in audio_notes
                if n.confidence >= 0.50
                and min(n.end_sec, e_in) - max(n.start_sec, s_in) >= 0.07
            ]
            core_bp_pcs = {n.midi % 12 for n in core_bp}

            if tab_pcs:
                sim_w = float(np.dot(tv_w, g_unit))
                sim_eq = float(np.dot(tv_eq, g_unit))
                chroma_sim = round(max(sim_w, sim_eq), 4)
            else:
                chroma_sim = 1.0 if guitar_db < min_active_rms_db else 0.0

            # Compute standard Jaccard for informational continuity
            if not tab_pcs and not audio_pcs:
                jaccard = 1.0
            elif not tab_pcs or not audio_pcs:
                jaccard = 0.0 if (tab_pcs or guitar_db >= min_active_rms_db) else 1.0
            else:
                jaccard = len(tab_pcs & audio_pcs) / len(tab_pcs | audio_pcs)

            # High-precision waveform-grounded flags
            if not tab_pcs:
                if guitar_db >= min_active_rms_db and len(core_bp) >= 1:
                    flags.append("empty_tab_active_audio")
            elif guitar_db <= silent_rms_db and not core_bp:
                flags.append("silent_audio_active_tab")
            elif guitar_db >= min_active_rms_db and chroma_sim < chroma_mismatch_threshold:
                tab_plus_5th = tab_pcs | {(p + 7) % 12 for p in tab_pcs}
                top_pc = int(np.argmax(g_unit)) if float(np.max(g_unit)) > 0 else -1
                top_val = float(g_unit[top_pc]) if top_pc >= 0 else 0.0

                bleed_filtered = sorted(
                    p for p in feat.bleed_pcs if p not in tab_plus_5th and g_unit[p] >= 0.35
                )
                unexplained_bp = [
                    p
                    for p in core_bp_pcs
                    if p not in tab_plus_5th and p not in feat.bleed_pcs and g_unit[p] >= 0.35
                ]
                unexplained_top = (
                    top_pc >= 0
                    and top_val >= 0.42
                    and top_pc not in tab_plus_5th
                    and top_pc not in feat.bleed_pcs
                )
                if unexplained_top or unexplained_bp:
                    flags.append("pitch_mismatch")
        else:
            # Pure note-list fallback (used in unit tests without WAV audio)
            if not tab_pcs and not audio_pcs:
                jaccard = 1.0
            elif not tab_pcs and audio_pcs:
                jaccard = 0.0
                flags.append("empty_tab_active_audio")
            elif tab_pcs and not audio_pcs:
                jaccard = 0.0
                flags.append("silent_audio_active_tab")
            else:
                union = tab_pcs | audio_pcs
                jaccard = len(tab_pcs & audio_pcs) / len(union)
                if jaccard < mismatch_threshold:
                    flags.append("pitch_mismatch")

        missing_pcs = sorted(audio_pcs - tab_pcs)
        extra_pcs = sorted(tab_pcs - audio_pcs)
        per_track = (
            dict(track_note_counts_by_bar.get(win.bar_index, {}))
            if track_note_counts_by_bar is not None
            else {}
        )

        notes_by_beat: dict[tuple[int, int, int], list[NoteRecord]] = defaultdict(list)
        for n in tab_notes:
            notes_by_beat[(n.bar_id, n.voice_slot, n.beat_index_in_voice)].append(n)

        tab_attacks = 0
        tab_chord_attacks = 0
        tab_repeat_chords = 0
        tab_muted_attacks = 0
        prev_voice_key: tuple[int, int] | None = None
        prev_chord_midis: tuple[int, ...] = ()

        for (b_id, v_slot, _b_idx) in sorted(notes_by_beat.keys()):
            if (b_id, v_slot) != prev_voice_key:
                prev_voice_key = (b_id, v_slot)
                prev_chord_midis = ()
            b_notes = notes_by_beat[(b_id, v_slot, _b_idx)]
            pitched_atk = tuple(sorted(n.midi for n in b_notes if not n.muted and not n.tie_destination))
            if pitched_atk:
                tab_attacks += 1
                if len(pitched_atk) >= 2:
                    tab_chord_attacks += 1
                    if pitched_atk == prev_chord_midis:
                        tab_repeat_chords += 1
                    prev_chord_midis = pitched_atk
                else:
                    prev_chord_midis = ()
            elif any(n.muted for n in b_notes) and not any(not n.muted for n in b_notes):
                tab_muted_attacks += 1
                prev_chord_midis = ()

        onset_ts = sorted(
            an.start_sec
            for an in bar_audio
            if an.confidence >= 0.42 and (win.start_sec - 0.04) <= an.start_sec <= (win.end_sec - 0.02)
        )
        audio_attacks = 0
        last_onset_t = -99.0
        for ots in onset_ts:
            if (ots - last_onset_t) > 0.07:
                audio_attacks += 1
                last_onset_t = ots

        wav_attacks = feat.waveform_attack_count if feat is not None else None

        audits.append(
            BarAudit(
                bar_index=win.bar_index,
                start_sec=win.start_sec,
                end_sec=win.end_sec,
                tab_note_count=len(tab_notes),
                audio_note_count=len(bar_audio),
                tab_pitch_classes=[_PITCH_CLASS_NAMES[p] for p in sorted(tab_pcs)],
                audio_pitch_classes=[_PITCH_CLASS_NAMES[p] for p in sorted(audio_pcs)],
                jaccard=round(jaccard, 4),
                flags=flags,
                audio_has_bends=audio_has_bends,
                missing_pitch_classes=[_PITCH_CLASS_NAMES[p] for p in missing_pcs],
                extra_pitch_classes=[_PITCH_CLASS_NAMES[p] for p in extra_pcs],
                audio_mean_confidence=audio_mean_conf,
                track_note_counts=per_track,
                chroma_sim=chroma_sim,
                guitar_db=guitar_db,
                bleed_filtered_pcs=[_PITCH_CLASS_NAMES[p] for p in bleed_filtered],
                tab_attack_count=tab_attacks,
                audio_attack_count=audio_attacks,
                waveform_attack_count=wav_attacks,
                tab_chord_attack_count=tab_chord_attacks,
                tab_repeat_chord_count=tab_repeat_chords,
                tab_muted_attack_count=tab_muted_attacks,
            )
        )
    return audits


def parse_track_indices(spec: str) -> list[int]:
    """Parse a comma-separated track index specification like `'0,1'` into unique ints."""
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("Track list cannot be empty (example: --tracks 0,1)")
    indices: list[int] = []
    seen: set[int] = set()
    for part in parts:
        try:
            idx = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid track index {part!r} in {spec!r}") from exc
        if idx < 0:
            raise ValueError(f"Track index must be >= 0, got {idx}")
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def audit_tab_against_audio(
    doc: GPDocument,
    audio_path: str | Path | None,
    track_idx: int | Sequence[int],
    *,
    cache_dir: str | Path = ".cache",
    sync_map_path: str | Path | None = None,
    default_bpm: float | None = None,
    min_confidence: float = 0.35,
    mismatch_threshold: float = 0.5,
    youtube_video_id: str | None = None,
    stem_wav: str | Path | None = None,
) -> AuditReport:
    """Run full audio-grounded bar-by-bar audit of one or more GP tracks against a song or isolated stem.

    When `stem_wav` is provided (e.g. an already-isolated Moises lead/rhythm/bass WAV),
    Demucs separation is skipped and Basic Pitch + CQT chroma run directly on `stem_wav`.
    """
    if isinstance(track_idx, int):
        track_indices = [track_idx]
    else:
        track_indices = list(dict.fromkeys(int(i) for i in track_idx))
    if not track_indices:
        raise ValueError("At least one track index is required for audit")

    cache_root = Path(cache_dir)
    tracks = [doc.get_track(idx) for idx in track_indices]

    if stem_wav is not None:
        guitar_wav = Path(stem_wav)
        if not guitar_wav.exists():
            raise FileNotFoundError(f"Pre-isolated stem WAV not found: {guitar_wav}")
        src_audio = Path(audio_path) if audio_path is not None else guitar_wav
        cache_json = cache_root / "stems" / _audio_cache_key(guitar_wav) / "basic_pitch_notes.json"
    else:
        if audio_path is None:
            raise ValueError("Either audio_path or stem_wav must be provided")
        src_audio = Path(audio_path)
        guitar_wav = isolate_guitar_stem(src_audio, cache_root)
        cache_json = guitar_wav.parent / "basic_pitch_notes.json"

    audio_notes = transcribe_stem_basic_pitch(guitar_wav, cache_json)

    master_bars = doc.get_master_bars()
    tempo_events = doc.get_tempo_automations()
    windows = load_bar_windows(
        sync_map_path=sync_map_path,
        num_bars=len(master_bars),
        default_bpm=default_bpm,
        master_bars=master_bars,
        tempo_events=tempo_events,
    )

    tab_notes_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
    track_note_counts_by_bar: dict[int, dict[int, int]] = defaultdict(
        lambda: {idx: 0 for idx in track_indices}
    )
    for idx in track_indices:
        for note in doc.get_track_notes(idx):
            tab_notes_by_bar[note.bar_index].append(note)
            track_note_counts_by_bar[note.bar_index][idx] += 1

    bar_features = compute_bar_audio_features(guitar_wav, windows, cache_dir=cache_root)

    bar_audits = compare_tab_and_audio_bars(
        tab_notes_by_bar=tab_notes_by_bar,
        audio_notes=audio_notes,
        bar_windows=windows,
        min_confidence=min_confidence,
        mismatch_threshold=mismatch_threshold,
        track_note_counts_by_bar=track_note_counts_by_bar,
        bar_features=bar_features,
    )

    flag_counts: dict[str, int] = defaultdict(int)
    for b in bar_audits:
        for fl in b.flags:
            flag_counts[fl] += 1

    mean_jaccard = (
        round(sum(b.jaccard for b in bar_audits) / len(bar_audits), 4)
        if bar_audits
        else 1.0
    )
    flagged_count = sum(1 for b in bar_audits if b.is_flagged)

    if sync_map_path is not None:
        sync_source = f"sync_map:{sync_map_path}"
    elif default_bpm is not None:
        sync_source = f"constant_bpm:{default_bpm}"
    else:
        sync_source = "gp_tempo_automations"

    resolved_yt_id = youtube_video_id
    if resolved_yt_id is None and re.fullmatch(r"[\w-]{11}", src_audio.stem):
        resolved_yt_id = src_audio.stem

    track_names = [t.name for t in tracks]
    combined_name = " + ".join(track_names)

    return AuditReport(
        gp_file=str(doc.source_path or ""),
        audio_file=str(src_audio),
        track_idx=track_indices[0],
        track_indices=track_indices,
        track_name=combined_name,
        track_names=track_names,
        youtube_video_id=resolved_yt_id,
        sync_source=sync_source,
        num_bars=len(bar_audits),
        mean_jaccard=mean_jaccard,
        flagged_count=flagged_count,
        flag_counts=dict(flag_counts),
        bars=bar_audits,
    )

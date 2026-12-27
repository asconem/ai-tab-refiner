"""Audio-grounded refinement pass (`refine`) for ai-tab-refiner.

Every proposed or applied musical fix MUST be backed by concrete evidence from
the isolated guitar stem (`guitar.wav`) and Basic Pitch ONNX transcription, and
logged in a bar-by-bar diff report (`RefineResult`).

Five conservative passes are supported:
1. `pitch_correction`: Fixes clear 1-2 fret or octave transcription errors on
   single non-bended, non-tied notes where isolated audio strongly disagrees
   with the tab and presents an unambiguous alternative pitch.
2. `ghost_note_deletion`: Removes non-tied notes in beats where both Basic
   Pitch and the isolated guitar waveform RMS confirm true silence.
3. `chord_declutter`: Strips low-CQT keyboard/sibling-bleed non-root extension
   tones from rapid (`>= 150 BPM` 8th-note) 4-5 note non-barre guitar strums,
   simplifying unnatural keyboard clusters to clean 3-note guitar triads/shells.
4. `bend_insertion`: Detects genuine >= half-step upward guitar bends via
   waveform F0 tracking (`librosa.yin`) on sustained single notes.
5. `missing_bar_fill`: Populates completely empty bars (empty across all
   context guitar tracks) where clear guitar audio is present, quantizing
   onto a clean eighth-note grid.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import warnings

import librosa
import numpy as np

from ai_tab_refiner.ears import (
    BarAudioFeatures,
    BarWindow,
    TranscribedNote,
    _audio_cache_key,
    _effective_tab_pitch_classes_and_chroma,
    compute_bar_audio_features,
    isolate_guitar_stem,
    load_bar_windows,
    load_mono_audio_cached,
    transcribe_stem_basic_pitch,
)
from ai_tab_refiner.fretboard import is_index_rooted_barre
from ai_tab_refiner.gp_io import (
    BarFill,
    BarFillBeat,
    BarFillNote,
    BeatRecord,
    BendInsertion,
    GPDocument,
    NotePitchUpdate,
    NoteRecord,
    midi_to_note_name,
)
from ai_tab_refiner.report import format_timestamp, youtube_timestamp_url


@dataclass(frozen=True)
class RefineConfig:
    """Thresholds and toggles governing audio-grounded refinement passes."""

    enable_pitch_correction: bool = True
    enable_ghost_deletion: bool = True
    enable_chord_declutter: bool = True
    enable_bend_insertion: bool = True
    enable_bar_fills: bool = True

    min_pitch_confidence: float = 0.62
    min_pitch_duration_sec: float = 0.22
    max_pitch_delta_semitones: int = 2
    allow_octave_correction: bool = True
    pitch_onset_tolerance_sec: float = 0.08
    pitch_rival_margin: float = 0.05

    ghost_rms_db_threshold: float = -42.0
    ghost_audio_note_floor: float = 0.20

    declutter_min_bpm: float = 150.0
    declutter_max_eff_quarters: float = 0.55
    declutter_max_beat_sec: float = 0.24
    declutter_max_ext_cqt: float = 0.36
    declutter_max_ext_ratio: float = 0.55

    min_bend_duration_sec: float = 0.25
    min_bend_semitones: float = 0.85
    max_bend_semitones: float = 2.60

    min_fill_confidence: float = 0.50
    min_fill_notes: int = 2
    min_fill_rms_db: float = -16.0

    cqt_fix_max_bar_chroma: float = 0.62
    cqt_fix_min_dom_chroma: float = 0.55
    cqt_fix_max_tab_chroma: float = 0.28
    cqt_fix_min_bp_confidence: float = 0.65
    cqt_fix_min_bp_count: int = 2

    max_fret: int = 22
    protected_ghost_bars: frozenset[int] = frozenset()
    protected_fill_bars: frozenset[int] = frozenset()


@dataclass(frozen=True)
class RefineChange:
    """Single logged bar-level or note-level audio-grounded change."""

    kind: str  # pitch_correction | ghost_note_deletion | chord_declutter | bend_insertion | missing_bar_fill
    bar_index: int  # 0-based
    timestamp_sec: float
    before: str
    after: str
    confidence: float
    evidence: str
    occurrence_key: tuple[int, int, int, int] | None = None


@dataclass
class RefineResult:
    """Complete result and diff log of an audio-grounded refinement run."""

    gp_file: str
    audio_file: str
    target_track: int
    target_track_name: str
    context_tracks: list[int]
    sync_source: str
    youtube_video_id: str | None = None
    applied: bool = False
    changes: list[RefineChange] = field(default_factory=list)
    pitch_updates: list[NotePitchUpdate] = field(default_factory=list)
    bend_insertions: list[BendInsertion] = field(default_factory=list)
    note_deletions: list[tuple[int, int, int, int]] = field(default_factory=list)
    bar_fills: list[BarFill] = field(default_factory=list)

    @property
    def change_counts(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for ch in self.changes:
            counts[ch.kind] += 1
        return dict(counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gp_file": self.gp_file,
            "audio_file": self.audio_file,
            "target_track": self.target_track,
            "target_track_name": self.target_track_name,
            "context_tracks": self.context_tracks,
            "sync_source": self.sync_source,
            "youtube_video_id": self.youtube_video_id,
            "applied": self.applied,
            "total_changes": len(self.changes),
            "change_counts": self.change_counts,
            "changes": [asdict(c) for c in self.changes],
        }

    def save_json(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


def _closest_string_fret(
    midi: int,
    tuning: Sequence[int],
    capo: int,
    ref_string: int,
    ref_fret: int,
    max_fret: int = 22,
) -> tuple[int, int] | None:
    """Find playable `(string_idx, fret)` for `midi` closest to `(ref_string, ref_fret)`."""
    best: tuple[float, int, int] | None = None
    for s_idx, open_midi in enumerate(tuning):
        fret = midi - open_midi - capo
        if 0 <= fret <= max_fret:
            dist = abs(fret - ref_fret) + 1.5 * abs(s_idx - ref_string) + 0.05 * fret
            if best is None or dist < best[0]:
                best = (dist, s_idx, fret)
    if best is None:
        return None
    return best[1], best[2]


def _local_window_chroma_unit(
    audio_mono: np.ndarray | None,
    sr: int | None,
    start_sec: float,
    end_sec: float,
    fallback_vec: np.ndarray,
) -> np.ndarray:
    """Compute unit-normalized 12-bin CQT chroma around `[start_sec, end_sec]`, falling back cleanly."""
    if audio_mono is None or sr is None or len(audio_mono) == 0:
        return fallback_vec
    mid = 0.5 * (start_sec + end_sec)
    half = max(0.22, 0.5 * (end_sec - start_sec) + 0.04)
    i0 = max(0, int((mid - half) * sr))
    i1 = min(len(audio_mono), int((mid + half) * sr))
    seg = audio_mono[i0:i1]
    if len(seg) < 2048:
        return fallback_vec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cqt = librosa.feature.chroma_cqt(
            y=seg,
            sr=sr,
            hop_length=256,
            fmin=float(librosa.note_to_hz("C2")),
            n_octaves=5,
        )
    if cqt.size == 0:
        return fallback_vec
    vec = np.mean(cqt, axis=1)
    nrm = float(np.linalg.norm(vec))
    return (vec / nrm) if nrm > 1e-9 else fallback_vec


def _has_fast_idiomatic_4plus_voicing(
    midis: Sequence[int],
    tuning: Sequence[int],
    capo: int,
    *,
    max_fret: int = 22,
) -> bool:
    """Return True if a 4-5 note chord admits a standard fast-strum barre, open grip, pure triad, or jangle drone."""
    if not tuning:
        return True
    uniq_m = sorted(set(midis))
    pcs = {m % 12 for m in midis}
    if len(pcs) <= 2:
        return True
    pos_ivs = [uniq_m[k + 1] - uniq_m[k] for k in range(len(uniq_m) - 1)]
    min_iv = min(pos_ivs) if pos_ivs else 99
    if len(pcs) <= 3 and min_iv >= 3:
        return True

    n = len(midis)
    num_s = len(tuning)
    opts: list[list[tuple[int, int]]] = []
    for m in midis:
        m_opts = [
            (s, m - om - capo)
            for s, om in enumerate(tuning)
            if 0 <= (m - om - capo) <= max_fret
        ]
        if not m_opts:
            return False
        opts.append(m_opts)

    found = False

    def dfs(idx: int, used_s: set[int], cur: list[tuple[int, int]]) -> None:
        nonlocal found
        if found:
            return
        if idx == n:
            by_s = sorted(cur)
            s_indices = [s for s, _ in by_s]
            max_gap = max(
                s_indices[k + 1] - s_indices[k] - 1 for k in range(len(s_indices) - 1)
            )
            if max_gap > 1:
                return
            if (
                max_gap == 1
                and len(by_s) >= 3
                and (s_indices[1] - s_indices[0]) == 1
                and any(
                    (s_indices[k + 1] - s_indices[k]) > 1
                    for k in range(1, len(s_indices) - 1)
                )
            ):
                return
            fretted = [f for _, f in by_s if f > 0]
            has_open = any(f == 0 for _, f in by_s)
            if not fretted:
                found = True
                return
            min_f, max_f = min(fretted), max(fretted)
            span = max_f - min_f
            if max_f <= 3 and max_gap == 0:
                found = True
                return
            if not has_open and is_index_rooted_barre(by_s, min_f, span):
                found = True
                return
            if (
                has_open
                and max_f <= 10
                and span <= 1
                and max_gap == 0
                and all(s >= num_s - 2 for s, f in by_s if f == 0)
            ):
                found = True
                return
            return
        for s, f in opts[idx]:
            if s not in used_s:
                used_s.add(s)
                cur.append((s, f))
                dfs(idx + 1, used_s, cur)
                cur.pop()
                used_s.remove(s)

    dfs(0, set(), [])
    return found


def _has_clean_contiguous_voicing(
    midis: Sequence[int],
    tuning: Sequence[int],
    capo: int,
    *,
    max_span: int = 3,
    max_fret: int = 22,
) -> bool:
    """Return True if `midis` admits a 0-gap contiguous-string guitar voicing with `span <= max_span`."""
    n = len(midis)
    if n < 2 or not tuning:
        return False
    opts: list[list[tuple[int, int]]] = []
    for m in midis:
        m_opts = [
            (s, m - om - capo)
            for s, om in enumerate(tuning)
            if 0 <= (m - om - capo) <= max_fret
        ]
        if not m_opts:
            return False
        opts.append(m_opts)

    ok = False

    def dfs(idx: int, used_s: set[int], cur: list[tuple[int, int]]) -> None:
        nonlocal ok
        if ok:
            return
        if idx == n:
            by_s = sorted(cur)
            if (by_s[-1][0] - by_s[0][0]) != n - 1:
                return
            fretted = [f for _, f in by_s if f > 0]
            has_open = any(f == 0 for _, f in by_s)
            if not fretted:
                ok = True
                return
            min_f, max_f = min(fretted), max(fretted)
            span = max_f - min_f
            if span > max_span or (min_f <= 2 and span >= 4) or (has_open and max_f >= 5):
                return
            ok = True
            return
        for s, f in opts[idx]:
            if s not in used_s:
                used_s.add(s)
                cur.append((s, f))
                dfs(idx + 1, used_s, cur)
                cur.pop()
                used_s.remove(s)

    dfs(0, set(), [])
    return ok


def _identify_core_triad_pcs(
    pitched_notes: Sequence[NoteRecord],
    chroma_unit: np.ndarray,
) -> set[int]:
    """Identify the core harmonic triad/shell pitch classes `{root, 3rd, 5th}` of `pitched_notes`."""
    pcs = sorted({n.midi % 12 for n in pitched_notes})
    lowest_pc = min(pitched_notes, key=lambda n: n.midi).midi % 12
    best_key: tuple[int, int, float, int] | None = None
    best_core: set[int] = set()
    for r in pcs:
        has_maj3 = ((r + 4) % 12) in pcs
        has_min3 = ((r + 3) % 12) in pcs
        third_pc: int | None = None
        if has_maj3 and has_min3:
            third_pc = (
                (r + 4) % 12
                if float(chroma_unit[(r + 4) % 12]) >= float(chroma_unit[(r + 3) % 12])
                else (r + 3) % 12
            )
        elif has_maj3:
            third_pc = (r + 4) % 12
        elif has_min3:
            third_pc = (r + 3) % 12
        fifth_pc = (r + 7) % 12 if ((r + 7) % 12) in pcs else None
        core = {r}
        if third_pc is not None:
            core.add(third_pc)
        if fifth_pc is not None:
            core.add(fifth_pc)
        cqt_score = 1.35 * float(chroma_unit[r])
        if third_pc is not None:
            cqt_score += float(chroma_unit[third_pc])
        if fifth_pc is not None:
            cqt_score += float(chroma_unit[fifth_pc])
        if r == lowest_pc:
            cqt_score += 0.25
        key = (
            len(core),
            1 if (len(core) <= 2 and r == lowest_pc) else 0,
            round(cqt_score, 4),
            1 if r == lowest_pc else 0,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_core = core
    return best_core


def _compute_beat_windows(
    beats: Sequence[BeatRecord],
    bar_windows: Mapping[int, BarWindow],
    bar_quarters: Mapping[int, float],
) -> list[tuple[BeatRecord, float, float]]:
    """Map chronological beats to `[start_sec, end_sec]` within their aligned bar window."""
    beats_by_bar_voice: dict[tuple[int, int], list[BeatRecord]] = defaultdict(list)
    for b in beats:
        beats_by_bar_voice[(b.bar_index, b.voice_slot)].append(b)

    timed: list[tuple[BeatRecord, float, float]] = []
    for (bar_idx, _), b_list in sorted(beats_by_bar_voice.items()):
        win = bar_windows.get(bar_idx)
        if win is None:
            continue
        bar_dur = max(0.01, win.end_sec - win.start_sec)
        total_q = sum(b.duration_quarters for b in b_list)
        if total_q <= 0:
            total_q = bar_quarters.get(bar_idx, 4.0)
        cur_q = 0.0
        for b in b_list:
            b_start = win.start_sec + (cur_q / total_q) * bar_dur
            cur_q += b.duration_quarters
            b_end = win.start_sec + (cur_q / total_q) * bar_dur
            timed.append((b, b_start, b_end))
    return timed


def _measure_waveform_bend_semitones(
    audio_mono: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    tab_midi: int,
    cfg: RefineConfig,
    *,
    tuning_offset_st: float = 0.0,
) -> tuple[float, float, float] | None:
    """Measure upward pitch bend in `audio_mono` over `[start_sec, end_sec]`.

    `tuning_offset_st` (in `[-0.45, +0.45]` semitones, estimated globally via
    `librosa.estimate_tuning`) normalizes non-440 Hz live/vintage recordings
    (e.g. `435 Hz` = `-0.20 st`) back onto the concert `A=440` tab MIDI grid.

    Returns `(quantized_bend_semitones, onset_midi, peak_midi)` if a genuine smooth
    upward bend matching `tab_midi` is detected, otherwise `None`.
    """
    dur = end_sec - start_sec
    if dur < cfg.min_bend_duration_sec:
        return None

    i0 = max(0, int(start_sec * sr))
    i1 = min(len(audio_mono), int(end_sec * sr))
    seg = audio_mono[i0:i1]
    if len(seg) < max(2048, int(0.20 * sr)):
        return None

    # Compute F0 in a tight band around tab_midi (-1.5 st .. +4.0 st)
    fmin = float(librosa.midi_to_hz(max(24, tab_midi - 2)))
    fmax = float(librosa.midi_to_hz(min(108, tab_midi + 4)))
    frame_length = min(2048, len(seg))
    hop_length = 256

    f0 = librosa.yin(seg, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length, hop_length=hop_length)
    rms = librosa.feature.rms(y=seg, frame_length=frame_length, hop_length=hop_length)[0]
    n_frames = min(len(f0), len(rms))
    if n_frames < 8:
        return None
    f0 = f0[:n_frames]
    rms = rms[:n_frames]

    peak_rms = float(np.max(rms))
    if peak_rms < 1e-4:
        return None

    midi_track = 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0) - tuning_offset_st
    voiced = rms >= (0.25 * peak_rms)

    split = max(2, int(n_frames * 0.30))
    tail_end = max(split + 2, int(n_frames * 0.82))

    onset_vals = midi_track[:split][voiced[:split]]
    tail_vals = midi_track[split:tail_end][voiced[split:tail_end]]
    if len(onset_vals) < 2 or len(tail_vals) < 3:
        return None

    onset_midi = float(np.median(onset_vals))
    # Verify the note actually starts on the tabbed pitch (±0.55 semitones)
    if abs(onset_midi - tab_midi) > 0.55:
        return None

    peak_midi = float(np.percentile(tail_vals, 85))
    delta = peak_midi - onset_midi
    if not (cfg.min_bend_semitones <= delta <= cfg.max_bend_semitones):
        return None

    # Require a sustained upward pitch rise through the body of the tail (median),
    # rejecting dead-flat notes whose tail edge briefly bleeds into a higher next note.
    median_midi = float(np.median(tail_vals))
    if (median_midi - onset_midi) < (0.40 * cfg.min_bend_semitones):
        return None

    # Reject YIN pitch-tracker instability: genuine upward bends do not collapse below
    # the starting fret pitch or rail at the upper YIN search ceiling (+4 st).
    low_collapse_frac = float(np.mean(tail_vals < (onset_midi - 0.75)))
    upper_rail_frac = float(np.mean(tail_vals >= (tab_midi + 3.4)))
    if low_collapse_frac > 0.20 or upper_rail_frac > 0.10:
        return None

    # Ensure the bent pitch is sustained across at least 3 frames (not a 1-frame pitch glitch)
    sustained = int(np.sum(tail_vals >= onset_midi + 0.75 * cfg.min_bend_semitones))
    if sustained < 3:
        return None

    quantized = 2.0 if delta >= 1.60 else 1.0
    return quantized, round(onset_midi, 2), round(peak_midi, 2)


def _quantize_bar_fill(
    bar_index: int,
    win: BarWindow,
    bar_quarters: float,
    bar_audio: Sequence[TranscribedNote],
    tuning: Sequence[int],
    capo: int,
    ref_fret: int,
    max_fret: int,
) -> tuple[BarFill, list[TranscribedNote]] | None:
    """Quantize audio notes in an empty bar onto an 8th-note grid with clean rests."""
    grid_step = 0.5  # eighth-note resolution
    n_slots = max(1, int(round(bar_quarters / grid_step)))
    bar_dur = max(0.01, win.end_sec - win.start_sec)

    playable_min = min(tuning) + capo
    playable_max = max(tuning) + capo + max_fret

    # Map each playable audio note to its nearest eighth-note onset slot
    slot_candidates: dict[int, list[TranscribedNote]] = defaultdict(list)
    for n in bar_audio:
        if not (playable_min <= n.midi <= playable_max):
            continue
        rel = (n.start_sec - win.start_sec) / bar_dur
        if rel < -0.08 or rel >= 1.0:
            continue
        slot = min(n_slots - 1, max(0, int(round(rel * n_slots))))
        slot_candidates[slot].append(n)

    if not slot_candidates:
        return None

    # Pick up to 2 highest-confidence distinct pitches per slot
    slot_notes: dict[int, list[TranscribedNote]] = {}
    used_audio: list[TranscribedNote] = []
    for slot, cands in sorted(slot_candidates.items()):
        cands.sort(key=lambda x: x.confidence, reverse=True)
        picked: list[TranscribedNote] = []
        seen_midi: set[int] = set()
        for c in cands:
            if c.midi not in seen_midi and all(abs(c.midi - m) >= 3 for m in seen_midi):
                seen_midi.add(c.midi)
                picked.append(c)
            if len(picked) >= 2:
                break
        if picked:
            slot_notes[slot] = picked
            used_audio.extend(picked)

    if not slot_notes:
        return None

    # Build clean rhythmic beats (combining consecutive empty slots into valid GP rests)
    valid_rest_chunks = (4.0, 2.0, 1.0, 0.5)
    fill_beats: list[BarFillBeat] = []
    cur_slot = 0
    cur_ref_fret = ref_fret

    while cur_slot < n_slots:
        if cur_slot in slot_notes:
            # Extend note duration across trailing empty slots up to a quarter note (2 slots)
            span_slots = 1
            if cur_slot + 1 < n_slots and (cur_slot + 1) not in slot_notes:
                span_slots = 2
            dur_q = span_slots * grid_step

            bf_notes: list[BarFillNote] = []
            used_strings: set[int] = set()
            for an in slot_notes[cur_slot]:
                # Pick closest unused string for this MIDI pitch
                best_opt: tuple[float, int, int] | None = None
                for s_idx, open_m in enumerate(tuning):
                    if s_idx in used_strings:
                        continue
                    fret = an.midi - open_m - capo
                    if 0 <= fret <= max_fret:
                        anchor = min(cur_ref_fret, 12)
                        cost = abs(fret - anchor) + 0.35 * fret
                        if best_opt is None or cost < best_opt[0]:
                            best_opt = (cost, s_idx, fret)
                if best_opt is not None:
                    _, s_idx, fret = best_opt
                    used_strings.add(s_idx)
                    bf_notes.append(BarFillNote(midi=an.midi, string_idx=s_idx, fret=fret))
                    if fret > 0:
                        cur_ref_fret = fret

            fill_beats.append(BarFillBeat(duration_quarters=dur_q, notes=tuple(bf_notes)))
            cur_slot += span_slots
        else:
            # Count consecutive empty slots
            empty_end = cur_slot
            while empty_end < n_slots and empty_end not in slot_notes:
                empty_end += 1
            rem_q = (empty_end - cur_slot) * grid_step
            while rem_q > 1e-4:
                chunk = next((c for c in valid_rest_chunks if c <= rem_q + 1e-4), 0.5)
                fill_beats.append(BarFillBeat(duration_quarters=chunk, notes=()))
                rem_q -= chunk
            cur_slot = empty_end

    if not any(b.notes for b in fill_beats):
        return None
    return BarFill(bar_index=bar_index, voice_slot=0, beats=tuple(fill_beats)), used_audio


def propose_refinements(
    doc: GPDocument,
    target_track: int,
    audio_notes: Sequence[TranscribedNote],
    bar_windows: Sequence[BarWindow],
    *,
    context_tracks: Sequence[int] | None = None,
    fill_context_tracks: Sequence[int] | None = None,
    audio_mono: np.ndarray | None = None,
    sample_rate: int | None = None,
    bar_features: Mapping[int, BarAudioFeatures] | None = None,
    config: RefineConfig | None = None,
    sync_source: str = "sync_map",
    audio_file: str = "",
    youtube_video_id: str | None = None,
) -> RefineResult:
    """Propose conservative, audio-grounded fixes for `target_track` without mutating `doc`."""
    cfg = config or RefineConfig()
    track = doc.get_track(target_track)
    if not track.is_fretted:
        raise ValueError(f"Track {target_track} ({track.name}) is not a fretted instrument")

    ctx_tracks = list(dict.fromkeys(context_tracks if context_tracks is not None else [target_track]))
    if target_track not in ctx_tracks:
        ctx_tracks.insert(0, target_track)
    fill_ctx_tracks = list(
        dict.fromkeys(fill_context_tracks if fill_context_tracks is not None else ctx_tracks)
    )
    if target_track not in fill_ctx_tracks:
        fill_ctx_tracks.insert(0, target_track)

    win_by_bar = {w.bar_index: w for w in bar_windows}
    master_bars = doc.get_master_bars()
    bar_q_map = {b.bar_index: b.quarter_length for b in master_bars}

    # Build sibling-track pitch windows so we don't confuse another guitar's notes with target_track
    sibling_notes_by_bar: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    fill_sibling_midis_by_bar: dict[int, list[int]] = defaultdict(list)
    all_ctx_nonmuted_by_bar: dict[int, int] = defaultdict(int)

    for tid in dict.fromkeys([*ctx_tracks, *fill_ctx_tracks]):
        beats_t = doc.get_track_beats(tid, include_rests=True)
        for beat, bs, be in _compute_beat_windows(beats_t, win_by_bar, bar_q_map):
            for n in beat.notes:
                if not n.muted:
                    if tid in fill_ctx_tracks:
                        all_ctx_nonmuted_by_bar[beat.bar_index] += 1
                        if tid != target_track:
                            fill_sibling_midis_by_bar[beat.bar_index].append(n.midi)
                    if tid in ctx_tracks and tid != target_track:
                        sibling_notes_by_bar[beat.bar_index].append((bs, be, n.midi))

    target_beats = doc.get_track_beats(target_track, include_rests=True)
    timed_beats = _compute_beat_windows(target_beats, win_by_bar, bar_q_map)
    target_nonempty_bars = {b.bar_index for b in target_beats if b.notes}

    # Pre-index audio notes by bar window (padded +/- 0.1s) for fast lookup
    audio_by_bar: dict[int, list[TranscribedNote]] = defaultdict(list)
    for win in bar_windows:
        for an in audio_notes:
            if an.end_sec >= win.start_sec - 0.10 and an.start_sec <= win.end_sec + 0.10:
                audio_by_bar[win.bar_index].append(an)

    # Track global peak RMS of guitar.wav for ghost-note silence checks, plus detect
    # Moises stem-routing dropouts (e.g. lo-fi bass routed into Rhythm/Other on >=50% of active bars)
    is_bass_track = (
        "bass" in track.instrument_type.lower()
        or "bass" in track.name.lower()
        or (bool(track.tuning) and min(track.tuning) < 36)
    )
    global_peak_rms: float | None = None
    bar_seg_rms_by_idx: dict[int, float] = {}
    stem_has_routing_dropout = False
    tuning_offset_st = 0.0
    if audio_mono is not None and sample_rate is not None and len(audio_mono) > 0:
        if cfg.enable_bend_insertion and not is_bass_track:
            import warnings

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est_tun = float(librosa.estimate_tuning(y=audio_mono, sr=sample_rate))
                tuning_offset_st = float(np.clip(est_tun, -0.45, 0.45))
            except Exception:
                tuning_offset_st = 0.0
        frame_rms = librosa.feature.rms(y=audio_mono, frame_length=2048, hop_length=1024)[0]
        if len(frame_rms) > 0:
            global_peak_rms = float(np.percentile(frame_rms, 99))
        for win in bar_windows:
            bi0 = max(0, int(win.start_sec * sample_rate))
            bi1 = min(len(audio_mono), int(win.end_sec * sample_rate))
            bseg = audio_mono[bi0:bi1]
            bar_seg_rms_by_idx[win.bar_index] = float(np.sqrt(np.mean(bseg * bseg))) if len(bseg) > 0 else 0.0
        if len(target_nonempty_bars) >= 8 and global_peak_rms and global_peak_rms > 1e-5:
            dropout_bars = 0
            for b_idx in target_nonempty_bars:
                b_rms = bar_seg_rms_by_idx.get(b_idx, 0.0)
                abs_db = 20.0 * math.log10(max(b_rms, 1e-12))
                rel_db = 20.0 * math.log10(max(b_rms, 1e-12) / global_peak_rms)
                if abs_db <= -48.0 and rel_db <= -30.0:
                    dropout_bars += 1
            if (dropout_bars / len(target_nonempty_bars)) >= 0.50:
                stem_has_routing_dropout = True

    result = RefineResult(
        gp_file=str(doc.source_path or ""),
        audio_file=audio_file,
        target_track=target_track,
        target_track_name=track.name,
        context_tracks=ctx_tracks,
        sync_source=sync_source,
        youtube_video_id=youtube_video_id,
    )

    mutated_occurrences: set[tuple[int, int, int, int]] = set()
    last_active_fret_by_bar: dict[int, int] = {}
    running_fret = 5

    # Precompute bar-level tab pitch classes & adjacent non-rest beat pitches for bleed guarding
    bar_tab_pcs: dict[int, set[int]] = defaultdict(set)
    bar_target_notes: dict[int, list[NoteRecord]] = defaultdict(list)
    non_rest_indices: list[int] = []
    for idx_tb, (bt, _, _) in enumerate(timed_beats):
        if bt.notes:
            non_rest_indices.append(idx_tb)
            for nn in bt.notes:
                if not nn.muted:
                    bar_tab_pcs[bt.bar_index].add(nn.midi % 12)
                    bar_target_notes[bt.bar_index].append(nn)

    other_guitar_pcs_by_bar: dict[int, set[int]] = defaultdict(set)
    if not is_bass_track:
        for t_info in doc.list_tracks():
            if (
                t_info.track_index == target_track
                or not t_info.is_fretted
                or "bass" in t_info.instrument_type.lower()
                or "bass" in t_info.name.lower()
                or (bool(t_info.tuning) and min(t_info.tuning) < 36)
            ):
                continue
            for n_other in doc.get_track_notes(t_info.track_index):
                if not n_other.muted:
                    other_guitar_pcs_by_bar[n_other.bar_index].add(n_other.midi % 12)
    bass_fill_max_midi: int | None = None
    if is_bass_track:
        existing_midis = sorted(n.midi for ns in bar_target_notes.values() for n in ns)
        if existing_midis:
            p90_midi = existing_midis[int(0.90 * (len(existing_midis) - 1))]
            bass_fill_max_midi = max(47, p90_midi + 7)
        else:
            bass_fill_max_midi = 49

    # Precompute CQT-verified bar dominant replacement pitch for low-chroma mismatch bars
    # (catches gross Songsterr AI mistakes like Bar 4's E2/E4 instead of F#4 without touching valid bars)
    bar_cqt_replacement: dict[int, tuple[int, float, float, int]] = {}
    if cfg.enable_pitch_correction and bar_features is not None:
        all_ctx_notes_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
        for tid in ctx_tracks:
            for nn in doc.get_track_notes(tid):
                all_ctx_notes_by_bar[nn.bar_index].append(nn)

        for win in bar_windows:
            bar_idx = win.bar_index
            feat = bar_features.get(bar_idx)
            if feat is None or feat.rms_db < cfg.min_fill_rms_db:
                continue
            ctx_notes = all_ctx_notes_by_bar.get(bar_idx, [])
            if not ctx_notes:
                continue
            eff_pcs, tv_w, tv_eq = _effective_tab_pitch_classes_and_chroma(ctx_notes)
            if not eff_pcs:
                continue
            g_unit = np.asarray(feat.chroma_unit, dtype=np.float64)
            chroma_sim = max(float(np.dot(tv_w, g_unit)), float(np.dot(tv_eq, g_unit)))
            if chroma_sim >= cfg.cqt_fix_max_bar_chroma:
                continue
            dom_pc = int(np.argmax(g_unit))
            dom_cqt = float(g_unit[dom_pc])
            if dom_cqt < cfg.cqt_fix_min_dom_chroma or dom_pc in eff_pcs or dom_pc in feat.bleed_pcs:
                continue
            # Require repeated high-confidence Basic Pitch evidence for the exact MIDI pitch
            strong_dom_bp = [
                an
                for an in audio_by_bar.get(bar_idx, [])
                if an.midi % 12 == dom_pc
                and an.confidence >= cfg.cqt_fix_min_bp_confidence
                and min(an.end_sec, win.end_sec) - max(an.start_sec, win.start_sec) >= 0.05
            ]
            if not strong_dom_bp:
                continue
            bar_span = max(0.25, win.end_sec - win.start_sec)
            midi_scores: dict[int, list[float]] = defaultdict(list)
            midi_durs: dict[int, float] = defaultdict(float)
            for an in strong_dom_bp:
                midi_scores[an.midi].append(an.confidence)
                midi_durs[an.midi] += max(0.0, min(an.end_sec, win.end_sec) - max(an.start_sec, win.start_sec))
            dom_midi, confs = max(
                midi_scores.items(),
                key=lambda kv: (len(kv[1]), midi_durs[kv[0]], sum(kv[1])),
            )
            if len(confs) >= cfg.cqt_fix_min_bp_count or midi_durs[dom_midi] >= 0.45 * bar_span:
                bar_cqt_replacement[bar_idx] = (dom_midi, dom_cqt, max(confs), len(confs))

    prev_neighbor_midis: dict[int, set[int]] = {}
    prev_neighbor_end: dict[int, float] = {}
    next_neighbor_midis: dict[int, set[int]] = {}
    next_neighbor_start: dict[int, float] = {}
    prev_neighbor_sf: dict[int, tuple[int, int]] = {}
    for pos_in_active, tb_idx in enumerate(non_rest_indices):
        if pos_in_active > 0:
            p_bt, _, p_end = timed_beats[non_rest_indices[pos_in_active - 1]]
            prev_neighbor_midis[tb_idx] = {nn.midi for nn in p_bt.notes}
            prev_neighbor_end[tb_idx] = p_end
            prev_neighbor_sf[tb_idx] = (p_bt.notes[0].string_idx, p_bt.notes[0].fret)
        if pos_in_active + 1 < len(non_rest_indices):
            n_bt, n_start, _ = timed_beats[non_rest_indices[pos_in_active + 1]]
            next_neighbor_midis[tb_idx] = {nn.midi for nn in n_bt.notes}
            next_neighbor_start[tb_idx] = n_start

    # --- Pass A0: Connected Multi-Bar Tied-Chain CQT Wrong-Note Substitution ---
    # Songsterr AI's autoregressive decoder can lock onto a multi-bar tied whole-note loop
    # (e.g. tying C#4 across bars while the solo stem screams F4 at >= 0.71 CQT with 0 C# hits).
    # Updating all notes in a verified single-note tie chain simultaneously preserves 100% tie consistency.
    if cfg.enable_pitch_correction and bar_features is not None:
        by_voice_tb: dict[int, list[tuple[int, BeatRecord, float, float]]] = defaultdict(list)
        for idx_tb, (bt, bs, be) in enumerate(timed_beats):
            by_voice_tb[bt.voice_slot].append((idx_tb, bt, bs, be))

        for v_items in by_voice_tb.values():
            pos = 0
            while pos < len(v_items):
                idx0, bt0, bs0, be0 = v_items[pos]
                if len(bt0.notes) != 1 or not bt0.notes[0].tie_origin or bt0.notes[0].tie_destination:
                    pos += 1
                    continue
                n0 = bt0.notes[0]
                chain: list[tuple[int, BeatRecord, float, float, NoteRecord]] = [(idx0, bt0, bs0, be0, n0)]
                cur = pos + 1
                while cur < len(v_items):
                    idx_c, bt_c, bs_c, be_c = v_items[cur]
                    if len(bt_c.notes) != 1:
                        break
                    nc = bt_c.notes[0]
                    if not nc.tie_destination or nc.midi != n0.midi:
                        break
                    chain.append((idx_c, bt_c, bs_c, be_c, nc))
                    cur += 1
                    if not nc.tie_origin:
                        break
                pos = max(pos + 1, cur)

                if len(chain) < 2:
                    continue
                chain_bars = sorted({bt_c.bar_index for _, bt_c, _, _, _ in chain})
                total_q = sum(bt_c.duration_quarters for _, bt_c, _, _, _ in chain)
                if len(chain_bars) < 2 or total_q < 4.0:
                    continue
                if any(
                    nc.muted
                    or nc.has_bend
                    or nc.hopo_origin
                    or nc.hopo_destination
                    or (nc.slide_flags is not None and nc.slide_flags != 0)
                    or nc.occurrence_key in mutated_occurrences
                    for _, _, _, _, nc in chain
                ):
                    continue

                written_midi = n0.midi
                written_pc = written_midi % 12
                anchor_dom_pcs: set[int] = set()
                best_anchor_cqt = 0.0
                for _, bt_c, _, _, _ in chain:
                    if bt_c.duration_quarters < 3.5:
                        continue
                    f_anch = bar_features.get(bt_c.bar_index)
                    if f_anch is None or f_anch.rms_db < cfg.min_fill_rms_db:
                        continue
                    d_pc = int(np.argmax(f_anch.chroma_unit))
                    d_cqt = float(f_anch.chroma_unit[d_pc])
                    w_cqt = float(f_anch.chroma_unit[written_pc])
                    if (
                        d_pc != written_pc
                        and d_pc not in f_anch.bleed_pcs
                        and d_cqt >= 0.70
                        and (d_cqt - w_cqt) >= 0.30
                    ):
                        anchor_dom_pcs.add(d_pc)
                        best_anchor_cqt = max(best_anchor_cqt, d_cqt)
                if len(anchor_dom_pcs) != 1:
                    continue
                dom_pc = next(iter(anchor_dom_pcs))

                if not all(
                    bar_features.get(bi) is not None
                    and bar_features[bi].chroma_unit[dom_pc] > bar_features[bi].chroma_unit[written_pc]
                    for bi in chain_bars
                ):
                    continue

                c_start = chain[0][2]
                c_end = chain[-1][3]
                chain_audio = [
                    an
                    for an in audio_notes
                    if min(an.end_sec, c_end) - max(an.start_sec, c_start) >= 0.05
                ]
                if any((an.midi % 12 == written_pc) and an.confidence >= 0.45 for an in chain_audio):
                    continue

                max_chain_midi_diff = (
                    24
                    if (is_bass_track and (bass_fill_max_midi is None or written_midi >= 45))
                    else 12
                )
                dom_by_midi: dict[int, list[TranscribedNote]] = defaultdict(list)
                for an in chain_audio:
                    if (
                        an.midi % 12 == dom_pc
                        and an.confidence >= 0.46
                        and abs(an.midi - written_midi) <= max_chain_midi_diff
                        and (not is_bass_track or bass_fill_max_midi is None or an.midi <= bass_fill_max_midi)
                    ):
                        dom_by_midi[an.midi].append(an)
                if not dom_by_midi:
                    continue
                dom_midi, dom_notes = max(
                    dom_by_midi.items(),
                    key=lambda kv: (
                        len(kv[1]),
                        sum(max(0.0, min(a.end_sec, c_end) - max(a.start_sec, c_start)) for a in kv[1]),
                    ),
                )
                dom_dur = sum(max(0.0, min(a.end_sec, c_end) - max(a.start_sec, c_start)) for a in dom_notes)
                dom_max_conf = max(a.confidence for a in dom_notes)
                if len(dom_notes) < 2 or dom_max_conf < 0.50 or dom_dur < 0.50:
                    continue

                border_adj = prev_neighbor_midis.get(chain[0][0], set()) | next_neighbor_midis.get(
                    chain[-1][0], set()
                )
                if dom_midi in border_adj:
                    continue

                ref_s, ref_f = prev_neighbor_sf.get(chain[0][0], (n0.string_idx, n0.fret))
                sf = _closest_string_fret(
                    dom_midi,
                    track.tuning,
                    track.capo,
                    ref_s,
                    ref_f,
                    max_fret=cfg.max_fret,
                )
                if sf is None:
                    continue
                new_s, new_f = sf
                for _, bt_c, bs_c, _, nc in chain:
                    result.pitch_updates.append(
                        NotePitchUpdate(
                            occurrence_key=nc.occurrence_key,
                            new_midi=dom_midi,
                            new_string=new_s,
                            new_fret=new_f,
                        )
                    )
                    mutated_occurrences.add(nc.occurrence_key)
                    result.changes.append(
                        RefineChange(
                            kind="pitch_correction",
                            bar_index=bt_c.bar_index,
                            timestamp_sec=round(bs_c, 3),
                            before=f"{midi_to_note_name(nc.midi)} (s{nc.string_idx}:f{nc.fret})",
                            after=f"{midi_to_note_name(dom_midi)} (s{new_s}:f{new_f})",
                            confidence=round(dom_max_conf, 3),
                            evidence=(
                                f"tied-chain CQT #1 peak {midi_to_note_name(dom_midi)} ({best_anchor_cqt:.2f}, "
                                f"{len(dom_notes)} BP hits, {dom_dur:.2f}s); tab {midi_to_note_name(nc.midi)} "
                                f"unsupported (0 BP hits)"
                            ),
                            occurrence_key=nc.occurrence_key,
                        )
                    )

    for tb_idx, (beat, b_start, b_end) in enumerate(timed_beats):
        if beat.notes:
            non_open = [n.fret for n in beat.notes if n.fret > 0]
            if non_open:
                running_fret = int(round(sum(non_open) / len(non_open)))
        last_active_fret_by_bar[beat.bar_index] = running_fret

        if beat.is_rest:
            continue

        bar_audio = audio_by_bar.get(beat.bar_index, [])

        # --- Pass B: Ghost / Hallucinated Note Deletion ---
        if (
            cfg.enable_ghost_deletion
            and not stem_has_routing_dropout
            and beat.bar_index not in cfg.protected_ghost_bars
            and global_peak_rms
            and global_peak_rms > 1e-5
            and audio_mono is not None
            and sample_rate is not None
        ):
            overlapping_any = [
                an
                for an in bar_audio
                if an.confidence >= cfg.ghost_audio_note_floor
                and min(an.end_sec, b_end + 0.05) - max(an.start_sec, b_start - 0.05) >= 0.02
            ]
            if not overlapping_any:
                i0 = max(0, int(b_start * sample_rate))
                i1 = min(len(audio_mono), int(b_end * sample_rate))
                seg = audio_mono[i0:i1]
                if len(seg) > 0:
                    seg_rms = float(np.sqrt(np.mean(seg * seg)))
                    rms_db = 20.0 * math.log10(max(seg_rms, 1e-12) / global_peak_rms)
                    if rms_db <= cfg.ghost_rms_db_threshold:
                        for n in beat.notes:
                            if n.tie_origin or n.tie_destination:
                                continue
                            result.note_deletions.append(n.occurrence_key)
                            mutated_occurrences.add(n.occurrence_key)
                            result.changes.append(
                                RefineChange(
                                    kind="ghost_note_deletion",
                                    bar_index=beat.bar_index,
                                    timestamp_sec=round(b_start, 3),
                                    before=f"{midi_to_note_name(n.midi)} (s{n.string_idx}:f{n.fret})",
                                    after="(deleted -> rest)",
                                    confidence=1.0,
                                    evidence=f"guitar.wav silent ({rms_db:.1f} dB vs peak, 0 Basic Pitch notes)",
                                    occurrence_key=n.occurrence_key,
                                )
                            )
                        continue

        # Passes A & C operate on clean single-note beats (avoid corrupting polyphonic chords or ties)
        if len(beat.notes) != 1:
            continue
        note = beat.notes[0]
        if note.occurrence_key in mutated_occurrences or note.muted or note.tie_origin or note.tie_destination:
            continue

        # Effective pitch range including any existing written bend
        written_midis = {note.midi}
        if note.has_bend and note.bend_semitones > 0:
            written_midis.add(int(round(note.midi + note.bend_semitones)))
        written_pcs = {m % 12 for m in written_midis}

        # Overlapping Basic Pitch notes for this beat
        tol = cfg.pitch_onset_tolerance_sec
        beat_audio = [
            an
            for an in bar_audio
            if min(an.end_sec, b_end + tol) - max(an.start_sec, b_start - tol) >= 0.03
        ]

        # --- Pass A1: CQT-Verified Bar Wrong-Note Substitution (for flagged low-chroma bars) ---
        pitch_corrected = False
        beat_dur = b_end - b_start
        is_legato_articulated = (
            note.hopo_origin
            or note.hopo_destination
            or (note.slide_flags is not None and note.slide_flags != 0)
        )
        if (
            cfg.enable_pitch_correction
            and not note.has_bend
            and not is_legato_articulated
            and beat.bar_index in bar_cqt_replacement
            and bar_features is not None
        ):
            feat_bar = bar_features[beat.bar_index]
            dom_midi, dom_cqt, dom_bp_max, dom_bp_cnt = bar_cqt_replacement[beat.bar_index]
            note_cqt = feat_bar.chroma_unit[note.midi % 12]
            # Only treat exact-MIDI neighbors (or same-bar neighbor PCs) as bleed; don't let
            # an octave-away downbeat in the next bar block fixing the last beat of this bar.
            same_bar_adj_pcs: set[int] = set()
            if tb_idx > 0 and timed_beats[tb_idx - 1][0].bar_index == beat.bar_index:
                same_bar_adj_pcs |= {nn.midi % 12 for nn in timed_beats[tb_idx - 1][0].notes}
            if tb_idx + 1 < len(timed_beats) and timed_beats[tb_idx + 1][0].bar_index == beat.bar_index:
                same_bar_adj_pcs |= {nn.midi % 12 for nn in timed_beats[tb_idx + 1][0].notes}
            adj_midis = prev_neighbor_midis.get(tb_idx, set()) | next_neighbor_midis.get(tb_idx, set())

            dom_hits_here = [
                an.confidence
                for an in beat_audio
                if an.midi == dom_midi and an.confidence >= 0.50
            ]
            dom_best_here = max(dom_hits_here) if dom_hits_here else 0.0
            tab_hits_here = [
                an.confidence
                for an in beat_audio
                if (an.midi % 12 in written_pcs) and an.confidence >= 0.45
            ]
            tab_best_here = max(tab_hits_here) if tab_hits_here else 0.0
            tab_clearly_beaten = dom_best_here >= 0.50 and (
                tab_best_here == 0.0 or (dom_best_here - tab_best_here) >= 0.20
            )
            if (
                note_cqt < cfg.cqt_fix_max_tab_chroma
                and tab_clearly_beaten
                and dom_midi not in adj_midis
                and (dom_midi % 12) not in same_bar_adj_pcs
            ):
                ref_s, ref_f = prev_neighbor_sf.get(tb_idx, (note.string_idx, note.fret))
                sf = _closest_string_fret(
                    dom_midi,
                    track.tuning,
                    track.capo,
                    ref_s,
                    ref_f,
                    max_fret=cfg.max_fret,
                )
                if sf is not None:
                    new_s, new_f = sf
                    result.pitch_updates.append(
                        NotePitchUpdate(
                            occurrence_key=note.occurrence_key,
                            new_midi=dom_midi,
                            new_string=new_s,
                            new_fret=new_f,
                        )
                    )
                    mutated_occurrences.add(note.occurrence_key)
                    pitch_corrected = True
                    result.changes.append(
                        RefineChange(
                            kind="pitch_correction",
                            bar_index=beat.bar_index,
                            timestamp_sec=round(b_start, 3),
                            before=f"{midi_to_note_name(note.midi)} (s{note.string_idx}:f{note.fret})",
                            after=f"{midi_to_note_name(dom_midi)} (s{new_s}:f{new_f})",
                            confidence=round(dom_bp_max, 3),
                            evidence=(
                                f"bar CQT #1 peak {midi_to_note_name(dom_midi)} ({dom_cqt:.2f}, "
                                f"{dom_bp_cnt} BP hits <= {dom_bp_max:.2f}); tab {midi_to_note_name(note.midi)} "
                                f"absent in CQT ({note_cqt:.2f}) & BP"
                            ),
                            occurrence_key=note.occurrence_key,
                        )
                    )

        # --- Pass A2: Standard Sustained-Note Pitch Correction ---
        # Guardrails:
        # 1. Never alter legato articulations (HOPOs, trills, slides) where Basic Pitch smears adjacent semitones.
        # 2. Require sustained note duration (>= min_pitch_duration_sec) to avoid fast-run onset jitter.
        # 3. Never "correct" a note into a pitch already played on the immediately preceding/following beat
        #    (open-string ring-out or onset bleed) or already present elsewhere in the bar when not missing.
        if (
            cfg.enable_pitch_correction
            and not pitch_corrected
            and not note.has_bend
            and not is_legato_articulated
            and beat_dur >= cfg.min_pitch_duration_sec
            and beat_audio
        ):
            # If audio already confirms the tabbed pitch class, do NOT touch it
            tab_supported = any(
                (an.midi % 12 in written_pcs) and an.confidence >= 0.35
                for an in beat_audio
            )
            if not tab_supported:
                # Sibling guitar pitches active right now (avoid pulling Lead onto Rhythm's note)
                sib_midis = {
                    sm
                    for ss, se, sm in sibling_notes_by_bar.get(beat.bar_index, [])
                    if min(se, b_end + 0.04) - max(ss, b_start - 0.04) > 0
                }
                sib_pcs = {m % 12 for m in sib_midis}

                # Immediate neighbor pitches on this same track (ring-out / bleed guard)
                adj_midis = prev_neighbor_midis.get(tb_idx, set()) | next_neighbor_midis.get(tb_idx, set())
                adj_pcs = {m % 12 for m in adj_midis}

                strong = [
                    an
                    for an in beat_audio
                    if an.confidence >= cfg.min_pitch_confidence
                    and abs(an.start_sec - b_start) <= max(tol, 0.12)
                    and (an.midi not in sib_midis)
                    and (an.midi % 12 not in sib_pcs)
                    and (an.midi not in adj_midis)
                    and (an.midi % 12 not in adj_pcs)
                ]
                strong.sort(key=lambda x: x.confidence, reverse=True)
                if strong:
                    top_an = strong[0]
                    # Reject if there is a close competing pitch with nearly identical confidence
                    rival = next(
                        (
                            an
                            for an in strong[1:]
                            if an.midi != top_an.midi
                            and (top_an.confidence - an.confidence) < cfg.pitch_rival_margin
                        ),
                        None,
                    )
                    delta = abs(top_an.midi - note.midi)
                    valid_delta = (1 <= delta <= cfg.max_pitch_delta_semitones) or (
                        cfg.allow_octave_correction and delta == 12
                    )
                    # Require the proposed pitch class to actually be missing from the bar's tab
                    is_bar_missing_pc = (top_an.midi % 12) not in bar_tab_pcs.get(beat.bar_index, set())
                    if rival is None and valid_delta and is_bar_missing_pc:
                        sf = _closest_string_fret(
                            top_an.midi,
                            track.tuning,
                            track.capo,
                            note.string_idx,
                            note.fret,
                            max_fret=cfg.max_fret,
                        )
                        if sf is not None:
                            new_s, new_f = sf
                            result.pitch_updates.append(
                                NotePitchUpdate(
                                    occurrence_key=note.occurrence_key,
                                    new_midi=top_an.midi,
                                    new_string=new_s,
                                    new_fret=new_f,
                                )
                            )
                            mutated_occurrences.add(note.occurrence_key)
                            pitch_corrected = True
                            sign = "+" if top_an.midi > note.midi else ""
                            result.changes.append(
                                RefineChange(
                                    kind="pitch_correction",
                                    bar_index=beat.bar_index,
                                    timestamp_sec=round(b_start, 3),
                                    before=f"{midi_to_note_name(note.midi)} (s{note.string_idx}:f{note.fret})",
                                    after=f"{midi_to_note_name(top_an.midi)} (s{new_s}:f{new_f})",
                                    confidence=round(top_an.confidence, 3),
                                    evidence=(
                                        f"audio {midi_to_note_name(top_an.midi)} "
                                        f"({sign}{top_an.midi - note.midi} st, conf={top_an.confidence:.2f} "
                                        f"@{top_an.start_sec:.2f}-{top_an.end_sec:.2f}s); tab pitch absent"
                                    ),
                                    occurrence_key=note.occurrence_key,
                                )
                            )

        # --- Pass C: Bend Annotation Insertion ---
        # Skip bass tracks and very low guitar notes (open strings / Low string first octave)
        # where YIN F0 tracking confuses slides or power-chord root changes with string bends.
        min_bend_midi = (min(track.tuning) + track.capo + 12) if track.tuning else 52
        if (
            cfg.enable_bend_insertion
            and not is_bass_track
            and not pitch_corrected
            and not is_legato_articulated
            and not note.has_bend
            and note.fret >= 2
            and note.midi >= min_bend_midi
            and audio_mono is not None
            and sample_rate is not None
        ):
            next_start = next_neighbor_start.get(tb_idx)
            has_immediate_next = next_start is not None and (next_start - b_end) <= 0.15
            bend_end = min(b_end, next_start - 0.03) if has_immediate_next and next_start is not None else b_end
            # On a shared/combined guitar stem (`len(ctx_tracks) > 1`, e.g. Demucs `guitar.wav`),
            # skip monophonic YIN upward-bend detection when a simultaneous sibling guitar voice sits
            # higher in pitch (`sm > note.midi`, pulling mixed F0 upward) or attacks a lockstep
            # close-interval twin-lead harmony (`1..9` st: 2nds/3rds/4ths/5ths/6ths).
            polyphonic_harmony_conflict = False
            if len(ctx_tracks) > 1:
                for ss, se, sm in sibling_notes_by_bar.get(beat.bar_index, []):
                    if min(se, bend_end) - max(ss, b_start) >= 0.03:
                        if sm > note.midi or (
                            abs(ss - b_start) <= 0.05
                            and abs(se - b_end) <= 0.10
                            and 1 <= abs(note.midi - sm) <= 9
                        ):
                            polyphonic_harmony_conflict = True
                            break
            bend_res = (
                None
                if polyphonic_harmony_conflict
                else _measure_waveform_bend_semitones(
                    audio_mono,
                    sample_rate,
                    b_start,
                    bend_end,
                    note.midi,
                    cfg,
                    tuning_offset_st=tuning_offset_st,
                )
            )
            if bend_res is not None:
                q_bend, onset_m, peak_m = bend_res
                # Reject ascending-step onset bleed: if the immediately following written beat
                # already lands on the proposed bend target pitch (e.g. E5 -> F#5 scale step),
                # YIN likely caught the next picked note early rather than a true string bend.
                next_midis = next_neighbor_midis.get(tb_idx, set()) if has_immediate_next else set()
                prev_end = prev_neighbor_end.get(tb_idx)
                prev_sf = prev_neighbor_sf.get(tb_idx)
                has_cross_string_ring = (
                    prev_end is not None
                    and (b_start - prev_end) <= 0.15
                    and prev_sf is not None
                    and prev_sf[0] != note.string_idx
                )
                ring_prev_midis = prev_neighbor_midis.get(tb_idx, set()) if has_cross_string_ring else set()
                bleed_midis = next_midis | ring_prev_midis
                target_midi = note.midi + int(round(q_bend))
                if any(
                    nm > note.midi and (nm == target_midi or abs(nm - peak_m) <= 0.75)
                    for nm in bleed_midis
                ):
                    bend_res = None
            if bend_res is not None:
                q_bend, onset_m, peak_m = bend_res
                bend_label = "full-step (+2 st)" if q_bend >= 1.5 else "half-step (+1 st)"
                result.bend_insertions.append(
                    BendInsertion(occurrence_key=note.occurrence_key, bend_semitones=q_bend)
                )
                mutated_occurrences.add(note.occurrence_key)
                result.changes.append(
                    RefineChange(
                        kind="bend_insertion",
                        bar_index=beat.bar_index,
                        timestamp_sec=round(b_start, 3),
                        before=f"{midi_to_note_name(note.midi)} (s{note.string_idx}:f{note.fret}, unbended)",
                        after=f"{midi_to_note_name(note.midi)} (s{note.string_idx}:f{note.fret}, bend {bend_label})",
                        confidence=0.85,
                        evidence=f"guitar.wav F0 rose MIDI {onset_m:.2f} -> {peak_m:.2f} (+{peak_m - onset_m:.2f} st)",
                        occurrence_key=note.occurrence_key,
                    )
                )

    # --- Pass B2: Fast-Strum Keyboard-Bleed Chord De-Cluttering ---
    # Simplifies rapid (>= 150 BPM 8th-note) 4-5 note non-barre chord clusters when non-root
    # extension tones come from keyboard/sibling bleed or phantom low-CQT clusters, preserving
    # clean 3-note contiguous guitar triads/shells.
    if cfg.enable_chord_declutter and not is_bass_track and bar_features is not None:
        kbd_track_idxs = [t.track_index for t in doc.list_tracks() if t.is_keyboard]
        kbd_pcs_by_bar: dict[int, set[int]] = defaultdict(set)
        for kt_idx in kbd_track_idxs:
            for kn in doc.get_track_notes(kt_idx):
                if not kn.muted:
                    kbd_pcs_by_bar[kn.bar_index].add(kn.midi % 12)

        is_halftime_grid = bool(doc.detect_halftime_tempo_octave_error())
        tempo_mult = 2.0 if is_halftime_grid else 1.0
        tempo_events = doc.get_tempo_automations()
        eff_bpm_by_bar: dict[int, float] = {}
        if tempo_events:
            cur_bpm = tempo_events[0].bpm
            t_map = {te.bar_index: te.bpm for te in tempo_events}
            for mb in master_bars:
                if mb.bar_index in t_map:
                    cur_bpm = t_map[mb.bar_index]
                eff_bpm_by_bar[mb.bar_index] = cur_bpm * tempo_mult
        else:
            for mb in master_bars:
                w_mb = win_by_bar.get(mb.bar_index)
                if w_mb is not None and (w_mb.end_sec - w_mb.start_sec) > 0.05:
                    eff_bpm_by_bar[mb.bar_index] = (
                        (mb.quarter_length * tempo_mult) * 60.0 / (w_mb.end_sec - w_mb.start_sec)
                    )
                else:
                    eff_bpm_by_bar[mb.bar_index] = 120.0 * tempo_mult

        timed_by_bv: dict[tuple[int, int], list[tuple[BeatRecord, float, float]]] = defaultdict(list)
        for bt_d, bs_d, be_d in timed_beats:
            timed_by_bv[(bt_d.bar_index, bt_d.voice_slot)].append((bt_d, bs_d, be_d))

        for (bar_idx_d, _), bv_list in sorted(timed_by_bv.items()):
            if bar_idx_d in cfg.protected_ghost_bars:
                continue
            eff_bpm = eff_bpm_by_bar.get(bar_idx_d, 120.0)
            if eff_bpm < cfg.declutter_min_bpm:
                continue
            feat_d = bar_features.get(bar_idx_d)
            if feat_d is None or feat_d.rms_db < -28.0:
                continue
            kpcs_win = (
                set(kbd_pcs_by_bar.get(bar_idx_d, set()))
                | set(kbd_pcs_by_bar.get(bar_idx_d - 1, set()))
                | set(kbd_pcs_by_bar.get(bar_idx_d + 1, set()))
            )
            bleed_or_kbd = kpcs_win | set(feat_d.bleed_pcs)
            if not bleed_or_kbd:
                continue

            bar_bp_d = audio_by_bar.get(bar_idx_d, [])
            sib_gpcs_d = other_guitar_pcs_by_bar.get(bar_idx_d, set())
            g_unit_bar = np.asarray(feat_d.chroma_unit, dtype=np.float64)
            bar_declutter_map: dict[
                tuple[int, ...], tuple[int, float, float, float, bool, int]
            ] = {}

            for bt_d, bs_d, be_d in bv_list:
                eff_q = bt_d.duration_quarters * tempo_mult
                if (
                    eff_q > cfg.declutter_max_eff_quarters
                    or (be_d - bs_d) > cfg.declutter_max_beat_sec
                    or not bt_d.notes
                ):
                    continue
                if any(n.occurrence_key in mutated_occurrences for n in bt_d.notes):
                    continue
                pitched_d = sorted(
                    (n for n in bt_d.notes if not n.muted), key=lambda x: x.midi
                )
                if len(pitched_d) < 4 or len(pitched_d) > 5:
                    continue
                m_tup = tuple(n.midi for n in pitched_d)
                if m_tup in bar_declutter_map:
                    continue
                if _has_fast_idiomatic_4plus_voicing(
                    m_tup, track.tuning, track.capo, max_fret=cfg.max_fret
                ):
                    continue

                lc = _local_window_chroma_unit(
                    audio_mono, sample_rate, bs_d, be_d, g_unit_bar
                )
                core_pcs = _identify_core_triad_pcs(pitched_d, lc)
                max_core_cqt = max((float(lc[pc]) for pc in core_pcs), default=0.0)
                if max_core_cqt < 0.35:
                    continue

                bass_occ = pitched_d[0].occurrence_key
                ext_cands = [
                    n
                    for n in pitched_d
                    if n.occurrence_key != bass_occ
                    and (n.midi % 12) not in core_pcs
                    and not (
                        n.tie_origin
                        or n.tie_destination
                        or n.has_bend
                        or n.hopo_origin
                        or n.hopo_destination
                        or (n.slide_flags is not None and n.slide_flags != 0)
                    )
                ]
                if not ext_cands:
                    continue
                ext_cands.sort(key=lambda n: (float(lc[n.midi % 12]), -n.midi))

                for cand in ext_cands:
                    ext_pc = cand.midi % 12
                    ext_cqt = float(lc[ext_pc])
                    if (
                        ext_cqt > cfg.declutter_max_ext_cqt
                        or ext_cqt > cfg.declutter_max_ext_ratio * max_core_cqt
                    ):
                        continue
                    bp_exact = max(
                        (
                            an.confidence
                            for an in bar_bp_d
                            if an.midi == cand.midi
                            and min(an.end_sec, be_d + 0.08) - max(an.start_sec, bs_d - 0.08)
                            >= 0.02
                        ),
                        default=0.0,
                    )
                    bp_bar_exact = max(
                        (an.confidence for an in bar_bp_d if an.midi == cand.midi),
                        default=0.0,
                    )
                    bp_pc = max(
                        (an.confidence for an in bar_bp_d if an.midi % 12 == ext_pc),
                        default=0.0,
                    )
                    kept_d = [
                        n for n in pitched_d if n.occurrence_key != cand.occurrence_key
                    ]
                    min_dist = min(abs(cand.midi - k.midi) for k in kept_d)
                    in_bleed = (ext_pc in bleed_or_kbd) or (ext_pc in sib_gpcs_d)
                    is_phantom = bp_bar_exact < 0.35 and bp_pc < 0.42 and ext_cqt <= 0.30
                    is_close_bleed_cluster = min_dist <= 2 and (in_bleed or bp_exact < 0.55)
                    if not (
                        (in_bleed and bp_exact < 0.50)
                        or is_phantom
                        or is_close_bleed_cluster
                    ):
                        continue
                    if len(kept_d) >= 3 and _has_clean_contiguous_voicing(
                        [k.midi for k in kept_d],
                        track.tuning,
                        track.capo,
                        max_span=3,
                        max_fret=cfg.max_fret,
                    ):
                        bar_declutter_map[m_tup] = (
                            cand.midi,
                            ext_cqt,
                            max_core_cqt,
                            bp_exact,
                            in_bleed,
                            min_dist,
                        )
                        break

            if bar_declutter_map:
                for bt_d, bs_d, _ in bv_list:
                    if not bt_d.notes or any(
                        n.occurrence_key in mutated_occurrences for n in bt_d.notes
                    ):
                        continue
                    pitched_d = sorted(
                        (n for n in bt_d.notes if not n.muted), key=lambda x: x.midi
                    )
                    m_tup = tuple(n.midi for n in pitched_d)
                    if m_tup not in bar_declutter_map:
                        continue
                    drop_m, ext_cqt, max_core_cqt, bp_exact, in_bleed, min_dist = (
                        bar_declutter_map[m_tup]
                    )
                    cand_n = next(
                        (
                            n
                            for n in pitched_d
                            if n.midi == drop_m
                            and not (
                                n.tie_origin
                                or n.tie_destination
                                or n.has_bend
                                or n.hopo_origin
                                or n.hopo_destination
                                or (n.slide_flags is not None and n.slide_flags != 0)
                            )
                        ),
                        None,
                    )
                    if cand_n is None:
                        continue
                    kept_d = [
                        n for n in pitched_d if n.occurrence_key != cand_n.occurrence_key
                    ]
                    before_lbl = "+".join(midi_to_note_name(n.midi) for n in pitched_d)
                    after_lbl = "+".join(midi_to_note_name(n.midi) for n in kept_d)
                    bleed_tag = "kbd/sibling bleed" if in_bleed else "phantom extension"
                    cluster_tag = f", {min_dist}-st cluster" if min_dist <= 2 else ""
                    conf_val = round(min(0.95, max(0.65, 1.0 - ext_cqt)), 3)
                    result.note_deletions.append(cand_n.occurrence_key)
                    mutated_occurrences.add(cand_n.occurrence_key)
                    result.changes.append(
                        RefineChange(
                            kind="chord_declutter",
                            bar_index=bar_idx_d,
                            timestamp_sec=round(bs_d, 3),
                            before=(
                                f"{before_lbl} (dropped {midi_to_note_name(cand_n.midi)} "
                                f"s{cand_n.string_idx}:f{cand_n.fret})"
                            ),
                            after=after_lbl,
                            confidence=conf_val,
                            evidence=(
                                f"fast strum @{eff_bpm:.0f} BPM ({bleed_tag}{cluster_tag}): "
                                f"ext {midi_to_note_name(cand_n.midi)} CQT {ext_cqt:.2f} vs core {max_core_cqt:.2f}, "
                                f"BP={bp_exact:.2f}"
                            ),
                            occurrence_key=cand_n.occurrence_key,
                        )
                    )

    # --- Pass D: Missing-Bar Fill Insertion ---
    if cfg.enable_bar_fills:
        for win in bar_windows:
            bar_idx = win.bar_index
            if bar_idx in cfg.protected_fill_bars or bar_idx in target_nonempty_bars:
                continue
            sib_fill_midis = fill_sibling_midis_by_bar.get(bar_idx, [])
            sibling_occupied = all_ctx_nonmuted_by_bar.get(bar_idx, 0) > 0
            # RMS loudness gate: never hallucinate guitar fills into quiet bass breaks / faint cross-stem bleed
            feat_bar = bar_features.get(bar_idx) if bar_features is not None else None
            if feat_bar is not None and feat_bar.rms_db < cfg.min_fill_rms_db:
                continue
            if sibling_occupied:
                # In full multi-stem builds, suppress fills when a sibling guitar already covers the bar,
                # EXCEPT when auditing an isolated per-track solo stem (`len(ctx_tracks) == 1`, never a
                # shared/combined `guitar.wav` where loud RMS comes from the sibling guitar itself!) that is
                # blazing loud (>= -8 dB) with >= 3 high-confidence solo notes in a distinctly higher register.
                if (
                    len(ctx_tracks) != 1
                    or is_bass_track
                    or feat_bar is None
                    or feat_bar.rms_db < -8.0
                    or not sib_fill_midis
                ):
                    continue
                sib_max_m = max(sib_fill_midis)
                sib_pcs_set = {m % 12 for m in sib_fill_midis}
                distinct_solo_hits = [
                    an
                    for an in audio_by_bar.get(bar_idx, [])
                    if an.confidence >= 0.55
                    and min(an.end_sec, win.end_sec) - max(an.start_sec, win.start_sec) >= 0.04
                    and (an.midi >= sib_max_m + 7 or (an.midi % 12 not in sib_pcs_set and an.midi >= sib_max_m))
                ]
                if len(distinct_solo_hits) < 3:
                    continue
            if bar_idx in bar_seg_rms_by_idx and global_peak_rms and global_peak_rms > 1e-5:
                b_rms = bar_seg_rms_by_idx[bar_idx]
                abs_bfs_db = 20.0 * math.log10(max(b_rms, 1e-12))
                rel_peak_db = 20.0 * math.log10(max(b_rms, 1e-12) / global_peak_rms)
                if abs_bfs_db < -34.0 or rel_peak_db < (cfg.min_fill_rms_db - 2.0):
                    continue
            bar_audio = [
                an
                for an in audio_by_bar.get(bar_idx, [])
                if an.confidence >= cfg.min_fill_confidence
                and min(an.end_sec, win.end_sec) - max(an.start_sec, win.start_sec) >= 0.04
                and (bass_fill_max_midi is None or an.midi <= bass_fill_max_midi)
            ]
            if len(bar_audio) < cfg.min_fill_notes:
                continue

            ref_fret = last_active_fret_by_bar.get(bar_idx - 1, 5)
            q_res = _quantize_bar_fill(
                bar_index=bar_idx,
                win=win,
                bar_quarters=bar_q_map.get(bar_idx, 4.0),
                bar_audio=bar_audio,
                tuning=track.tuning,
                capo=track.capo,
                ref_fret=ref_fret,
                max_fret=cfg.max_fret,
            )
            if q_res is None:
                continue
            fill, used_audio = q_res
            inserted_notes = [n for bt in fill.beats for n in bt.notes]
            if not inserted_notes:
                continue
            if not is_bass_track and feat_bar is not None and feat_bar.rms_db < -7.5:
                other_gpcs = other_guitar_pcs_by_bar.get(bar_idx)
                if other_gpcs:
                    ins_midis = sorted(n.midi for n in inserted_notes)
                    ins_median = ins_midis[len(ins_midis) // 2]
                    ins_pcs = {m % 12 for m in ins_midis}
                    if (
                        ins_median <= 53
                        and ins_midis[0] <= 50
                        and (len(ins_pcs & other_gpcs) / max(1, len(ins_pcs)) >= 0.75)
                    ):
                        continue
            mean_conf = round(sum(a.confidence for a in used_audio) / len(used_audio), 3)
            after_summary = ", ".join(
                f"{midi_to_note_name(n.midi)}(s{n.string_idx}:f{n.fret})" for n in inserted_notes
            )
            result.bar_fills.append(fill)
            result.changes.append(
                RefineChange(
                    kind="missing_bar_fill",
                    bar_index=bar_idx,
                    timestamp_sec=round(win.start_sec, 3),
                    before="(empty bar across audited guitar tracks)",
                    after=f"inserted {len(inserted_notes)} note(s): {after_summary}",
                    confidence=mean_conf,
                    evidence=(
                        f"{len(used_audio)} audio notes >= {cfg.min_fill_confidence:.2f} conf "
                        f"in {win.start_sec:.2f}-{win.end_sec:.2f}s"
                    ),
                )
            )

    result.changes.sort(key=lambda c: (c.bar_index, c.timestamp_sec, c.kind))
    return result


def apply_refinements(doc: GPDocument, result: RefineResult) -> dict[str, int]:
    """Apply all proposed refinements in `result` to `doc` in-place via CoW XML updates."""
    tid = result.target_track
    pitch_cnt = doc.apply_note_pitch_updates(result.pitch_updates, track_idx=tid)
    bend_cnt = doc.apply_bend_insertions(result.bend_insertions, track_idx=tid)
    total_deleted = doc.apply_note_deletions(result.note_deletions, track_idx=tid)
    declutter_keys = {
        ch.occurrence_key
        for ch in result.changes
        if ch.kind == "chord_declutter" and ch.occurrence_key is not None
    }
    declutter_cnt = min(total_deleted, len(declutter_keys))
    ghost_cnt = max(0, total_deleted - declutter_cnt)
    fill_cnt = doc.apply_bar_fills(result.bar_fills, track_idx=tid)
    applied = {
        "pitch_correction": pitch_cnt,
        "bend_insertion": bend_cnt,
        "ghost_note_deletion": ghost_cnt,
        "chord_declutter": declutter_cnt,
        "missing_bar_fill": fill_cnt,
    }
    result.applied = True
    return applied


def refine_track_against_audio(
    doc: GPDocument,
    audio_path: str | Path | None,
    target_track: int,
    *,
    context_tracks: Sequence[int] | None = None,
    fill_context_tracks: Sequence[int] | None = None,
    cache_dir: str | Path = ".cache",
    sync_map_path: str | Path | None = None,
    default_bpm: float | None = None,
    config: RefineConfig | None = None,
    apply: bool = False,
    youtube_video_id: str | None = None,
    stem_wav: str | Path | None = None,
) -> RefineResult:
    """Run full audio-grounded refinement analysis (and optionally apply fixes to `doc`).

    When `stem_wav` is supplied (e.g. a solo Moises stem), Demucs is skipped and
    refinement runs directly against `stem_wav`.
    """
    cache_root = Path(cache_dir)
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

    cfg = config or RefineConfig()
    bar_features = compute_bar_audio_features(guitar_wav, windows, cache_dir=cache_root)
    audio_mono: np.ndarray | None = None
    sr: int | None = None
    if (
        cfg.enable_bend_insertion
        or cfg.enable_ghost_deletion
        or cfg.enable_bar_fills
        or cfg.enable_chord_declutter
    ):
        audio_mono, sr = load_mono_audio_cached(guitar_wav, sr=22050)

    if sync_map_path is not None:
        sync_source = f"sync_map:{sync_map_path}"
    elif default_bpm is not None:
        sync_source = f"constant_bpm:{default_bpm}"
    else:
        sync_source = "gp_tempo_automations"

    resolved_yt_id = youtube_video_id
    if resolved_yt_id is None and re.fullmatch(r"[\w-]{11}", src_audio.stem):
        resolved_yt_id = src_audio.stem

    result = propose_refinements(
        doc=doc,
        target_track=target_track,
        audio_notes=audio_notes,
        bar_windows=windows,
        context_tracks=context_tracks,
        fill_context_tracks=fill_context_tracks,
        audio_mono=audio_mono,
        sample_rate=sr,
        bar_features=bar_features,
        config=cfg,
        sync_source=sync_source,
        audio_file=str(src_audio),
        youtube_video_id=resolved_yt_id,
    )

    if apply and result.changes:
        apply_refinements(doc, result)

    return result


def write_refine_diff_markdown(result: RefineResult, output_path: str | Path) -> Path:
    """Write a bar-by-bar Markdown diff report logging every audio-grounded fix and its evidence."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    gp_name = Path(result.gp_file).name if result.gp_file else "Unknown .gp"
    mode_lbl = "APPLIED" if result.applied else "DRY-RUN PROPOSAL"
    counts = result.change_counts
    counts_str = ", ".join(f"`{k}`={v}" for k, v in sorted(counts.items())) or "none"

    def ts_cell(sec: float) -> str:
        lbl = format_timestamp(sec)
        url = youtube_timestamp_url(result.youtube_video_id, sec)
        return f"[{lbl}]({url})" if url else lbl

    lines = [
        f"# Audio-Grounded Refinement Diff — {gp_name} ({mode_lbl})",
        "",
        f"- **Target track:** `{result.target_track}` ({result.target_track_name})",
        f"- **Context tracks:** `{', '.join(str(i) for i in result.context_tracks)}`",
        f"- **Sync source:** `{result.sync_source}`",
        f"- **Total changes:** **{len(result.changes)}** ({counts_str})",
        "",
    ]

    if not result.changes:
        lines.append("_No high-confidence audio-grounded changes met the evidence thresholds._")
    else:
        lines.extend(
            [
                "| Bar | Time | Type | Before | After | Conf | Audio Evidence |",
                "|---:|---|---|---|---|---:|---|",
            ]
        )
        for ch in result.changes:
            lines.append(
                f"| {ch.bar_index + 1} | {ts_cell(ch.timestamp_sec)} | `{ch.kind}` | "
                f"{ch.before} | {ch.after} | `{ch.confidence:.2f}` | {ch.evidence} |"
            )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out

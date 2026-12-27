"""Merge isolated Songsterr AI stem `.gp` exports into one cohesive master `.gp` file.

Supports three automatic modes per imported track:
1. `exact_transplant`: When the source `.gp` shares the master `.gp`'s bar count,
   time signatures, and tempo map, deep-copies the track's `<Rhythm>`, `<Note>`,
   `<Beat>`, `<Voice>`, and `<Bar>` XML subtrees with collision-free ID remapping,
   preserving every articulation, tie, bend, tuplet, and slide losslessly.
2. `bar_mapped_transplant`: When >=80% of master bars map 1-to-1 onto timestamp-matched
   source bars (same time signature and duration), transplants each bar's exact XML
   losslessly while allocating unique `<Bar>`/`<Voice>` IDs per `MasterBar` and
   sanitizing any dangling cross-bar ties.
3. `audio_regrid`: When Songsterr's beat tracker produced a half-time/double-time or
   substantially different tempo grid on a stem export, aligns BOTH master and stem `.gp`
   files to audio via `songsterr-runner/score-alignment.js` (or tempo-map fallback),
   projects every stem note (including multi-bar sustains) to exact audio seconds, and
   re-quantizes onto the master `.gp`'s exact bar/16th-note grid.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

from lxml import etree
import numpy as np

from ai_tab_refiner.ears import AuditReport, BarWindow, load_bar_windows
from ai_tab_refiner.gp_io import GPDocument, NoteRecord
from ai_tab_refiner.sync_bridge import generate_sync_map_with_songsterr_runner


@dataclass(frozen=True)
class TrackMergeSpec:
    """Instruction specifying which source `.gp` track to merge into which master track."""

    source_gp: Path
    source_track_idx: int | None  # None -> auto-pick first fretted (non-drum/vocal) track
    target_track_idx: int | None  # None -> append as a new track; int -> replace master track
    track_name: str | None = None
    align_audio: Path | None = None  # Optional stem-specific audio for score-alignment.js


@dataclass(frozen=True)
class MergedTrackReport:
    """Outcome summary for a single merged track."""

    source_gp: str
    source_track_idx: int
    source_track_name: str
    target_track_idx: int
    target_track_name: str
    mode: str  # exact_transplant | audio_regrid
    source_bars: int
    master_bars: int
    notes_transplanted: int


@dataclass
class MergeResult:
    """Overall result of `merge_stem_tracks`."""

    master_gp: str
    tracks: list[MergedTrackReport] = field(default_factory=list)


def parse_replace_spec(spec: str) -> TrackMergeSpec:
    """Parse `'TARGET_IDX=PATH[:SRC_TRACK_IDX]'` (e.g. `'0=workspace/lead.gp'` or `'0=lead.gp:1'`)."""
    if "=" not in spec:
        raise ValueError(
            f"Invalid --replace spec {spec!r}. Expected '<target_idx>=<source.gp>[:<src_track_idx>]'"
        )
    lhs, rhs = spec.split("=", 1)
    try:
        target_idx = int(lhs.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid target track index {lhs!r} in {spec!r}") from exc
    if target_idx < 0:
        raise ValueError(f"Target track index must be >= 0, got {target_idx}")

    src_path, src_idx = _split_gp_and_track(rhs.strip())
    return TrackMergeSpec(
        source_gp=src_path,
        source_track_idx=src_idx,
        target_track_idx=target_idx,
    )


def parse_append_spec(spec: str) -> TrackMergeSpec:
    """Parse `'PATH[:SRC_TRACK_IDX]'` to append a source track as a new track in master."""
    src_path, src_idx = _split_gp_and_track(spec.strip())
    return TrackMergeSpec(
        source_gp=src_path,
        source_track_idx=src_idx,
        target_track_idx=None,
    )


def _split_gp_and_track(text: str) -> tuple[Path, int | None]:
    """Split `C:\\path\\to\\lead.gp:0` safely on Windows drive letters."""
    if ":" in text:
        head, tail = text.rsplit(":", 1)
        if tail.isdigit() and head:
            return Path(head), int(tail)
    return Path(text), None


def _resolve_source_track_idx(src_doc: GPDocument, requested: int | None) -> int:
    tracks = src_doc.list_tracks()
    if requested is not None:
        if requested < 0 or requested >= len(tracks):
            raise IndexError(f"Source track index {requested} out of range in {src_doc.source_path}")
        return requested
    # Auto-pick the fretted track with the most notes (skips Drums & Vocals)
    fretted = [t for t in tracks if t.is_fretted and t.note_count > 0]
    if not fretted:
        fretted = [t for t in tracks if t.is_fretted]
    if not fretted:
        raise ValueError(f"No fretted guitar/bass tracks found in {src_doc.source_path}")
    fretted.sort(key=lambda t: t.note_count, reverse=True)
    return fretted[0].track_index


def grids_match(master_doc: GPDocument, src_doc: GPDocument, bpm_tol: float = 1.5) -> bool:
    """Return True if `master_doc` and `src_doc` have identical bar counts, time sigs, and tempos."""
    m_bars = master_doc.get_master_bars()
    s_bars = src_doc.get_master_bars()
    if len(m_bars) != len(s_bars):
        return False
    for mb, sb in zip(m_bars, s_bars):
        if mb.time_signature != sb.time_signature:
            return False

    m_tempos = master_doc.get_tempo_automations()
    s_tempos = src_doc.get_tempo_automations()
    if len(m_tempos) != len(s_tempos):
        return False
    for mt, st in zip(m_tempos, s_tempos):
        if mt.bar_index != st.bar_index or abs(mt.quarter_bpm - st.quarter_bpm) > bpm_tol:
            return False
    return True


def _is_lower_compatible_tuning(
    lower_tuning: Sequence[int],
    lower_capo: int,
    higher_tuning: Sequence[int],
    higher_capo: int,
) -> bool:
    """Return True when `lower_tuning` (e.g. Drop D `38 45 50 55 59 64`) covers every pitch of `higher_tuning`."""
    if (
        lower_capo != higher_capo
        or len(lower_tuning) != len(higher_tuning)
        or len(lower_tuning) < 4
        or tuple(lower_tuning) == tuple(higher_tuning)
    ):
        return False
    return all(
        lo <= hi and (hi - lo) <= 5
        for lo, hi in zip(lower_tuning, higher_tuning)
    )


def _is_native_capo_master_vs_uncapoed_stem(
    master_tuning: Sequence[int],
    master_capo: int,
    src_tuning: Sequence[int],
    src_capo: int,
) -> bool:
    """Return True when Master carries a native `<CapoFret> > 0` and an AI stem `.gp` exported at `Capo = 0`."""
    return (
        master_capo > 0
        and src_capo == 0
        and len(master_tuning) >= 4
        and len(master_tuning) == len(src_tuning)
    )


def _notes_fit_track_tuning(notes: Sequence[NoteRecord], track_info: Any) -> bool:
    """Return True if all non-muted `notes` fall within `track_info`'s playable MIDI range."""
    if not track_info.tuning:
        return False
    min_midi = min(track_info.tuning) + track_info.capo
    max_midi = max(track_info.tuning) + track_info.capo + max(22, track_info.fret_count)
    return all(min_midi <= n.midi <= max_midi for n in notes if not n.muted)


def _retune_track_notes_to_track_tuning(
    doc: GPDocument,
    track_idx: int,
    *,
    only_bar_indices: set[int] | None = None,
) -> int:
    """Adapt `(string_idx, fret)` on `track_idx` so `tuning[string_idx] + fret + capo == midi` holds."""
    from ai_tab_refiner.gp_io import FingeringUpdate

    doc._reindex()
    info = doc.get_track(track_idx)
    if not info.is_fretted or not info.tuning:
        return 0
    max_fret = max(22, info.fret_count)
    updates: list[FingeringUpdate] = []
    for bt in doc.get_track_beats(track_idx, include_rests=False):
        if only_bar_indices is not None and bt.bar_index not in only_bar_indices:
            continue
        used_strings: set[int] = set()
        pending: list[NoteRecord] = []
        for n in bt.notes:
            if n.muted:
                used_strings.add(n.string_idx)
                continue
            if (
                0 <= n.string_idx < len(info.tuning)
                and (info.tuning[n.string_idx] + n.fret + info.capo) == n.midi
            ):
                used_strings.add(n.string_idx)
            else:
                pending.append(n)
        for n in pending:
            min_f = 1 if n.has_bend else 0
            best_sf: tuple[int, int] | None = None
            if 0 <= n.string_idx < len(info.tuning) and n.string_idx not in used_strings:
                f_same = n.midi - info.tuning[n.string_idx] - info.capo
                if min_f <= f_same <= max_fret:
                    best_sf = (n.string_idx, f_same)
            if best_sf is None:
                cands: list[tuple[tuple[int, int], int, int]] = []
                for s_i, open_m in enumerate(info.tuning):
                    if s_i in used_strings:
                        continue
                    f_i = n.midi - open_m - info.capo
                    if min_f <= f_i <= max_fret:
                        cands.append(((abs(s_i - n.string_idx), abs(f_i - n.fret)), s_i, f_i))
                if cands:
                    cands.sort(key=lambda item: item[0])
                    _, s_best, f_best = cands[0]
                    best_sf = (s_best, f_best)
            if best_sf is not None:
                used_strings.add(best_sf[0])
                updates.append(
                    FingeringUpdate(
                        occurrence_key=n.occurrence_key,
                        new_string=best_sf[0],
                        new_fret=best_sf[1],
                        old_string=n.string_idx,
                        old_fret=n.fret,
                        midi=n.midi,
                    )
                )
    if updates:
        doc.apply_fingering_updates(updates, track_idx=track_idx)
    return len(updates)


def _sync_track_tuning_properties(
    master_doc: GPDocument,
    target_track_idx: int,
    src_doc: GPDocument,
    src_track_idx: int,
    track_name: str | None = None,
    *,
    preserve_tuning: bool = False,
) -> None:
    """Copy Tuning, CapoFret, FretCount, and Transpose from source track to target track."""
    tgt_tid = master_doc._track_order[target_track_idx]
    src_tid = src_doc._track_order[src_track_idx]
    tgt_el = master_doc._tracks_by_id[tgt_tid]
    src_el = src_doc._tracks_by_id[src_tid]

    if track_name:
        name_el = tgt_el.find("Name")
        if name_el is not None:
            name_el.text = track_name

    # Sync Tuning (unless preserving Master's lower/drop tuning), CapoFret, FretCount on first staff
    tgt_props = tgt_el.find(".//Staves/Staff/Properties")
    src_props = src_el.find(".//Staves/Staff/Properties")
    prop_names = ("CapoFret", "FretCount") if preserve_tuning else ("Tuning", "CapoFret", "FretCount")
    if tgt_props is not None and src_props is not None:
        for prop_name in prop_names:
            sp = src_props.find(f"Property[@name='{prop_name}']")
            if sp is None:
                continue
            tp = tgt_props.find(f"Property[@name='{prop_name}']")
            if tp is not None:
                idx = list(tgt_props).index(tp)
                tgt_props.remove(tp)
                tgt_props.insert(idx, deepcopy(sp))
            else:
                tgt_props.append(deepcopy(sp))

    # Sync Transpose
    src_tr = src_el.find("Transpose")
    tgt_tr = tgt_el.find("Transpose")
    if src_tr is not None and tgt_tr is not None:
        idx = list(tgt_el).index(tgt_tr)
        tgt_el.remove(tgt_tr)
        tgt_el.insert(idx, deepcopy(src_tr))


def _append_new_track_slot(
    master_doc: GPDocument,
    src_doc: GPDocument,
    src_track_idx: int,
    track_name: str | None = None,
) -> int:
    """Clone a `<Track>` element from `src_doc` into `master_doc` and add a new slot to MasterTrack/MasterBars."""
    tracks_container = master_doc.root.find("Tracks")
    assert tracks_container is not None
    src_tid = src_doc._track_order[src_track_idx]
    cloned_tr = deepcopy(src_doc._tracks_by_id[src_tid])
    new_tid = max(master_doc._tracks_by_id.keys(), default=-1) + 1
    cloned_tr.attrib["id"] = str(new_tid)
    if track_name:
        name_el = cloned_tr.find("Name")
        if name_el is not None:
            name_el.text = track_name
    cloned_tr.tail = "\n  "
    tracks_container.append(cloned_tr)

    mt_tracks_el = master_doc.root.find("MasterTrack/Tracks")
    assert mt_tracks_el is not None
    order = [int(x) for x in (mt_tracks_el.text or "").split()]
    order.append(new_tid)
    mt_tracks_el.text = " ".join(str(x) for x in order)

    # Append placeholder bar IDs to each MasterBar (immediately overwritten by transplant/regrid)
    for mb in master_doc.root.findall("MasterBars/MasterBar"):
        bars_el = mb.find("Bars")
        assert bars_el is not None
        bar_ids = (bars_el.text or "").split()
        bar_ids.append("0")
        bars_el.text = " ".join(bar_ids)

    master_doc._reindex()
    return len(order) - 1


def _can_bar_map_transplant(
    master_doc: GPDocument,
    src_doc: GPDocument,
    master_windows: Sequence[BarWindow],
    src_windows: Sequence[BarWindow],
) -> dict[int, int] | None:
    """Check if >=80% of master bars map cleanly 1-to-1 onto timestamp-matched source bars.

    If so, returns `{master_bar_idx: src_bar_idx}` allowing 100% lossless XML bar transplant
    (preserving all ties, triplets, bends, trills, and slides) even when Songsterr added
    extra trailing bars or had a minor local tempo-change difference. Returns `None` for
    half-time / double-time stem exports (like 100 BPM vs 190 BPM) that require `audio_regrid`.
    """
    m_bars = master_doc.get_master_bars()
    s_bars = src_doc.get_master_bars()
    m_ts = {b.bar_index: b.time_signature for b in m_bars}
    s_ts = {b.bar_index: b.time_signature for b in s_bars}

    mapping: dict[int, int] = {}
    good_matches = 0
    for mw in master_windows:
        m_dur = max(0.05, mw.end_sec - mw.start_sec)
        best_j: int | None = None
        best_iou = 0.0
        for sw in src_windows:
            if s_ts.get(sw.bar_index) != m_ts.get(mw.bar_index):
                continue
            ov = min(mw.end_sec, sw.end_sec) - max(mw.start_sec, sw.start_sec)
            if ov <= 0:
                continue
            s_dur = max(0.05, sw.end_sec - sw.start_sec)
            dur_ratio = s_dur / m_dur
            if not (0.78 <= dur_ratio <= 1.28):
                continue
            union = max(mw.end_sec, sw.end_sec) - min(mw.start_sec, sw.start_sec)
            iou = ov / max(0.05, union)
            if iou > best_iou:
                best_iou = iou
                best_j = sw.bar_index
        if best_j is not None and best_iou >= 0.45:
            mapping[mw.bar_index] = best_j
            if best_iou >= 0.65:
                good_matches += 1

    if not master_windows:
        return None
    # Require >= 80% strong 1-to-1 bar matches (e.g. rejects half-time bass exports!)
    if good_matches / len(master_windows) < 0.80:
        return None

    # Fill any tiny unmapped edge/time-sig-mismatch bar: use -1 sentinel so `_exact_transplant_track`
    # writes a clean rest bar with the exact MasterBar time signature rather than copying a
    # mismatched-time-signature (e.g. trailing blank 4/4) bar into a 5/4 MasterBar.
    for mw in master_windows:
        if mw.bar_index not in mapping:
            mapping[mw.bar_index] = -1
    return mapping


def _exact_transplant_track(
    master_doc: GPDocument,
    target_track_idx: int,
    src_doc: GPDocument,
    src_track_idx: int,
    bar_index_map: dict[int, int] | None = None,
) -> int:
    """Losslessly copy all Bars/Voices/Beats/Notes/Rhythms of `src_track_idx` into `master_doc`.

    When `bar_index_map` (`{master_bar_idx: src_bar_idx}`) is supplied, maps each master bar
    to its audio-aligned source bar (handling extra trailing bars or minor tempo differences
    while preserving 100% of ties, tuplets, bends, hammer-ons, and slides).
    """
    bars_container = master_doc.root.find("Bars")
    voices_container = master_doc.root.find("Voices")
    beats_container = master_doc.root.find("Beats")
    notes_container = master_doc.root.find("Notes")
    rhythms_container = master_doc.root.find("Rhythms")
    assert (
        bars_container is not None
        and voices_container is not None
        and beats_container is not None
        and notes_container is not None
        and rhythms_container is not None
    )

    next_bar_id = max(master_doc._bars_by_id.keys(), default=-1) + 1
    next_voice_id = max(master_doc._voices_by_id.keys(), default=-1) + 1
    next_beat_id = max(master_doc._beats_by_id.keys(), default=-1) + 1
    next_note_id = max(master_doc._notes_by_id.keys(), default=-1) + 1
    next_rhythm_id = max(master_doc._rhythms_by_id.keys(), default=-1) + 1

    rhythm_map: dict[int, int] = {}
    note_map: dict[int, int] = {}
    beat_map: dict[int, int] = {}
    voice_map: dict[int, int] = {}
    bar_map: dict[int, int] = {}

    def map_rhythm(src_rid: int) -> int:
        nonlocal next_rhythm_id
        if src_rid in rhythm_map:
            return rhythm_map[src_rid]
        cloned = deepcopy(src_doc._rhythms_by_id[src_rid])
        new_id = next_rhythm_id
        next_rhythm_id += 1
        cloned.attrib["id"] = str(new_id)
        cloned.tail = "\n    "
        rhythms_container.append(cloned)
        rhythm_map[src_rid] = new_id
        return new_id

    def map_note(src_nid: int) -> int:
        nonlocal next_note_id
        if src_nid in note_map:
            return note_map[src_nid]
        cloned = deepcopy(src_doc._notes_by_id[src_nid])
        new_id = next_note_id
        next_note_id += 1
        cloned.attrib["id"] = str(new_id)
        cloned.tail = "\n    "
        notes_container.append(cloned)
        note_map[src_nid] = new_id
        return new_id

    def map_beat(src_bid: int) -> int:
        nonlocal next_beat_id
        if src_bid in beat_map:
            return beat_map[src_bid]
        cloned = deepcopy(src_doc._beats_by_id[src_bid])
        new_id = next_beat_id
        next_beat_id += 1
        cloned.attrib["id"] = str(new_id)
        r_el = cloned.find("Rhythm")
        if r_el is not None and "ref" in r_el.attrib:
            r_el.attrib["ref"] = str(map_rhythm(int(r_el.attrib["ref"])))
        notes_el = cloned.find("Notes")
        if notes_el is not None and notes_el.text and notes_el.text.strip():
            remapped_nids = [map_note(int(tok)) for tok in notes_el.text.split()]
            notes_el.text = " ".join(str(x) for x in remapped_nids)
        cloned.tail = "\n    "
        beats_container.append(cloned)
        beat_map[src_bid] = new_id
        return new_id

    def map_voice(src_vid: int) -> int:
        nonlocal next_voice_id
        if src_vid < 0:
            return -1
        # Always allocate a distinct <Voice> per <Bar> so alphaTab never sees shared Bar/Voice objects
        cloned = deepcopy(src_doc._voices_by_id[src_vid])
        new_id = next_voice_id
        next_voice_id += 1
        cloned.attrib["id"] = str(new_id)
        beats_el = cloned.find("Beats")
        if beats_el is not None and beats_el.text and beats_el.text.strip():
            remapped_bids = [map_beat(int(tok)) for tok in beats_el.text.split()]
            beats_el.text = " ".join(str(x) for x in remapped_bids)
        cloned.tail = "\n    "
        voices_container.append(cloned)
        return new_id

    def map_bar(src_bar_id: int) -> int:
        nonlocal next_bar_id
        # Always allocate a distinct <Bar> per <MasterBar> (required by alphaTab)
        cloned = deepcopy(src_doc._bars_by_id[src_bar_id])
        new_id = next_bar_id
        next_bar_id += 1
        cloned.attrib["id"] = str(new_id)
        voices_el = cloned.find("Voices")
        if voices_el is not None and voices_el.text and voices_el.text.strip():
            remapped_vids = [map_voice(int(tok)) for tok in voices_el.text.split()]
            voices_el.text = " ".join(str(x) for x in remapped_vids)
        cloned.tail = "\n    "
        bars_container.append(cloned)
        return new_id

    target_track = master_doc.get_track(target_track_idx)
    target_clef = "F4" if "bass" in target_track.instrument_type.lower() else "G2"
    master_mbs = master_doc.root.findall("MasterBars/MasterBar")
    if master_mbs:
        first_toks = (master_mbs[0].findtext("Bars") or "").split()
        if target_track_idx < len(first_toks):
            orig_b = master_doc._bars_by_id.get(int(first_toks[target_track_idx]))
            if orig_b is not None and (orig_b.findtext("Clef") or "").strip():
                target_clef = (orig_b.findtext("Clef") or target_clef).strip()

    def make_empty_bar(bar_quarters: float) -> int:
        nonlocal next_bar_id, next_voice_id, next_beat_id, next_rhythm_id
        valid_chunks = (4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25)
        chunks: list[float] = []
        rem = max(0.25, bar_quarters)
        while rem > 1e-4:
            ch = next((c for c in valid_chunks if c <= rem + 1e-4), 0.25)
            chunks.append(ch)
            rem -= ch
        beat_ids: list[int] = []
        for ch_q in chunks:
            master_doc._rhythms_by_id  # keep rhythm lookup synced before creating rhythm
            rid = master_doc._get_or_create_rhythm(ch_q)
            next_rhythm_id = max(next_rhythm_id, rid + 1)
            bid = next_beat_id
            next_beat_id += 1
            beat_el = etree.SubElement(beats_container, "Beat", id=str(bid))
            etree.SubElement(beat_el, "Rhythm", ref=str(rid))
            b_props = etree.SubElement(beat_el, "Properties")
            for pname in ("PrimaryPickupVolume", "PrimaryPickupTone"):
                bp = etree.SubElement(b_props, "Property", name=pname)
                bf = etree.SubElement(bp, "Float")
                bf.text = "0.500000"
            d_el = etree.SubElement(beat_el, "Dynamic")
            d_el.text = "F"
            beat_el.tail = "\n    "
            beat_ids.append(bid)
        vid = next_voice_id
        next_voice_id += 1
        v_el = etree.SubElement(voices_container, "Voice", id=str(vid))
        b_list_el = etree.SubElement(v_el, "Beats")
        b_list_el.text = " ".join(str(x) for x in beat_ids)
        v_el.tail = "\n    "
        bar_id = next_bar_id
        next_bar_id += 1
        bar_el = etree.SubElement(bars_container, "Bar", id=str(bar_id))
        clef_el = etree.SubElement(bar_el, "Clef")
        clef_el.text = target_clef
        v_list_el = etree.SubElement(bar_el, "Voices")
        v_list_el.text = f"{vid} -1 -1 -1"
        bar_el.tail = "\n    "
        return bar_id

    src_mbs = src_doc.root.findall("MasterBars/MasterBar")
    if bar_index_map is None:
        assert len(src_mbs) == len(master_mbs)

    master_bar_q = {b.bar_index: b.quarter_length for b in master_doc.get_master_bars()}
    for m_idx, m_mb in enumerate(master_mbs):
        s_idx = bar_index_map[m_idx] if bar_index_map is not None else m_idx
        if s_idx < 0:
            new_bar_id = make_empty_bar(master_bar_q.get(m_idx, 4.0))
        else:
            s_mb = src_mbs[s_idx]
            src_bar_id = int((s_mb.findtext("Bars") or "").split()[src_track_idx])
            new_bar_id = map_bar(src_bar_id)
        m_bars_el = m_mb.find("Bars")
        assert m_bars_el is not None and m_bars_el.text is not None
        m_bar_ids = [int(x) for x in m_bars_el.text.split()]
        m_bar_ids[target_track_idx] = new_bar_id
        m_bars_el.text = " ".join(str(x) for x in m_bar_ids)

    master_doc._reindex()
    if bar_index_map is not None:
        _sanitize_dangling_ties(master_doc, target_track_idx)
    return len(master_doc.get_track_notes(target_track_idx))


def _sanitize_dangling_ties(doc: GPDocument, track_idx: int) -> None:
    """Clear any dangling `tie_destination` left by non-consecutive bar mapping using CoW cloning."""
    beats_by_voice: dict[int, list] = defaultdict(list)
    for beat in doc.get_track_beats(track_idx, include_rests=True):
        beats_by_voice[beat.voice_slot].append(beat)

    bad_occs: list[tuple[int, int, int, int]] = []
    for _v_slot, v_beats in beats_by_voice.items():
        prev_origins: dict[int, list[tuple[int, int]]] = {}
        for beat in v_beats:
            cur_origins: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for note in beat.notes:
                if note.tie_destination:
                    origin_positions = prev_origins.get(note.midi, [])
                    if (note.string_idx, note.fret) not in origin_positions:
                        bad_occs.append(note.occurrence_key)
                if note.tie_origin:
                    cur_origins[note.midi].append((note.string_idx, note.fret))
            prev_origins = dict(cur_origins)

    if not bad_occs:
        return

    beats_container = doc.root.find("Beats")
    notes_container = doc.root.find("Notes")
    assert beats_container is not None and notes_container is not None
    next_beat_id = max(doc._beats_by_id.keys(), default=-1) + 1
    next_note_id = max(doc._notes_by_id.keys(), default=-1) + 1
    master_bars = doc.root.findall("MasterBars/MasterBar")

    for bar_index, voice_slot, beat_idx_in_voice, note_idx_in_beat in bad_occs:
        mb = master_bars[bar_index]
        bar_id = int((mb.findtext("Bars") or "").split()[track_idx])
        bar_el = doc._bars_by_id[bar_id]
        vid = int((bar_el.findtext("Voices") or "").split()[voice_slot])
        v_el = doc._voices_by_id[vid]
        beats_el = v_el.find("Beats")
        assert beats_el is not None and beats_el.text is not None
        beat_ids = [int(x) for x in beats_el.text.split()]
        orig_bid = beat_ids[beat_idx_in_voice]

        # Clone beat & note CoW so shared beats/notes elsewhere stay intact
        new_beat = deepcopy(doc._beats_by_id[orig_bid])
        new_bid = next_beat_id
        next_beat_id += 1
        new_beat.attrib["id"] = str(new_bid)
        notes_el = new_beat.find("Notes")
        assert notes_el is not None and notes_el.text is not None
        nids = [int(x) for x in notes_el.text.split()]
        orig_nid = nids[note_idx_in_beat]

        new_note = deepcopy(doc._notes_by_id[orig_nid])
        new_nid = next_note_id
        next_note_id += 1
        new_note.attrib["id"] = str(new_nid)
        tie_el = new_note.find("Tie")
        if tie_el is not None:
            if tie_el.attrib.get("origin") == "true":
                tie_el.attrib["destination"] = "false"
            else:
                new_note.remove(tie_el)
        new_note.tail = "\n    "
        notes_container.append(new_note)
        doc._notes_by_id[new_nid] = new_note

        nids[note_idx_in_beat] = new_nid
        notes_el.text = " ".join(str(x) for x in nids)
        new_beat.tail = "\n    "
        beats_container.append(new_beat)
        doc._beats_by_id[new_bid] = new_beat

        beat_ids[beat_idx_in_voice] = new_bid
        beats_el.text = " ".join(str(x) for x in beat_ids)

    doc._reindex()


def _regrid_transplant_track(
    master_doc: GPDocument,
    target_track_idx: int,
    src_doc: GPDocument,
    src_track_idx: int,
    master_windows: Sequence[BarWindow],
    src_windows: Sequence[BarWindow],
    *,
    only_bar_indices: set[int] | None = None,
) -> int:
    """Project `src_track_idx` notes via exact audio timestamps onto `master_doc`'s bar/16th-note grid."""
    src_win_by_bar = {w.bar_index: w for w in src_windows}
    src_bar_q = {b.bar_index: b.quarter_length for b in src_doc.get_master_bars()}
    master_bar_q = {b.bar_index: b.quarter_length for b in master_doc.get_master_bars()}

    # 1. Convert every non-rest beat in source track voice 0 to exact audio onset/end seconds
    src_beats = src_doc.get_track_beats(src_track_idx, voice_slot=0, include_rests=True)
    beats_by_bar: dict[int, list] = defaultdict(list)
    for b in src_beats:
        beats_by_bar[b.bar_index].append(b)

    timed_events: list[tuple[float, float, list[NoteRecord], str | None]] = []
    for bar_idx, b_list in sorted(beats_by_bar.items()):
        win = src_win_by_bar.get(bar_idx)
        if win is None:
            continue
        bar_dur = max(0.01, win.end_sec - win.start_sec)
        tot_q = sum(b.duration_quarters for b in b_list) or src_bar_q.get(bar_idx, 4.0)
        cur_q = 0.0
        for b in b_list:
            bs = win.start_sec + (cur_q / tot_q) * bar_dur
            cur_q += b.duration_quarters
            be = win.start_sec + (cur_q / tot_q) * bar_dur
            if b.notes:
                timed_events.append((bs, be, b.notes, b.dynamic))

    # 2. Map each timed event onto its containing master bar & 16th-note slot (0.25 quarters)
    grid_step = 0.25
    # slot_map[bar_idx][slot] = (notes, dynamic, is_sustain_carry)
    slot_map: dict[int, dict[int, tuple[list[NoteRecord], str | None, bool]]] = defaultdict(dict)
    m_wins_sorted = sorted(master_windows, key=lambda w: w.start_sec)

    for onset_sec, _end_sec, notes, dynamic in timed_events:
        # Find master bar whose window contains onset_sec (or nearest within 0.03s)
        chosen_win: BarWindow | None = None
        for w in m_wins_sorted:
            if w.start_sec - 0.03 <= onset_sec < w.end_sec:
                chosen_win = w
                break
        if chosen_win is None:
            continue
        bar_q = master_bar_q.get(chosen_win.bar_index, 4.0)
        n_slots = max(1, int(round(bar_q / grid_step)))
        rel = (onset_sec - chosen_win.start_sec) / max(0.01, chosen_win.end_sec - chosen_win.start_sec)
        slot = min(n_slots - 1, max(0, int(round(rel * n_slots))))
        if slot not in slot_map[chosen_win.bar_index]:
            slot_map[chosen_win.bar_index][slot] = (list(notes), dynamic, False)
        else:
            # Merge chords that quantize into the same 16th slot without duplicate strings
            existing_notes, ex_dyn, ex_carry = slot_map[chosen_win.bar_index][slot]
            used_s = {n.string_idx for n in existing_notes}
            for n in notes:
                if n.string_idx not in used_s:
                    existing_notes.append(n)
                    used_s.add(n.string_idx)
            slot_map[chosen_win.bar_index][slot] = (existing_notes, ex_dyn or dynamic, ex_carry and False)

    # 2b. Carry sustained source notes (e.g. half-time whole notes) across subsequent master barlines
    for onset_sec, end_sec, notes, dynamic in timed_events:
        if end_sec - onset_sec < 0.40:
            continue
        for w in m_wins_sorted:
            if w.start_sec <= onset_sec + 0.08:
                continue
            if end_sec < w.start_sec + 0.25:
                break
            if 0 not in slot_map[w.bar_index]:
                slot_map[w.bar_index][0] = (list(notes), dynamic, True)

    # 3. Synthesize fresh <Bar>/<Voice>/<Beat>/<Note> XML for every master bar
    bars_container = master_doc.root.find("Bars")
    voices_container = master_doc.root.find("Voices")
    beats_container = master_doc.root.find("Beats")
    notes_container = master_doc.root.find("Notes")
    assert (
        bars_container is not None
        and voices_container is not None
        and beats_container is not None
        and notes_container is not None
    )

    next_bar_id = max(master_doc._bars_by_id.keys(), default=-1) + 1
    next_voice_id = max(master_doc._voices_by_id.keys(), default=-1) + 1
    next_beat_id = max(master_doc._beats_by_id.keys(), default=-1) + 1
    next_note_id = max(master_doc._notes_by_id.keys(), default=-1) + 1

    valid_chunks = (4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25)
    target_track = master_doc.get_track(target_track_idx)
    src_note_cache = src_doc._notes_by_id

    def split_chunks(quarters: float) -> list[float]:
        out: list[float] = []
        rem = quarters
        while rem > 1e-4:
            ch = next((c for c in valid_chunks if c <= rem + 1e-4), 0.25)
            out.append(ch)
            rem -= ch
        return out

    master_mbs = master_doc.root.findall("MasterBars/MasterBar")
    # Preserve the existing clef of target_track_idx (e.g. F4 for Bass, G2 for Guitar)
    target_clef = "F4" if "bass" in target_track.instrument_type.lower() else "G2"
    if master_mbs:
        first_bar_toks = (master_mbs[0].findtext("Bars") or "").split()
        if target_track_idx < len(first_bar_toks):
            orig_bar = master_doc._bars_by_id.get(int(first_bar_toks[target_track_idx]))
            if orig_bar is not None and (orig_bar.findtext("Clef") or "").strip():
                target_clef = orig_bar.findtext("Clef").strip()

    prev_bar_tail_notes: dict[tuple[int, int, int], etree._Element] = {}
    for bar_idx, m_mb in enumerate(master_mbs):
        if only_bar_indices is not None:
            if bar_idx not in only_bar_indices or not slot_map.get(bar_idx):
                prev_bar_tail_notes = {}
                continue
        bar_q = master_bar_q.get(bar_idx, 4.0)
        n_slots = max(1, int(round(bar_q / grid_step)))
        bar_slots = slot_map.get(bar_idx, {})

        beat_ids: list[int] = []
        last_beat_notes: dict[tuple[int, int, int], etree._Element] = {}
        cur = 0
        while cur < n_slots:
            if cur in bar_slots:
                notes_here, dyn, is_carry = bar_slots[cur]
                nxt = cur + 1
                while nxt < n_slots and nxt not in bar_slots:
                    nxt += 1
                dur_q = (nxt - cur) * grid_step
                # First chunk carries the notes; any remainder chunks become rests
                chunks = split_chunks(dur_q)
                for chunk_i, ch_q in enumerate(chunks):
                    rid = master_doc._get_or_create_rhythm(ch_q)
                    beat_nids: list[int] = []
                    chunk_note_map: dict[tuple[int, int, int], etree._Element] = {}
                    if chunk_i == 0:
                        for nrec in notes_here:
                            orig_n_el = src_note_cache[nrec.note_id]
                            cloned_n = deepcopy(orig_n_el)
                            # Reset ties first; re-link cleanly if this is a verified cross-bar sustain carry
                            tie_el = cloned_n.find("Tie")
                            if tie_el is not None:
                                cloned_n.remove(tie_el)
                            nid = next_note_id
                            next_note_id += 1
                            cloned_n.attrib["id"] = str(nid)
                            master_doc._set_note_pitch(
                                cloned_n,
                                nrec.midi,
                                nrec.string_idx,
                                nrec.fret,
                                transpose_octave=target_track.transpose_octave,
                                transpose_chromatic=target_track.transpose_chromatic,
                                capo=target_track.capo,
                            )
                            key = (nrec.midi, nrec.string_idx, nrec.fret)
                            if cur == 0 and is_carry and key in prev_bar_tail_notes:
                                prev_el = prev_bar_tail_notes[key]
                                prev_tie = prev_el.find("Tie")
                                if prev_tie is None:
                                    etree.SubElement(prev_el, "Tie", origin="true", destination="false")
                                else:
                                    prev_tie.attrib["origin"] = "true"
                                etree.SubElement(cloned_n, "Tie", origin="false", destination="true")
                            cloned_n.tail = "\n    "
                            notes_container.append(cloned_n)
                            master_doc._notes_by_id[nid] = cloned_n
                            beat_nids.append(nid)
                            chunk_note_map[key] = cloned_n

                    bid = next_beat_id
                    next_beat_id += 1
                    beat_el = etree.SubElement(beats_container, "Beat", id=str(bid))
                    etree.SubElement(beat_el, "Rhythm", ref=str(rid))
                    b_props = etree.SubElement(beat_el, "Properties")
                    for pname in ("PrimaryPickupVolume", "PrimaryPickupTone"):
                        bp = etree.SubElement(b_props, "Property", name=pname)
                        bf = etree.SubElement(bp, "Float")
                        bf.text = "0.500000"
                    d_el = etree.SubElement(beat_el, "Dynamic")
                    d_el.text = dyn or "F"
                    if beat_nids:
                        n_el = etree.SubElement(beat_el, "Notes")
                        n_el.text = " ".join(str(x) for x in beat_nids)
                    beat_el.tail = "\n    "
                    master_doc._beats_by_id[bid] = beat_el
                    beat_ids.append(bid)
                    last_beat_notes = chunk_note_map
                cur = nxt
            else:
                empty_end = cur
                while empty_end < n_slots and empty_end not in bar_slots:
                    empty_end += 1
                for ch_q in split_chunks((empty_end - cur) * grid_step):
                    rid = master_doc._get_or_create_rhythm(ch_q)
                    bid = next_beat_id
                    next_beat_id += 1
                    beat_el = etree.SubElement(beats_container, "Beat", id=str(bid))
                    etree.SubElement(beat_el, "Rhythm", ref=str(rid))
                    b_props = etree.SubElement(beat_el, "Properties")
                    for pname in ("PrimaryPickupVolume", "PrimaryPickupTone"):
                        bp = etree.SubElement(b_props, "Property", name=pname)
                        bf = etree.SubElement(bp, "Float")
                        bf.text = "0.500000"
                    d_el = etree.SubElement(beat_el, "Dynamic")
                    d_el.text = "F"
                    beat_el.tail = "\n    "
                    master_doc._beats_by_id[bid] = beat_el
                    beat_ids.append(bid)
                    last_beat_notes = {}
                cur = empty_end
        prev_bar_tail_notes = last_beat_notes

        vid = next_voice_id
        next_voice_id += 1
        v_el = etree.SubElement(voices_container, "Voice", id=str(vid))
        b_list_el = etree.SubElement(v_el, "Beats")
        b_list_el.text = " ".join(str(x) for x in beat_ids)
        v_el.tail = "\n    "
        master_doc._voices_by_id[vid] = v_el

        bar_id = next_bar_id
        next_bar_id += 1
        bar_el = etree.SubElement(bars_container, "Bar", id=str(bar_id))
        clef_el = etree.SubElement(bar_el, "Clef")
        clef_el.text = target_clef
        v_list_el = etree.SubElement(bar_el, "Voices")
        v_list_el.text = f"{vid} -1 -1 -1"
        bar_el.tail = "\n    "
        master_doc._bars_by_id[bar_id] = bar_el

        m_bars_el = m_mb.find("Bars")
        assert m_bars_el is not None and m_bars_el.text is not None
        m_bar_ids = [int(x) for x in m_bars_el.text.split()]
        m_bar_ids[target_track_idx] = bar_id
        m_bars_el.text = " ".join(str(x) for x in m_bar_ids)

    master_doc._reindex()
    if only_bar_indices is not None:
        _sanitize_dangling_ties(master_doc, target_track_idx)
    return len(master_doc.get_track_notes(target_track_idx))


def merge_stem_tracks(
    master_gp: str | Path,
    specs: Sequence[TrackMergeSpec],
    *,
    audio_path: str | Path | None = None,
    songsterr_runner_dir: str | Path | None = None,
    cache_dir: str | Path = ".cache",
    force_regrid: bool = False,
    master_sync_map: str | Path | None = None,
) -> tuple[GPDocument, MergeResult]:
    """Merge tracks from one or more stem `.gp` files into a loaded `master_gp` document."""
    master_path = Path(master_gp)
    master_doc = GPDocument.load(master_path)
    result = MergeResult(master_gp=str(master_path))

    master_windows_cache: list[BarWindow] | None = None
    master_meta_cache: dict[str, Any] = {}
    if master_sync_map is not None and Path(master_sync_map).exists():
        master_windows_cache = load_bar_windows(master_sync_map, num_bars=master_doc.num_bars)
        try:
            master_meta_cache.update(json.loads(Path(master_sync_map).read_text(encoding="utf-8")))
        except OSError:
            pass

    def _median_doc_bpm(doc: GPDocument) -> float:
        tempos = [t.quarter_bpm for t in doc.get_tempo_automations() if t.quarter_bpm > 0]
        if not tempos:
            return 120.0
        tempos.sort()
        return float(tempos[len(tempos) // 2])

    def _symbolic_master_locked_windows(
        m_doc: GPDocument,
        s_doc: GPDocument,
        m_wins: Sequence[BarWindow],
    ) -> list[BarWindow] | None:
        """Align `s_doc` symbolically onto `m_doc` via quarter-note chroma + drum correlation.

        Used as a rescue fallback when `score-alignment.js` collapses on a 1-chord drone
        (low confidence + large tempo_ratio divergence despite matching written BPMs).
        """
        if not m_wins or m_doc.num_bars == 0 or s_doc.num_bars == 0:
            return None

        def _quarter_feats(doc: GPDocument) -> tuple[np.ndarray, list[float]]:
            mbs = doc.get_master_bars()
            q_starts: list[float] = []
            acc = 0.0
            for mb in mbs:
                q_starts.append(acc)
                acc += mb.quarter_length
            n_q = max(2, int(np.ceil(acc)) + 1)
            feats = np.zeros((n_q, 15), dtype=np.float64)
            for tr in doc.list_tracks():
                if not tr.is_fretted and not tr.is_percussion:
                    continue
                cur_b = -1
                cur_q = 0.0
                for bt in doc.get_track_beats(tr.track_index, voice_slot=0, include_rests=True):
                    if bt.bar_index != cur_b:
                        cur_b = bt.bar_index
                        cur_q = 0.0
                    q0 = int(round(q_starts[cur_b] + cur_q))
                    q1 = max(q0 + 1, int(round(q_starts[cur_b] + cur_q + bt.duration_quarters)))
                    if bt.notes:
                        for q in range(max(0, q0), min(n_q, q1)):
                            if tr.is_percussion:
                                for n in bt.notes:
                                    p = n.fret if n.fret > 0 else n.midi
                                    feats[q, 14] = 1.0
                                    if p in (35, 36):
                                        feats[q, 12] = 1.0
                                    elif p in (38, 40, 37):
                                        feats[q, 13] = 1.0
                            else:
                                for n in bt.notes:
                                    if not n.muted:
                                        feats[q, n.midi % 12] += 1.0
                    cur_q += bt.duration_quarters
            c_norm = np.linalg.norm(feats[:, :12], axis=1, keepdims=True)
            feats[:, :12] = np.where(c_norm > 1e-6, feats[:, :12] / np.maximum(c_norm, 1e-6), 0.0)
            return feats, q_starts

        mf, _ = _quarter_feats(m_doc)
        sf, s_qs = _quarter_feats(s_doc)
        best_lag: int | None = None
        best_score = -1e9
        for lag in range(-128, 129):
            s0 = max(0, -lag)
            s1 = min(len(sf), len(mf) - lag)
            if s1 - s0 < 40:
                continue
            s_sub = sf[s0:s1]
            m_sub = mf[s0 + lag : s1 + lag]
            c_sim = float(np.sum(s_sub[:, :12] * m_sub[:, :12])) / (s1 - s0)
            d_sim = float(np.sum(s_sub[:, 12:] * m_sub[:, 12:])) / (s1 - s0)
            d_env = float(np.mean(s_sub[:, 14] == m_sub[:, 14]))
            sc = c_sim + 0.8 * d_sim + 0.8 * d_env
            if sc > best_score:
                best_score = sc
                best_lag = lag
        if best_lag is None:
            return None

        m_q_knots = [0.0]
        m_t_knots = [m_wins[0].start_sec]
        for mb, w in zip(m_doc.get_master_bars(), m_wins):
            m_q_knots.append(m_q_knots[-1] + mb.quarter_length)
            m_t_knots.append(w.end_sec)

        def _q_to_sec(qv: float) -> float:
            if qv <= m_q_knots[0]:
                sl = (m_t_knots[1] - m_t_knots[0]) / max(1e-6, m_q_knots[1] - m_q_knots[0])
                return max(0.0, m_t_knots[0] + (qv - m_q_knots[0]) * sl)
            if qv >= m_q_knots[-1]:
                sl = (m_t_knots[-1] - m_t_knots[-2]) / max(1e-6, m_q_knots[-1] - m_q_knots[-2])
                return m_t_knots[-1] + (qv - m_q_knots[-1]) * sl
            return float(np.interp(qv, m_q_knots, m_t_knots))

        locked: list[BarWindow] = []
        for b_idx, mb in enumerate(s_doc.get_master_bars()):
            qs = s_qs[b_idx] + best_lag
            qe = qs + mb.quarter_length
            t0 = round(_q_to_sec(qs), 4)
            t1 = round(max(t0 + 0.05, _q_to_sec(qe)), 4)
            locked.append(BarWindow(bar_index=b_idx, start_sec=t0, end_sec=t1))
        return locked

    def get_windows(
        doc: GPDocument,
        gp_file: Path,
        override_audio: Path | None = None,
        *,
        is_master: bool = False,
    ) -> tuple[list[BarWindow], dict[str, Any]]:
        use_audio = override_audio if override_audio is not None else audio_path
        if use_audio is not None and songsterr_runner_dir is not None:
            sync_p, meta = generate_sync_map_with_songsterr_runner(
                gp_file,
                use_audio,
                songsterr_runner_dir,
                cache_dir=cache_dir,
            )
            if is_master:
                master_meta_cache.update(meta)
            return load_bar_windows(sync_p, num_bars=doc.num_bars), meta
        return (
            load_bar_windows(
                None,
                num_bars=doc.num_bars,
                default_bpm=None,
                master_bars=doc.get_master_bars(),
                tempo_events=doc.get_tempo_automations(),
            ),
            {},
        )

    m_bpm = _median_doc_bpm(master_doc)
    src_doc_cache: dict[Path, GPDocument] = {}
    src_win_cache: dict[tuple[Path, str], tuple[list[BarWindow], dict[str, Any]]] = {}
    for spec in specs:
        src_gp_resolved = Path(spec.source_gp).resolve()
        if src_gp_resolved in src_doc_cache:
            src_doc = src_doc_cache[src_gp_resolved]
        else:
            src_doc = GPDocument.load(spec.source_gp)
            src_doc_cache[src_gp_resolved] = src_doc
        src_idx = _resolve_source_track_idx(src_doc, spec.source_track_idx)
        src_info = src_doc.get_track(src_idx)

        preserve_lower_master_tuning = False
        preserve_native_master_capo = False
        saved_master_tuning: list[int] = []
        saved_master_capo = 0
        if spec.target_track_idx is None:
            tgt_idx = _append_new_track_slot(master_doc, src_doc, src_idx, track_name=spec.track_name)
        else:
            tgt_idx = spec.target_track_idx
            orig_tgt_info = master_doc.get_track(tgt_idx)
            saved_master_tuning = list(orig_tgt_info.tuning)
            saved_master_capo = orig_tgt_info.capo
            preserve_lower_master_tuning = (
                orig_tgt_info.is_fretted
                and src_info.is_fretted
                and _is_lower_compatible_tuning(
                    orig_tgt_info.tuning,
                    orig_tgt_info.capo,
                    src_info.tuning,
                    src_info.capo,
                )
            )
            preserve_native_master_capo = (
                orig_tgt_info.is_fretted
                and src_info.is_fretted
                and _is_native_capo_master_vs_uncapoed_stem(
                    orig_tgt_info.tuning,
                    orig_tgt_info.capo,
                    src_info.tuning,
                    src_info.capo,
                )
            )
            # When Master has a native Capo > 0 and Stem exported at Capo 0, let transplant/regrid
            # land on Stem's (tuning, capo=0) first so true sounding MIDI is unambiguous, then
            # adapt cleanly back onto Master's `(saved_master_tuning, saved_master_capo)` below.
            _sync_track_tuning_properties(
                master_doc,
                tgt_idx,
                src_doc,
                src_idx,
                track_name=spec.track_name,
                preserve_tuning=preserve_lower_master_tuning,
            )

        use_exact = (not force_regrid) and grids_match(master_doc, src_doc)
        if use_exact:
            notes_count = _exact_transplant_track(master_doc, tgt_idx, src_doc, src_idx)
            mode = "exact_transplant"
        else:
            if master_windows_cache is None:
                master_windows_cache, _ = get_windows(master_doc, master_path, is_master=True)
            win_key = (
                src_gp_resolved,
                str(Path(spec.align_audio).resolve()) if spec.align_audio is not None else "",
            )
            if win_key in src_win_cache:
                src_windows, src_meta = src_win_cache[win_key]
            else:
                try:
                    src_windows, src_meta = get_windows(src_doc, spec.source_gp, override_audio=spec.align_audio)
                except RuntimeError:
                    locked_wins = (
                        _symbolic_master_locked_windows(master_doc, src_doc, master_windows_cache)
                        if master_windows_cache
                        else None
                    )
                    if locked_wins is None:
                        raise
                    src_windows = locked_wins
                    src_meta = {"symbolic_rescue": True}
                src_win_cache[win_key] = (src_windows, src_meta)
            s_bpm = _median_doc_bpm(src_doc)
            bpm_ratio = s_bpm / max(1.0, m_bpm)
            m_tr = float(master_meta_cache.get("tempo_ratio") or 1.0)
            s_tr = float(src_meta.get("tempo_ratio") or m_tr)
            s_conf = float(src_meta.get("confidence") or 99.0)
            # Rescue 1-chord drone stems where DTW railed onto a metric alias (e.g. 4/5 = 0.766)
            # with weak confidence despite sharing Master's written BPM, OR same-BPM uniform-meter
            # stem exports with 1..4 extra trailing fade-out bars where DTW compressed ending drones.
            m_mbs_chk = master_doc.get_master_bars()
            s_mbs_chk = src_doc.get_master_bars()
            common_n = min(len(m_mbs_chk), len(s_mbs_chk))
            has_matching_prefix_meter = (
                common_n >= 16
                and 1 <= (len(s_mbs_chk) - len(m_mbs_chk)) <= 4
                and 0.98 <= bpm_ratio <= 1.02
                and all(m_mbs_chk[k].time_signature == s_mbs_chk[k].time_signature for k in range(common_n))
            )
            if (0.88 <= bpm_ratio <= 1.14 and s_conf < 1.8 and abs(s_tr - m_tr) >= 0.12) or has_matching_prefix_meter:
                locked_wins = _symbolic_master_locked_windows(master_doc, src_doc, master_windows_cache)
                if locked_wins is not None:
                    if not has_matching_prefix_meter or abs(locked_wins[0].start_sec - master_windows_cache[0].start_sec) <= 0.15:
                        src_windows = locked_wins
            bar_map = (
                None
                if force_regrid
                else _can_bar_map_transplant(master_doc, src_doc, master_windows_cache, src_windows)
            )
            if bar_map is not None:
                notes_count = _exact_transplant_track(
                    master_doc, tgt_idx, src_doc, src_idx, bar_index_map=bar_map
                )
                unmapped_bars = {m_i for m_i, s_i in bar_map.items() if s_i < 0}
                if unmapped_bars and master_windows_cache and src_windows:
                    notes_count = _regrid_transplant_track(
                        master_doc,
                        tgt_idx,
                        src_doc,
                        src_idx,
                        master_windows=master_windows_cache,
                        src_windows=src_windows,
                        only_bar_indices=unmapped_bars,
                    )
                mode = "bar_mapped_transplant"
            else:
                notes_count = _regrid_transplant_track(
                    master_doc,
                    tgt_idx,
                    src_doc,
                    src_idx,
                    master_windows=master_windows_cache,
                    src_windows=src_windows,
                )
                mode = "audio_regrid"

        if preserve_native_master_capo:
            from ai_tab_refiner.fretboard import retune_track_to_tuning_and_capo

            retune_track_to_tuning_and_capo(
                master_doc,
                tgt_idx,
                saved_master_tuning,
                capo=saved_master_capo,
                optimize_after=False,
            )
            _sanitize_dangling_ties(master_doc, tgt_idx)
        elif preserve_lower_master_tuning:
            _retune_track_notes_to_track_tuning(master_doc, tgt_idx)
            _sanitize_dangling_ties(master_doc, tgt_idx)

        violations = master_doc.verify_tuning_midi_invariance(tgt_idx)
        if violations:
            raise RuntimeError(
                f"Merged track {tgt_idx} failed tuning/MIDI invariance: {violations[:3]}"
            )

        tgt_info = master_doc.get_track(tgt_idx)
        result.tracks.append(
            MergedTrackReport(
                source_gp=str(spec.source_gp),
                source_track_idx=src_idx,
                source_track_name=src_info.name,
                target_track_idx=tgt_idx,
                target_track_name=tgt_info.name,
                mode=mode,
                source_bars=src_doc.num_bars,
                master_bars=master_doc.num_bars,
                notes_transplanted=notes_count,
            )
        )

    return master_doc, result


@dataclass
class CondenseReport:
    """Summary of smart 2-guitar condensation across secondary stem layers."""

    lead_track_idx: int
    rhythm_track_idx: int
    removed_track_names: list[str] = field(default_factory=list)
    folded_to_lead_bars: int = 0
    folded_to_rhythm_bars: int = 0
    dropped_duplicate_bars: int = 0
    dropped_third_layer_bars: int = 0
    dropped_silent_lead_bars: int = 0
    dropped_silent_rhythm_bars: int = 0
    preserved_master_articulation_bars: int = 0
    folded_lead_bar_indices: set[int] = field(default_factory=set)
    folded_rhythm_bar_indices: set[int] = field(default_factory=set)
    cross_folded_lead_bar_indices: set[int] = field(default_factory=set)
    cross_folded_rhythm_bar_indices: set[int] = field(default_factory=set)


def remove_track(doc: GPDocument, track_idx: int) -> str:
    """Cleanly remove `track_idx` from `<Tracks>`, `<MasterTrack/Tracks>`, and every `<MasterBar/Bars>`."""
    tracks_container = doc.root.find("Tracks")
    mt_tracks_el = doc.root.find("MasterTrack/Tracks")
    assert tracks_container is not None and mt_tracks_el is not None

    order = [int(x) for x in (mt_tracks_el.text or "").split()]
    if track_idx < 0 or track_idx >= len(order):
        raise IndexError(f"Track index {track_idx} out of range (0..{len(order) - 1})")

    removed_tid = order.pop(track_idx)
    mt_tracks_el.text = " ".join(str(x) for x in order)

    removed_name = f"Track {track_idx}"
    tr_el = doc._tracks_by_id.get(removed_tid)
    if tr_el is not None:
        removed_name = (tr_el.findtext("Name") or removed_name).strip()
        tracks_container.remove(tr_el)

    for mb in doc.root.findall("MasterBars/MasterBar"):
        bars_el = mb.find("Bars")
        if bars_el is None or not bars_el.text:
            continue
        bar_ids = bars_el.text.split()
        if track_idx < len(bar_ids):
            bar_ids.pop(track_idx)
            bars_el.text = " ".join(bar_ids)

    doc._reindex()
    return removed_name


def _copy_single_bar_xml(
    dest_doc: GPDocument,
    dest_track_idx: int,
    bar_idx: int,
    src_doc: GPDocument,
    src_track_idx: int,
) -> None:
    """Losslessly copy one bar's XML (`<Bar>`/`<Voice>`/`<Beat>`/`<Note>`/`<Rhythm>`) from `src_doc` to `dest_doc`."""
    bars_c = dest_doc.root.find("Bars")
    voices_c = dest_doc.root.find("Voices")
    beats_c = dest_doc.root.find("Beats")
    notes_c = dest_doc.root.find("Notes")
    rhythms_c = dest_doc.root.find("Rhythms")
    assert (
        bars_c is not None
        and voices_c is not None
        and beats_c is not None
        and notes_c is not None
        and rhythms_c is not None
    )

    next_bar_id = dest_doc.next_free_id("bars", dest_doc._bars_by_id)
    next_voice_id = dest_doc.next_free_id("voices", dest_doc._voices_by_id)
    next_beat_id = dest_doc.next_free_id("beats", dest_doc._beats_by_id)
    next_note_id = dest_doc.next_free_id("notes", dest_doc._notes_by_id)
    next_rhythm_id = dest_doc.next_free_id("rhythms", dest_doc._rhythms_by_id)

    rhythm_map: dict[int, int] = {}

    def map_rhythm(src_rid: int) -> int:
        nonlocal next_rhythm_id
        if src_rid in rhythm_map:
            return rhythm_map[src_rid]
        cloned = deepcopy(src_doc._rhythms_by_id[src_rid])
        nid = next_rhythm_id
        next_rhythm_id += 1
        cloned.attrib["id"] = str(nid)
        cloned.tail = "\n    "
        rhythms_c.append(cloned)
        dest_doc._rhythms_by_id[nid] = cloned
        dest_doc.record_allocated_id("rhythms", dest_doc._rhythms_by_id, nid)
        rhythm_map[src_rid] = nid
        return nid

    src_t_info = src_doc.get_track(src_track_idx)
    dest_t_info = dest_doc.get_track(dest_track_idx)
    cross_tuning_or_capo = (
        src_t_info.is_fretted
        and dest_t_info.is_fretted
        and (src_t_info.tuning != dest_t_info.tuning or src_t_info.capo != dest_t_info.capo)
    )

    src_mb = src_doc.root.findall("MasterBars/MasterBar")[bar_idx]
    src_bar_id = int((src_mb.findtext("Bars") or "").split()[src_track_idx])
    src_bar_el = src_doc._bars_by_id[src_bar_id]

    new_bar = deepcopy(src_bar_el)
    new_bar_id = next_bar_id
    next_bar_id += 1
    new_bar.attrib["id"] = str(new_bar_id)

    voices_el = new_bar.find("Voices")
    if voices_el is not None and voices_el.text and voices_el.text.strip():
        new_vids: list[int] = []
        for v_tok in voices_el.text.split():
            svid = int(v_tok)
            if svid < 0:
                new_vids.append(-1)
                continue
            new_v = deepcopy(src_doc._voices_by_id[svid])
            nvid = next_voice_id
            next_voice_id += 1
            new_v.attrib["id"] = str(nvid)
            b_el = new_v.find("Beats")
            if b_el is not None and b_el.text and b_el.text.strip():
                new_bids: list[int] = []
                for b_tok in b_el.text.split():
                    sbid = int(b_tok)
                    new_b = deepcopy(src_doc._beats_by_id[sbid])
                    nbid = next_beat_id
                    next_beat_id += 1
                    new_b.attrib["id"] = str(nbid)
                    r_el = new_b.find("Rhythm")
                    if r_el is not None and "ref" in r_el.attrib:
                        r_el.attrib["ref"] = str(map_rhythm(int(r_el.attrib["ref"])))
                    n_el = new_b.find("Notes")
                    if n_el is not None and n_el.text and n_el.text.strip():
                        new_nids: list[int] = []
                        used_dest_strings: set[int] = set()
                        for n_tok in n_el.text.split():
                            snid = int(n_tok)
                            new_n = deepcopy(src_doc._notes_by_id[snid])
                            if cross_tuning_or_capo and dest_t_info.tuning:
                                s_txt = new_n.findtext("Properties/Property[@name='String']/String")
                                f_txt = new_n.findtext("Properties/Property[@name='Fret']/Fret")
                                m_txt = new_n.findtext("Properties/Property[@name='Midi']/Number")
                                is_muted = new_n.find("Properties/Property[@name='Muted']/Enable") is not None
                                has_bend = new_n.find("Properties/Property[@name='Bended']/Enable") is not None
                                if s_txt is not None and f_txt is not None and m_txt is not None:
                                    s_orig = int(s_txt.strip())
                                    f_orig = int(f_txt.strip())
                                    raw_m = int(m_txt.strip())
                                    sounding_m = GPDocument.resolve_sounding_midi(
                                        raw_m, s_orig, f_orig, src_t_info.tuning, src_t_info.capo
                                    )
                                    if is_muted:
                                        s_dst = min(max(0, s_orig), len(dest_t_info.tuning) - 1)
                                        f_dst = max(0, f_orig)
                                        m_dst = dest_t_info.tuning[s_dst] + f_dst + dest_t_info.capo
                                        used_dest_strings.add(s_dst)
                                        dest_doc._set_note_pitch(
                                            new_n,
                                            m_dst,
                                            s_dst,
                                            f_dst,
                                            transpose_octave=dest_t_info.transpose_octave,
                                            transpose_chromatic=dest_t_info.transpose_chromatic,
                                            capo=dest_t_info.capo,
                                        )
                                    else:
                                        max_f_dst = max(22, dest_t_info.fret_count) - dest_t_info.capo
                                        min_f_dst = 1 if has_bend else 0
                                        best_sf: tuple[int, int] | None = None
                                        if 0 <= s_orig < len(dest_t_info.tuning) and s_orig not in used_dest_strings:
                                            f_same = sounding_m - dest_t_info.tuning[s_orig] - dest_t_info.capo
                                            if min_f_dst <= f_same <= max_f_dst:
                                                best_sf = (s_orig, f_same)
                                        if best_sf is None:
                                            cands_sf: list[tuple[tuple[int, int], int, int]] = []
                                            for s_i, om in enumerate(dest_t_info.tuning):
                                                if s_i in used_dest_strings:
                                                    continue
                                                f_i = sounding_m - om - dest_t_info.capo
                                                if min_f_dst <= f_i <= max_f_dst:
                                                    cands_sf.append(((abs(s_i - s_orig), abs(f_i - f_orig)), s_i, f_i))
                                            if cands_sf:
                                                cands_sf.sort(key=lambda it: it[0])
                                                best_sf = (cands_sf[0][1], cands_sf[0][2])
                                        if best_sf is not None:
                                            used_dest_strings.add(best_sf[0])
                                            dest_doc._set_note_pitch(
                                                new_n,
                                                sounding_m,
                                                best_sf[0],
                                                best_sf[1],
                                                transpose_octave=dest_t_info.transpose_octave,
                                                transpose_chromatic=dest_t_info.transpose_chromatic,
                                                capo=dest_t_info.capo,
                                            )
                            nnid = next_note_id
                            next_note_id += 1
                            new_n.attrib["id"] = str(nnid)
                            new_n.tail = "\n    "
                            notes_c.append(new_n)
                            dest_doc._notes_by_id[nnid] = new_n
                            new_nids.append(nnid)
                        n_el.text = " ".join(str(x) for x in new_nids)
                    new_b.tail = "\n    "
                    beats_c.append(new_b)
                    dest_doc._beats_by_id[nbid] = new_b
                    new_bids.append(nbid)
                b_el.text = " ".join(str(x) for x in new_bids)
            new_v.tail = "\n    "
            voices_c.append(new_v)
            dest_doc._voices_by_id[nvid] = new_v
            new_vids.append(nvid)
        voices_el.text = " ".join(str(x) for x in new_vids)

    new_bar.tail = "\n    "
    bars_c.append(new_bar)
    dest_doc._bars_by_id[new_bar_id] = new_bar
    dest_doc.record_allocated_id("bars", dest_doc._bars_by_id, new_bar_id)
    if next_voice_id > 0:
        dest_doc.record_allocated_id("voices", dest_doc._voices_by_id, next_voice_id - 1)
    if next_beat_id > 0:
        dest_doc.record_allocated_id("beats", dest_doc._beats_by_id, next_beat_id - 1)
    if next_note_id > 0:
        dest_doc.record_allocated_id("notes", dest_doc._notes_by_id, next_note_id - 1)

    dest_mb = (
        dest_doc._master_bars_els[bar_idx]
        if bar_idx < len(dest_doc._master_bars_els)
        else dest_doc.root.findall("MasterBars/MasterBar")[bar_idx]
    )
    m_bars_el = dest_mb.find("Bars")
    assert m_bars_el is not None and m_bars_el.text is not None
    m_bar_ids = [int(x) for x in m_bars_el.text.split()]
    m_bar_ids[dest_track_idx] = new_bar_id
    m_bars_el.text = " ".join(str(x) for x in m_bar_ids)
    dest_doc.invalidate_cache()


def _bar_articulation_score(notes: Sequence[NoteRecord]) -> int:
    return sum(
        (2 if (n.hopo_origin or n.hopo_destination) else 0)
        + (2 if n.slide_flags else 0)
        + (2 if n.has_bend else 0)
        + (1 if n.palm_muted else 0)
        for n in notes
    )


def condense_guitar_layers(
    doc: GPDocument,
    lead_track_idx: int,
    rhythm_track_idx: int,
    extra_track_indices: Sequence[int],
    *,
    original_master_doc: GPDocument | None = None,
    preserve_master_articulations: bool = True,
    lead_bar_rms_db: dict[int, float] | None = None,
    rhythm_bar_rms_db: dict[int, float] | None = None,
) -> CondenseReport:
    """Fold secondary guitar layers back into a clean 2-guitar `(lead, rhythm)` layout.

    For every active bar in each secondary track:
    - Drops bars that are strict subsets/duplicates of Lead or Rhythm.
    - Folds non-overlapping bars into whichever of Lead or Rhythm is empty (preferring
      Lead when both are empty, e.g. clean intros, and Rhythm when Lead holds the upper
      line of a twin-guitar harmony).
    - Drops remaining 3rd-guitar simultaneous studio overdubs so the result stays cleanly
      playable by 2 guitars.
    - Optionally preserves richer articulations (HOPOs, pull-offs, slides, bends) from
      `original_master_doc` on bars whose ordered MIDI pitch sequence matches identically.
    - Removes the consumed secondary track slots and sanitizes any cross-bar ties.
    """
    report = CondenseReport(lead_track_idx=lead_track_idx, rhythm_track_idx=rhythm_track_idx)
    extra_list = [idx for idx in dict.fromkeys(extra_track_indices) if idx not in (lead_track_idx, rhythm_track_idx)]

    lead_info = doc.get_track(lead_track_idx)
    rhy_info = doc.get_track(rhythm_track_idx)

    def notes_by_bar(d: GPDocument, tidx: int) -> dict[int, list[NoteRecord]]:
        by_b: dict[int, list[NoteRecord]] = defaultdict(list)
        for n in d.get_track_notes(tidx):
            if not n.muted:
                by_b[n.bar_index].append(n)
        return by_b

    single_target = lead_track_idx == rhythm_track_idx
    if extra_list:
        lead_by_bar = notes_by_bar(doc, lead_track_idx)
        rhy_by_bar = lead_by_bar if single_target else notes_by_bar(doc, rhythm_track_idx)
        orig_lead_by_bar = (
            notes_by_bar(original_master_doc, lead_track_idx)
            if original_master_doc is not None
            and original_master_doc.num_bars == doc.num_bars
            and lead_track_idx < len(original_master_doc.list_tracks())
            else {}
        )
        orig_rhy_by_bar = (
            notes_by_bar(original_master_doc, rhythm_track_idx)
            if original_master_doc is not None
            and original_master_doc.num_bars == doc.num_bars
            and rhythm_track_idx < len(original_master_doc.list_tracks())
            else {}
        )
        active_key_bars: set[int] = set()
        for t_info in doc.list_tracks():
            if t_info.is_keyboard:
                active_key_bars.update(notes_by_bar(doc, t_info.track_index).keys())
        master_mbs = doc.root.findall("MasterBars/MasterBar")

        for extra_idx in extra_list:
            extra_info = doc.get_track(extra_idx)
            extra_name_l = extra_info.name.lower()
            is_rhythm_extra = "rhythm" in extra_name_l or "rhy" in extra_name_l
            is_lead_extra = "lead" in extra_name_l or "solo" in extra_name_l
            extra_by_bar = notes_by_bar(doc, extra_idx)
            same_lead_tuning = (extra_info.tuning == lead_info.tuning and extra_info.capo == lead_info.capo)
            same_rhy_tuning = (extra_info.tuning == rhy_info.tuning and extra_info.capo == rhy_info.capo)

            for bar_idx in sorted(extra_by_bar.keys()):
                ex_notes = extra_by_bar[bar_idx]
                if not ex_notes:
                    continue
                l_notes = lead_by_bar.get(bar_idx, [])
                r_notes = rhy_by_bar.get(bar_idx, [])

                ex_midis = {n.midi for n in ex_notes}
                l_midis = {n.midi for n in l_notes}
                r_midis = {n.midi for n in r_notes}

                # 1. Drop pure duplicates / strict subsets of an already-active guitar track
                # (Keep genuine Rhythm unison chords/drones on empty Rhythm slots, while dropping
                # monophonic single-note lead-solo bleed from rhythm.gp's secondary track when Lead
                # already plays that exact >=3-PC monophonic solo!)
                l_beat_poly: dict[tuple[int, int, int], int] = defaultdict(int)
                for n in l_notes:
                    if not n.muted:
                        l_beat_poly[n.occurrence_key[:3]] += 1
                ex_pitched_poly: dict[tuple[int, int, int], int] = defaultdict(int)
                for n in ex_notes:
                    if not n.muted:
                        ex_pitched_poly[n.occurrence_key[:3]] += 1
                l_pcs = {n.midi % 12 for n in l_notes if not n.muted}
                ex_pitched_pcs = {n.midi % 12 for n in ex_notes if not n.muted}
                is_monophonic_lead_solo_bleed = (
                    bool(l_notes)
                    and len(l_notes) >= 4
                    and len(l_pcs) >= 3
                    and max(l_beat_poly.values(), default=0) == 1
                    and max(ex_pitched_poly.values(), default=0) == 1
                    and len(ex_notes) <= len(l_notes) + 2
                    and (
                        len(ex_pitched_pcs & l_pcs) / max(1, len(ex_pitched_pcs)) >= 0.75
                        or sum(1 for n in ex_notes if n.midi in l_midis) / max(1, len(ex_notes)) >= 0.75
                    )
                )
                filling_own_empty_rhythm = (
                    not single_target
                    and is_rhythm_extra
                    and not r_notes
                    and same_rhy_tuning
                    and not is_monophonic_lead_solo_bleed
                    and (rhythm_bar_rms_db is None or rhythm_bar_rms_db.get(bar_idx, 0.0) >= -30.0)
                )
                is_dup_rhy = bool(r_midis) and (ex_midis <= r_midis)
                is_dup_lead = is_monophonic_lead_solo_bleed or (
                    (not filling_own_empty_rhythm)
                    and bool(l_midis)
                    and (
                        (ex_midis <= l_midis)
                        or (bool(r_midis) and len(ex_midis & l_midis) / max(1, len(ex_midis)) >= 0.80)
                    )
                )
                # Also drop secondary-layer 4+ note block rhythm chords whose pitch classes
                # purely duplicate Rhythm during active Piano/Keys sections where Lead is empty.
                ex_beat_poly: dict[tuple[int, int, int], int] = defaultdict(int)
                for n in ex_notes:
                    ex_beat_poly[n.occurrence_key[:3]] += 1
                ex_pcs = {n.midi % 12 for n in ex_notes}
                r_pcs = {n.midi % 12 for n in r_notes if not n.muted}
                r_union_pcs = {n.midi % 12 for n in r_notes} | {
                    n.midi % 12 for n in orig_rhy_by_bar.get(bar_idx, [])
                }
                is_dup_keys_rhy_chord = (
                    not l_notes
                    and bool(r_notes)
                    and bar_idx in active_key_bars
                    and not orig_lead_by_bar.get(bar_idx)
                    and max(ex_beat_poly.values(), default=0) >= 4
                    and bool(r_union_pcs)
                    and (ex_pcs <= r_union_pcs)
                )
                l_db_here = lead_bar_rms_db.get(bar_idx, 0.0) if lead_bar_rms_db is not None else 0.0
                r_db_here = rhythm_bar_rms_db.get(bar_idx, 0.0) if rhythm_bar_rms_db is not None else 0.0
                pitched_ex_midis = [n.midi for n in ex_notes if not n.muted]
                eff_r_pcs = set(r_pcs)
                if (
                    extra_info.tuning
                    and rhy_info.tuning
                    and rhy_info.tuning[0] < extra_info.tuning[0]
                    and any(m < extra_info.tuning[0] for m in r_midis)
                ):
                    # Standard-E stem exports clamp sub-E2 Drop-D roots (D2=38/Eb2=39) onto open E2=40
                    eff_r_pcs.add(extra_info.tuning[0] % 12)
                is_low_rhythm_riff_bleed_on_lead = (
                    is_lead_extra
                    and not l_notes
                    and bool(r_notes)
                    and bool(pitched_ex_midis)
                    and not orig_lead_by_bar.get(bar_idx)
                    and lead_bar_rms_db is not None
                    and rhythm_bar_rms_db is not None
                    and l_db_here < -7.5
                    and r_db_here >= l_db_here + 2.0
                    and min(pitched_ex_midis) <= 50
                    and max(pitched_ex_midis) <= 58
                    and bool(eff_r_pcs)
                    and (len(ex_pitched_pcs & eff_r_pcs) / max(1, len(ex_pitched_pcs)) >= 0.75)
                )
                if is_dup_rhy or is_dup_lead or is_dup_keys_rhy_chord or is_low_rhythm_riff_bleed_on_lead:
                    report.dropped_duplicate_bars += 1
                    continue

                compat_lead_tuning = same_lead_tuning or (
                    len(extra_info.tuning) == len(lead_info.tuning)
                    and _notes_fit_track_tuning(ex_notes, lead_info)
                )
                compat_rhy_tuning = same_rhy_tuning or (
                    len(extra_info.tuning) == len(rhy_info.tuning)
                    and _notes_fit_track_tuning(ex_notes, rhy_info)
                )

                # 2. Fold non-overlapping bar respecting source-stem affinity and silent-stem guards
                dest_idx: int | None = None
                if is_rhythm_extra and not single_target:
                    if not r_notes and compat_rhy_tuning:
                        dest_idx = rhythm_track_idx
                        rhy_by_bar[bar_idx] = ex_notes
                        report.folded_to_rhythm_bars += 1
                        report.folded_rhythm_bar_indices.add(bar_idx)
                        if is_lead_extra:
                            report.cross_folded_rhythm_bar_indices.add(bar_idx)
                    elif not l_notes and compat_lead_tuning:
                        # Never cross-fold a Rhythm secondary layer onto a < -30 dB silent Lead bar
                        if lead_bar_rms_db is not None and lead_bar_rms_db.get(bar_idx, 0.0) < -30.0:
                            report.dropped_silent_lead_bars += 1
                            continue
                        dest_idx = lead_track_idx
                        lead_by_bar[bar_idx] = ex_notes
                        report.folded_to_lead_bars += 1
                        report.folded_lead_bar_indices.add(bar_idx)
                        report.cross_folded_lead_bar_indices.add(bar_idx)
                    else:
                        report.dropped_third_layer_bars += 1
                        continue
                else:
                    if not l_notes and compat_lead_tuning:
                        if (
                            bool(r_notes)
                            and lead_bar_rms_db is not None
                            and lead_bar_rms_db.get(bar_idx, 0.0) < -30.0
                            and not orig_lead_by_bar.get(bar_idx)
                        ):
                            report.dropped_silent_lead_bars += 1
                            continue
                        dest_idx = lead_track_idx
                        lead_by_bar[bar_idx] = ex_notes
                        report.folded_to_lead_bars += 1
                        report.folded_lead_bar_indices.add(bar_idx)
                        if not is_lead_extra and not single_target:
                            report.cross_folded_lead_bar_indices.add(bar_idx)
                    elif not r_notes and compat_rhy_tuning:
                        # Never cross-fold a Lead secondary layer onto a < -30 dB silent Rhythm bar
                        if (
                            is_lead_extra
                            and rhythm_bar_rms_db is not None
                            and rhythm_bar_rms_db.get(bar_idx, 0.0) < -30.0
                        ):
                            report.dropped_silent_rhythm_bars += 1
                            continue
                        dest_idx = rhythm_track_idx
                        rhy_by_bar[bar_idx] = ex_notes
                        report.folded_to_rhythm_bars += 1
                        report.folded_rhythm_bar_indices.add(bar_idx)
                        if is_lead_extra:
                            report.cross_folded_rhythm_bar_indices.add(bar_idx)
                    else:
                        # Both Lead and Rhythm already play distinct parts on this bar (3rd studio overdub)
                        report.dropped_third_layer_bars += 1
                        continue

                dest_same_tuning = (
                    same_lead_tuning if dest_idx == lead_track_idx else same_rhy_tuning
                )
                if dest_same_tuning:
                    # Transplant unique <Bar id> from extra_idx into dest_idx on MasterBar[bar_idx]
                    m_bars_el = master_mbs[bar_idx].find("Bars")
                    assert m_bars_el is not None and m_bars_el.text is not None
                    bar_ids = m_bars_el.text.split()
                    bar_ids[dest_idx] = bar_ids[extra_idx]
                    m_bars_el.text = " ".join(bar_ids)
                else:
                    _copy_single_bar_xml(doc, dest_idx, bar_idx, doc, extra_idx)
                    _retune_track_notes_to_track_tuning(doc, dest_idx, only_bar_indices={bar_idx})

        # Remove consumed extra tracks in descending index order so lower indices stay stable
        for extra_idx in sorted(extra_list, reverse=True):
            removed_name = remove_track(doc, extra_idx)
            report.removed_track_names.append(removed_name)
            if extra_idx < lead_track_idx:
                lead_track_idx -= 1
            if extra_idx < rhythm_track_idx:
                rhythm_track_idx -= 1

    report.lead_track_idx = lead_track_idx
    report.rhythm_track_idx = rhythm_track_idx

    # 3. Preserve richer original master articulations (e.g. 4h5 hammer-ons / 4p2 pull-offs)
    # whenever a bar's ordered MIDI pitch sequence is 100% identical to the original master bar.
    if preserve_master_articulations and original_master_doc is not None and original_master_doc.num_bars == doc.num_bars:
        orig_guitar_tracks = [
            t.track_index
            for t in original_master_doc.list_tracks()
            if t.is_fretted and "bass" not in t.instrument_type.lower()
        ]
        orig_by_track = {tidx: notes_by_bar(original_master_doc, tidx) for tidx in orig_guitar_tracks}

        for dest_idx in dict.fromkeys((lead_track_idx, rhythm_track_idx)):
            dest_info = doc.get_track(dest_idx)
            dest_by_bar = notes_by_bar(doc, dest_idx)
            # Check matching track index first, then other master guitar tracks with identical tuning
            cand_orig_tracks = [dest_idx] + [t for t in orig_guitar_tracks if t != dest_idx]
            for bar_idx, cur_notes in dest_by_bar.items():
                if not cur_notes:
                    continue
                cur_seq = [n.midi for n in cur_notes]
                cur_score = _bar_articulation_score(cur_notes)
                cur_bends = sum(1 for n in cur_notes if n.has_bend)

                best_src: tuple[int, int] | None = None
                for o_tidx in cand_orig_tracks:
                    if o_tidx not in orig_by_track:
                        continue
                    o_info = original_master_doc.get_track(o_tidx)
                    if o_info.tuning != dest_info.tuning or o_info.capo != dest_info.capo:
                        continue
                    o_notes = orig_by_track[o_tidx].get(bar_idx, [])
                    if not o_notes or [n.midi for n in o_notes] != cur_seq:
                        continue
                    o_score = _bar_articulation_score(o_notes)
                    o_bends = sum(1 for n in o_notes if n.has_bend)
                    # Never drop bends gained from per-stem refinement
                    if o_score > cur_score and o_bends >= cur_bends:
                        if best_src is None or o_score > best_src[0]:
                            best_src = (o_score, o_tidx)

                if best_src is not None:
                    _copy_single_bar_xml(doc, dest_idx, bar_idx, original_master_doc, best_src[1])
                    report.preserved_master_articulation_bars += 1

        doc._reindex()

    # 4. Guarantee tie consistency & MIDI invariance after bar folding
    for tidx in dict.fromkeys((lead_track_idx, rhythm_track_idx)):
        _sanitize_dangling_ties(doc, tidx)
        inv = doc.verify_tuning_midi_invariance(tidx)
        if inv:
            raise RuntimeError(f"Condensed track {tidx} failed tuning/MIDI invariance: {inv[:3]}")
        tie_err = doc.verify_tie_consistency(tidx)
        if tie_err:
            raise RuntimeError(f"Condensed track {tidx} failed tie consistency: {tie_err[:3]}")

    return report


def score_audit_report(report: AuditReport) -> float:
    """Compute a unified `[0..1]` audio-accuracy score from a solo-stem `AuditReport`.

    Combines waveform CQT chroma similarity (`0.55`), Basic Pitch Jaccard agreement (`0.30`),
    strong-bar coverage (`0.15`), minus penalties for flagged mismatch/missing bars (`0.15`),
    severe note-onset collapse on multi-attack bars (`0.10`), and over-transcribed
    "machine-gun chord chattering" on sustained waveform bars (`0.10`).
    """
    n_bars = max(1, report.num_bars)
    chromas = [b.chroma_sim for b in report.bars if b.chroma_sim is not None]
    mean_cqt = (sum(chromas) / len(chromas)) if chromas else report.mean_jaccard
    strong = sum(1 for b in report.bars if (b.chroma_sim or 0.0) >= 0.72 and not b.is_flagged)

    # Penalize bars where the stem audio has >= 4 distinct attacks (>= -16 dB)
    # but the tab collapsed the phrase down to sustained whole/half notes.
    collapse_deficits = [
        max(0.0, 1.0 - (b.tab_attack_count / max(1, b.audio_attack_count)))
        for b in report.bars
        if b.audio_attack_count >= 4 and (b.guitar_db is None or b.guitar_db >= -16.0)
    ]
    collapse_penalty = (sum(collapse_deficits) / n_bars) if collapse_deficits else 0.0

    # Penalize over-transcribed "machine-gun chord chattering" bars where a tab
    # re-triggers identical chords >= 6 times while the solo waveform shows sustained decay.
    chatter_excesses = [
        max(0.0, 1.0 - (b.waveform_attack_count / max(1, b.tab_attack_count)))
        for b in report.bars
        if b.waveform_attack_count is not None
        and b.tab_chord_attack_count >= 6
        and b.tab_repeat_chord_count >= 4
        and b.waveform_attack_count <= int(0.50 * b.tab_attack_count)
        and (b.guitar_db is None or b.guitar_db >= -16.0)
    ]
    chatter_penalty = (sum(chatter_excesses) / n_bars) if chatter_excesses else 0.0

    score = (
        0.55 * mean_cqt
        + 0.30 * report.mean_jaccard
        + 0.15 * (strong / n_bars)
        - 0.15 * (report.flagged_count / n_bars)
        - 0.10 * collapse_penalty
        - 0.10 * chatter_penalty
    )
    return round(float(score), 4)


def restore_track_from_master(
    doc: GPDocument,
    target_track_idx: int,
    original_master_doc: GPDocument,
    orig_track_idx: int,
) -> int:
    """Losslessly restore a track in `doc` back to `original_master_doc`'s version when Master scores higher."""
    _sync_track_tuning_properties(doc, target_track_idx, original_master_doc, orig_track_idx)
    return _exact_transplant_track(doc, target_track_idx, original_master_doc, orig_track_idx)


@dataclass(frozen=True)
class CrossTrackDuplicationStats:
    """Bar-level simultaneous pitch & onset duplication metrics between two guitar tracks."""

    duplicate_bars: int
    both_active_bars: int
    num_bars: int
    duplicate_bar_indices: tuple[int, ...] = ()

    @property
    def duplicate_ratio(self) -> float:
        return self.duplicate_bars / max(1, self.both_active_bars)


@dataclass(frozen=True)
class GuitarSelectBestDecision:
    """Result of paired + per-track override `--select-best` evaluation for Lead & Rhythm guitars."""

    mode: str  # "paired_stem" | "paired_master" | "hybrid_stem_lead_master_rhythm" | "hybrid_master_lead_stem_rhythm"
    kept_master_lead: bool
    kept_master_rhythm: bool
    paired_master_score: float
    paired_stem_score: float
    lead_master_score: float | None = None
    lead_stem_score: float | None = None
    rhythm_master_score: float | None = None
    rhythm_stem_score: float | None = None
    hybrid_duplication: CrossTrackDuplicationStats | None = None
    override_blocked_by_duplication: bool = False
    summary: str = ""


def measure_cross_track_duplication(
    doc_a: GPDocument,
    track_idx_a: int,
    doc_b: GPDocument,
    track_idx_b: int,
    *,
    ignore_bars_a: set[int] | frozenset[int] = frozenset(),
    ignore_bars_b: set[int] | frozenset[int] = frozenset(),
) -> CrossTrackDuplicationStats:
    """Measure simultaneous bar-level pitch + onset duplication between two guitar tracks.

    A bar where both tracks have non-muted notes is counted as a duplicate when:
    1. Rhythmic beat onsets overlap strongly (`onset_jaccard >= 0.65` at `0.01`-quarter precision), AND
    2. Either exact MIDI pitches overlap (`midi_jaccard >= 0.75`) or same-register pitch classes
       overlap (`pc_jaccard >= 0.85` with mean MIDI register separation `<= 4.5` semitones) —
       catching unison riff doubling and same-register chord doubling while allowing complementary
       octave harmonies, 3rd/6th twin leads, and low-rhythm + high-triad arrangements.
    """
    n_bars = min(doc_a.num_bars, doc_b.num_bars)
    if n_bars == 0 or doc_a.num_bars != doc_b.num_bars:
        return CrossTrackDuplicationStats(duplicate_bars=0, both_active_bars=0, num_bars=n_bars)

    def _active_beats_by_bar(
        doc: GPDocument,
        tidx: int,
        ignore_bars: set[int] | frozenset[int],
    ) -> dict[int, list[tuple[float, tuple[int, ...]]]]:
        out: dict[int, list[tuple[float, tuple[int, ...]]]] = defaultdict(list)
        cur_bar = -1
        cur_q = 0.0
        for bt in doc.get_track_beats(tidx):
            if bt.voice_slot != 0:
                continue
            if bt.bar_index != cur_bar:
                cur_bar = bt.bar_index
                cur_q = 0.0
            onset_q = round(cur_q, 2)
            cur_q += bt.duration_quarters
            if bt.bar_index in ignore_bars:
                continue
            midis = tuple(sorted(n.midi for n in bt.notes if not n.muted))
            if midis:
                out[bt.bar_index].append((onset_q, midis))
        return out

    bars_a = _active_beats_by_bar(doc_a, track_idx_a, ignore_bars_a)
    bars_b = _active_beats_by_bar(doc_b, track_idx_b, ignore_bars_b)

    both_active = 0
    dupe_indices: list[int] = []
    for b in range(n_bars):
        ba = bars_a.get(b)
        bb = bars_b.get(b)
        if not ba or not bb:
            continue
        both_active += 1
        onsets_a = {q for q, _ in ba}
        onsets_b = {q for q, _ in bb}
        onset_jacc = len(onsets_a & onsets_b) / max(1, len(onsets_a | onsets_b))
        if onset_jacc < 0.65:
            continue

        pitches_a = {m for _, ms in ba for m in ms}
        pitches_b = {m for _, ms in bb for m in ms}
        midi_jacc = len(pitches_a & pitches_b) / max(1, len(pitches_a | pitches_b))
        pcs_a = {m % 12 for m in pitches_a}
        pcs_b = {m % 12 for m in pitches_b}
        pc_jacc = len(pcs_a & pcs_b) / max(1, len(pcs_a | pcs_b))
        reg_diff = abs((sum(pitches_a) / len(pitches_a)) - (sum(pitches_b) / len(pitches_b)))
        if midi_jacc >= 0.75 or (pc_jacc >= 0.85 and reg_diff <= 4.5):
            dupe_indices.append(b)

    return CrossTrackDuplicationStats(
        duplicate_bars=len(dupe_indices),
        both_active_bars=both_active,
        num_bars=n_bars,
        duplicate_bar_indices=tuple(dupe_indices),
    )


def select_best_guitar_sources(
    merged_doc: GPDocument,
    master_doc: GPDocument,
    lead_track_idx: int | None,
    rhythm_track_idx: int | None,
    *,
    rep_master_lead: AuditReport | None = None,
    rep_stem_lead: AuditReport | None = None,
    rep_master_rhythm_pair: AuditReport | None = None,
    rep_stem_rhythm_pair: AuditReport | None = None,
    rep_master_rhythm_solo: AuditReport | None = None,
    rep_stem_rhythm_solo: AuditReport | None = None,
    cross_folded_lead_bars: set[int] | frozenset[int] = frozenset(),
    cross_folded_rhythm_bars: set[int] | frozenset[int] = frozenset(),
    paired_master_margin: float = 0.01,
    per_track_override_margin: float = 0.03,
    apply: bool = True,
) -> GuitarSelectBestDecision | None:
    """Select the highest-accuracy Lead + Rhythm guitar sources with a per-track override escape hatch.

    Default behavior evaluates `[Lead, Rhythm]` as a complementary pair (`paired_master_margin = 0.01`).
    When one guitar stem decisively beats Master (`>= +per_track_override_margin`, default `+0.03`) while
    the sibling guitar stem trails Master (`<= -per_track_override_margin`, default `-0.03`), activates an
    independent per-track hybrid override (keeping the winning Stem track and restoring only the losing
    track from Master) provided `measure_cross_track_duplication` confirms the hybrid pair does not
    introduce widespread cross-track pitch/onset duplication (`added_dupes >= 2` at `>= 14%` dual-bar
    duplication ratio, or `added_dupes >= max(8, 6% of num_bars)`).
    """
    n_merged = len(merged_doc.list_tracks())
    n_master = len(master_doc.list_tracks())
    max_t = min(n_merged, n_master)
    l_ok = lead_track_idx is not None and 0 <= lead_track_idx < max_t
    r_ok = (
        rhythm_track_idx is not None
        and 0 <= rhythm_track_idx < max_t
        and rhythm_track_idx != lead_track_idx
    )
    g_pair = [i for i, ok in ((lead_track_idx, l_ok), (rhythm_track_idx, r_ok)) if ok and i is not None]
    if not g_pair:
        return None

    lead_m = score_audit_report(rep_master_lead) if (l_ok and rep_master_lead is not None) else None
    lead_s = score_audit_report(rep_stem_lead) if (l_ok and rep_stem_lead is not None) else None
    rhy_solo_m = score_audit_report(rep_master_rhythm_solo) if (r_ok and rep_master_rhythm_solo is not None) else None
    rhy_solo_s = score_audit_report(rep_stem_rhythm_solo) if (r_ok and rep_stem_rhythm_solo is not None) else None
    rhy_pair_m = (
        score_audit_report(rep_master_rhythm_pair)
        if rep_master_rhythm_pair is not None
        else rhy_solo_m
    )
    rhy_pair_s = (
        score_audit_report(rep_stem_rhythm_pair)
        if rep_stem_rhythm_pair is not None
        else rhy_solo_s
    )

    m_scores: list[float] = []
    s_scores: list[float] = []
    if lead_m is not None and lead_s is not None:
        m_scores.append(lead_m)
        s_scores.append(lead_s)
    if rhy_pair_m is not None and rhy_pair_s is not None:
        m_scores.append(rhy_pair_m)
        s_scores.append(rhy_pair_s)
    if not m_scores:
        return None

    avg_m = round(sum(m_scores) / len(m_scores), 4)
    avg_s = round(sum(s_scores) / len(s_scores), 4)

    hybrid_dup: CrossTrackDuplicationStats | None = None
    override_blocked = False

    if (
        l_ok
        and r_ok
        and lead_track_idx is not None
        and rhythm_track_idx is not None
        and merged_doc.num_bars == master_doc.num_bars
        and lead_m is not None
        and lead_s is not None
        and rhy_solo_m is not None
        and rhy_solo_s is not None
    ):
        delta_lead = lead_s - lead_m
        delta_rhy = rhy_solo_s - rhy_solo_m
        want_stem_lead_master_rhy = (
            delta_lead >= per_track_override_margin and delta_rhy <= -per_track_override_margin
        )
        want_master_lead_stem_rhy = (
            delta_rhy >= per_track_override_margin and delta_lead <= -per_track_override_margin
        )

        if want_stem_lead_master_rhy or want_master_lead_stem_rhy:
            ss_dup = measure_cross_track_duplication(
                merged_doc, lead_track_idx, merged_doc, rhythm_track_idx
            )
            mm_dup = measure_cross_track_duplication(
                master_doc, lead_track_idx, master_doc, rhythm_track_idx
            )
            base_dupes = max(ss_dup.duplicate_bars, mm_dup.duplicate_bars)

            if want_stem_lead_master_rhy:
                master_rhy_active = {
                    n.bar_index for n in master_doc.get_track_notes(rhythm_track_idx) if not n.muted
                }
                stale_cross_folds = set(cross_folded_lead_bars) & master_rhy_active
                hybrid_dup = measure_cross_track_duplication(
                    merged_doc,
                    lead_track_idx,
                    master_doc,
                    rhythm_track_idx,
                    ignore_bars_a=stale_cross_folds,
                )
            else:
                master_lead_active = {
                    n.bar_index for n in master_doc.get_track_notes(lead_track_idx) if not n.muted
                }
                stale_cross_folds = set(cross_folded_rhythm_bars) & master_lead_active
                hybrid_dup = measure_cross_track_duplication(
                    master_doc,
                    lead_track_idx,
                    merged_doc,
                    rhythm_track_idx,
                    ignore_bars_b=stale_cross_folds,
                )

            added_dupes = max(0, hybrid_dup.duplicate_bars - base_dupes)
            override_blocked = (
                (added_dupes >= 2 and hybrid_dup.duplicate_ratio >= 0.14)
                or added_dupes >= max(8, int(0.06 * max(1, hybrid_dup.num_bars)))
            )

            if not override_blocked:
                if want_stem_lead_master_rhy:
                    if apply:
                        restore_track_from_master(
                            merged_doc, rhythm_track_idx, master_doc, rhythm_track_idx
                        )
                        if stale_cross_folds:
                            bar_q_map = {
                                b.bar_index: b.quarter_length for b in merged_doc.get_master_bars()
                            }
                            for bi in sorted(stale_cross_folds):
                                _replace_bar_with_empty_rest(
                                    merged_doc, lead_track_idx, bi, bar_q_map.get(bi, 4.0)
                                )
                            merged_doc._reindex()
                            _sanitize_dangling_ties(merged_doc, lead_track_idx)
                        _sanitize_dangling_ties(merged_doc, rhythm_track_idx)
                    return GuitarSelectBestDecision(
                        mode="hybrid_stem_lead_master_rhythm",
                        kept_master_lead=False,
                        kept_master_rhythm=True,
                        paired_master_score=avg_m,
                        paired_stem_score=avg_s,
                        lead_master_score=lead_m,
                        lead_stem_score=lead_s,
                        rhythm_master_score=rhy_solo_m,
                        rhythm_stem_score=rhy_solo_s,
                        hybrid_duplication=hybrid_dup,
                        override_blocked_by_duplication=False,
                        summary=(
                            f"Guitars {g_pair} per-track override: "
                            f"T{lead_track_idx} (lead) kept Stem ({lead_s:.3f} > Master {lead_m:.3f}), "
                            f"T{rhythm_track_idx} (rhythm) kept Master ({rhy_solo_m:.3f} > Stem {rhy_solo_s:.3f})"
                        ),
                    )

                if apply:
                    restore_track_from_master(
                        merged_doc, lead_track_idx, master_doc, lead_track_idx
                    )
                    if stale_cross_folds:
                        bar_q_map = {
                            b.bar_index: b.quarter_length for b in merged_doc.get_master_bars()
                        }
                        for bi in sorted(stale_cross_folds):
                            _replace_bar_with_empty_rest(
                                merged_doc, rhythm_track_idx, bi, bar_q_map.get(bi, 4.0)
                            )
                        merged_doc._reindex()
                        _sanitize_dangling_ties(merged_doc, rhythm_track_idx)
                    _sanitize_dangling_ties(merged_doc, lead_track_idx)
                return GuitarSelectBestDecision(
                    mode="hybrid_master_lead_stem_rhythm",
                    kept_master_lead=True,
                    kept_master_rhythm=False,
                    paired_master_score=avg_m,
                    paired_stem_score=avg_s,
                    lead_master_score=lead_m,
                    lead_stem_score=lead_s,
                    rhythm_master_score=rhy_solo_m,
                    rhythm_stem_score=rhy_solo_s,
                    hybrid_duplication=hybrid_dup,
                    override_blocked_by_duplication=False,
                    summary=(
                        f"Guitars {g_pair} per-track override: "
                        f"T{lead_track_idx} (lead) kept Master ({lead_m:.3f} > Stem {lead_s:.3f}), "
                        f"T{rhythm_track_idx} (rhythm) kept Stem ({rhy_solo_s:.3f} > Master {rhy_solo_m:.3f})"
                    ),
                )

    blocked_note = (
        f" [per-track override skipped: {hybrid_dup.duplicate_bars}/{hybrid_dup.both_active_bars} cross-track duplicate bars]"
        if (override_blocked and hybrid_dup is not None)
        else ""
    )
    if avg_m > avg_s + paired_master_margin:
        if apply:
            for gi in g_pair:
                restore_track_from_master(merged_doc, gi, master_doc, gi)
        return GuitarSelectBestDecision(
            mode="paired_master",
            kept_master_lead=True,
            kept_master_rhythm=True,
            paired_master_score=avg_m,
            paired_stem_score=avg_s,
            lead_master_score=lead_m,
            lead_stem_score=lead_s,
            rhythm_master_score=rhy_solo_m,
            rhythm_stem_score=rhy_solo_s,
            hybrid_duplication=hybrid_dup,
            override_blocked_by_duplication=override_blocked,
            summary=f"Guitars {g_pair}: kept Master ({avg_m:.3f} > Stem {avg_s:.3f}){blocked_note}",
        )

    return GuitarSelectBestDecision(
        mode="paired_stem",
        kept_master_lead=False,
        kept_master_rhythm=False,
        paired_master_score=avg_m,
        paired_stem_score=avg_s,
        lead_master_score=lead_m,
        lead_stem_score=lead_s,
        rhythm_master_score=rhy_solo_m,
        rhythm_stem_score=rhy_solo_s,
        hybrid_duplication=hybrid_dup,
        override_blocked_by_duplication=override_blocked,
        summary=f"Guitars {g_pair}: kept Stem ({avg_s:.3f} >= Master {avg_m:.3f}){blocked_note}",
    )


def strip_silent_stem_drum_bleed(
    doc: GPDocument,
    target_track_idx: int,
    stem_audit_report: AuditReport,
    *,
    skip_bar_indices: set[int] | None = None,
) -> list[int]:
    """Clear `-6 dB` drum-anchor pitch hallucinations (e.g. `E4` snare or `D5` chug loops) on solo-WAV stem bars.

    1. Clears bars on `target_track_idx` (excluding `skip_bar_indices`) where the drumless solo WAV is
       silent (`guitar_db < -30 dB`) and the bar is flagged `silent_audio_active_tab`, `< -36 dB`, or
       has weak chroma (`< 0.55`).
    2. When cleared silent bars establish an autoregressive 1-pitch-class monotone drone (`>= 3` bars,
       e.g. `E4` snare loop) or 2-pitch-class power-chord chug loop (`>= 6` bars, e.g. `D3+A3` kick+snare
       loop), also clears remaining active continuation bars carrying that exact pitch-class set when
       solo audio confirms a mismatch (`0.0` Jaccard with `< 0.38` CQT, or `<= 0.20` Jaccard with
       `< 0.38` CQT after `>= 10` cleared silent loop bars).
    """
    skip_set = skip_bar_indices or set()
    bar_q_map = {b.bar_index: b.quarter_length for b in doc.get_master_bars()}
    pitched_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
    for n in doc.get_track_notes(target_track_idx):
        if not n.muted:
            pitched_by_bar[n.bar_index].append(n)

    stem_bars = {b.bar_index: b for b in stem_audit_report.bars}
    cleared: list[int] = []
    silent_loop_pc_counts: Counter[frozenset[int]] = Counter()
    silent_loop_note_totals: Counter[frozenset[int]] = Counter()

    for bar_idx, notes in sorted(pitched_by_bar.items()):
        if bar_idx in skip_set or not notes:
            continue
        sb = stem_bars.get(bar_idx)
        if sb is None or sb.guitar_db is None:
            continue
        c_sim = sb.chroma_sim if sb.chroma_sim is not None else sb.jaccard
        if sb.guitar_db < -30.0 and (
            "silent_audio_active_tab" in sb.flags or sb.guitar_db < -36.0 or c_sim < 0.55
        ):
            _replace_bar_with_empty_rest(doc, target_track_idx, bar_idx, bar_q_map.get(bar_idx, 4.0))
            cleared.append(bar_idx)
            pcs = frozenset(n.midi % 12 for n in notes)
            if 1 <= len(pcs) <= 2:
                silent_loop_pc_counts[pcs] += 1
                silent_loop_note_totals[pcs] += len(notes)

    drone_pc_sets = {
        pcs
        for pcs, cnt in silent_loop_pc_counts.items()
        if (len(pcs) == 1 and cnt >= 3)
        or (len(pcs) == 2 and (cnt >= 6 or (cnt >= 4 and silent_loop_note_totals[pcs] >= 64)))
    }
    if drone_pc_sets:
        cleared_set = set(cleared)
        for bar_idx, notes in sorted(pitched_by_bar.items()):
            if bar_idx in skip_set or bar_idx in cleared_set or not notes:
                continue
            pcs = frozenset(n.midi % 12 for n in notes)
            if pcs not in drone_pc_sets:
                continue
            sb = stem_bars.get(bar_idx)
            if sb is None:
                continue
            c_sim = sb.chroma_sim if sb.chroma_sim is not None else sb.jaccard
            is_silent_drone_tail = sb.guitar_db is not None and (
                sb.guitar_db < -30.0 or (sb.guitar_db < -24.0 and sb.jaccard == 0.0 and c_sim < 0.35)
            )
            is_active_drone_mismatch = (
                sb.jaccard == 0.0
                and (c_sim < 0.38 or (c_sim < 0.45 and (sb.guitar_db is None or sb.guitar_db < -18.0)))
            ) or (
                len(pcs) == 2
                and silent_loop_pc_counts[pcs] >= 10
                and sb.jaccard <= 0.20
                and c_sim < 0.38
            )
            if is_silent_drone_tail or is_active_drone_mismatch:
                _replace_bar_with_empty_rest(doc, target_track_idx, bar_idx, bar_q_map.get(bar_idx, 4.0))
                cleared.append(bar_idx)

    if cleared:
        cleared.sort()
        doc._reindex()
        _sanitize_dangling_ties(doc, target_track_idx)
        inv = doc.verify_tuning_midi_invariance(target_track_idx)
        if inv:
            raise RuntimeError(f"Stem drum-bleed cleanup track {target_track_idx} failed tuning/MIDI invariance: {inv[:3]}")
        tie_err = doc.verify_tie_consistency(target_track_idx)
        if tie_err:
            raise RuntimeError(f"Stem drum-bleed cleanup track {target_track_idx} failed tie consistency: {tie_err[:3]}")

    return cleared


def recover_empty_bars_from_master(
    doc: GPDocument,
    target_track_idx: int,
    original_master_doc: GPDocument,
    orig_track_idx: int,
    stem_audit_report: AuditReport,
    master_audit_report: AuditReport,
    *,
    skip_bar_indices: set[int] | None = None,
    min_master_chroma: float = 0.65,
    recover_degraded: bool = True,
) -> list[int]:
    """Recover dropout, onset-collapsed, chord-chattering, or `pitch_mismatch` bars from
    `original_master_doc` whenever solo-stem audio confirms Master is decisively more accurate.

    Recovers bars (not in `skip_bar_indices`) where `original_master_doc` has active notes
    with matching tuning/capo, is unflagged, and satisfies one of:
    1. **Empty stem dropout:** `doc` has 0 non-muted notes and solo audio flagged
       `empty_tab_active_audio` (or final resolving chord bar immediately after a recovered
       truncated ending bar), with Master `chroma_sim >= min_master_chroma`.
    2. **Severe onset-density collapse (`recover_degraded=True`):** solo audio is active
       (`guitar_db >= -16 dB`, `audio_attack_count >= 5`), Master has `>= 4` attacks and
       `>= stem_attacks + 3` with `stem_attacks <= 40%` of Master's attacks (e.g. an 8-note
       arpeggio collapsed to 2 half notes), and Master `chroma_sim >= 0.78`.
    3. **Active `pitch_mismatch` (`recover_degraded=True`):** solo audio is active
       (`guitar_db >= -16 dB`), Stem is flagged `pitch_mismatch`, and Master scores
       `chroma_sim >= 0.80` beating Stem by `>= +0.22` CQT.
    4. **Over-transcribed "machine-gun chord chattering" (`recover_degraded=True`):** solo audio
       is active (`guitar_db >= -16 dB`), Stem re-triggers chords `>= 6` times (`>= 4` consecutive
       identical chord repeats and `>= 3x` Master's rhythmic attack density), yet solo waveform
       transient analysis shows sustained decay (`waveform_attack_count <= 50%` of Stem attacks
       and `<= master_attacks + 3`) and Master scores `chroma_sim >= 0.80`.
    """
    if doc.num_bars != original_master_doc.num_bars:
        return []

    tgt_info = doc.get_track(target_track_idx)
    orig_info = original_master_doc.get_track(orig_track_idx)
    if len(tgt_info.tuning) != len(orig_info.tuning) or tgt_info.capo != orig_info.capo:
        return []
    same_exact_tuning = tgt_info.tuning == orig_info.tuning

    is_bass_target = "bass" in tgt_info.instrument_type.lower() or "bass" in tgt_info.name.lower()
    skip_set = skip_bar_indices or set()
    tgt_active_bars = {n.bar_index for n in doc.get_track_notes(target_track_idx) if not n.muted}
    orig_notes_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
    for n in original_master_doc.get_track_notes(orig_track_idx):
        if not n.muted:
            orig_notes_by_bar[n.bar_index].append(n)
    orig_active_bars = set(orig_notes_by_bar.keys())

    stem_bars = {b.bar_index: b for b in stem_audit_report.bars}
    master_bars = {b.bar_index: b for b in master_audit_report.bars}

    recovered: list[int] = []
    last_bar_idx = doc.num_bars - 1

    for bar_idx in range(doc.num_bars):
        if bar_idx in skip_set or bar_idx not in orig_active_bars:
            continue
        sb = stem_bars.get(bar_idx)
        mb = master_bars.get(bar_idx)
        if sb is None or mb is None or mb.is_flagged:
            continue

        m_score = mb.chroma_sim if mb.chroma_sim is not None else mb.jaccard
        s_score = sb.chroma_sim if sb.chroma_sim is not None else sb.jaccard
        is_loud_audio = sb.guitar_db is None or sb.guitar_db >= -16.0

        if not is_bass_target:
            m_midis = [n.midi for n in orig_notes_by_bar.get(bar_idx, [])]
            if (
                len(m_midis) >= 8
                and len(set(m_midis)) == 1
                and max(m_midis) <= 46
                and mb.tab_attack_count >= 3 * max(1, sb.audio_attack_count)
            ):
                continue

        if bar_idx not in tgt_active_bars:
            is_dropout = "empty_tab_active_audio" in sb.flags and m_score >= min_master_chroma
            is_truncated_final_chord = (
                bar_idx == last_bar_idx
                and (last_bar_idx - 1) in recovered
                and m_score >= 0.65
                and mb.jaccard >= 0.40
            )
            # Also catch active loud pickup bars where Stem has 0 notes even if Basic Pitch
            # missed the empty flag threshold while Master has >= 3 attacks and CQT >= 0.85
            is_loud_unflagged_dropout = (
                recover_degraded
                and sb.guitar_db is not None
                and (
                    (
                        sb.guitar_db >= -12.0
                        and sb.audio_attack_count >= 4
                        and mb.tab_attack_count >= 3
                        and m_score >= 0.85
                    )
                    or (
                        sb.guitar_db >= -22.5
                        and sb.audio_attack_count >= 3
                        and mb.tab_attack_count >= 2
                        and m_score >= 0.84
                        and mb.jaccard >= 0.75
                    )
                )
            )
            should_recover = is_dropout or is_truncated_final_chord or is_loud_unflagged_dropout
        elif recover_degraded and (is_loud_audio or (sb.guitar_db is not None and sb.guitar_db >= -24.0)):
            is_onset_collapse = (
                is_loud_audio
                and sb.guitar_db is not None
                and sb.audio_attack_count >= 5
                and mb.tab_attack_count >= 4
                and (mb.tab_attack_count - sb.tab_attack_count) >= 3
                and sb.tab_attack_count <= int(0.40 * mb.tab_attack_count)
                and m_score >= 0.78
            )
            is_pitch_mismatch_win = (
                (
                    is_loud_audio
                    and "pitch_mismatch" in sb.flags
                    and m_score >= 0.75
                    and (m_score - s_score) >= 0.22
                )
                or (
                    is_loud_audio
                    and "pitch_mismatch" in sb.flags
                    and m_score >= 0.74
                    and mb.jaccard >= 0.75
                    and (m_score - s_score) >= 0.30
                )
                or (
                    sb.jaccard == 0.0
                    and s_score < 0.35
                    and m_score >= 0.80
                    and (m_score - s_score) >= 0.45
                )
                or (
                    is_loud_audio
                    and "pitch_mismatch" in sb.flags
                    and sb.jaccard == 0.0
                    and s_score < 0.30
                    and m_score >= 0.65
                    and mb.jaccard >= 0.25
                    and (m_score - s_score) >= 0.38
                )
                or (
                    is_loud_audio
                    and len(sb.tab_pitch_classes) <= 2
                    and len(mb.tab_pitch_classes) >= 4
                    and s_score < 0.60
                    and m_score >= 0.88
                    and mb.jaccard >= 0.75
                    and (m_score - s_score) >= 0.35
                )
            )
            eff_m_attacks = max(1, mb.tab_attack_count + mb.tab_muted_attack_count)
            is_chord_chattering = (
                is_loud_audio
                and sb.tab_chord_attack_count >= 6
                and sb.tab_repeat_chord_count >= 4
                and sb.tab_attack_count >= 3 * eff_m_attacks
                and (sb.tab_attack_count - eff_m_attacks) >= 4
                and sb.waveform_attack_count is not None
                and sb.waveform_attack_count <= int(0.50 * sb.tab_attack_count)
                and sb.waveform_attack_count <= eff_m_attacks + 3
                and m_score >= 0.80
            )
            should_recover = is_onset_collapse or is_pitch_mismatch_win or is_chord_chattering
        else:
            should_recover = False

        if should_recover and (same_exact_tuning or _notes_fit_track_tuning(orig_notes_by_bar.get(bar_idx, []), tgt_info)):
            _copy_single_bar_xml(doc, target_track_idx, bar_idx, original_master_doc, orig_track_idx)
            recovered.append(bar_idx)

    if recovered:
        doc._reindex()
        if not same_exact_tuning:
            _retune_track_notes_to_track_tuning(doc, target_track_idx, only_bar_indices=set(recovered))
        _sanitize_dangling_ties(doc, target_track_idx)
        inv = doc.verify_tuning_midi_invariance(target_track_idx)
        if inv:
            raise RuntimeError(f"Recovered track {target_track_idx} failed tuning/MIDI invariance: {inv[:3]}")
        tie_err = doc.verify_tie_consistency(target_track_idx)
        if tie_err:
            raise RuntimeError(f"Recovered track {target_track_idx} failed tie consistency: {tie_err[:3]}")

    return recovered


@dataclass
class SingleGuitarContinuityReport:
    """Summary of single-guitar track consolidation during 1-guitar + keys sections."""

    lead_track_idx: int
    rhythm_track_idx: int
    key_track_indices: list[int] = field(default_factory=list)
    consolidated_phrases: int = 0
    moved_lead_to_rhythm_bars: list[int] = field(default_factory=list)
    moved_rhythm_to_lead_bars: list[int] = field(default_factory=list)

    @property
    def total_moved_bars(self) -> int:
        return len(self.moved_lead_to_rhythm_bars) + len(self.moved_rhythm_to_lead_bars)


def _replace_bar_with_empty_rest(
    doc: GPDocument,
    track_idx: int,
    bar_idx: int,
    bar_quarters: float,
) -> int:
    """Allocate a fresh, globally unique rest-only `<Bar>`/`<Voice>`/`<Beat>` at `(track_idx, bar_idx)`."""
    bars_c = doc.root.find("Bars")
    voices_c = doc.root.find("Voices")
    beats_c = doc.root.find("Beats")
    assert bars_c is not None and voices_c is not None and beats_c is not None

    mb = (
        doc._master_bars_els[bar_idx]
        if bar_idx < len(doc._master_bars_els)
        else doc.root.findall("MasterBars/MasterBar")[bar_idx]
    )
    m_bars_el = mb.find("Bars")
    assert m_bars_el is not None and m_bars_el.text is not None
    m_bar_ids = [int(x) for x in m_bars_el.text.split()]

    old_bar_el = doc._bars_by_id.get(m_bar_ids[track_idx])
    clef = "G2"
    if old_bar_el is not None and (old_bar_el.findtext("Clef") or "").strip():
        clef = (old_bar_el.findtext("Clef") or "G2").strip()

    valid_chunks = (4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25)
    chunks: list[float] = []
    rem = max(0.25, bar_quarters)
    while rem > 1e-4:
        ch = next((c for c in valid_chunks if c <= rem + 1e-4), 0.25)
        chunks.append(ch)
        rem -= ch

    next_beat_id = doc.next_free_id("beats", doc._beats_by_id)
    next_voice_id = doc.next_free_id("voices", doc._voices_by_id)
    next_bar_id = doc.next_free_id("bars", doc._bars_by_id)

    beat_ids: list[int] = []
    for ch_q in chunks:
        rid = doc._get_or_create_rhythm(ch_q)
        bid = next_beat_id
        next_beat_id += 1
        beat_el = etree.SubElement(beats_c, "Beat", id=str(bid))
        etree.SubElement(beat_el, "Rhythm", ref=str(rid))
        b_props = etree.SubElement(beat_el, "Properties")
        for pname in ("PrimaryPickupVolume", "PrimaryPickupTone"):
            bp = etree.SubElement(b_props, "Property", name=pname)
            bf = etree.SubElement(bp, "Float")
            bf.text = "0.500000"
        d_el = etree.SubElement(beat_el, "Dynamic")
        d_el.text = "F"
        beat_el.tail = "\n    "
        doc._beats_by_id[bid] = beat_el
        doc.record_allocated_id("beats", doc._beats_by_id, bid)
        beat_ids.append(bid)

    vid = next_voice_id
    v_el = etree.SubElement(voices_c, "Voice", id=str(vid))
    b_list_el = etree.SubElement(v_el, "Beats")
    b_list_el.text = " ".join(str(x) for x in beat_ids)
    v_el.tail = "\n    "
    doc._voices_by_id[vid] = v_el
    doc.record_allocated_id("voices", doc._voices_by_id, vid)

    bar_id = next_bar_id
    bar_el = etree.SubElement(bars_c, "Bar", id=str(bar_id))
    clef_el = etree.SubElement(bar_el, "Clef")
    clef_el.text = clef
    v_list_el = etree.SubElement(bar_el, "Voices")
    v_list_el.text = f"{vid} -1 -1 -1"
    bar_el.tail = "\n    "
    doc._bars_by_id[bar_id] = bar_el
    doc.record_allocated_id("bars", doc._bars_by_id, bar_id)

    m_bar_ids[track_idx] = bar_id
    m_bars_el.text = " ".join(str(x) for x in m_bar_ids)
    doc.invalidate_cache()
    return bar_id


def _move_single_bar_between_tracks(
    doc: GPDocument,
    src_track_idx: int,
    dest_track_idx: int,
    bar_idx: int,
    bar_quarters: float,
) -> None:
    """Losslessly relocate `bar_idx` from `src_track_idx` to an empty `dest_track_idx` slot."""
    src_info = doc.get_track(src_track_idx)
    dest_info = doc.get_track(dest_track_idx)
    master_mbs = doc.root.findall("MasterBars/MasterBar")
    mb = master_mbs[bar_idx]
    old_dest_bar_id = int((mb.findtext("Bars") or "").split()[dest_track_idx])
    old_dest_bar_el = doc._bars_by_id.get(old_dest_bar_id)
    dest_clef = (old_dest_bar_el.findtext("Clef") or "").strip() if old_dest_bar_el is not None else ""

    _copy_single_bar_xml(doc, dest_track_idx, bar_idx, doc, src_track_idx)

    new_dest_bar_id = int((mb.findtext("Bars") or "").split()[dest_track_idx])
    new_dest_bar_el = doc._bars_by_id[new_dest_bar_id]
    if dest_clef:
        clef_el = new_dest_bar_el.find("Clef")
        if clef_el is None:
            clef_el = etree.SubElement(new_dest_bar_el, "Clef")
        clef_el.text = dest_clef

    if (
        src_info.transpose_octave != dest_info.transpose_octave
        or src_info.transpose_chromatic != dest_info.transpose_chromatic
    ):
        for v_tok in (new_dest_bar_el.findtext("Voices") or "").split():
            vid = int(v_tok)
            if vid < 0:
                continue
            v_el = doc._voices_by_id.get(vid)
            if v_el is None:
                continue
            for b_tok in (v_el.findtext("Beats") or "").split():
                b_el = doc._beats_by_id.get(int(b_tok))
                if b_el is None:
                    continue
                for n_tok in (b_el.findtext("Notes") or "").split():
                    n_el = doc._notes_by_id.get(int(n_tok))
                    if n_el is None:
                        continue
                    s_el = n_el.find("Properties/Property[@name='String']/String")
                    f_el = n_el.find("Properties/Property[@name='Fret']/Fret")
                    m_el = n_el.find("Properties/Property[@name='Midi']/Number")
                    if s_el is not None and f_el is not None and m_el is not None:
                        s_v = int((s_el.text or "0").strip())
                        f_v = int((f_el.text or "0").strip())
                        raw_m = int((m_el.text or "0").strip())
                        sounding_m = doc.resolve_sounding_midi(
                            raw_m, s_v, f_v, dest_info.tuning, dest_info.capo
                        )
                        doc._set_note_pitch(
                            n_el,
                            sounding_m,
                            s_v,
                            f_v,
                            transpose_octave=dest_info.transpose_octave,
                            transpose_chromatic=dest_info.transpose_chromatic,
                            capo=dest_info.capo,
                        )

    _replace_bar_with_empty_rest(doc, src_track_idx, bar_idx, bar_quarters)


def consolidate_single_guitar_keys_phrases(
    doc: GPDocument,
    lead_track_idx: int,
    rhythm_track_idx: int,
    *,
    min_phrase_bars: int = 4,
    min_keys_coverage: float = 0.50,
    max_rest_gap_bars: int = 3,
) -> SingleGuitarContinuityReport:
    """Prevent Lead <-> Rhythm ping-pong during 1-guitar + Piano/Keys sections.

    In bands where the second guitarist switches to Piano/Organ/Synth (e.g. Goose, Aqueous),
    stem separation often splits a single continuous guitar performance across `Lead` and
    `Rhythm` on mutually-exclusive bars. When Piano/Keys tracks are active across a multi-bar
    non-overlapping guitar phrase (`min_phrase_bars`, `>= min_keys_coverage`), this pass
    consolidates the ping-ponging bars onto the dominant guitar track (`Lead` or `Rhythm`)
    while protecting genuine simultaneous 2-guitar polyphony (`'B'` bars), cross-bar ties,
    muted rhythm scratches, and short `<= 2`-bar solo tails/pickups bordering 2-guitar sections.
    """
    tracks = doc.list_tracks()
    key_indices = [t.track_index for t in tracks if t.is_keyboard]
    report = SingleGuitarContinuityReport(
        lead_track_idx=lead_track_idx,
        rhythm_track_idx=rhythm_track_idx,
        key_track_indices=key_indices,
    )
    if (
        not key_indices
        or lead_track_idx == rhythm_track_idx
        or lead_track_idx < 0
        or rhythm_track_idx < 0
        or lead_track_idx >= len(tracks)
        or rhythm_track_idx >= len(tracks)
        or doc.num_bars < min_phrase_bars
    ):
        return report

    lead_info = tracks[lead_track_idx]
    rhy_info = tracks[rhythm_track_idx]
    if (
        not lead_info.is_fretted
        or not rhy_info.is_fretted
        or "bass" in lead_info.instrument_type.lower()
        or "bass" in rhy_info.instrument_type.lower()
        or lead_info.tuning != rhy_info.tuning
        or lead_info.capo != rhy_info.capo
    ):
        return report

    num_bars = doc.num_bars
    bar_q_map = {b.bar_index: b.quarter_length for b in doc.get_master_bars()}

    # Count all notes (including muted scratches so dead-note bars are never treated as empty)
    lead_all_cnt: dict[int, int] = defaultdict(int)
    lead_pitched_cnt: dict[int, int] = defaultdict(int)
    for n in doc.get_track_notes(lead_track_idx):
        lead_all_cnt[n.bar_index] += 1
        if not n.muted:
            lead_pitched_cnt[n.bar_index] += 1

    rhy_all_cnt: dict[int, int] = defaultdict(int)
    rhy_pitched_cnt: dict[int, int] = defaultdict(int)
    for n in doc.get_track_notes(rhythm_track_idx):
        rhy_all_cnt[n.bar_index] += 1
        if not n.muted:
            rhy_pitched_cnt[n.bar_index] += 1

    keys_active: set[int] = set()
    for kt in key_indices:
        for n in doc.get_track_notes(kt):
            if not n.muted:
                keys_active.add(n.bar_index)
    if not keys_active:
        return report

    def cross_bar_ties(tidx: int) -> tuple[set[int], set[int]]:
        """Return `(tied_from_prev_bars, tied_to_next_bars)` for verified cross-bar ties on `tidx`."""
        by_bv: dict[tuple[int, int], list] = defaultdict(list)
        for bt in doc.get_track_beats(tidx, include_rests=True):
            by_bv[(bt.bar_index, bt.voice_slot)].append(bt)
        tied_in: set[int] = set()
        tied_out: set[int] = set()
        for (b_idx, v_slot), b_list in by_bv.items():
            if not b_list or b_idx <= 0:
                continue
            dest_midis = {n.midi for n in b_list[0].notes if n.tie_destination}
            if not dest_midis:
                continue
            prev_list = by_bv.get((b_idx - 1, v_slot), [])
            if prev_list and any(n.tie_origin and n.midi in dest_midis for n in prev_list[-1].notes):
                tied_in.add(b_idx)
                tied_out.add(b_idx - 1)
        return tied_in, tied_out

    lead_tied_in, lead_tied_out = cross_bar_ties(lead_track_idx)
    rhy_tied_in, rhy_tied_out = cross_bar_ties(rhythm_track_idx)

    state: list[str] = []
    for b in range(num_bars):
        hl = lead_all_cnt[b] > 0
        hr = rhy_all_cnt[b] > 0
        state.append("B" if (hl and hr) else ("L" if hl else ("R" if hr else ".")))

    # 1. Extract maximal contiguous non-'B' windows and trim cross-bar ties connected to 'B' neighbors
    non_b_windows: list[tuple[int, int]] = []
    i = 0
    while i < num_bars:
        if state[i] == "B":
            i += 1
            continue
        j = i
        while j < num_bars and state[j] != "B":
            j += 1
        w0, w1 = i, j - 1
        if w0 > 0 and state[w0 - 1] == "B":
            while w0 <= w1 and (
                (state[w0] == "L" and w0 in lead_tied_in)
                or (state[w0] == "R" and w0 in rhy_tied_in)
            ):
                w0 += 1
        if w1 + 1 < num_bars and state[w1 + 1] == "B":
            while w0 <= w1 and (
                (state[w1] == "L" and w1 in lead_tied_out)
                or (state[w1] == "R" and w1 in rhy_tied_out)
            ):
                w1 -= 1
        if w0 <= w1:
            non_b_windows.append((w0, w1))
        i = j

    # 2. Split windows across long multi-bar guitar silences (> max_rest_gap_bars)
    candidate_phrases: list[tuple[int, int]] = []
    for w0, w1 in non_b_windows:
        active_in_win = [b for b in range(w0, w1 + 1) if state[b] in ("L", "R")]
        if len(active_in_win) < min_phrase_bars:
            continue
        p_start = active_in_win[0]
        prev_b = active_in_win[0]
        for b in active_in_win[1:]:
            if (b - prev_b - 1) > max_rest_gap_bars:
                candidate_phrases.append((p_start, prev_b))
                p_start = b
            prev_b = b
        candidate_phrases.append((p_start, prev_b))

    # 3. Consolidate genuine 1-guitar + keys ping-pong phrases onto one consistent track
    for p0, p1 in candidate_phrases:
        runs: list[tuple[str, list[int]]] = []
        for b in range(p0, p1 + 1):
            st = state[b]
            if st not in ("L", "R"):
                continue
            if not runs or runs[-1][0] != st:
                runs.append((st, [b]))
            else:
                runs[-1][1].append(b)

        if len(runs) < 2:
            continue

        # Protect short (<= 2 bar) solo overhang/pickup runs directly bordering a 2-guitar 'B' section
        # on single-switch (2-run) transitions where no ping-pong back occurs.
        if (
            len(runs) == 2
            and runs[0][1][0] > 0
            and state[runs[0][1][0] - 1] == "B"
            and len(runs[0][1]) <= 2
        ):
            continue
        if (
            len(runs) == 2
            and runs[-1][1][-1] + 1 < num_bars
            and state[runs[-1][1][-1] + 1] == "B"
            and len(runs[-1][1]) <= 2
        ):
            continue

        l_bars = [b for st, bs in runs if st == "L" for b in bs]
        r_bars = [b for st, bs in runs if st == "R" for b in bs]
        active_bars = sorted(l_bars + r_bars)
        if not l_bars or not r_bars or len(active_bars) < min_phrase_bars:
            continue

        phrase_keys_cov = sum(1 for b in active_bars if b in keys_active) / len(active_bars)
        if phrase_keys_cov < min_keys_coverage:
            continue

        r_weight = (len(r_bars), sum(rhy_pitched_cnt[b] for b in r_bars))
        l_weight = (len(l_bars), sum(lead_pitched_cnt[b] for b in l_bars))
        if r_weight >= l_weight:
            src_st, src_tidx, dest_tidx = "L", lead_track_idx, rhythm_track_idx
        else:
            src_st, src_tidx, dest_tidx = "R", rhythm_track_idx, lead_track_idx

        moved_in_phrase: list[int] = []
        for st, run_bs in runs:
            if st != src_st:
                continue
            # Ensure Piano/Keys is genuinely active during (or immediately framing) this relocated run
            run_keys_cov = sum(1 for b in run_bs if b in keys_active) / len(run_bs)
            near_keys = len(run_bs) <= 2 and any(
                nb in keys_active
                for nb in range(max(0, run_bs[0] - 1), min(num_bars, run_bs[-1] + 2))
            )
            if run_keys_cov < min_keys_coverage and not near_keys:
                continue
            # Never split a cross-bar tie extending outside run_bs on src_tidx
            src_tied_in = lead_tied_in if src_tidx == lead_track_idx else rhy_tied_in
            src_tied_out = lead_tied_out if src_tidx == lead_track_idx else rhy_tied_out
            if (run_bs[0] in src_tied_in and (run_bs[0] - 1) not in run_bs) or (
                run_bs[-1] in src_tied_out and (run_bs[-1] + 1) not in run_bs
            ):
                continue

            for bar_idx in run_bs:
                _move_single_bar_between_tracks(
                    doc,
                    src_tidx,
                    dest_tidx,
                    bar_idx,
                    bar_q_map.get(bar_idx, 4.0),
                )
                moved_in_phrase.append(bar_idx)
                if src_st == "L":
                    report.moved_lead_to_rhythm_bars.append(bar_idx)
                else:
                    report.moved_rhythm_to_lead_bars.append(bar_idx)

        if moved_in_phrase:
            report.consolidated_phrases += 1

    if report.total_moved_bars > 0:
        doc._reindex()
        for tidx in (lead_track_idx, rhythm_track_idx):
            _sanitize_dangling_ties(doc, tidx)
            inv = doc.verify_tuning_midi_invariance(tidx)
            if inv:
                raise RuntimeError(
                    f"Consolidated guitar track {tidx} failed tuning/MIDI invariance: {inv[:3]}"
                )
            tie_err = doc.verify_tie_consistency(tidx)
            if tie_err:
                raise RuntimeError(
                    f"Consolidated guitar track {tidx} failed tie consistency: {tie_err[:3]}"
                )

    return report


@dataclass
class UnscrambleGuitarsReport:
    """Summary of 0-credit Moises WAV Lead <-> Rhythm bar routing & silent-bleed cleanup."""

    lead_track_idx: int
    rhythm_track_idx: int
    moved_lead_to_rhythm_bars: list[int] = field(default_factory=list)
    moved_rhythm_to_lead_bars: list[int] = field(default_factory=list)
    swapped_dual_bars: list[int] = field(default_factory=list)
    cleared_silent_lead_bars: list[int] = field(default_factory=list)
    cleared_silent_rhythm_bars: list[int] = field(default_factory=list)

    @property
    def total_changed_bars(self) -> int:
        return (
            len(self.moved_lead_to_rhythm_bars)
            + len(self.moved_rhythm_to_lead_bars)
            + len(self.swapped_dual_bars)
            + len(self.cleared_silent_lead_bars)
            + len(self.cleared_silent_rhythm_bars)
        )


def _swap_single_bar_between_tracks(
    doc: GPDocument,
    tidx_a: int,
    tidx_b: int,
    bar_idx: int,
) -> None:
    """Losslessly swap `bar_idx` between two matching-tuning tracks while preserving clef & transpose."""
    info_a = doc.get_track(tidx_a)
    info_b = doc.get_track(tidx_b)
    master_mbs = doc.root.findall("MasterBars/MasterBar")
    mb = master_mbs[bar_idx]
    m_bars_el = mb.find("Bars")
    assert m_bars_el is not None and m_bars_el.text is not None
    bar_ids = [int(x) for x in m_bars_el.text.split()]

    old_a_el = doc._bars_by_id.get(bar_ids[tidx_a])
    old_b_el = doc._bars_by_id.get(bar_ids[tidx_b])
    clef_a = (old_a_el.findtext("Clef") or "G2").strip() if old_a_el is not None else "G2"
    clef_b = (old_b_el.findtext("Clef") or "G2").strip() if old_b_el is not None else "G2"

    # Snapshot both bars into fresh clones so shared <Bar id>s or transpositions never collide
    tmp_doc = deepcopy(doc)
    _copy_single_bar_xml(doc, tidx_a, bar_idx, tmp_doc, tidx_b)
    _copy_single_bar_xml(doc, tidx_b, bar_idx, tmp_doc, tidx_a)

    new_ids = [int(x) for x in (mb.findtext("Bars") or "").split()]
    for tidx, clef, dst_info, src_info in (
        (tidx_a, clef_a, info_a, info_b),
        (tidx_b, clef_b, info_b, info_a),
    ):
        new_bar_el = doc._bars_by_id[new_ids[tidx]]
        c_el = new_bar_el.find("Clef")
        if c_el is None:
            c_el = etree.SubElement(new_bar_el, "Clef")
        c_el.text = clef
        if (
            dst_info.transpose_octave != src_info.transpose_octave
            or dst_info.transpose_chromatic != src_info.transpose_chromatic
        ):
            for v_tok in (new_bar_el.findtext("Voices") or "").split():
                vid = int(v_tok)
                if vid < 0:
                    continue
                v_el = doc._voices_by_id.get(vid)
                if v_el is None:
                    continue
                for b_tok in (v_el.findtext("Beats") or "").split():
                    b_el = doc._beats_by_id.get(int(b_tok))
                    if b_el is None:
                        continue
                    for n_tok in (b_el.findtext("Notes") or "").split():
                        n_el = doc._notes_by_id.get(int(n_tok))
                        if n_el is None:
                            continue
                        s_el = n_el.find("Properties/Property[@name='String']/String")
                        f_el = n_el.find("Properties/Property[@name='Fret']/Fret")
                        m_el = n_el.find("Properties/Property[@name='Midi']/Number")
                        if s_el is not None and f_el is not None and m_el is not None:
                            s_v = int((s_el.text or "0").strip())
                            f_v = int((f_el.text or "0").strip())
                            raw_m = int((m_el.text or "0").strip())
                            sounding_m = doc.resolve_sounding_midi(
                                raw_m, s_v, f_v, dst_info.tuning, dst_info.capo
                            )
                            doc._set_note_pitch(
                                n_el,
                                sounding_m,
                                s_v,
                                f_v,
                                transpose_octave=dst_info.transpose_octave,
                                transpose_chromatic=dst_info.transpose_chromatic,
                                capo=dst_info.capo,
                            )


def unscramble_master_guitars_with_stems(
    doc: GPDocument,
    lead_track_idx: int,
    rhythm_track_idx: int,
    *,
    lead_wav: str | Path | None = None,
    rhythm_wav: str | Path | None = None,
    sync_map_path: str | Path | None = None,
    cache_dir: str | Path = ".cache",
    rep_lead_on_lead: AuditReport | None = None,
    rep_lead_on_rhythm: AuditReport | None = None,
    rep_rhythm_on_rhythm: AuditReport | None = None,
    rep_rhythm_on_lead: AuditReport | None = None,
) -> UnscrambleGuitarsReport:
    """Use isolated Moises `lead.wav` and `rhythm.wav` stems to un-scramble misrouted
    full-mix Master GP guitar bars and strip cross-guitar silent bleed for 0 Songsterr credits.

    Preserves 100% of Master GP's native rhythms, HOPOs, slides, bends, and palm mutes while:
    1. Moving single-guitar bars placed on `Lead` onto empty `Rhythm` when `lead.wav` is quiet
       and `rhythm.wav` clearly carries the audio (and symmetrically `Rhythm -> Lead`).
    2. Clearing ghost cross-guitar bleed on `< -32 dB` silent `lead.wav` or `rhythm.wav` bars
       (rescuing the bar onto the active guitar track first if the silent track held a markedly
       more accurate transcription than the active track).
    3. Swapping inverted simultaneous dual-guitar bars when swapping `Lead <-> Rhythm` improves
       both tracks' CQT chroma similarity by `>= +0.12` each (`>= +0.28` combined).
    """
    from ai_tab_refiner.ears import audit_tab_against_audio

    report = UnscrambleGuitarsReport(
        lead_track_idx=lead_track_idx,
        rhythm_track_idx=rhythm_track_idx,
    )
    tracks = doc.list_tracks()
    if (
        lead_track_idx == rhythm_track_idx
        or lead_track_idx < 0
        or rhythm_track_idx < 0
        or lead_track_idx >= len(tracks)
        or rhythm_track_idx >= len(tracks)
    ):
        return report

    lead_info = tracks[lead_track_idx]
    rhy_info = tracks[rhythm_track_idx]
    if (
        not lead_info.is_fretted
        or not rhy_info.is_fretted
        or "bass" in lead_info.instrument_type.lower()
        or "bass" in rhy_info.instrument_type.lower()
        or lead_info.tuning != rhy_info.tuning
        or lead_info.capo != rhy_info.capo
    ):
        return report

    if (
        rep_lead_on_lead is None
        or rep_lead_on_rhythm is None
        or rep_rhythm_on_rhythm is None
        or rep_rhythm_on_lead is None
    ):
        if lead_wav is None or rhythm_wav is None:
            raise ValueError("Provide either (lead_wav, rhythm_wav) or all 4 precomputed AuditReports.")
        lw, rw = Path(lead_wav), Path(rhythm_wav)
        rep_lead_on_lead = audit_tab_against_audio(
            doc, None, [lead_track_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=lw
        )
        rep_lead_on_rhythm = audit_tab_against_audio(
            doc, None, [lead_track_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=rw
        )
        rep_rhythm_on_rhythm = audit_tab_against_audio(
            doc, None, [rhythm_track_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=rw
        )
        rep_rhythm_on_lead = audit_tab_against_audio(
            doc, None, [rhythm_track_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=lw
        )

    bar_q_map = {b.bar_index: b.quarter_length for b in doc.get_master_bars()}
    lead_all_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
    lead_pitched_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
    for n in doc.get_track_notes(lead_track_idx):
        lead_all_by_bar[n.bar_index].append(n)
        if not n.muted:
            lead_pitched_by_bar[n.bar_index].append(n)

    rhy_all_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
    rhy_pitched_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
    for n in doc.get_track_notes(rhythm_track_idx):
        rhy_all_by_bar[n.bar_index].append(n)
        if not n.muted:
            rhy_pitched_by_bar[n.bar_index].append(n)

    n_bars = min(
        doc.num_bars,
        len(rep_lead_on_lead.bars),
        len(rep_lead_on_rhythm.bars),
        len(rep_rhythm_on_rhythm.bars),
        len(rep_rhythm_on_lead.bars),
    )

    for b in range(n_bars):
        bl_l = rep_lead_on_lead.bars[b]
        bl_r = rep_lead_on_rhythm.bars[b]
        br_r = rep_rhythm_on_rhythm.bars[b]
        br_l = rep_rhythm_on_lead.bars[b]

        l_db = bl_l.guitar_db if bl_l.guitar_db is not None else 0.0
        r_db = br_r.guitar_db if br_r.guitar_db is not None else 0.0
        c_ll = bl_l.chroma_sim if bl_l.chroma_sim is not None else bl_l.jaccard
        c_lr = bl_r.chroma_sim if bl_r.chroma_sim is not None else bl_r.jaccard
        c_rr = br_r.chroma_sim if br_r.chroma_sim is not None else br_r.jaccard
        c_rl = br_l.chroma_sim if br_l.chroma_sim is not None else br_l.jaccard

        hl = bool(lead_all_by_bar.get(b))
        hr = bool(rhy_all_by_bar.get(b))
        hl_p = bool(lead_pitched_by_bar.get(b))
        hr_p = bool(rhy_pitched_by_bar.get(b))
        bar_q = bar_q_map.get(b, 4.0)

        if not hl and not hr:
            continue

        # Case 1: Only Lead has notes, Rhythm is empty
        if hl and not hr:
            if (
                (l_db < -28.0 and r_db >= -24.0 and (c_lr >= 0.58 or bl_r.jaccard >= 0.35 or not hl_p))
                or (l_db < -18.0 and (r_db - l_db) >= 10.0 and c_lr >= max(0.70, c_ll + 0.10))
            ):
                _move_single_bar_between_tracks(doc, lead_track_idx, rhythm_track_idx, b, bar_q)
                report.moved_lead_to_rhythm_bars.append(b)
            elif l_db < -36.0 and r_db < -32.0 and "silent_audio_active_tab" in bl_l.flags:
                _replace_bar_with_empty_rest(doc, lead_track_idx, b, bar_q)
                report.cleared_silent_lead_bars.append(b)
            continue

        # Case 2: Only Rhythm has notes, Lead is empty
        if hr and not hl:
            if (
                (r_db < -28.0 and l_db >= -24.0 and (c_rl >= 0.58 or br_l.jaccard >= 0.35 or not hr_p))
                or (r_db < -18.0 and (l_db - r_db) >= 10.0 and c_rl >= max(0.70, c_rr + 0.10))
            ):
                _move_single_bar_between_tracks(doc, rhythm_track_idx, lead_track_idx, b, bar_q)
                report.moved_rhythm_to_lead_bars.append(b)
            elif r_db < -36.0 and l_db < -32.0 and "silent_audio_active_tab" in br_r.flags:
                _replace_bar_with_empty_rest(doc, rhythm_track_idx, b, bar_q)
                report.cleared_silent_rhythm_bars.append(b)
            continue

        # Case 3: Both Lead and Rhythm have notes
        if l_db < -32.0 and r_db >= -24.0:
            if hl_p and c_lr >= max(0.74, c_rr + 0.18):
                _move_single_bar_between_tracks(doc, lead_track_idx, rhythm_track_idx, b, bar_q)
                report.moved_lead_to_rhythm_bars.append(b)
            else:
                _replace_bar_with_empty_rest(doc, lead_track_idx, b, bar_q)
                report.cleared_silent_lead_bars.append(b)
        elif r_db < -32.0 and l_db >= -24.0:
            if hr_p and c_rl >= max(0.74, c_ll + 0.18):
                _move_single_bar_between_tracks(doc, rhythm_track_idx, lead_track_idx, b, bar_q)
                report.moved_rhythm_to_lead_bars.append(b)
            else:
                _replace_bar_with_empty_rest(doc, rhythm_track_idx, b, bar_q)
                report.cleared_silent_rhythm_bars.append(b)
        elif l_db < -36.0 and r_db < -36.0:
            if "silent_audio_active_tab" in bl_l.flags:
                _replace_bar_with_empty_rest(doc, lead_track_idx, b, bar_q)
                report.cleared_silent_lead_bars.append(b)
            if "silent_audio_active_tab" in br_r.flags:
                _replace_bar_with_empty_rest(doc, rhythm_track_idx, b, bar_q)
                report.cleared_silent_rhythm_bars.append(b)
        elif l_db >= -22.0 and r_db >= -22.0 and hl_p and hr_p:
            l_midis = [n.midi for n in lead_pitched_by_bar[b]]
            r_midis = [n.midi for n in rhy_pitched_by_bar[b]]
            l_poly = max(
                Counter((n.voice_slot, n.beat_index_in_voice) for n in lead_pitched_by_bar[b]).values(),
                default=0,
            )
            r_poly = max(
                Counter((n.voice_slot, n.beat_index_in_voice) for n in rhy_pitched_by_bar[b]).values(),
                default=0,
            )
            # Never swap a monophonic low bass-bleed drone (`<= D3`, <= 2 pitches) on Lead
            # onto Rhythm in place of Rhythm's >= 3-note polyphonic chords.
            is_bass_drone_vs_chord_swap = (
                l_poly == 1
                and max(l_midis) <= 50
                and len(set(l_midis)) <= 2
                and r_poly >= 3
                and max(r_midis) >= max(l_midis) + 12
            )
            if (
                l_midis != r_midis
                and not is_bass_drone_vs_chord_swap
                and c_lr >= c_ll + 0.12
                and c_rl >= c_rr + 0.12
                and ((c_lr + c_rl) - (c_ll + c_rr)) >= 0.28
            ):
                _swap_single_bar_between_tracks(doc, lead_track_idx, rhythm_track_idx, b)
                report.swapped_dual_bars.append(b)

    if report.total_changed_bars > 0:
        doc._reindex()
        for tidx in (lead_track_idx, rhythm_track_idx):
            _sanitize_dangling_ties(doc, tidx)
            inv = doc.verify_tuning_midi_invariance(tidx)
            if inv:
                raise RuntimeError(
                    f"Unscrambled guitar track {tidx} failed tuning/MIDI invariance: {inv[:3]}"
                )
            tie_err = doc.verify_tie_consistency(tidx)
            if tie_err:
                raise RuntimeError(
                    f"Unscrambled guitar track {tidx} failed tie consistency: {tie_err[:3]}"
                )

    return report


@dataclass(frozen=True)
class TrackCreditVerdict:
    """Per-stem Songsterr AI credit recommendation after 0-credit local Moises cleanup."""

    part: str  # "lead" | "rhythm" | "bass"
    track_idx: int
    raw_score: float
    local_score: float
    local_cqt: float
    local_jaccard: float
    strong_bars: int
    num_bars: int
    flagged_bars: int
    empty_dropout_bars: int
    masked_dual_guitar_bars: int
    recommend_upload: bool
    reason: str
    youtube_mp4: str = ""


@dataclass
class StemCreditTriageReport:
    """Full Songsterr AI credit-budget evaluation for a song."""

    num_bars: int
    verdicts: list[TrackCreditVerdict] = field(default_factory=list)

    @property
    def recommended_extra_turns(self) -> int:
        return sum(1 for v in self.verdicts if v.recommend_upload)

    @property
    def total_song_turns(self) -> int:
        return 1 + self.recommended_extra_turns


def evaluate_stem_credit_triage(
    raw_reports: Mapping[str, tuple[int, AuditReport]],
    local_reports: Mapping[str, tuple[int, AuditReport]],
    *,
    mp4_by_part: Mapping[str, str] | None = None,
) -> StemCreditTriageReport:
    """Decide which Moises stems (if any) earn an extra Songsterr AI credit after 0-credit local cleanup.

    Calibration across jam-band benchmarks (`50` turns/month quota):
    - **Bass:** Always `SKIP` unless post-local Bass score `< 0.72` and `>= 15` flagged bars
      (full-mix Songsterr already isolates sub-150 Hz Bass cleanly on the native tempo grid).
    - **Lead / Rhythm Guitars:** Recommend `+1` turn ONLY when post-local cleanup still leaves
      meaningful polyphonic dual-guitar masking or low overall fidelity:
      - `local_score < 0.755`, OR
      - `empty_dropout_bars >= 12`, OR
      - (`masked_dual_guitar_bars >= 22` and `local_cqt < 0.82`), OR
      - (`masked_dual_guitar_bars >= 20` and `active_cqt < 0.70` and `empty_dropout_bars >= 6`), OR
      - sparse-stem dual-guitar masking where silent bars (`< -18 dB`) inflate whole-song averages
        (`>= 15` active `>= -18 dB` bars, `masked_dual_guitar_bars >= 6`, `>= 28%` of dual-guitar bars
        masked, active CQT `< 0.80`, and active Jaccard `< 0.58`), OR
      - (`flagged_bars >= max(22, int(0.08 * num_bars))` and `local_score < 0.785`).
    """
    lead_rep = local_reports["lead"][1] if "lead" in local_reports else None
    rhy_rep = local_reports["rhythm"][1] if "rhythm" in local_reports else None
    num_bars = next((rep.num_bars for _, rep in local_reports.values()), 0)
    triage = StemCreditTriageReport(num_bars=num_bars)

    for part in ("lead", "rhythm", "guitar", "bass"):
        if part not in local_reports:
            continue
        tidx, l_rep = local_reports[part]
        r_rep = raw_reports.get(part, (tidx, l_rep))[1]
        raw_sc = score_audit_report(r_rep)
        loc_sc = score_audit_report(l_rep)
        cvals = [b.chroma_sim for b in l_rep.bars if b.chroma_sim is not None]
        loc_cqt = (sum(cvals) / len(cvals)) if cvals else l_rep.mean_jaccard
        strong = sum(
            1
            for b in l_rep.bars
            if (b.chroma_sim if b.chroma_sim is not None else b.jaccard) >= 0.72 and not b.is_flagged
        )
        empty_bars = l_rep.flag_counts.get("empty_tab_active_audio", 0)

        act18_bars = [b for b in l_rep.bars if b.guitar_db is not None and b.guitar_db >= -18.0]
        act18_cqt = (
            sum((b.chroma_sim if b.chroma_sim is not None else b.jaccard) for b in act18_bars)
            / len(act18_bars)
            if act18_bars
            else loc_cqt
        )
        act18_jac = (
            sum(b.jaccard for b in act18_bars) / len(act18_bars)
            if act18_bars
            else l_rep.mean_jaccard
        )

        masked_dual = 0
        dual_guitar_bars = 0
        if part in ("lead", "rhythm") and lead_rep is not None and rhy_rep is not None:
            n_b = min(len(l_rep.bars), len(lead_rep.bars), len(rhy_rep.bars))
            for bi in range(n_b):
                ldb = lead_rep.bars[bi].guitar_db
                rdb = rhy_rep.bars[bi].guitar_db
                if ldb is not None and rdb is not None and ldb >= -18.0 and rdb >= -18.0:
                    dual_guitar_bars += 1
                    bs = l_rep.bars[bi]
                    cs = bs.chroma_sim if bs.chroma_sim is not None else bs.jaccard
                    if bs.is_flagged or cs < 0.68:
                        masked_dual += 1

        mp4_str = (mp4_by_part or {}).get(part, "")
        if part == "bass":
            if loc_sc < 0.72 and l_rep.flagged_count >= 15:
                rec = True
                reason = f"Low bass score ({loc_sc:.3f}) with {l_rep.flagged_count} flagged bars"
            else:
                rec = False
                reason = f"SKIP (save 1 turn) — Master+local Bass already strong ({loc_sc:.3f}, {strong}/{l_rep.num_bars} strong)"
        else:
            flag_floor = max(22, int(0.08 * max(1, l_rep.num_bars)))
            if loc_sc < 0.755:
                rec = True
                reason = (
                    f"UPLOAD (+1 turn) — score {loc_sc:.3f} < 0.755 after local cleanup "
                    f"({masked_dual} dual-gtr masked bars, {l_rep.flagged_count} flags)"
                )
            elif empty_bars >= 12:
                rec = True
                reason = f"UPLOAD (+1 turn) — {empty_bars} active dropout bars remain empty"
            elif masked_dual >= 22 and loc_cqt < 0.82:
                rec = True
                reason = f"UPLOAD (+1 turn) — {masked_dual} dual-guitar bars masked in full mix (CQT {loc_cqt:.3f})"
            elif masked_dual >= 20 and act18_cqt < 0.70 and empty_bars >= 6:
                rec = True
                reason = (
                    f"UPLOAD (+1 turn) — {masked_dual} dual-guitar bars masked and {empty_bars} active dropouts remain "
                    f"(active CQT {act18_cqt:.3f})"
                )
            elif (
                len(act18_bars) >= 15
                and masked_dual >= 6
                and dual_guitar_bars > 0
                and (masked_dual / dual_guitar_bars) >= 0.28
                and act18_cqt < 0.80
                and act18_jac < 0.58
            ):
                rec = True
                reason = (
                    f"UPLOAD (+1 turn) — sparse stem masked on {masked_dual}/{dual_guitar_bars} dual-guitar bars "
                    f"(active CQT {act18_cqt:.3f}, Jaccard {act18_jac:.3f})"
                )
            elif l_rep.flagged_count >= flag_floor and loc_sc < 0.785:
                rec = True
                reason = f"UPLOAD (+1 turn) — {l_rep.flagged_count} flagged bars remain (score {loc_sc:.3f})"
            else:
                rec = False
                reason = (
                    f"SKIP (save 1 turn) — 0-credit local cleanup reached {loc_sc:.3f} "
                    f"(CQT {loc_cqt:.3f}, {strong}/{l_rep.num_bars} strong)"
                )

        triage.verdicts.append(
            TrackCreditVerdict(
                part=part,
                track_idx=tidx,
                raw_score=raw_sc,
                local_score=loc_sc,
                local_cqt=round(loc_cqt, 3),
                local_jaccard=round(l_rep.mean_jaccard, 3),
                strong_bars=strong,
                num_bars=l_rep.num_bars,
                flagged_bars=l_rep.flagged_count,
                empty_dropout_bars=empty_bars,
                masked_dual_guitar_bars=masked_dual,
                recommend_upload=rec,
                reason=reason,
                youtube_mp4=mp4_str,
            )
        )

    return triage


@dataclass
class CombinedGuitarStemCleanupReport:
    """Summary of post-merge cleanup for a 5-stem combined `GUITAR-drums.mp4` Songsterr export."""

    cleared_drum_bleed_bars: list[int] = field(default_factory=list)
    deduplicated_unison_bars: list[int] = field(default_factory=list)
    consolidated_to_rhythm_bars: list[int] = field(default_factory=list)
    recovered_lead_bars: list[int] = field(default_factory=list)
    recovered_rhythm_bars: list[int] = field(default_factory=list)


def reconcile_combined_guitar_stem_tracks(
    doc: GPDocument,
    original_master_doc: GPDocument,
    lead_track_idx: int,
    rhythm_track_idx: int,
    *,
    guitar_wav: Path,
    sync_map_path: Path | None = None,
    cache_dir: Path = Path(".cache"),
) -> CombinedGuitarStemCleanupReport:
    """Clean and reconcile `Lead` + `Rhythm` tracks merged from a single combined `guitar.gp` stem.

    When Moises exports one combined `Guitars` stem (5-stem model) instead of separate `Lead` and
    `Rhythm` stems, Songsterr AI's `guitar.gp` export exhibits three predictable artifacts:
    1. `-6 dB` drum-anchor chug loops across unaccompanied bass/drum breaks (`strip_silent_stem_drum_bleed`).
    2. Unison solo doubling where a single-guitar solo is written identically on both `T0` and `T1`
       (`measure_cross_track_duplication` -> cleared from `Rhythm` so `Lead` owns the solo cleanly).
    3. Arbitrary `T0 -> T1` track switching mid-song on 1-guitar rhythm sections (`Master Lead` empty,
       `Master Rhythm` active -> consolidated onto `Rhythm` for unbroken track continuity), plus
       audio-verified Master recovery on bars where `guitar.gp` dropped a layer (e.g. solo entry build
       or underlying rhythm chords) and `guitar.wav` CQT confirms `Master` improves the bar.
    """
    from ai_tab_refiner.ears import audit_tab_against_audio

    rep = CombinedGuitarStemCleanupReport()
    if (
        doc.num_bars == 0
        or doc.num_bars != original_master_doc.num_bars
        or lead_track_idx == rhythm_track_idx
    ):
        return rep

    l_info = doc.get_track(lead_track_idx)
    r_info = doc.get_track(rhythm_track_idx)
    if l_info.tuning != r_info.tuning or l_info.capo != r_info.capo:
        return rep

    bar_q_map = {b.bar_index: b.quarter_length for b in doc.get_master_bars()}

    # 1. Strip silent & continuation `-6 dB` drum-bleed loops on each guitar track
    cleared_bleed: set[int] = set()
    for tidx in (lead_track_idx, rhythm_track_idx):
        rep_t = audit_tab_against_audio(
            doc, None, [tidx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=guitar_wav
        )
        cb = strip_silent_stem_drum_bleed(doc, tidx, rep_t)
        cleared_bleed.update(cb)
    rep.cleared_drum_bleed_bars = sorted(cleared_bleed)

    # 2. Deduplicate simultaneous unison solo doubling (`T0 == T1`) -> keep on Lead (`T0`), clear on Rhythm (`T1`)
    dup_stats = measure_cross_track_duplication(doc, lead_track_idx, doc, rhythm_track_idx)
    if dup_stats.duplicate_bar_indices:
        lead_notes_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
        rhy_notes_by_bar: dict[int, list[NoteRecord]] = defaultdict(list)
        for n in doc.get_track_notes(lead_track_idx):
            if not n.muted:
                lead_notes_by_bar[n.bar_index].append(n)
        for n in doc.get_track_notes(rhythm_track_idx):
            if not n.muted:
                rhy_notes_by_bar[n.bar_index].append(n)
        for b_idx in dup_stats.duplicate_bar_indices:
            # If Rhythm's copy happened to capture more bends/notes, keep the richer copy on Lead
            l_ns = lead_notes_by_bar.get(b_idx, [])
            r_ns = rhy_notes_by_bar.get(b_idx, [])
            if _bar_articulation_score(r_ns) > _bar_articulation_score(l_ns):
                _copy_single_bar_xml(doc, lead_track_idx, b_idx, doc, rhythm_track_idx)
            _replace_bar_with_empty_rest(doc, rhythm_track_idx, b_idx, bar_q_map.get(b_idx, 4.0))
            rep.deduplicated_unison_bars.append(b_idx)
        doc._reindex()

    # 3. Consolidate 1-guitar rhythm sections where `guitar.gp` placed non-overlapping accompaniment
    #    on `Lead` while `Master` had `Lead` empty and `Rhythm` active
    l_active = {n.bar_index for n in doc.get_track_notes(lead_track_idx) if not n.muted}
    r_active = {n.bar_index for n in doc.get_track_notes(rhythm_track_idx) if not n.muted}
    m_l_active = {n.bar_index for n in original_master_doc.get_track_notes(lead_track_idx) if not n.muted}
    m_r_active = {n.bar_index for n in original_master_doc.get_track_notes(rhythm_track_idx) if not n.muted}

    for b_idx in range(doc.num_bars):
        if b_idx in l_active and b_idx not in r_active and b_idx not in m_l_active and b_idx in m_r_active:
            _move_single_bar_between_tracks(
                doc, lead_track_idx, rhythm_track_idx, b_idx, bar_q_map.get(b_idx, 4.0)
            )
            l_active.discard(b_idx)
            r_active.add(b_idx)
            rep.consolidated_to_rhythm_bars.append(b_idx)
    if rep.consolidated_to_rhythm_bars:
        doc._reindex()

    # 4. Audio-verified Master layer recovery against `guitar.wav`:
    #    Check bars where Master had an active Lead (e.g. solo entry build) or non-duplicate Rhythm
    #    accompaniment that `guitar.gp` missed or replaced with weaker bleed, adopting Master's bar
    #    ONLY when `[Lead, Rhythm]` union CQT on `guitar.wav` improves decisively.
    rep_cur_u = audit_tab_against_audio(
        doc, None, [lead_track_idx, rhythm_track_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=guitar_wav
    )
    rep_mst_u = audit_tab_against_audio(
        original_master_doc,
        None,
        [lead_track_idx, rhythm_track_idx],
        cache_dir=cache_dir,
        sync_map_path=sync_map_path,
        stem_wav=guitar_wav,
    )
    rep_mst_l = audit_tab_against_audio(
        original_master_doc,
        None,
        [lead_track_idx],
        cache_dir=cache_dir,
        sync_map_path=sync_map_path,
        stem_wav=guitar_wav,
    )

    # Also build a lightweight candidate probing `(Stem Lead + Master Rhythm)` for deduplicated solo bars
    probe_hybrid = deepcopy(doc)
    hybrid_cand_bars: list[int] = []
    for b_idx in range(doc.num_bars):
        if b_idx not in r_active and b_idx in m_r_active and b_idx in l_active:
            _copy_single_bar_xml(probe_hybrid, rhythm_track_idx, b_idx, original_master_doc, rhythm_track_idx)
            hybrid_cand_bars.append(b_idx)
    probe_hybrid._reindex()
    dup_hybrid = (
        measure_cross_track_duplication(probe_hybrid, lead_track_idx, probe_hybrid, rhythm_track_idx)
        if hybrid_cand_bars
        else None
    )
    dup_hybrid_set = set(dup_hybrid.duplicate_bar_indices) if dup_hybrid is not None else set()
    rep_hyb_u = (
        audit_tab_against_audio(
            probe_hybrid,
            None,
            [lead_track_idx, rhythm_track_idx],
            cache_dir=cache_dir,
            sync_map_path=sync_map_path,
            stem_wav=guitar_wav,
        )
        if hybrid_cand_bars
        else None
    )

    for b_idx in range(doc.num_bars):
        cb = rep_cur_u.bars[b_idx]
        mb_u = rep_mst_u.bars[b_idx]
        mb_l = rep_mst_l.bars[b_idx]
        c_sc = cb.chroma_sim if cb.chroma_sim is not None else cb.jaccard
        ml_sc = mb_l.chroma_sim if mb_l.chroma_sim is not None else mb_l.jaccard
        mu_sc = mb_u.chroma_sim if mb_u.chroma_sim is not None else mb_u.jaccard
        loud = cb.guitar_db is None or cb.guitar_db >= -20.0

        # 4a. Missing Lead bar in `doc` where `Master Lead` is active (e.g. Bars 63..67 `E4` solo build)
        if b_idx not in l_active and b_idx in m_l_active and loud and not mb_l.is_flagged:
            if b_idx not in r_active and ml_sc >= 0.58:
                _copy_single_bar_xml(doc, lead_track_idx, b_idx, original_master_doc, lead_track_idx)
                l_active.add(b_idx)
                rep.recovered_lead_bars.append(b_idx)
                if b_idx in m_r_active and not mb_u.is_flagged and mu_sc >= ml_sc + 0.08:
                    _copy_single_bar_xml(doc, rhythm_track_idx, b_idx, original_master_doc, rhythm_track_idx)
                    r_active.add(b_idx)
                    rep.recovered_rhythm_bars.append(b_idx)
                continue
            if b_idx in r_active and not mb_u.is_flagged and mu_sc >= c_sc + 0.05:
                _copy_single_bar_xml(doc, lead_track_idx, b_idx, original_master_doc, lead_track_idx)
                l_active.add(b_idx)
                rep.recovered_lead_bars.append(b_idx)
                _copy_single_bar_xml(doc, rhythm_track_idx, b_idx, original_master_doc, rhythm_track_idx)
                if b_idx not in m_r_active:
                    r_active.discard(b_idx)
                else:
                    rep.recovered_rhythm_bars.append(b_idx)
                continue

        # 4b. Deduplicated Lead-solo bar (`Lead` active, `Rhythm` empty) where `Master Rhythm` carries
        #     non-duplicate backing chords that lift union CQT on `guitar.wav` by >= +0.05
        if (
            rep_hyb_u is not None
            and b_idx in hybrid_cand_bars
            and b_idx not in dup_hybrid_set
            and loud
        ):
            hb = rep_hyb_u.bars[b_idx]
            h_sc = hb.chroma_sim if hb.chroma_sim is not None else hb.jaccard
            if not hb.is_flagged and h_sc >= 0.70 and h_sc >= c_sc + 0.05:
                _copy_single_bar_xml(doc, rhythm_track_idx, b_idx, original_master_doc, rhythm_track_idx)
                r_active.add(b_idx)
                rep.recovered_rhythm_bars.append(b_idx)
                continue

        # 4c. Silent trailing bleed bar where `Master` had tacet rest and `guitar.wav < -24 dB`
        if (
            (b_idx in l_active or b_idx in r_active)
            and b_idx not in m_l_active
            and b_idx not in m_r_active
            and cb.guitar_db is not None
            and cb.guitar_db < -24.0
            and c_sc < 0.60
        ):
            if b_idx in l_active:
                _replace_bar_with_empty_rest(doc, lead_track_idx, b_idx, bar_q_map.get(b_idx, 4.0))
                l_active.discard(b_idx)
                rep.cleared_drum_bleed_bars.append(b_idx)
            if b_idx in r_active:
                _replace_bar_with_empty_rest(doc, rhythm_track_idx, b_idx, bar_q_map.get(b_idx, 4.0))
                r_active.discard(b_idx)
                rep.cleared_drum_bleed_bars.append(b_idx)

    rep.cleared_drum_bleed_bars = sorted(set(rep.cleared_drum_bleed_bars))
    doc._reindex()
    for tidx in (lead_track_idx, rhythm_track_idx):
        _sanitize_dangling_ties(doc, tidx)
        inv = doc.verify_tuning_midi_invariance(tidx)
        if inv:
            raise RuntimeError(f"Reconciled combined guitar track {tidx} failed tuning/MIDI invariance: {inv[:3]}")
        tie_err = doc.verify_tie_consistency(tidx)
        if tie_err:
            raise RuntimeError(f"Reconciled combined guitar track {tidx} failed tie consistency: {tie_err[:3]}")

    return rep

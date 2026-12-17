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

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from lxml import etree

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


def _sync_track_tuning_properties(
    master_doc: GPDocument,
    target_track_idx: int,
    src_doc: GPDocument,
    src_track_idx: int,
    track_name: str | None = None,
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

    # Sync Tuning, CapoFret, FretCount on first staff
    tgt_props = tgt_el.find(".//Staves/Staff/Properties")
    src_props = src_el.find(".//Staves/Staff/Properties")
    if tgt_props is not None and src_props is not None:
        for prop_name in ("Tuning", "CapoFret", "FretCount"):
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

    # Fill any tiny unmapped edge bar (e.g. final fadeout bar) by clamping to nearest source bar
    max_src = len(s_bars) - 1
    for mw in master_windows:
        if mw.bar_index not in mapping:
            mapping[mw.bar_index] = min(max_src, mw.bar_index)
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

    src_mbs = src_doc.root.findall("MasterBars/MasterBar")
    master_mbs = master_doc.root.findall("MasterBars/MasterBar")
    if bar_index_map is None:
        assert len(src_mbs) == len(master_mbs)

    for m_idx, m_mb in enumerate(master_mbs):
        s_idx = bar_index_map[m_idx] if bar_index_map is not None else m_idx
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
    return len(master_doc.get_track_notes(target_track_idx))


def merge_stem_tracks(
    master_gp: str | Path,
    specs: Sequence[TrackMergeSpec],
    *,
    audio_path: str | Path | None = None,
    songsterr_runner_dir: str | Path | None = None,
    cache_dir: str | Path = ".cache",
    force_regrid: bool = False,
) -> tuple[GPDocument, MergeResult]:
    """Merge tracks from one or more stem `.gp` files into a loaded `master_gp` document."""
    master_path = Path(master_gp)
    master_doc = GPDocument.load(master_path)
    result = MergeResult(master_gp=str(master_path))

    master_windows_cache: list[BarWindow] | None = None

    def get_windows(doc: GPDocument, gp_file: Path, override_audio: Path | None = None) -> list[BarWindow]:
        use_audio = override_audio if override_audio is not None else audio_path
        if use_audio is not None and songsterr_runner_dir is not None:
            sync_p, _ = generate_sync_map_with_songsterr_runner(
                gp_file,
                use_audio,
                songsterr_runner_dir,
                cache_dir=cache_dir,
            )
            return load_bar_windows(sync_p, num_bars=doc.num_bars)
        return load_bar_windows(
            None,
            num_bars=doc.num_bars,
            default_bpm=None,
            master_bars=doc.get_master_bars(),
            tempo_events=doc.get_tempo_automations(),
        )

    for spec in specs:
        src_doc = GPDocument.load(spec.source_gp)
        src_idx = _resolve_source_track_idx(src_doc, spec.source_track_idx)
        src_info = src_doc.get_track(src_idx)

        if spec.target_track_idx is None:
            tgt_idx = _append_new_track_slot(master_doc, src_doc, src_idx, track_name=spec.track_name)
        else:
            tgt_idx = spec.target_track_idx
            _sync_track_tuning_properties(
                master_doc, tgt_idx, src_doc, src_idx, track_name=spec.track_name
            )

        use_exact = (not force_regrid) and grids_match(master_doc, src_doc)
        if use_exact:
            notes_count = _exact_transplant_track(master_doc, tgt_idx, src_doc, src_idx)
            mode = "exact_transplant"
        else:
            if master_windows_cache is None:
                master_windows_cache = get_windows(master_doc, master_path)
            src_windows = get_windows(src_doc, spec.source_gp, override_audio=spec.align_audio)
            bar_map = (
                None
                if force_regrid
                else _can_bar_map_transplant(master_doc, src_doc, master_windows_cache, src_windows)
            )
            if bar_map is not None:
                notes_count = _exact_transplant_track(
                    master_doc, tgt_idx, src_doc, src_idx, bar_index_map=bar_map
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
    preserved_master_articulation_bars: int = 0
    folded_lead_bar_indices: set[int] = field(default_factory=set)
    folded_rhythm_bar_indices: set[int] = field(default_factory=set)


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

    next_bar_id = max(dest_doc._bars_by_id.keys(), default=-1) + 1
    next_voice_id = max(dest_doc._voices_by_id.keys(), default=-1) + 1
    next_beat_id = max(dest_doc._beats_by_id.keys(), default=-1) + 1
    next_note_id = max(dest_doc._notes_by_id.keys(), default=-1) + 1
    next_rhythm_id = max(dest_doc._rhythms_by_id.keys(), default=-1) + 1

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
        rhythm_map[src_rid] = nid
        return nid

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
                        for n_tok in n_el.text.split():
                            snid = int(n_tok)
                            new_n = deepcopy(src_doc._notes_by_id[snid])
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

    dest_mb = dest_doc.root.findall("MasterBars/MasterBar")[bar_idx]
    m_bars_el = dest_mb.find("Bars")
    assert m_bars_el is not None and m_bars_el.text is not None
    m_bar_ids = [int(x) for x in m_bars_el.text.split()]
    m_bar_ids[dest_track_idx] = new_bar_id
    m_bars_el.text = " ".join(str(x) for x in m_bar_ids)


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

    if extra_list:
        lead_by_bar = notes_by_bar(doc, lead_track_idx)
        rhy_by_bar = notes_by_bar(doc, rhythm_track_idx)
        orig_lead_by_bar = (
            notes_by_bar(original_master_doc, lead_track_idx)
            if original_master_doc is not None
            and original_master_doc.num_bars == doc.num_bars
            and lead_track_idx < len(original_master_doc.list_tracks())
            else {}
        )
        master_mbs = doc.root.findall("MasterBars/MasterBar")

        for extra_idx in extra_list:
            extra_info = doc.get_track(extra_idx)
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
                is_dup_rhy = bool(r_midis) and (ex_midis <= r_midis)
                is_dup_lead = bool(l_midis) and (
                    (ex_midis <= l_midis)
                    or (bool(r_midis) and len(ex_midis & l_midis) / max(1, len(ex_midis)) >= 0.80)
                )
                if is_dup_rhy or is_dup_lead:
                    report.dropped_duplicate_bars += 1
                    continue

                # 1b. If Lead solo stem is dead silent (< -30 dB) AND original Master Lead also rested
                # while Rhythm is already playing, do NOT dump split Rhythm chord tones onto silent Lead.
                if (
                    not l_notes
                    and bool(r_notes)
                    and lead_bar_rms_db is not None
                    and lead_bar_rms_db.get(bar_idx, 0.0) < -30.0
                    and not orig_lead_by_bar.get(bar_idx)
                ):
                    report.dropped_silent_lead_bars += 1
                    continue

                # 2. Fold non-overlapping bar into the empty guitar slot
                dest_idx: int | None = None
                if not l_notes and same_lead_tuning:
                    dest_idx = lead_track_idx
                    lead_by_bar[bar_idx] = ex_notes
                    report.folded_to_lead_bars += 1
                    report.folded_lead_bar_indices.add(bar_idx)
                elif not r_notes and same_rhy_tuning:
                    dest_idx = rhythm_track_idx
                    rhy_by_bar[bar_idx] = ex_notes
                    report.folded_to_rhythm_bars += 1
                    report.folded_rhythm_bar_indices.add(bar_idx)
                else:
                    # Both Lead and Rhythm already play distinct parts on this bar (3rd studio overdub)
                    report.dropped_third_layer_bars += 1
                    continue

                # Transplant unique <Bar id> from extra_idx into dest_idx on MasterBar[bar_idx]
                m_bars_el = master_mbs[bar_idx].find("Bars")
                assert m_bars_el is not None and m_bars_el.text is not None
                bar_ids = m_bars_el.text.split()
                bar_ids[dest_idx] = bar_ids[extra_idx]
                m_bars_el.text = " ".join(bar_ids)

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

        for dest_idx in (lead_track_idx, rhythm_track_idx):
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
    for tidx in (lead_track_idx, rhythm_track_idx):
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


def recover_empty_bars_from_master(
    doc: GPDocument,
    target_track_idx: int,
    original_master_doc: GPDocument,
    orig_track_idx: int,
    stem_audit_report: AuditReport,
    master_audit_report: AuditReport,
    *,
    skip_bar_indices: set[int] | None = None,
    min_master_chroma: float = 0.72,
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
    if tgt_info.tuning != orig_info.tuning or tgt_info.capo != orig_info.capo:
        return []

    skip_set = skip_bar_indices or set()
    tgt_active_bars = {n.bar_index for n in doc.get_track_notes(target_track_idx) if not n.muted}
    orig_active_bars = {n.bar_index for n in original_master_doc.get_track_notes(orig_track_idx) if not n.muted}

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
                and sb.guitar_db >= -12.0
                and sb.audio_attack_count >= 4
                and mb.tab_attack_count >= 3
                and m_score >= 0.85
            )
            should_recover = is_dropout or is_truncated_final_chord or is_loud_unflagged_dropout
        elif recover_degraded and is_loud_audio:
            is_onset_collapse = (
                sb.guitar_db is not None
                and sb.audio_attack_count >= 5
                and mb.tab_attack_count >= 4
                and (mb.tab_attack_count - sb.tab_attack_count) >= 3
                and sb.tab_attack_count <= int(0.40 * mb.tab_attack_count)
                and m_score >= 0.78
            )
            is_pitch_mismatch_win = (
                "pitch_mismatch" in sb.flags
                and m_score >= 0.80
                and (m_score - s_score) >= 0.22
            )
            eff_m_attacks = max(1, mb.tab_attack_count + mb.tab_muted_attack_count)
            is_chord_chattering = (
                sb.tab_chord_attack_count >= 6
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

        if should_recover:
            _copy_single_bar_xml(doc, target_track_idx, bar_idx, original_master_doc, orig_track_idx)
            recovered.append(bar_idx)

    if recovered:
        doc._reindex()
        _sanitize_dangling_ties(doc, target_track_idx)
        inv = doc.verify_tuning_midi_invariance(target_track_idx)
        if inv:
            raise RuntimeError(f"Recovered track {target_track_idx} failed tuning/MIDI invariance: {inv[:3]}")
        tie_err = doc.verify_tie_consistency(target_track_idx)
        if tie_err:
            raise RuntimeError(f"Recovered track {target_track_idx} failed tie consistency: {tie_err[:3]}")

    return recovered

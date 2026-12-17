"""Viterbi dynamic-programming fretboard ergonomics optimizer.

Relocates `(string, fret)` fingerings across chronological beats to minimize
hand shifts, awkward stretches, and unnecessary string skips while enforcing:
1. 100% MIDI pitch invariance (`tuning[string] + fret + capo == midi`).
2. Strict tie preservation (tied notes never switch strings mid-tie).
3. Physical playability (no duplicate strings on a beat, non-open span <= 4
   frets, max fret <= 22, with automatic fallback to original Songsterr
   voicings when a beat is physically outside those bounds).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Sequence

from ai_tab_refiner.gp_io import BeatRecord, FingeringUpdate, GPDocument, NoteRecord

Voicing = tuple[tuple[int, int], ...]  # tuple of (string_idx, fret) aligned with beat.notes


@dataclass(frozen=True)
class FretboardWeights:
    """Cost function weights for the Viterbi fretboard optimizer."""

    shift_weight: float = 1.0
    large_shift_threshold: float = 5.0
    large_shift_quadratic: float = 0.15
    span_weight: float = 0.05
    wide_span_weight: float = 0.85
    high_neck_weight: float = 0.08
    high_neck_start_fret: float = 7.0
    above_12_weight: float = 0.06
    open_string_bonus: float = 0.35
    open_position_max_fret: float = 4.5
    open_with_high_fret_weight: float = 2.0
    string_skip_weight: float = 0.75
    chord_string_gap_weight: float = 0.25
    chord_close_dyad_skip_weight: float = 2.8
    chord_multi_gap_weight: float = 4.5
    chord_inverted_reach_weight: float = 2.0
    chord_high_wound_weight: float = 2.6
    chord_string_set_change_weight: float = 1.6
    chord_open_bonus_scale: float = 0.0
    arpeggio_chord_grip_bonus: float = 2.8
    bend_nut_proximity_cost: float = 1.0
    hopo_slide_string_change_penalty: float = 16.0
    original_tiebreak: float = 0.02
    fallback_penalty: float = 50.0


@dataclass(frozen=True)
class JumpReduction:
    """Record of a concrete fret-jump reduction between two consecutive musical beats."""

    bar_from: int
    bar_to: int
    rest_quarters_between: float
    before_from: Voicing
    before_to: Voicing
    after_from: Voicing
    after_to: Voicing
    jump_before: float
    jump_after: float

    @property
    def reduction(self) -> float:
        return self.jump_before - self.jump_after


@dataclass
class OptimizationResult:
    """Summary and updates produced by `optimize_track`."""

    track_idx: int
    track_name: str
    total_notes: int
    relocated_notes: int
    updates: list[FingeringUpdate] = field(default_factory=list)
    total_fret_travel_before: float = 0.0
    total_fret_travel_after: float = 0.0
    biggest_jump_reductions: list[JumpReduction] = field(default_factory=list)


@dataclass(frozen=True)
class ErgonomicIssue:
    """Single ergonomic or structural defect detected by `analyze_track_ergonomics`."""

    bar_index: int  # 0-based
    beat_index: int
    category: str
    voicing: Voicing
    detail: str


@dataclass
class TrackErgonomicsReport:
    """Comprehensive fretboard playability & structural audit for a single fretted track."""

    track_idx: int
    track_name: str
    total_notes: int
    active_beats: int
    total_fret_travel: float = 0.0
    open_string_bends: list[ErgonomicIssue] = field(default_factory=list)
    nut_bends: list[ErgonomicIssue] = field(default_factory=list)
    out_of_range_frets: list[ErgonomicIssue] = field(default_factory=list)
    wide_span_chords: list[ErgonomicIssue] = field(default_factory=list)
    multi_string_skip_chords: list[ErgonomicIssue] = field(default_factory=list)
    close_dyad_skips: list[ErgonomicIssue] = field(default_factory=list)
    inverted_reach_chords: list[ErgonomicIssue] = field(default_factory=list)
    open_high_clashes: list[ErgonomicIssue] = field(default_factory=list)
    high_wound_chords: list[ErgonomicIssue] = field(default_factory=list)
    broken_legato_transitions: list[ErgonomicIssue] = field(default_factory=list)
    intrinsic_pitch_stretches: list[ErgonomicIssue] = field(default_factory=list)
    large_shifts: list[ErgonomicIssue] = field(default_factory=list)
    broken_ties: list[str] = field(default_factory=list)
    tuning_midi_violations: list[str] = field(default_factory=list)

    @property
    def hard_defect_count(self) -> int:
        """Total count of unplayable / un-idiomatic fretboard or GP8 structural defects."""
        return (
            len(self.open_string_bends)
            + len(self.out_of_range_frets)
            + len(self.wide_span_chords)
            + len(self.multi_string_skip_chords)
            + len(self.close_dyad_skips)
            + len(self.inverted_reach_chords)
            + len(self.open_high_clashes)
            + len(self.high_wound_chords)
            + len(self.broken_legato_transitions)
            + len(self.broken_ties)
            + len(self.tuning_midi_violations)
        )


def is_open_bass_pedal_voicing(
    voicing: Sequence[tuple[int, int]],
    *,
    max_span: int = 3,
) -> bool:
    """Return True for idiomatic open-bass-pedal upper triads/dyads (e.g. `x-x-0-11-10-10`).

    Matches chord or arpeggio-cell voicings with a single open bass pedal string
    (`E/A/D`, `s <= 2`) sitting directly below `>= 2` contiguous upper fretted strings
    (`span <= max_span`, pedal string gap `<= 1`).
    """
    open_strings = sorted({s for s, f in voicing if f == 0})
    if len(open_strings) != 1 or open_strings[0] > 2:
        return False
    fretted = [(s, f) for s, f in voicing if f > 0]
    if not fretted:
        return False
    fretted_strings = sorted({s for s, _ in fretted})
    if len(fretted_strings) < 2:
        return False
    non_open_f = [f for _, f in fretted]
    if (max(non_open_f) - min(non_open_f)) > max_span:
        return False
    if fretted_strings[0] <= open_strings[0]:
        return False
    if (fretted_strings[0] - open_strings[0] - 1) > 1:
        return False
    fretted_gaps = [
        max(0, (fretted_strings[k + 1] - fretted_strings[k]) - 1)
        for k in range(len(fretted_strings) - 1)
    ]
    return max(fretted_gaps, default=0) == 0


def is_upper_f_shape_inversion(
    s_lo: int,
    f_lo: int,
    f_hi: int,
    span: int,
) -> bool:
    """Return True for standard compact upper-string F-shape/m7 shapes (e.g. `x-x-7-6-5-5`, `x-x-12-10-10-12`)."""
    return (s_lo >= 2) and (span <= 2) and ((f_lo - f_hi) == 2)


def is_index_rooted_barre(
    by_string: Sequence[tuple[int, int]],
    min_f: int,
    span: int,
) -> bool:
    """Return True for standard index-rooted E-shape / A-shape barre chords (`span <= 2`).

    In shapes like `1-3-3-2-1-1`, `6-8-8-6-6-6`, `x-10-12-12-12-x`, and `x-10-12-10-11-10`,
    the lowest fretted bass string sits on the index barre `min_f` while ring/pinky fret `+2`
    on inner strings — normal forward barre geometry rather than a backwards/muddy claw reach.
    """
    return bool(by_string) and (by_string[0][1] == min_f) and (span <= 2)


def voicing_anchor(voicing: Voicing) -> float | None:
    """Compute the fretting hand's neck anchor (midpoint of non-open frets), or None if all open."""
    non_open = [fret for _, fret in voicing if fret > 0]
    if not non_open:
        return None
    return 0.5 * (min(non_open) + max(non_open))


def voicing_span(voicing: Voicing) -> int:
    """Return the fret span across non-open notes in a voicing."""
    non_open = [fret for _, fret in voicing if fret > 0]
    if len(non_open) <= 1:
        return 0
    return max(non_open) - min(non_open)


def enumerate_beat_voicings(
    notes: Sequence[NoteRecord],
    tuning: Sequence[int],
    capo: int = 0,
    max_fret: int = 22,
    max_span: int = 4,
) -> tuple[list[Voicing], bool]:
    """Enumerate all physically valid `(string, fret)` voicings for a beat's notes.

    Returns `(voicings, used_fallback)`. If no physically valid voicing exists
    (e.g., a note above `max_fret`, duplicate MIDI pitches, or a chord requiring
    > `max_span` frets), falls back to the original Songsterr voicing.
    """
    original: Voicing = tuple((n.string_idx, n.fret) for n in notes)
    if not notes:
        return [original], False

    num_strings = len(tuning)
    per_note_options: list[list[tuple[int, int]]] = []
    for n in notes:
        # You cannot bend an open string (fret 0) on guitar; require fret >= 1 when bended
        # (falling back to fret 0 only if no fretted position exists, e.g. lowest open string).
        min_fret = 1 if n.has_bend else 0
        opts: list[tuple[int, int]] = []
        for s_idx in range(num_strings):
            fret = n.midi - tuning[s_idx] - capo
            if min_fret <= fret <= max_fret:
                opts.append((s_idx, fret))
        if not opts and min_fret > 0:
            for s_idx in range(num_strings):
                fret = n.midi - tuning[s_idx] - capo
                if 0 <= fret <= max_fret:
                    opts.append((s_idx, fret))
        if not opts:
            return [original], True
        per_note_options.append(opts)

    results: list[Voicing] = []
    chosen: list[tuple[int, int]] = []
    used_strings: set[int] = set()

    def backtrack(idx: int, min_non_open: int | None, max_non_open: int | None) -> None:
        if idx == len(per_note_options):
            results.append(tuple(chosen))
            return
        for s_idx, fret in per_note_options[idx]:
            if s_idx in used_strings:
                continue
            new_min = min_non_open
            new_max = max_non_open
            if fret > 0:
                new_min = fret if new_min is None else min(new_min, fret)
                new_max = fret if new_max is None else max(new_max, fret)
                if new_max - new_min > max_span:
                    continue
            used_strings.add(s_idx)
            chosen.append((s_idx, fret))
            backtrack(idx + 1, new_min, new_max)
            chosen.pop()
            used_strings.remove(s_idx)

    backtrack(0, None, None)

    if not results:
        return [original], True
    return results, False


def _match_tied_pairs(prev_notes: Sequence[NoteRecord], cur_notes: Sequence[NoteRecord]) -> list[tuple[int, int]]:
    """Find `(prev_note_idx, cur_note_idx)` pairs linked by a Guitar Pro tie."""
    pairs: list[tuple[int, int]] = []
    used_prev: set[int] = set()

    for j, cur_n in enumerate(cur_notes):
        if not cur_n.tie_destination:
            continue
        # Prefer exact original (string, fret) + midi match among origin notes
        match_idx: int | None = None
        for i, prev_n in enumerate(prev_notes):
            if i in used_prev or not prev_n.tie_origin:
                continue
            if prev_n.midi == cur_n.midi and (prev_n.string_idx, prev_n.fret) == (cur_n.string_idx, cur_n.fret):
                match_idx = i
                break
        if match_idx is None:
            for i, prev_n in enumerate(prev_notes):
                if i in used_prev or not prev_n.tie_origin:
                    continue
                if prev_n.midi == cur_n.midi:
                    match_idx = i
                    break
        if match_idx is not None:
            used_prev.add(match_idx)
            pairs.append((match_idx, j))
    return pairs


def _emission_cost(
    voicing: Voicing,
    original: Voicing,
    notes: Sequence[NoteRecord],
    is_fallback: bool,
    weights: FretboardWeights,
    preferred_single_positions: set[tuple[int, int]] | None = None,
) -> float:
    cost = weights.fallback_penalty if is_fallback else 0.0

    non_open = [f for _, f in voicing if f > 0]
    span = (max(non_open) - min(non_open)) if len(non_open) > 1 else 0
    # 1-2 fret spans (power chords, standard octaves, barre shapes) are zero-strain;
    # 3-4 fret stretches incur steep stretch penalties.
    cost += weights.span_weight * span
    if span > 2:
        cost += weights.wide_span_weight * (span - 2) * (span - 1)

    if non_open:
        avg_fret = sum(non_open) / len(non_open)
        if avg_fret > weights.high_neck_start_fret:
            cost += weights.high_neck_weight * (avg_fret - weights.high_neck_start_fret)
        if avg_fret > 12.0:
            cost += weights.above_12_weight * (avg_fret - 12.0)

    # Encourage open strings when the chord itself sits in open position
    # (never reward open strings on awkward multi-skip dyads like s1:f2 + s4:f0,
    # and heavily penalize combining an open string with frets >= 5 like s1:f0 + s2:f7)
    max_internal_gap = 0
    if len(voicing) > 1:
        strings = sorted(s for s, _ in voicing)
        gaps = [max(0, (strings[k + 1] - strings[k]) - 1) for k in range(len(strings) - 1)]
        max_internal_gap = max(gaps, default=0)
        for gap in gaps:
            if gap == 1:
                cost += weights.chord_string_gap_weight
            elif gap >= 2:
                # Skipping 2+ inner strings inside a dyad/chord (e.g. s0:f4 + s3:f1)
                # is unergonomic and nearly impossible to mute cleanly on electric guitar
                cost += weights.chord_string_gap_weight + weights.chord_multi_gap_weight * (gap - 1)

        # Close-interval dyads (<= 7 semitones: 3rds, 4ths, tritones, power chords) belong
        # on adjacent strings (e.g. x/5/3 instead of 0/x/3); 6ths/7ths/octaves (>= 8 st)
        # naturally skip 1 string and are unaffected.
        if len(voicing) == 2 and len(notes) == 2 and max_internal_gap >= 1:
            interval = abs(notes[0].midi - notes[1].midi)
            if interval <= 7:
                cost += weights.chord_close_dyad_skip_weight * max_internal_gap

        # Penalize backwards/inverted wide reaches (higher fret on a lower string across >=2 strings,
        # e.g. Low E fret 4 + G string fret 1, or E:13/A:12/D:10/G:10), while exempting standard
        # compact upper-string F-shape major triads (D-G-B-e like x-x-7-6-5-5 where span <= 2).
        by_string = sorted((s, f) for s, f in voicing if f > 0)
        min_f = min(non_open) if non_open else 0
        index_barre = is_index_rooted_barre(by_string, min_f, span)
        if not index_barre:
            for i_lo in range(len(by_string)):
                s_lo, f_lo = by_string[i_lo]
                for i_hi in range(i_lo + 1, len(by_string)):
                    s_hi, f_hi = by_string[i_hi]
                    if (s_hi - s_lo) >= 2 and (f_lo - f_hi) >= 2:
                        if not is_upper_f_shape_inversion(s_lo, f_lo, f_hi, span):
                            cost += weights.chord_inverted_reach_weight * ((f_lo - f_hi) - 1)

        # Penalize muddy high-fret 3+ note chords on thick wound low strings (Low E / A at fret >= 10,
        # especially backwards inversions like E:13/A:12/D:10/G:10 or A:12/D:10/G:10 where the wound
        # bass string sits higher up the neck than the upper strings instead of a normal barre root).
        if len(non_open) >= 3:
            for s_idx, f_val in by_string:
                if s_idx <= 1 and f_val >= 10:
                    if f_val > min_f and not index_barre:
                        cost += weights.chord_high_wound_weight * (f_val - 8)
                    elif f_val >= 11:
                        cost += 0.5 * weights.chord_high_wound_weight * (f_val - 10)
                elif s_idx == 2 and f_val >= 13 and f_val > min_f and span >= 3:
                    cost += 0.5 * weights.chord_high_wound_weight * (f_val - 12)

    open_count = sum(1 for _, f in voicing if f == 0)
    if open_count > 0:
        if non_open and max(non_open) > weights.open_position_max_fret:
            if is_open_bass_pedal_voicing(voicing):
                cost += weights.open_with_high_fret_weight * 1.25
            else:
                cost += weights.open_with_high_fret_weight * (max(non_open) - 4) * open_count
        elif max_internal_gap <= 1:
            bonus = weights.open_string_bonus * (
                weights.chord_open_bonus_scale if len(voicing) > 1 else 1.0
            )
            cost -= bonus * open_count

    # Gentle ergonomic preference against bending at fret 1 when a mid-neck option exists
    # (e.g. prefers B:6 over e:1 on standalone/mid-neck bends, while still letting an
    # open-position riff around frets 0-3 keep a genuine fret-1 bend).
    for note, (_s, f) in zip(notes, voicing):
        if note.has_bend and f == 1:
            cost += weights.bend_nut_proximity_cost

    # Reward single-note arpeggio tones that trace the exact (string, fret) grip of an
    # adjacent chord in the same phrase (e.g. holding B:3 / G:4 / D:3 across Bars 53-59
    # leading into a G7 chord instead of bouncing B:3 -> B:0 -> D:3).
    if (
        preferred_single_positions
        and len(voicing) == 1
        and voicing[0] in preferred_single_positions
    ):
        cost -= weights.arpeggio_chord_grip_bonus

    # Tiny tie-breaker favoring original fingering when costs are identical
    if weights.original_tiebreak > 0.0:
        diff_count = sum(1 for a, b in zip(voicing, original) if a != b)
        cost += weights.original_tiebreak * diff_count

    return cost


def _transition_cost(
    prev_voicing: Voicing,
    cur_voicing: Voicing,
    prev_notes: Sequence[NoteRecord],
    cur_notes: Sequence[NoteRecord],
    tied_pairs: Sequence[tuple[int, int]],
    rest_quarters: float,
    weights: FretboardWeights,
) -> float:
    # 1. Hard lock for tied notes
    for prev_i, cur_j in tied_pairs:
        if prev_voicing[prev_i] != cur_voicing[cur_j]:
            return math.inf

    cost = 0.0

    # 2. Attenuate shift weight across long rests (phrase boundaries)
    if rest_quarters >= 4.0:
        rest_factor = 0.2
    elif rest_quarters >= 1.0:
        rest_factor = 0.55
    else:
        rest_factor = 1.0

    a_prev = voicing_anchor(prev_voicing)
    a_cur = voicing_anchor(cur_voicing)

    if a_prev is not None and a_cur is not None:
        dist = abs(a_cur - a_prev)
        shift_c = weights.shift_weight * dist
        if dist > weights.large_shift_threshold:
            excess = dist - weights.large_shift_threshold
            shift_c += weights.large_shift_quadratic * (excess * excess)
        cost += rest_factor * shift_c
    elif a_prev is not None and a_cur is None:
        # Transition from fretted note to open string(s): slight preference when near open pos
        if a_prev <= weights.open_position_max_fret:
            cost -= 0.15 * weights.open_string_bonus
        else:
            cost += rest_factor * 0.25 * weights.shift_weight * a_prev
    elif a_prev is None and a_cur is not None:
        if a_cur <= weights.open_position_max_fret:
            cost -= 0.15 * weights.open_string_bonus
        else:
            cost += rest_factor * 0.25 * weights.shift_weight * a_cur

    # 3. String-skip penalty on adjacent single-note lines (including staccato 16th/8th-rest lines)
    if rest_quarters <= 0.50 and len(prev_voicing) == 1 and len(cur_voicing) == 1:
        s_prev, f_prev = prev_voicing[0]
        s_cur, f_cur = cur_voicing[0]
        if (s_prev, f_prev) != (s_cur, f_cur):
            string_skip = max(0, abs(s_cur - s_prev) - 1)
            skip_scale = 1.0 if rest_quarters == 0.0 else 0.75
            cost += skip_scale * weights.string_skip_weight * string_skip

        # 4. Keep hammer-ons, pull-offs, and legato/shift slides on the same string
        if rest_quarters == 0.0:
            p_note = prev_notes[0]
            c_note = cur_notes[0]
            is_hopo = p_note.hopo_origin and c_note.hopo_destination
            is_connected_slide = p_note.slide_flags is not None and bool(p_note.slide_flags & 0b11)
            if (is_hopo or is_connected_slide) and s_cur != s_prev:
                cost += weights.hopo_slide_string_change_penalty

    # 5. String-set & movable-shape continuity across consecutive chords/dyads (e.g. sliding octaves/power chords)
    if rest_quarters < 2.0 and len(prev_voicing) > 1 and len(cur_voicing) > 1:
        prev_strings = tuple(sorted(s for s, _ in prev_voicing))
        cur_strings = tuple(sorted(s for s, _ in cur_voicing))
        if prev_strings != cur_strings:
            cost += rest_factor * weights.chord_string_set_change_weight
            # Extra penalty if switching from a closed movable shape to an open-string shape mid-riff
            prev_closed = all(f > 0 for _, f in prev_voicing)
            cur_closed = all(f > 0 for _, f in cur_voicing)
            if prev_closed != cur_closed:
                cost += rest_factor * 0.8

    return cost


def _extract_arpeggio_chord_grips(
    active_beats: Sequence[tuple[BeatRecord, float]],
    pass1_voicings: Sequence[Voicing],
    pass1_fallbacks: Sequence[bool],
    *,
    max_bar_distance: int = 8,
    min_distinct_pitches: int = 2,
    min_matched_beats: int = 3,
) -> dict[int, set[tuple[int, int]]]:
    """Identify single-note arpeggio runs tracing a nearby 3+ note chord shape.

    Walks backward and forward from each resolved 3+ note chord in the same phrase
    (within `max_bar_distance` bars and without crossing a full-bar rest or a
    conflicting chord). When the surrounding single-note beats outline at least
    `min_distinct_pitches` pitches across at least `min_matched_beats` notes of that
    chord, returns a map `beat_idx -> set[(string_idx, fret)]` encouraging the
    arpeggio to hold that chord's grip rather than breaking into open-string hops.
    """
    n_beats = len(active_beats)
    # Track best (coverage_ratio, -beat_distance, positions) per single-note beat index
    best_for_beat: dict[int, tuple[float, int, set[tuple[int, int]]]] = {}

    for c_idx in range(n_beats):
        c_beat, _ = active_beats[c_idx]
        if pass1_fallbacks[c_idx] or len(c_beat.notes) < 3:
            continue
        if all(n.muted for n in c_beat.notes):
            continue

        c_voicing = pass1_voicings[c_idx]
        midi_to_sfs: dict[int, set[tuple[int, int]]] = defaultdict(set)
        for n, sf in zip(c_beat.notes, c_voicing):
            if not n.muted:
                midi_to_sfs[n.midi].add(sf)
        if len(midi_to_sfs) < 3:
            continue

        c_midis = set(midi_to_sfs.keys())
        c_min_midi = min(c_midis)
        c_bar = c_beat.bar_index

        for direction in (-1, 1):
            k = c_idx + direction
            matched_beats: list[tuple[int, int]] = []  # (beat_idx, midi)
            matched_midis: set[int] = set()

            while 0 <= k < n_beats:
                k_beat, k_rest = active_beats[k]
                if abs(k_beat.bar_index - c_bar) > max_bar_distance:
                    break
                edge_rest = active_beats[k + 1][1] if direction == -1 else k_rest
                if edge_rest >= 4.0:
                    break

                k_notes = [n for n in k_beat.notes if not n.muted]
                if len(k_notes) >= 3:
                    other_midis = {n.midi for n in k_notes}
                    jacc = len(c_midis & other_midis) / max(1, len(c_midis | other_midis))
                    if jacc < 0.5:
                        break
                    k += direction
                    continue

                if len(k_notes) == 2:
                    if all(n.midi in midi_to_sfs for n in k_notes):
                        k += direction
                        continue
                    break

                if len(k_notes) == 1:
                    m = k_notes[0].midi
                    if m in midi_to_sfs:
                        matched_beats.append((k, m))
                        matched_midis.add(m)
                    elif m <= c_min_midi - 5:
                        # Low bass/root pedal strictly below the chord grip (e.g. G2 under G7 triad)
                        pass
                    else:
                        # Foreign harmonic tone -> end of this chord's arpeggio section
                        break

                k += direction

            if len(matched_midis) < min_distinct_pitches or len(matched_beats) < min_matched_beats:
                continue

            coverage = len(matched_midis) / len(c_midis)
            for b_idx, m in matched_beats:
                dist = abs(b_idx - c_idx)
                rank = (coverage, -dist)
                prev = best_for_beat.get(b_idx)
                if prev is None or rank > (prev[0], prev[1]):
                    best_for_beat[b_idx] = (coverage, -dist, set(midi_to_sfs[m]))

    return {b_idx: sfs for b_idx, (_, _, sfs) in best_for_beat.items()}


def _enumerate_arpeggio_cell_grips(
    unique_midis: Sequence[int],
    *,
    tuning: Sequence[int],
    capo: int,
    max_fret: int,
    max_span: int,
    open_position_max_fret: float,
) -> list[dict[int, tuple[int, int]]]:
    """Enumerate playable compact chord grips for sorted `unique_midis` (3–4 arpeggio pitches)."""
    num_strings = len(tuning)
    per_pitch_opts: list[list[tuple[int, int]]] = []
    for m in unique_midis:
        opts = [
            (s_idx, m - tuning[s_idx] - capo)
            for s_idx in range(num_strings)
            if 0 <= (m - tuning[s_idx] - capo) <= max_fret
        ]
        if not opts:
            return []
        per_pitch_opts.append(opts)

    grips: list[dict[int, tuple[int, int]]] = []
    chosen: list[tuple[int, int]] = []
    string_counts: dict[int, int] = defaultdict(int)

    def backtrack(
        idx: int,
        min_non_open: int | None,
        max_non_open: int | None,
        has_open: bool,
    ) -> None:
        if idx == len(unique_midis):
            if (
                has_open
                and max_non_open is not None
                and max_non_open > open_position_max_fret
                and not is_open_bass_pedal_voicing(chosen)
            ):
                return
            grips.append({m: sf for m, sf in zip(unique_midis, chosen)})
            return

        prev_s = chosen[-1][0] if chosen else -1
        prev_m = unique_midis[idx - 1] if idx > 0 else None
        cur_m = unique_midis[idx]
        cur_open_strings = {s for s, f in chosen if f == 0}

        for s_idx, fret in per_pitch_opts[idx]:
            # Keep ascending arpeggio pitches on non-decreasing strings (natural chord geometry)
            if s_idx < prev_s:
                continue
            # Avoid 2+-string internal gaps between adjacent chord tones
            if prev_s >= 0 and (s_idx - prev_s) > 2:
                continue
            # Allow at most 2 pitches on the same string, and only when they are close (<= 3 st)
            if string_counts[s_idx] >= 2:
                continue
            if s_idx == prev_s and prev_m is not None and (cur_m - prev_m) > 3:
                continue

            new_min = min_non_open
            new_max = max_non_open
            new_open = has_open or (fret == 0)
            if fret > 0:
                new_min = fret if new_min is None else min(new_min, fret)
                new_max = fret if new_max is None else max(new_max, fret)
                if new_max - new_min > max_span:
                    continue
            if new_open and new_max is not None and new_max > open_position_max_fret:
                cand_open_strings = cur_open_strings | ({s_idx} if fret == 0 else set())
                if len(cand_open_strings) > 1 or any(os > 2 for os in cand_open_strings):
                    continue

            string_counts[s_idx] += 1
            chosen.append((s_idx, fret))
            backtrack(idx + 1, new_min, new_max, new_open)
            chosen.pop()
            string_counts[s_idx] -= 1

    backtrack(0, None, None, False)
    return grips


def _score_arpeggio_cell_grip(
    grip: dict[int, tuple[int, int]],
    midi_seq: Sequence[int],
    weights: FretboardWeights,
) -> tuple[float, float | None]:
    """Score a candidate grip on an arpeggio cell's pitch sequence; returns `(cost, anchor)`."""
    cost = 0.0
    for i in range(len(midi_seq) - 1):
        m0, m1 = midi_seq[i], midi_seq[i + 1]
        if m0 == m1:
            continue
        s0, _ = grip[m0]
        s1, _ = grip[m1]
        if s0 == s1:
            interval = abs(m1 - m0)
            # Heavily penalize same-string arpeggio leaps (>= 3 st) that choke ringing chord tones
            cost += 3.5 if interval >= 3 else 0.35
        else:
            skip = max(0, abs(s1 - s0) - 1)
            cost += 0.6 * skip

    non_open = [f for _, f in grip.values() if f > 0]
    span = (max(non_open) - min(non_open)) if len(non_open) > 1 else 0
    cost += 0.35 * span
    if span > 3:
        cost += 1.2 * (span - 3)

    # Reward true 1-note-per-string ringing chord shapes
    if len({s for s, _ in grip.values()}) == len(grip):
        cost -= 0.6

    anchor = (0.5 * (min(non_open) + max(non_open))) if non_open else None
    if anchor is not None:
        if anchor > weights.high_neck_start_fret:
            cost += 0.14 * (anchor - weights.high_neck_start_fret)
        if anchor > 11.5:
            cost += 0.45 * (anchor - 11.5)
    # Discourage cramped high-fret voicings on thick wound bass strings (E/A/D above fret 12)
    for s_idx, fret in grip.values():
        if s_idx <= 2 and fret >= 13:
            cost += 0.65 * (fret - 12)

    # Slight preference for contiguous all-fretted shapes when available, matching _emission_cost
    if any(f == 0 for _, f in grip.values()) and non_open and max(non_open) > weights.open_position_max_fret:
        cost += weights.open_with_high_fret_weight * 1.25

    return cost, anchor


def _extract_standalone_arpeggio_grips(
    active_beats: Sequence[tuple[BeatRecord, float]],
    pass1_voicings: Sequence[Voicing],
    *,
    tuning: Sequence[int],
    capo: int,
    max_fret: int,
    max_span: int,
    claimed_beats: set[int],
    weights: FretboardWeights,
) -> dict[int, set[tuple[int, int]]]:
    """Detect standalone cyclic single-note arpeggio cells (no nearby 3-note chord block)
    and select compact, ringing 1-note-per-string grips anchored to surrounding phrases.
    """
    # Guitar-only heuristic (bass lines don't sustain 3–4 string chord grips)
    if len(tuning) < 5 or (tuning and min(tuning) < 36):
        return {}

    n_beats = len(active_beats)
    if n_beats < 5:
        return {}

    def is_eligible_beat(idx: int) -> bool:
        if idx in claimed_beats:
            return False
        bt = active_beats[idx][0]
        if len(bt.notes) != 1:
            return False
        n = bt.notes[0]
        if n.muted or n.has_bend:
            return False
        return True

    def is_legato_beat(idx: int) -> bool:
        n = active_beats[idx][0].notes[0]
        if n.hopo_origin or n.hopo_destination:
            return True
        if n.slide_flags is not None and bool(n.slide_flags & 0b11):
            return True
        return False

    # 1. Greedily segment contiguous single-note runs into cyclic arpeggio cells
    # Each cell: (start_idx, end_idx_excl, unique_sorted_midis, midi_seq)
    cells: list[tuple[int, int, list[int], list[int]]] = []
    i = 0
    while i < n_beats:
        if not is_eligible_beat(i):
            i += 1
            continue

        u_set: set[int] = {active_beats[i][0].notes[0].midi}
        j = i + 1
        while j < n_beats and is_eligible_beat(j) and active_beats[j][1] < 1.0:
            m = active_beats[j][0].notes[0].midi
            new_u = u_set | {m}
            if len(new_u) > 4 or (max(new_u) - min(new_u)) > 16:
                break
            u_set = new_u
            j += 1

        seg_len = j - i
        if seg_len >= 5 and 3 <= len(u_set) <= 4:
            u_sorted = sorted(u_set)
            pitch_span = u_sorted[-1] - u_sorted[0]
            seq = [active_beats[k][0].notes[0].midi for k in range(i, j)]
            steps = [abs(seq[k + 1] - seq[k]) for k in range(len(seq) - 1) if seq[k + 1] != seq[k]]
            if pitch_span >= 5 and steps:
                leap_frac = sum(1 for st in steps if st >= 3) / len(steps)
                mean_step = sum(steps) / len(steps)
                if leap_frac >= 0.50 and mean_step >= 2.5:
                    cells.append((i, j, u_sorted, seq))
                    i = j
                    continue
        i += 1

    if not cells:
        return {}

    def cell_pass1_metrics(c_start: int, c_end: int) -> tuple[int, bool, int]:
        """Return `(same_string_leaps, has_open_high_clash, non_open_span)` for Pass 1 on `[c_start, c_end)`."""
        p1_sfs = [pass1_voicings[k][0] for k in range(c_start, c_end)]
        p1_midis = [active_beats[k][0].notes[0].midi for k in range(c_start, c_end)]
        same_str_leaps = sum(
            1
            for k in range(len(p1_sfs) - 1)
            if p1_sfs[k][0] == p1_sfs[k + 1][0] and abs(p1_midis[k + 1] - p1_midis[k]) >= 3
        )
        non_open_f = [f for _, f in p1_sfs if f > 0]
        has_open = any(f == 0 for _, f in p1_sfs)
        open_high = (
            has_open
            and bool(non_open_f)
            and max(non_open_f) > weights.open_position_max_fret
            and not is_open_bass_pedal_voicing(p1_sfs)
        )
        span = (max(non_open_f) - min(non_open_f)) if len(non_open_f) > 1 else 0
        return same_str_leaps, open_high, span

    # Keep only cells where Pass 1 actually has an arpeggio-ergonomics flaw
    # (same-string leap >= 3 st, open+high-fret clash, or wide >= 5-fret spread)
    flawed_cells = [
        cell
        for cell in cells
        if (lambda m: m[0] >= 1 or m[1] or m[2] >= 5)(cell_pass1_metrics(cell[0], cell[1]))
    ]
    if not flawed_cells:
        return {}

    # 2. Group consecutive flawed arpeggio cells into chains separated by rests / non-arpeggio beats
    chains: list[list[tuple[int, int, list[int], list[int]]]] = []
    for cell in flawed_cells:
        if not chains:
            chains.append([cell])
            continue
        prev_end = chains[-1][-1][1]
        cur_start = cell[0]
        # Same chain if adjacent (or at most 2 connecting beats and no >= 4-beat rest)
        gap_beats = cur_start - prev_end
        max_rest = max((active_beats[k][1] for k in range(prev_end, min(n_beats, cur_start + 1))), default=0.0)
        if gap_beats <= 2 and max_rest < 4.0:
            chains[-1].append(cell)
        else:
            chains.append([cell])

    grip_prefs: dict[int, set[tuple[int, int]]] = {}

    for chain in chains:
        # Enumerate scored candidate grips for every cell in the chain
        chain_cands: list[list[tuple[dict[int, tuple[int, int]], float, float | None]]] = []
        valid_chain = True
        for _, _, u_sorted, seq in chain:
            raw_grips = _enumerate_arpeggio_cell_grips(
                u_sorted,
                tuning=tuning,
                capo=capo,
                max_fret=max_fret,
                max_span=max_span,
                open_position_max_fret=weights.open_position_max_fret,
            )
            if not raw_grips:
                valid_chain = False
                break
            scored = []
            for g in raw_grips:
                c, anc = _score_arpeggio_cell_grip(g, seq, weights)
                scored.append((g, c, anc))
            chain_cands.append(scored)

        if not valid_chain or not chain_cands:
            continue

        # Entry & exit context anchors from surrounding non-chain Pass 1 beats (within <= 2 bars)
        first_idx = chain[0][0]
        last_idx = chain[-1][1] - 1
        first_bar = active_beats[first_idx][0].bar_index
        last_bar = active_beats[last_idx][0].bar_index

        entry_anchor: float | None = None
        if first_idx > 0 and active_beats[first_idx][1] < 4.0:
            prev_bar = active_beats[first_idx - 1][0].bar_index
            if first_bar - prev_bar <= 2:
                entry_anchor = voicing_anchor(pass1_voicings[first_idx - 1])

        exit_anchor: float | None = None
        if last_idx + 1 < n_beats and active_beats[last_idx + 1][1] < 4.0:
            next_bar = active_beats[last_idx + 1][0].bar_index
            if next_bar - last_bar <= 2:
                exit_anchor = voicing_anchor(pass1_voicings[last_idx + 1])

        def anchor_dist(a0: float | None, a1: float | None) -> float:
            if a0 is not None and a1 is not None:
                return abs(a1 - a0)
            if a0 is None and a1 is None:
                return 0.0
            a = a1 if a0 is None else a0
            return 0.0 if a <= weights.open_position_max_fret else 0.5 * a

        # Mini-Viterbi across cells in the chain for smooth neck-position continuity
        n_cells = len(chain_cands)
        dp: list[list[float]] = []
        bp: list[list[int]] = []

        dp0 = []
        for _, c, anc in chain_cands[0]:
            e_cost = 0.75 * anchor_dist(entry_anchor, anc) if entry_anchor is not None else 0.0
            dp0.append(c + e_cost)
        dp.append(dp0)
        bp.append([-1] * len(chain_cands[0]))

        for ci in range(1, n_cells):
            cur_dp = [math.inf] * len(chain_cands[ci])
            cur_bp = [-1] * len(chain_cands[ci])
            for j, (_, cj, anc_j) in enumerate(chain_cands[ci]):
                for p, (_, _, anc_p) in enumerate(chain_cands[ci - 1]):
                    tot = dp[ci - 1][p] + 0.85 * anchor_dist(anc_p, anc_j) + cj
                    if tot < cur_dp[j]:
                        cur_dp[j] = tot
                        cur_bp[j] = p
            dp.append(cur_dp)
            bp.append(cur_bp)

        # Add exit anchor continuity on the final cell
        final_scores = [
            dp[-1][j] + (0.75 * anchor_dist(chain_cands[-1][j][2], exit_anchor) if exit_anchor is not None else 0.0)
            for j in range(len(chain_cands[-1]))
        ]
        chosen_c = [0] * n_cells
        chosen_c[-1] = min(range(len(final_scores)), key=lambda j: final_scores[j])
        for ci in range(n_cells - 1, 0, -1):
            chosen_c[ci - 1] = bp[ci][chosen_c[ci]]

        for (c_start, c_end, _, seq), cand_idx, cands in zip(chain, chosen_c, chain_cands):
            best_grip = cands[cand_idx][0]
            old_leaps, old_open_high, old_span = cell_pass1_metrics(c_start, c_end)
            new_leaps = sum(
                1
                for k in range(len(seq) - 1)
                if seq[k] != seq[k + 1]
                and best_grip[seq[k]][0] == best_grip[seq[k + 1]][0]
                and abs(seq[k + 1] - seq[k]) >= 3
            )
            new_non_open = [f for _, f in best_grip.values() if f > 0]
            new_span = (max(new_non_open) - min(new_non_open)) if len(new_non_open) > 1 else 0
            improves = (new_leaps < old_leaps) or old_open_high or (new_span < old_span)
            if not improves:
                continue
            for b_idx in range(c_start, c_end):
                if is_legato_beat(b_idx):
                    continue
                m = active_beats[b_idx][0].notes[0].midi
                if m in best_grip:
                    grip_prefs[b_idx] = {best_grip[m]}

    return grip_prefs


def _run_viterbi_pass(
    active_beats: Sequence[tuple[BeatRecord, float]],
    originals: Sequence[Voicing],
    candidates: list[list[tuple[Voicing, bool]]],
    tied_pairs_list: Sequence[Sequence[tuple[int, int]]],
    weights: FretboardWeights,
    grip_prefs: dict[int, set[tuple[int, int]]] | None = None,
) -> list[int]:
    """Run a single forward-backward Viterbi DP pass and return chosen candidate indices."""
    n_beats = len(active_beats)
    dp: list[list[float]] = []
    backptr: list[list[int]] = []

    prefs0 = grip_prefs.get(0) if grip_prefs else None
    dp0 = [
        _emission_cost(v, originals[0], active_beats[0][0].notes, is_fb, weights, prefs0)
        for v, is_fb in candidates[0]
    ]
    dp.append(dp0)
    backptr.append([-1] * len(candidates[0]))

    for t in range(1, n_beats):
        prev_beat = active_beats[t - 1][0]
        cur_beat, rest_q = active_beats[t]
        prev_cands = candidates[t - 1]
        cur_cands = candidates[t]
        prev_dp = dp[t - 1]
        tied_pairs = tied_pairs_list[t]
        prefs_t = grip_prefs.get(t) if grip_prefs else None

        cur_dp = [math.inf] * len(cur_cands)
        cur_bp = [-1] * len(cur_cands)

        for j, (cur_v, cur_fb) in enumerate(cur_cands):
            em = _emission_cost(cur_v, originals[t], cur_beat.notes, cur_fb, weights, prefs_t)
            best_cost = math.inf
            best_i = -1
            for i, (prev_v, _) in enumerate(prev_cands):
                if math.isinf(prev_dp[i]):
                    continue
                tr = _transition_cost(
                    prev_v,
                    cur_v,
                    prev_beat.notes,
                    cur_beat.notes,
                    tied_pairs,
                    rest_q,
                    weights,
                )
                if math.isinf(tr):
                    continue
                total = prev_dp[i] + tr + em
                if total < best_cost:
                    best_cost = total
                    best_i = i
            cur_dp[j] = best_cost
            cur_bp[j] = best_i

        # Defensive safeguard: if every path became inf (e.g. pathological chord+tie),
        # fall back to the original Songsterr voicing for beat t.
        if all(math.isinf(c) for c in cur_dp):
            orig_v = originals[t]
            if not any(v == orig_v for v, _ in cur_cands):
                cur_cands.append((orig_v, True))
                cur_dp.append(math.inf)
                cur_bp.append(-1)
            orig_idx = next(idx for idx, (v, _) in enumerate(cur_cands) if v == orig_v)
            best_prev = min(range(len(prev_dp)), key=lambda i: prev_dp[i])
            cur_dp[orig_idx] = prev_dp[best_prev] + weights.fallback_penalty
            cur_bp[orig_idx] = best_prev

        dp.append(cur_dp)
        backptr.append(cur_bp)

    best_last = min(range(len(dp[-1])), key=lambda i: dp[-1][i])
    chosen_indices = [0] * n_beats
    chosen_indices[-1] = best_last
    for t in range(n_beats - 1, 0, -1):
        chosen_indices[t - 1] = backptr[t][chosen_indices[t]]
    return chosen_indices


def _optimize_voice_beats(
    all_beats: Sequence[BeatRecord],
    tuning: Sequence[int],
    capo: int,
    max_fret: int,
    max_span: int,
    weights: FretboardWeights,
) -> tuple[list[tuple[BeatRecord, Voicing, Voicing, float]], float, float]:
    """Run Viterbi DP over chronological beats of a single voice.

    Returns `(beat_assignments, travel_before, travel_after)` where each item in
    `beat_assignments` is `(beat, orig_voicing, opt_voicing, rest_quarters_before)`.
    """
    # Filter to pitched non-rest beats while tracking intervening rest durations.
    # Purely muted dead-note beats (`x` chugs) have no real pitch and should keep their
    # original string/fret without dragging hand-position anchors to fret 0!
    active_beats: list[tuple[BeatRecord, float]] = []
    muted_passthrough: list[tuple[BeatRecord, Voicing, Voicing, float]] = []
    accum_rest = 0.0
    for beat in all_beats:
        if beat.is_rest:
            accum_rest += beat.duration_quarters
        elif all(n.muted and not n.tie_origin and not n.tie_destination for n in beat.notes):
            orig_v = tuple((n.string_idx, n.fret) for n in beat.notes)
            muted_passthrough.append((beat, orig_v, orig_v, accum_rest))
            # Count percussive muted chugs as small rhythmic gaps (preserves sliding-riff continuity)
            accum_rest += 0.25 * beat.duration_quarters
        else:
            active_beats.append((beat, accum_rest))
            accum_rest = 0.0

    if not active_beats:
        return muted_passthrough, 0.0, 0.0

    n_beats = len(active_beats)
    originals: list[Voicing] = [
        tuple((n.string_idx, n.fret) for n in b.notes) for b, _ in active_beats
    ]

    # Identify tied pairs between consecutive beats (ties only link adjacent beats with no rest)
    tied_pairs_list: list[list[tuple[int, int]]] = [[] for _ in range(n_beats)]
    in_tie_chain: list[bool] = [False] * n_beats
    for t in range(1, n_beats):
        beat_t, rest_q = active_beats[t]
        if rest_q == 0.0:
            pairs = _match_tied_pairs(active_beats[t - 1][0].notes, beat_t.notes)
            if pairs:
                tied_pairs_list[t] = pairs
                in_tie_chain[t - 1] = True
                in_tie_chain[t] = True

    # Enumerate candidate voicings for each beat
    candidates: list[list[tuple[Voicing, bool]]] = []
    for t, (beat_t, _) in enumerate(active_beats):
        voicings, used_fb = enumerate_beat_voicings(
            beat_t.notes,
            tuning=tuning,
            capo=capo,
            max_fret=max_fret,
            max_span=max_span,
        )
        cands = [(v, used_fb) for v in voicings]
        # Guarantee tie chains always have a feasible fallback path via original voicing
        if in_tie_chain[t] and originals[t] not in voicings:
            cands.append((originals[t], True))
        candidates.append(cands)

    # Pass 1: standard Viterbi to establish ergonomic voicings for multi-note chords
    chosen_indices = _run_viterbi_pass(active_beats, originals, candidates, tied_pairs_list, weights)

    # Pass 2: propagate resolved 3+ note chord shapes AND standalone cyclic arpeggio grips
    # into surrounding single-note arpeggio runs
    if weights.arpeggio_chord_grip_bonus > 0.0:
        pass1_voicings = [candidates[t][chosen_indices[t]][0] for t in range(n_beats)]
        pass1_fallbacks = [candidates[t][chosen_indices[t]][1] for t in range(n_beats)]
        grip_prefs = _extract_arpeggio_chord_grips(active_beats, pass1_voicings, pass1_fallbacks)
        standalone_prefs = _extract_standalone_arpeggio_grips(
            active_beats,
            pass1_voicings,
            tuning=tuning,
            capo=capo,
            max_fret=max_fret,
            max_span=max_span,
            claimed_beats=set(grip_prefs.keys()),
            weights=weights,
        )
        for b_idx, sfs in standalone_prefs.items():
            if b_idx not in grip_prefs:
                grip_prefs[b_idx] = sfs
        if grip_prefs:
            chosen_indices = _run_viterbi_pass(
                active_beats, originals, candidates, tied_pairs_list, weights, grip_prefs=grip_prefs
            )

    assignments: list[tuple[BeatRecord, Voicing, Voicing, float]] = []
    for t in range(n_beats):
        beat_t, rest_q = active_beats[t]
        opt_v = candidates[t][chosen_indices[t]][0]
        assignments.append((beat_t, originals[t], opt_v, rest_q))

    # Measure total fret travel before vs after across consecutive non-rest beats
    travel_before = 0.0
    travel_after = 0.0
    for t in range(1, n_beats):
        _, prev_orig, prev_opt, _ = assignments[t - 1]
        _, cur_orig, cur_opt, _ = assignments[t]
        ab0, ab1 = voicing_anchor(prev_orig), voicing_anchor(cur_orig)
        aa0, aa1 = voicing_anchor(prev_opt), voicing_anchor(cur_opt)
        if ab0 is not None and ab1 is not None:
            travel_before += abs(ab1 - ab0)
        if aa0 is not None and aa1 is not None:
            travel_after += abs(aa1 - aa0)

    return assignments + muted_passthrough, travel_before, travel_after


def optimize_track(
    doc: GPDocument,
    track_idx: int,
    *,
    max_fret: int = 22,
    max_span: int = 4,
    weights: FretboardWeights | None = None,
) -> OptimizationResult:
    """Optimize fretboard fingerings for a fretted track using Viterbi DP.

    Does NOT mutate `doc` directly; returns an `OptimizationResult` whose
    `.updates` list can be passed to `doc.apply_fingering_updates(res.updates, track_idx=track_idx)`.
    """
    track = doc.get_track(track_idx)
    if not track.is_fretted:
        raise ValueError(
            f"Track {track_idx} ({track.name!r}, type={track.instrument_type!r}) "
            "is not a fretted instrument and cannot be fretboard-optimized."
        )

    w = weights or FretboardWeights()
    all_beats = doc.get_track_beats(track_idx, include_rests=True)

    beats_by_voice: dict[int, list[BeatRecord]] = defaultdict(list)
    for b in all_beats:
        beats_by_voice[b.voice_slot].append(b)

    updates: list[FingeringUpdate] = []
    total_notes = 0
    total_before = 0.0
    total_after = 0.0
    jump_reductions: list[JumpReduction] = []

    for v_slot in sorted(beats_by_voice.keys()):
        assignments, tb, ta = _optimize_voice_beats(
            beats_by_voice[v_slot],
            tuning=track.tuning,
            capo=track.capo,
            max_fret=max_fret,
            max_span=max_span,
            weights=w,
        )
        total_before += tb
        total_after += ta

        for beat, orig_v, opt_v, _ in assignments:
            total_notes += len(beat.notes)
            for note, (os, of), (ns, nf) in zip(beat.notes, orig_v, opt_v):
                if (ns, nf) != (os, of):
                    updates.append(
                        FingeringUpdate(
                            occurrence_key=note.occurrence_key,
                            new_string=ns,
                            new_fret=nf,
                            old_string=os,
                            old_fret=of,
                            midi=note.midi,
                        )
                    )

        # Collect concrete fret-jump reductions
        for t in range(1, len(assignments)):
            prev_beat, prev_orig, prev_opt, _ = assignments[t - 1]
            cur_beat, cur_orig, cur_opt, rest_q = assignments[t]
            if all(n.muted for n in prev_beat.notes) or all(n.muted for n in cur_beat.notes):
                continue
            ab0, ab1 = voicing_anchor(prev_orig), voicing_anchor(cur_orig)
            aa0, aa1 = voicing_anchor(prev_opt), voicing_anchor(cur_opt)
            if ab0 is None or ab1 is None or aa0 is None or aa1 is None:
                continue
            jb = abs(ab1 - ab0)
            ja = abs(aa1 - aa0)
            if jb - ja > 0.5:
                jump_reductions.append(
                    JumpReduction(
                        bar_from=prev_beat.bar_index,
                        bar_to=cur_beat.bar_index,
                        rest_quarters_between=rest_q,
                        before_from=prev_orig,
                        before_to=cur_orig,
                        after_from=prev_opt,
                        after_to=cur_opt,
                        jump_before=jb,
                        jump_after=ja,
                    )
                )

    jump_reductions.sort(key=lambda r: (r.reduction, r.jump_before), reverse=True)

    return OptimizationResult(
        track_idx=track_idx,
        track_name=track.name,
        total_notes=total_notes,
        relocated_notes=len(updates),
        updates=updates,
        total_fret_travel_before=round(total_before, 2),
        total_fret_travel_after=round(total_after, 2),
        biggest_jump_reductions=jump_reductions,
    )


def optimize_tracks(
    doc: GPDocument,
    track_indices: Sequence[int],
    *,
    max_fret: int = 22,
    max_span: int = 4,
    weights: FretboardWeights | None = None,
    apply: bool = True,
) -> list[OptimizationResult]:
    """Optimize multiple fretted tracks in one document (applying CoW updates per track when `apply=True`)."""
    unique_indices = list(dict.fromkeys(int(i) for i in track_indices))
    if not unique_indices:
        raise ValueError("At least one track index is required for optimization")

    results: list[OptimizationResult] = []
    for tidx in unique_indices:
        res = optimize_track(
            doc,
            tidx,
            max_fret=max_fret,
            max_span=max_span,
            weights=weights,
        )
        if apply:
            doc.apply_fingering_updates(res.updates, track_idx=tidx)
        results.append(res)
    return results


def analyze_track_ergonomics(
    doc: GPDocument,
    track_idx: int,
    *,
    max_fret: int = 22,
    max_span: int = 4,
    large_shift_frets: float = 7.0,
    weights: FretboardWeights | None = None,
) -> TrackErgonomicsReport:
    """Audit a fretted track for ergonomic and structural defects using all hardened rules.

    Mirrors the exact exemptions and penalties of `_emission_cost`, `_transition_cost`, and
    `_extract_standalone_arpeggio_grips`:
    - Purely muted dead-note beats (`x` chugs) are ignored so percussive scratches never false-flag
      anchors or fret jumps.
    - Open+high-fret clashes exempt idiomatic open-bass-pedal upper triads/dyads (`is_open_bass_pedal_voicing`,
      e.g. `x-x-0-11-10-10`).
    - Inverted chord reaches exempt compact upper-string F-shape major triads (`is_upper_f_shape_inversion`,
      e.g. `x-x-7-6-5-5`).
    - Close-interval dyads (`<= 7` st) require adjacent strings (`gap == 0`), while `>= 8` st 6ths/octaves
      naturally skip 1 string.
    - High-wound 3+ note chords flag thick wound bass strings (`E/A >= 10` above `min_f` or `>= 11`,
      `D >= 12` above `min_f`).
    """
    track = doc.get_track(track_idx)
    if not track.is_fretted:
        raise ValueError(
            f"Track {track_idx} ({track.name!r}, type={track.instrument_type!r}) "
            "is not a fretted instrument."
        )

    w = weights or FretboardWeights()
    report = TrackErgonomicsReport(
        track_idx=track_idx,
        track_name=track.name,
        total_notes=len([n for n in doc.get_track_notes(track_idx) if not n.muted]),
        active_beats=0,
        broken_ties=doc.verify_tie_consistency(track_idx),
        tuning_midi_violations=doc.verify_tuning_midi_invariance(track_idx),
    )

    all_beats = doc.get_track_beats(track_idx, include_rests=True)
    beats_by_voice: dict[int, list[BeatRecord]] = defaultdict(list)
    for b in all_beats:
        beats_by_voice[b.voice_slot].append(b)

    total_travel = 0.0
    active_count = 0

    def _classify_voicing_issues(
        voicing: Voicing,
        ns: Sequence[NoteRecord],
    ) -> list[tuple[str, str]]:
        """Return `(category, detail)` defects present on a single beat voicing."""
        found: list[tuple[str, str]] = []
        non_open_v = [f for _, f in voicing if f > 0]
        span_v = (max(non_open_v) - min(non_open_v)) if len(non_open_v) > 1 else 0

        for n, (s_i, f_i) in zip(ns, voicing):
            if f_i < 0 or f_i > max_fret:
                found.append(("out_of_range_fret", f"s{s_i}:f{f_i} outside [0..{max_fret}]"))
            if n.has_bend and f_i == 0:
                found.append(("open_string_bend", f"open-string bend on s{s_i}:f0 (MIDI {n.midi})"))

        if len(voicing) >= 2:
            if span_v > max_span:
                found.append(("wide_span_chord", f"non-open fret span {span_v} > {max_span}"))

            strings = sorted(s for s, _ in voicing)
            gaps = [max(0, (strings[k + 1] - strings[k]) - 1) for k in range(len(strings) - 1)]
            max_gap = max(gaps, default=0)
            if max_gap >= 2:
                found.append(("multi_string_skip_chord", f"internal string gap {max_gap} >= 2"))
            elif len(voicing) == 2 and max_gap >= 1 and abs(ns[0].midi - ns[1].midi) <= 7:
                found.append(
                    ("close_dyad_skip", f"close dyad ({abs(ns[0].midi - ns[1].midi)} st) skips {max_gap} string(s)")
                )

            by_string = sorted((s, f) for s, f in voicing if f > 0)
            min_f = min(non_open_v) if non_open_v else 0
            index_barre = is_index_rooted_barre(by_string, min_f, span_v)
            if not index_barre:
                found_inv = False
                for i_lo in range(len(by_string)):
                    s_lo, f_lo = by_string[i_lo]
                    for i_hi in range(i_lo + 1, len(by_string)):
                        s_hi, f_hi = by_string[i_hi]
                        if (s_hi - s_lo) >= 2 and (f_lo - f_hi) >= 2:
                            if not is_upper_f_shape_inversion(s_lo, f_lo, f_hi, span_v):
                                found.append(
                                    ("inverted_reach_chord", f"inverted reach s{s_lo}:f{f_lo} vs s{s_hi}:f{f_hi}")
                                )
                                found_inv = True
                                break
                    if found_inv:
                        break

            if len(non_open_v) >= 3:
                for s_idx, f_val in by_string:
                    is_bad_wound = (
                        (s_idx <= 1 and f_val >= 10 and f_val > min_f and not index_barre)
                        or (s_idx == 2 and f_val >= 13 and f_val > min_f and span_v >= 3)
                    )
                    if is_bad_wound:
                        found.append(
                            ("high_wound_chord", f"high wound chord note s{s_idx}:f{f_val} (min fret {min_f})")
                        )
                        break

            if (
                any(f == 0 for _, f in voicing)
                and non_open_v
                and max(non_open_v) > w.open_position_max_fret
                and not is_open_bass_pedal_voicing(voicing)
            ):
                found.append(("open_high_clash", f"open string combined with high fret {max(non_open_v)}"))

        return found

    clean_alt_cache: dict[tuple[tuple[int, bool], ...], bool] = {}

    def _has_defect_free_alternative(ns: Sequence[NoteRecord]) -> bool:
        sig = tuple(sorted((n.midi, n.has_bend) for n in ns))
        if sig in clean_alt_cache:
            return clean_alt_cache[sig]
        cands, used_fb = enumerate_beat_voicings(
            ns, tuning=track.tuning, capo=track.capo, max_fret=max_fret, max_span=max_span
        )
        ok = (not used_fb) and any(not _classify_voicing_issues(cv, ns) for cv in cands)
        clean_alt_cache[sig] = ok
        return ok

    for v_slot in sorted(beats_by_voice.keys()):
        prev_beat: BeatRecord | None = None
        prev_notes: list[NoteRecord] = []
        prev_voicing: Voicing | None = None
        prev_anchor: float | None = None
        accum_rest = 0.0

        for beat in beats_by_voice[v_slot]:
            if beat.is_rest:
                accum_rest += beat.duration_quarters
                continue
            if all(n.muted and not n.tie_origin and not n.tie_destination for n in beat.notes):
                accum_rest += 0.25 * beat.duration_quarters
                continue

            ns = [n for n in beat.notes if not n.muted]
            if not ns:
                accum_rest += 0.25 * beat.duration_quarters
                continue

            active_count += 1
            voicing: Voicing = tuple((n.string_idx, n.fret) for n in ns)
            cur_anchor = voicing_anchor(voicing)

            for n in ns:
                if (
                    n.has_bend
                    and n.fret == 1
                    and prev_anchor is not None
                    and prev_anchor > w.open_position_max_fret
                ):
                    report.nut_bends.append(
                        ErgonomicIssue(
                            beat.bar_index,
                            beat.beat_index_in_voice,
                            "nut_bend",
                            voicing,
                            f"fret-1 bend on s{n.string_idx}:f1 after mid-neck anchor {prev_anchor:.1f}",
                        )
                    )

            raw_issues = _classify_voicing_issues(voicing, ns)
            if raw_issues:
                avoidable = _has_defect_free_alternative(ns)
                for cat, detail in raw_issues:
                    iss = ErgonomicIssue(beat.bar_index, beat.beat_index_in_voice, cat, voicing, detail)
                    if cat == "open_string_bend":
                        report.open_string_bends.append(iss)
                    elif not avoidable:
                        report.intrinsic_pitch_stretches.append(iss)
                    elif cat == "out_of_range_fret":
                        report.out_of_range_frets.append(iss)
                    elif cat == "wide_span_chord":
                        report.wide_span_chords.append(iss)
                    elif cat == "multi_string_skip_chord":
                        report.multi_string_skip_chords.append(iss)
                    elif cat == "close_dyad_skip":
                        report.close_dyad_skips.append(iss)
                    elif cat == "inverted_reach_chord":
                        report.inverted_reach_chords.append(iss)
                    elif cat == "high_wound_chord":
                        report.high_wound_chords.append(iss)
                    elif cat == "open_high_clash":
                        report.open_high_clashes.append(iss)

            if prev_voicing is not None and prev_beat is not None:
                if prev_anchor is not None and cur_anchor is not None:
                    dist = abs(cur_anchor - prev_anchor)
                    total_travel += dist
                    if accum_rest < 4.0 and dist >= large_shift_frets:
                        report.large_shifts.append(
                            ErgonomicIssue(
                                beat.bar_index,
                                beat.beat_index_in_voice,
                                "large_shift",
                                voicing,
                                f"jump {dist:.1f} frets from bar {prev_beat.bar_index + 1} ({prev_anchor:.1f} -> {cur_anchor:.1f})",
                            )
                        )

                if accum_rest == 0.0 and len(prev_voicing) == 1 and len(voicing) == 1:
                    p_note = prev_notes[0]
                    c_note = ns[0]
                    is_hopo = p_note.hopo_origin and c_note.hopo_destination
                    is_slide = p_note.slide_flags is not None and bool(p_note.slide_flags & 0b11)
                    prev_s = prev_voicing[0][0]
                    same_str_fret = c_note.midi - track.tuning[prev_s] - track.capo
                    same_str_playable = (1 if c_note.has_bend else 0) <= same_str_fret <= max_fret
                    if (is_hopo or is_slide) and prev_s != voicing[0][0] and same_str_playable:
                        report.broken_legato_transitions.append(
                            ErgonomicIssue(
                                beat.bar_index,
                                beat.beat_index_in_voice,
                                "broken_legato",
                                voicing,
                                f"legato/slide switched string s{prev_s} -> s{voicing[0][0]}",
                            )
                        )

            prev_beat = beat
            prev_notes = ns
            prev_voicing = voicing
            prev_anchor = cur_anchor
            accum_rest = 0.0

    report.active_beats = active_count
    report.total_fret_travel = round(total_travel, 2)
    return report


def analyze_tracks_ergonomics(
    doc: GPDocument,
    track_indices: Sequence[int] | None = None,
    *,
    max_fret: int = 22,
    max_span: int = 4,
    large_shift_frets: float = 7.0,
    weights: FretboardWeights | None = None,
) -> list[TrackErgonomicsReport]:
    """Audit all specified (or all fretted) tracks in `doc` using `analyze_track_ergonomics`."""
    indices = (
        [t.track_index for t in doc.list_tracks() if t.is_fretted]
        if track_indices is None
        else list(dict.fromkeys(int(i) for i in track_indices))
    )
    return [
        analyze_track_ergonomics(
            doc,
            tidx,
            max_fret=max_fret,
            max_span=max_span,
            large_shift_frets=large_shift_frets,
            weights=weights,
        )
        for tidx in indices
    ]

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
from itertools import combinations
import math
from typing import Mapping, Sequence

from ai_tab_refiner.gp_io import (
    BeatRecord,
    FingeringUpdate,
    GPDocument,
    NotePitchUpdate,
    NoteRecord,
    resolve_track_tuning_overrides,
    tuning_label_for_pitches,
)

Voicing = tuple[tuple[int, int], ...]  # tuple of (string_idx, fret) aligned with beat.notes


@dataclass(frozen=True)
class FretboardWeights:
    """Cost function weights for the Viterbi fretboard optimizer."""

    shift_weight: float = 1.0
    large_shift_threshold: float = 5.0
    large_shift_quadratic: float = 0.15
    span_weight: float = 0.05
    wide_span_weight: float = 0.85
    nut_wide_span_weight: float = 4.0
    high_neck_weight: float = 0.08
    high_neck_start_fret: float = 7.0
    above_12_weight: float = 0.06
    open_string_bonus: float = 0.35
    open_position_max_fret: float = 4.5
    open_with_high_fret_weight: float = 3.0
    string_skip_weight: float = 0.75
    chord_string_gap_weight: float = 0.25
    chord_split_block_gap_weight: float = 9.5
    chord_close_dyad_skip_weight: float = 5.0
    chord_multi_gap_weight: float = 4.5
    chord_inverted_reach_weight: float = 2.0
    chord_high_wound_weight: float = 2.6
    chord_string_set_change_weight: float = 1.6
    chord_open_bonus_scale: float = 0.0
    arpeggio_chord_grip_bonus: float = 2.8
    single_bar_box_bonus: float = 18.0
    bend_nut_proximity_cost: float = 1.0
    hopo_slide_string_change_penalty: float = 28.0
    low_string_mud_weight: float = 0.0
    is_bass_profile: bool = False
    is_acoustic_profile: bool = False
    original_tiebreak: float = 0.02
    fallback_penalty: float = 50.0


BASS_FRETBOARD_WEIGHTS = FretboardWeights(
    is_bass_profile=True,
    large_shift_threshold=4.0,
    large_shift_quadratic=0.22,
    wide_span_weight=1.35,
    nut_wide_span_weight=6.0,
    high_neck_weight=0.09,
    high_neck_start_fret=5.0,
    above_12_weight=0.10,
    open_string_bonus=0.22,
    open_position_max_fret=3.5,
    string_skip_weight=0.85,
    low_string_mud_weight=0.55,
)

ACOUSTIC_FRETBOARD_WEIGHTS = FretboardWeights(
    is_acoustic_profile=True,
)


def is_bass_tuning_or_instrument(
    tuning: Sequence[int],
    instrument_type: str = "",
    track_name: str = "",
) -> bool:
    """Return True when `instrument_type`, `track_name`, or `tuning` indicates a 34\"-scale bass."""
    if "bass" in instrument_type.lower() or "bass" in track_name.lower():
        return True
    return bool(tuning) and len(tuning) <= 5 and min(tuning) <= 35


def is_acoustic_guitar_instrument(
    instrument_type: str = "",
    track_name: str = "",
) -> bool:
    """Return True when `instrument_type` or `track_name` indicates a non-cutaway steel/nylon acoustic guitar."""
    il = instrument_type.lower()
    nl = track_name.lower()
    if "bass" in il or "bass" in nl:
        return False
    return (
        "steelguitar" in il
        or "nylonguitar" in il
        or "acousticguitar" in il
        or "acoustic" in il
        or "acoustic" in nl
    )


def default_weights_for_track(
    tuning: Sequence[int],
    instrument_type: str = "",
    track_name: str = "",
) -> FretboardWeights:
    """Select dedicated Bass, Acoustic Guitar, or Electric Guitar `FretboardWeights`."""
    if is_bass_tuning_or_instrument(tuning, instrument_type=instrument_type, track_name=track_name):
        return BASS_FRETBOARD_WEIGHTS
    if is_acoustic_guitar_instrument(instrument_type=instrument_type, track_name=track_name):
        return ACOUSTIC_FRETBOARD_WEIGHTS
    return FretboardWeights()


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
    split_block_chords: list[ErgonomicIssue] = field(default_factory=list)
    close_dyad_skips: list[ErgonomicIssue] = field(default_factory=list)
    inverted_reach_chords: list[ErgonomicIssue] = field(default_factory=list)
    open_high_clashes: list[ErgonomicIssue] = field(default_factory=list)
    high_wound_chords: list[ErgonomicIssue] = field(default_factory=list)
    broken_legato_transitions: list[ErgonomicIssue] = field(default_factory=list)
    unison_position_drifts: list[ErgonomicIssue] = field(default_factory=list)
    intrinsic_pitch_stretches: list[ErgonomicIssue] = field(default_factory=list)
    large_shifts: list[ErgonomicIssue] = field(default_factory=list)
    broken_ties: list[str] = field(default_factory=list)
    tuning_midi_violations: list[str] = field(default_factory=list)

    def all_hard_issues(self) -> list[ErgonomicIssue]:
        """Return every beat/bar-level hard `ErgonomicIssue` on this track."""
        return [
            *self.open_string_bends,
            *self.nut_bends,
            *self.out_of_range_frets,
            *self.wide_span_chords,
            *self.multi_string_skip_chords,
            *self.split_block_chords,
            *self.close_dyad_skips,
            *self.inverted_reach_chords,
            *self.open_high_clashes,
            *self.high_wound_chords,
            *self.broken_legato_transitions,
            *self.unison_position_drifts,
        ]

    def issues_for_bar(
        self,
        bar_index: int,
        *,
        include_large_shifts: bool = False,
    ) -> list[ErgonomicIssue]:
        """Return all `ErgonomicIssue`s recorded on `bar_index` (0-based)."""
        pool = [*self.all_hard_issues(), *self.large_shifts] if include_large_shifts else self.all_hard_issues()
        return [iss for iss in pool if iss.bar_index == bar_index]

    @property
    def hard_defect_count(self) -> int:
        """Total count of unplayable / un-idiomatic fretboard or GP8 structural defects."""
        return (
            len(self.open_string_bends)
            + len(self.nut_bends)
            + len(self.out_of_range_frets)
            + len(self.wide_span_chords)
            + len(self.multi_string_skip_chords)
            + len(self.split_block_chords)
            + len(self.close_dyad_skips)
            + len(self.inverted_reach_chords)
            + len(self.open_high_clashes)
            + len(self.high_wound_chords)
            + len(self.broken_legato_transitions)
            + len(self.unison_position_drifts)
            + len(self.broken_ties)
            + len(self.tuning_midi_violations)
        )


def pitched_voicing_and_notes(
    voicing: Voicing,
    notes: Sequence[NoteRecord],
) -> tuple[Voicing, list[NoteRecord]]:
    """Filter `(voicing, notes)` strictly to non-muted pitched notes (`not n.muted`)."""
    if not notes or len(voicing) != len(notes) or not any(n.muted for n in notes):
        return voicing, list(notes)
    p_v: list[tuple[int, int]] = []
    p_n: list[NoteRecord] = []
    for sf, n in zip(voicing, notes):
        if not n.muted:
            p_v.append(sf)
            p_n.append(n)
    return tuple(p_v), p_n


def is_unmutable_open_skip_chord(
    voicing: Sequence[tuple[int, int]],
    notes: Sequence[NoteRecord] | None = None,
) -> bool:
    """Return True when two simultaneously attacked open strings straddle `>= 1` skipped inner string (e.g. `x-0-x-0-x-x`).

    When consecutive active strings `(s_lo, 0)` and `(s_hi, 0)` have `s_hi - s_lo >= 2` and neither
    open string is merely sustaining from a previous beat via `tie_destination`, neither bordering
    string carries a fretting finger to flesh-mute the skipped inner string(s) during pick strumming.
    Also exempts 2-note thumb+finger open-bass + open-high-`e` 9th/10th+ fingerstyle pinches
    (`s_lo <= 2`, `s_hi >= 5`, `s_hi - s_lo >= 3`, e.g. `x-x-0-x-x-0`).
    """
    if len(voicing) < 2:
        return False
    if notes is not None and len(notes) == len(voicing):
        paired = sorted(zip(voicing, notes), key=lambda item: item[0][0])
        if (
            len(paired) == 2
            and paired[0][0][1] == 0
            and paired[1][0][1] == 0
            and paired[0][0][0] <= 2
            and paired[1][0][0] >= 5
            and (paired[1][0][0] - paired[0][0][0]) >= 3
        ):
            return False
        return any(
            (paired[k + 1][0][0] - paired[k][0][0]) >= 2
            and paired[k][0][1] == 0
            and paired[k + 1][0][1] == 0
            and not paired[k][1].tie_destination
            and not paired[k + 1][1].tie_destination
            for k in range(len(paired) - 1)
        )
    by_s = sorted(voicing, key=lambda sf: sf[0])
    if (
        len(by_s) == 2
        and by_s[0][1] == 0
        and by_s[1][1] == 0
        and by_s[0][0] <= 2
        and by_s[1][0] >= 5
        and (by_s[1][0] - by_s[0][0]) >= 3
    ):
        return False
    return any(
        (by_s[k + 1][0] - by_s[k][0]) >= 2 and by_s[k][1] == 0 and by_s[k + 1][1] == 0
        for k in range(len(by_s) - 1)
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
    if len(fretted_strings) < 2 or len(fretted_strings) > 3:
        return False
    non_open_f = [f for _, f in fretted]
    if (max(non_open_f) - min(non_open_f)) > max_span:
        return False
    if min(non_open_f) <= 2 and max(non_open_f) >= 5:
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
    """Return True for standard compact movable C/C7 (`x-7-6-5-5-x`, `x-7-6-7-5-x`) and F/m7 (`x-x-7-6-5-5`, `x-x-12-10-10-12`) shapes."""
    return (s_lo >= 1) and (span <= 2) and ((f_lo - f_hi) == 2)


def is_contiguous_upper_f_shape_chord(
    by_string: Sequence[tuple[int, int]],
    min_f: int,
    span: int,
) -> bool:
    """Return True for contiguous upper-string F-shape / inner-4-string E-shape grips (e.g. `x-10-10-9-8-x`, `x-14-14-12-12-x`).

    Exempts standard blues/soul/Hendrix/Frusciante 4-string `A-D-G-B` grips (`s_lo == 1`, `span <= 2`,
    `min_f <= 12`, `f(A) == min_f + 2`, `f(highest) == min_f`, zero muted string gaps) from false
    `high_wound_chord` penalties while still catching muddy low-register `E:13/A:12/D:10/G:10` claws.
    """
    if len(by_string) < 3 or span > 2:
        return False
    s_lo, f_lo = by_string[0]
    if s_lo < 1 or f_lo != min_f + 2 or min_f > 12:
        return False
    if by_string[-1][1] != min_f:
        return False
    return all((by_string[k + 1][0] - by_string[k][0]) == 1 for k in range(len(by_string) - 1))


def is_movable_caged_inner_chord(
    by_string: Sequence[tuple[int, int]],
    min_f: int,
    span: int,
) -> bool:
    """Return True for standard movable C-AGED inner-string `C-shape` / `m7` / thumb-over `Fmaj7` grips (`span <= 3`).

    Matches three universal non-claw guitar chord shapes up to index `min_f <= 12`:
    1. Contiguous `A-D-G-B` (`(1, 2, 3, 4)`) C-AGED `C-shape` major triad `(min_f+3, min_f+2, min_f, min_f+1)`
       (e.g. `x-3-2-0-1-x` moved up to `x-6-5-3-4-x` or `x-15-14-12-13-x`);
    2. Contiguous `A-D-G-B` (`(1, 2, 3, 4)`) 6th-string-form inner `m7` grip `(min_f+2, min_f+2, min_f, min_f+3)`
       (e.g. `x-9-9-7-10-x` `Bm7/F#`);
    3. Diagonal `D-G-B-e` (`(2, 3, 4, 5)`) `Fmaj7` staircase `(min_f+3, min_f+2, min_f+1, min_f)` with or without
       a 6th-string Hendrix/Frusciante thumb-over root `s0` at `min_f <= f_thumb <= min_f + 1`
       (e.g. `x-x-10-9-8-7` and `8-x-10-9-8-7` `Cmaj7`).
    """
    if len(by_string) < 4 or span > 3 or min_f <= 0 or min_f > 12:
        return False
    s_tuple = tuple(s for s, _ in by_string)
    f_tuple = tuple(f for _, f in by_string)
    if s_tuple == (1, 2, 3, 4):
        return f_tuple in (
            (min_f + 3, min_f + 2, min_f, min_f + 1),
            (min_f + 2, min_f + 2, min_f, min_f + 3),
        )
    if s_tuple == (2, 3, 4, 5):
        return f_tuple == (min_f + 3, min_f + 2, min_f + 1, min_f)
    if s_tuple == (0, 2, 3, 4, 5):
        return (min_f <= f_tuple[0] <= min_f + 1) and (
            f_tuple[1:]
            in (
                (min_f + 3, min_f + 2, min_f + 1, min_f),
                (min_f + 2, min_f + 1, min_f, min_f),
            )
        )
    return False


def is_open_high_e_bend_drone(
    voicing: Sequence[tuple[int, int]],
    notes: Sequence[NoteRecord],
    *,
    num_strings: int = 6,
) -> bool:
    """Return True for Hendrix/Frusciante upper-neck B-string bend over an open high-`e` drone (`B:15b + e:0`)."""
    if num_strings < 6 or len(voicing) != 2 or len(notes) != 2:
        return False
    paired = sorted(zip(voicing, notes), key=lambda item: item[0][0])
    (s_lo, f_lo), n_lo = paired[0]
    (s_hi, f_hi), n_hi = paired[1]
    return (
        s_lo == num_strings - 2
        and s_hi == num_strings - 1
        and f_lo >= 10
        and n_lo.has_bend
        and f_hi == 0
        and not n_hi.has_bend
    )


def is_blues_shuffle_sixth_voicing(
    voicing: Sequence[tuple[int, int]],
    notes: Sequence[NoteRecord],
    *,
    is_bass: bool = False,
) -> bool:
    """Return True for standard guitar blues boogie 6th shuffle grips (`1-5`, `x-3-7`, `8-12-10`, `1-5-3`).

    Matches index-anchored guitar power-shuffle voicings (never 34\"-scale bass) where all notes
    are fretted (`f >= 1`) on contiguous lower/middle strings:
    1. 2-note adjacent-string major-6th (`+9 st`) dyad on `E+A`, `A+D`, or `D+G`
       (`s0 in {0, 1, 2}`, `s1 == s0 + 1`, `f1 == f0 + 4`, e.g. `1-3 <-> 1-5`, `x-3-5 <-> x-3-7`);
    2. 3-note contiguous 3-string `1-6-8` (`+9, +12 st`) power-shuffle triad on `E-A-D`, `A-D-G`,
       or `D-G-B` (`(s0, s0+1, s0+2)`, `frets == (f0, f0+4, f0+2)`, e.g. `1-5-3`, `x-3-7-5`, `8-12-10`).
    """
    if is_bass or len(voicing) not in (2, 3) or len(voicing) != len(notes):
        return False
    if any(f <= 0 for _, f in voicing):
        return False
    paired = sorted(zip(voicing, notes), key=lambda item: item[0][0])
    (s0, f0), n0 = paired[0]
    if s0 not in (0, 1, 2):
        return False
    if len(paired) == 2:
        (s1, f1), n1 = paired[1]
        return (s1 == s0 + 1) and (f1 == f0 + 4) and ((n1.midi - n0.midi) == 9)
    (s1, f1), n1 = paired[1]
    (s2, f2), n2 = paired[2]
    return (
        (s1 == s0 + 1)
        and (s2 == s0 + 2)
        and (f1 == f0 + 4)
        and (f2 == f0 + 2)
        and ((n1.midi - n0.midi) == 9)
        and ((n2.midi - n0.midi) == 12)
    )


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


def is_stiff_low_fret_single_bend(
    string_idx: int,
    fret: int,
    bend_semitones: float,
    *,
    is_bass: bool = False,
) -> bool:
    """Return True if a single-note bend sits in a stiff nut-adjacent position where a mid-neck box bend is preferred.

    - Preserves genuine open-position half/quarter-step (`< 1.5 st`) blues curls (`e:1b`, `E:3b`, `G:3b` `+0.5/+1.0 st`, `B:2b` `+1.0 st`).
    - Flags guitar fret-1 bends on inner strings (`A..B`) or full-step (`>= 1.5 st`) fret-1 bends on `A..e`.
    - Flags guitar full-step (`>= 1.5 st`) bends at fret 2 on `A..e` (`string_idx >= 1`) and fret 3 on `G..e` (`string_idx >= 3`),
      routing `D:2b` -> `A:7b`, `G:3b` -> `D:8b`, `B:3b` -> `G:7b`, and `e:3b` -> `B:8b`.
    - Flags 34"-scale bass full-step (`>= 1.5 st`) bends at `fret <= 2` on `A..G` (`string_idx >= 1`).
    """
    is_full_bend = bend_semitones >= 1.5
    if is_bass:
        return is_full_bend and string_idx >= 1 and 1 <= fret <= 2
    if fret == 1:
        return (1 <= string_idx <= 4) or (string_idx >= 1 and is_full_bend)
    if is_full_bend:
        return (string_idx >= 1 and fret == 2) or (string_idx >= 3 and fret == 3)
    return False


def is_reachable_hopo_span(f_prev: int, f_cur: int, *, is_bass: bool = False) -> bool:
    """Return True if a single-hand hammer-on/pull-off between `f_prev` and `f_cur` on one string is physically ergonomic.

    Open-string HOPOs (`0h5`, `7p0`) are always reachable.
    - Guitar (25.5\" scale): `<= 4` frets below fret 10, `<= 5` frets at `min_fret >= 10` (e.g. `19p14`).
    - Bass (34\" scale): `<= 3` frets in Simandl low position (`min_fret < 5`, blocking 5.4\" `1h5` nut stretches),
      `<= 4` frets mid-neck (`5 <= min_fret < 12`), and `<= 5` frets at `min_fret >= 12`.
    """
    if f_prev == 0 or f_cur == 0:
        return True
    lo_f = min(f_prev, f_cur)
    if is_bass:
        limit = 3 if lo_f < 5 else (4 if lo_f < 12 else 5)
    else:
        limit = 5 if lo_f >= 10 else 4
    return abs(f_cur - f_prev) <= limit


def is_compact_shell_voicing(
    voicing: Sequence[tuple[int, int]],
    notes: Sequence[NoteRecord],
    *,
    max_shell_span: int = 2,
    tuning: Sequence[int] | None = None,
    capo: int = 0,
) -> bool:
    """Return True for idiomatic jazz / fingerstyle bass-root + upper-string shell pinches (`span <= 2`).

    Matches voicings like `1-x-x-x-1-x` (`F2+C4`), `x-1-x-x-1-x` (`Bb2+C4`), `x-1-x-x-3-x` (`Bb2+D4`),
    `7-x-x-7-x-x` (`B2+D4`), and `6-x-x-7-6-8` (`Bbadd9` jazz shell) where:
    - All notes are fretted (`f > 0`, no open strings) within a compact `<= 2`-fret hand box;
    - A single bass root sits on `Low E` or `A` (`s_bass in {0, 1}`), and all upper chord tones
      sit on contiguous treble strings (`s >= s_bass + 3`, `0` internal gap among upper strings);
    - Forward/neutral geometry (`f_bass <= max_upper_f` and `f_bass - min_upper_f <= 1`);
    - Compound interval `>= 14` semitones (`9th`/`10th`+) between bass root and lowest upper note,
      so standard octaves (`12 st`), 7ths, 6ths, power chords, and triads never skip `>= 2` strings.
    """
    if len(voicing) < 2 or len(voicing) != len(notes):
        return False
    if any(f < 0 for _, f in voicing):
        return False
    paired = sorted(zip(voicing, notes), key=lambda item: item[0][0])
    (s_bass, f_bass), n_bass = paired[0]
    if s_bass not in (0, 1, 2):
        return False
    upper = paired[1:]
    upper_s = [sf[0] for sf, _ in upper]
    upper_f = [sf[1] for sf, _ in upper]
    if upper_s[0] < s_bass + 3:
        return False
    if any((upper_s[k + 1] - upper_s[k]) != 1 for k in range(len(upper_s) - 1)):
        return False
    min_upper_midi = min(n.midi for _, n in upper)
    if (min_upper_midi - n_bass.midi) < 14:
        return False
    # Open-bass fingerstyle 9th/10th+ pinches (e.g. `x-x-0-x-x-2` D3+F#4 or `x-x-0-x-x-0` D3+E4):
    # thumb plucks open `E/A/D` (`f_bass == 0`) while fingers pluck open-position treble (`0 <= f_u <= 3`).
    if f_bass == 0:
        if max(upper_f) > 3:
            return False
        non_open_u = [fu for fu in upper_f if fu > 0]
        if len(non_open_u) >= 2 and (max(non_open_u) - min(non_open_u)) > max_shell_span:
            return False
        return not is_unmutable_open_skip_chord(voicing, notes)
    if any(fu <= 0 for fu in upper_f):
        return False
    frets = [f for _, f in voicing]
    if (max(frets) - min(frets)) > max_shell_span:
        return False
    if any((f_bass - fu) > 1 for fu in upper_f):
        return False
    # Above fret 8, if the bass pitch itself is an open bass string (`E/A/D` in the track's tuning),
    # prefer the contiguous open-bass-pedal triad (e.g. x-x-0-11-10-10) over 10-x-x-11-10-10.
    open_bass_midis = (
        {tuning[s] + capo for s in range(min(3, len(tuning)))}
        if tuning
        else {40, 45, 50}
    )
    if min(frets) >= 9 and n_bass.midi in open_bass_midis:
        return False
    return True


def is_open_chord_damped_fifth_dyad(
    voicing: Sequence[tuple[int, int]],
    notes: Sequence[NoteRecord],
    *,
    is_bass: bool = False,
    is_acoustic: bool = False,
) -> bool:
    """Return True for acoustic open-`G` (`3-x-0-x-x-x`) and open-`C` (`x-3-x-0-x-x`) fretted-bass + open-5th dyads.

    On acoustic open `G` (`s0:f3 + s2:f0`) and open `C` (`s1:f3 + s3:f0`) boom-chick strumming, the
    fretting finger on `E:3`/`A:3` flesh-mutes the adjacent skipped inner string while the open `D:0`/`G:0`
    5th rings; keeps electric rock power-chord `3-x-0 -> 3-5` enforcement, un-mutable `0-x-3`, and fretted
    skipped power-chord dyads penalized.
    """
    if is_bass or not is_acoustic or len(voicing) != 2 or len(notes) != 2:
        return False
    if abs(notes[1].midi - notes[0].midi) != 7:
        return False
    (s_lo, f_lo), (s_hi, f_hi) = sorted(voicing, key=lambda sf: sf[0])
    return s_lo in (0, 1) and f_lo in (2, 3) and s_hi == (s_lo + 2) and f_hi == 0


def is_open_string_unison_dyad(
    voicing: Sequence[tuple[int, int]],
    notes: Sequence[NoteRecord],
) -> bool:
    """Return True for adjacent-string 1-finger open unison drones (e.g. `x-x-x-x-5-0` `E4+E4`)."""
    if len(voicing) != 2 or len(notes) != 2:
        return False
    if notes[0].midi != notes[1].midi:
        return False
    (s0, f0), (s1, f1) = sorted(voicing, key=lambda sf: sf[0])
    return (s1 - s0) == 1 and 1 <= f0 <= 5 and f1 == 0


def is_split_block_chord_gap(
    voicing: Sequence[tuple[int, int]],
    notes: Sequence[NoteRecord],
) -> bool:
    """Return True when a 3+ note chord punches a muted string hole above `>= 2` lower strings
    (e.g. `x-6-6-x-4-4`, `1-3-3-x-1-x`, `x-x-7-6-x-5`), has `>= 2` separate internal gaps,
    or splits a 3-note `1-5-8` power chord / `1-6-8` blues power-shuffle (`x-x-3-x-1-1`,
    `x-3-x-0-1-x`, `x-x-12-x-10-10`) across a muted inner string when a contiguous 3-string
    grip exists.

    Standard jazz/fingerstyle single-bass-root skip chords (`k == 0`, e.g. `6-x-6-6-6-x`,
    `4-x-6-5-4-x`, `0-x-2-1-0-x`, `x-4-x-2-2-x` `A/C#`), open-position damped-G `E5`/`Asus2`
    power chords (`0-2-2-x-0-0`, `x-0-2-x-0-0`), and compact `>= 14`-st shells
    (`is_compact_shell_voicing`) return False.
    """
    if len(voicing) < 3 or is_compact_shell_voicing(voicing, notes):
        return False
    by_s = sorted(voicing, key=lambda sf: sf[0])
    strings = [s for s, _ in by_s]
    gaps = [max(0, (strings[k + 1] - strings[k]) - 1) for k in range(len(strings) - 1)]
    gap_positions = [k for k, g in enumerate(gaps) if g >= 1]
    if not gap_positions:
        return False
    # Exempt standard open-position `0-2-2-x-0-0` / `x-0-2-x-0-0` rock chords where the
    # `D:2` finger damps open `G` (`s=3`) while `B:0` and/or `e:0` ring open (`max_fret <= 3`),
    # as well as open damped-`G5`/`C5` partial strums (`3-x-0-0-x-x`, `x-3-x-0-0-x`) where
    # the `E:3`/`A:3` finger damps `A`/`D` while the two open strings above ring open.
    if len(gap_positions) == 1:
        gk = gap_positions[0]
        if (
            len(by_s) >= 4
            and by_s[0][0] <= 1
            and gaps[gk] == 1
            and strings[gk] == 2
            and strings[gk + 1] == 4
            and max((f for _, f in by_s), default=0) <= 3
            and all(f == 0 for s, f in by_s if s >= 4)
        ):
            return False
        if (
            len(by_s) == 3
            and gk == 0
            and gaps[0] == 1
            and by_s[0][0] in (0, 1)
            and 1 <= by_s[0][1] <= 3
            and by_s[1][0] == by_s[0][0] + 2
            and by_s[2][0] == by_s[0][0] + 3
            and by_s[1][1] == 0
            and by_s[2][1] == 0
        ):
            return False
    if len(voicing) == 3 and len(notes) == 3:
        midis = sorted(n.midi for n in notes)
        if (midis[1] - midis[0], midis[2] - midis[0]) in ((7, 12), (9, 12)):
            return True
    return any(k >= 1 for k in gap_positions) or len(gap_positions) >= 2


def can_play_hopo_on_any_string(
    pn: NoteRecord,
    cn: NoteRecord,
    tuning: Sequence[int],
    capo: int = 0,
    max_fret: int = 22,
    *,
    max_interval_semitones: int | None = None,
    is_bass: bool | None = None,
) -> bool:
    """Return True if `(pn -> cn)` can be executed as a reachable single-string HOPO on any string."""
    if pn.midi == cn.midi:
        return True
    if max_interval_semitones is not None and abs(cn.midi - pn.midi) > max_interval_semitones:
        return False
    eff_bass = is_bass_tuning_or_instrument(tuning) if is_bass is None else is_bass
    eff_max_fret = max(1, max_fret - capo)
    min_p = 1 if pn.has_bend else 0
    min_c = 1 if cn.has_bend else 0
    for open_m in tuning:
        fp = pn.midi - open_m - capo
        fc = cn.midi - open_m - capo
        if (
            min_p <= fp <= eff_max_fret
            and min_c <= fc <= eff_max_fret
            and is_reachable_hopo_span(fp, fc, is_bass=eff_bass)
        ):
            return True
    return False


def can_play_fretted_slide_on_any_string(
    pn: NoteRecord,
    cn: NoteRecord,
    tuning: Sequence[int],
    capo: int = 0,
    max_fret: int = 22,
    max_slide_span: int = 10,
) -> bool:
    """Return True if a connected pitch-changing slide `(pn -> cn)` fits with BOTH endpoints fretted (`>= 1`)."""
    if pn.midi == cn.midi or abs(cn.midi - pn.midi) > max_slide_span:
        return False
    eff_max_fret = max(1, max_fret - capo)
    for open_m in tuning:
        fp = pn.midi - open_m - capo
        fc = cn.midi - open_m - capo
        if 1 <= fp <= eff_max_fret and 1 <= fc <= eff_max_fret and abs(fc - fp) <= max_slide_span:
            return True
    return False


def is_chained_descending_slide_dive(
    prev2_notes: Sequence[NoteRecord],
    prev_notes: Sequence[NoteRecord],
    cur_notes: Sequence[NoteRecord],
    tuning: Sequence[int],
    capo: int = 0,
    max_fret: int = 22,
    max_slide_span: int = 10,
) -> bool:
    """Return True when `prev2 -> prev -> cur` is a continuous 3-beat single-note descending slide dive
    whose full pitch span cannot be kept all-fretted (`>= 1`) below the cutaway (`<= 17`) on any single string
    (e.g. Dave Murray's `B:15\\ -> B:5\\ -> B:0` 15-semitone neck dive).
    """
    p2 = [n for n in prev2_notes if not n.muted]
    p1 = [n for n in prev_notes if not n.muted]
    p0 = [n for n in cur_notes if not n.muted]
    if len(p2) != 1 or len(p1) != 1 or len(p0) != 1:
        return False
    n2, n1, n0 = p2[0], p1[0], p0[0]
    if not (n2.midi > n1.midi > n0.midi):
        return False
    leg_prev = _match_articulated_legato_pairs(p2, p1)
    leg_cur = _match_articulated_legato_pairs(p1, p0)
    if not (leg_prev and leg_prev[0][3] and leg_cur and leg_cur[0][3]):
        return False
    eff_hi = min(17, max(1, max_fret - capo))
    for open_m in tuning:
        f2 = n2.midi - open_m - capo
        f1 = n1.midi - open_m - capo
        f0 = n0.midi - open_m - capo
        if (
            1 <= f0 < f1 < f2 <= eff_hi
            and (f2 - f1) <= max_slide_span
            and (f1 - f0) <= max_slide_span
        ):
            return False
    return True


def can_play_slide_on_any_string(
    pn: NoteRecord,
    cn: NoteRecord,
    tuning: Sequence[int],
    capo: int = 0,
    max_fret: int = 22,
    max_slide_span: int = 10,
) -> bool:
    """Return True if a connected slide `(pn -> cn)` fits cleanly on any shared string (`<= max_slide_span` frets)."""
    if pn.midi == cn.midi:
        return True
    if abs(cn.midi - pn.midi) > max_slide_span:
        return False
    if can_play_fretted_slide_on_any_string(
        pn, cn, tuning, capo=capo, max_fret=max_fret, max_slide_span=max_slide_span
    ):
        return True
    eff_max_fret = max(1, max_fret - capo)
    min_c = 1 if cn.has_bend else 0
    # Allow ascending slide from fret 0 only when no fretted origin exists (e.g. lowest open string)
    if cn.midi > pn.midi:
        for open_m in tuning:
            fp = pn.midi - open_m - capo
            fc = cn.midi - open_m - capo
            if fp == 0 and min_c <= fc <= eff_max_fret and abs(fc - fp) <= max_slide_span:
                return True
    return False


def _match_articulated_legato_pairs(
    prev_notes: Sequence[NoteRecord],
    cur_notes: Sequence[NoteRecord],
) -> list[tuple[int, int, bool, bool]]:
    """Pair `(prev_idx, cur_idx, is_hopo, is_connected_slide)` across consecutive 0-rest beats.

    Ignores muted dead-note (`x`) inner strings (e.g. `2-x-2-2 -> 4-x-4-4` shell slides) and
    supports both single-note lines and equal-cardinality dyads/chords.
    """
    p_idx = [i for i, n in enumerate(prev_notes) if not n.muted]
    c_idx = [j for j, n in enumerate(cur_notes) if not n.muted]
    if not p_idx or not c_idx:
        return []
    if len(p_idx) == 1 and len(c_idx) == 1:
        ip, jc = p_idx[0], c_idx[0]
        pn, cn = prev_notes[ip], cur_notes[jc]
        is_h = bool(pn.hopo_origin and cn.hopo_destination)
        is_s = bool(pn.slide_flags is not None and (pn.slide_flags & 0b11))
        return [(ip, jc, is_h, is_s)] if (is_h or is_s) else []
    if len(p_idx) == len(c_idx):
        has_any = any(
            prev_notes[i].hopo_origin
            or (prev_notes[i].slide_flags is not None and bool(prev_notes[i].slide_flags & 0b11))
            for i in p_idx
        )
        if not has_any:
            return []
        p_order = sorted(p_idx, key=lambda idx: prev_notes[idx].midi)
        c_order = sorted(c_idx, key=lambda idx: cur_notes[idx].midi)
        pairs: list[tuple[int, int, bool, bool]] = []
        for ip, jc in zip(p_order, c_order):
            pn, cn = prev_notes[ip], cur_notes[jc]
            is_h = bool(pn.hopo_origin and cn.hopo_destination)
            is_s = bool(pn.slide_flags is not None and (pn.slide_flags & 0b11))
            if is_h or is_s:
                pairs.append((ip, jc, is_h, is_s))
        return pairs
    # Unequal-cardinality connected slides (e.g. single bass slide pickup `[F2/]` into `[A2, E3]` `A5` power chord)
    p_slides = [
        i
        for i in p_idx
        if prev_notes[i].slide_flags is not None and bool(prev_notes[i].slide_flags & 0b11)
    ]
    if len(p_slides) == 1:
        ip = p_slides[0]
        pn = prev_notes[ip]
        p_sorted = sorted(p_idx, key=lambda idx: prev_notes[idx].midi)
        c_sorted = sorted(c_idx, key=lambda idx: cur_notes[idx].midi)
        c_cands = [
            j
            for j in c_sorted
            if 1 <= abs(cur_notes[j].midi - pn.midi) <= 7
        ]
        if c_cands:
            if ip == p_sorted[0] and c_sorted[0] in c_cands:
                jc = c_sorted[0]
            elif ip == p_sorted[-1] and c_sorted[-1] in c_cands:
                jc = c_sorted[-1]
            else:
                jc = min(c_cands, key=lambda j: abs(cur_notes[j].midi - pn.midi))
            return [(ip, jc, False, True)]
    return []


def voicing_anchor(voicing: Voicing, notes: Sequence[NoteRecord] | None = None) -> float | None:
    """Compute the fretting hand's neck anchor (midpoint of non-open pitched frets), or None if all open."""
    if notes is not None and len(notes) == len(voicing):
        non_open = [fret for (_, fret), n in zip(voicing, notes) if not n.muted and fret > 0]
    else:
        non_open = [fret for _, fret in voicing if fret > 0]
    if not non_open:
        return None
    return 0.5 * (min(non_open) + max(non_open))


def voicing_span(voicing: Voicing, notes: Sequence[NoteRecord] | None = None) -> int:
    """Return the fret span across non-open pitched notes in a voicing."""
    if notes is not None and len(notes) == len(voicing):
        non_open = [fret for (_, fret), n in zip(voicing, notes) if not n.muted and fret > 0]
    else:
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
    eff_max_fret = max(1, max_fret - capo)
    per_note_options: list[list[tuple[int, int]]] = []
    for n in notes:
        # You cannot bend an open string (fret 0) on guitar; require fret >= 1 when bended
        # (falling back to fret 0 only if no fretted position exists, e.g. lowest open string).
        min_fret = 1 if n.has_bend else 0
        opts: list[tuple[int, int]] = []
        for s_idx in range(num_strings):
            fret = n.midi - tuning[s_idx] - capo
            if min_fret <= fret <= eff_max_fret:
                opts.append((s_idx, fret))
        if not opts and min_fret > 0:
            for s_idx in range(num_strings):
                fret = n.midi - tuning[s_idx] - capo
                if 0 <= fret <= eff_max_fret:
                    opts.append((s_idx, fret))
        if not opts:
            return [original], True
        per_note_options.append(opts)

    pitched_indices = [i for i, n in enumerate(notes) if not n.muted]
    muted_indices = [i for i, n in enumerate(notes) if n.muted]

    if pitched_indices and muted_indices:
        # Collapse combinatorial `k!` permutations of unpitched `x` dampers on percussive
        # funk-strum beats (e.g. 1 pitched note + 5 muted `x` notes = 120 permutations per string!)
        # by enumerating all valid placements of `pitched_indices` and pairing each with its single
        # optimal `n.midi`-preserving muted damper assignment (covering inner gaps first, then
        # keeping muted notes on their original strings whenever free).
        p_results: list[list[tuple[int, int]]] = []
        p_chosen: list[tuple[int, int]] = []
        p_used: set[int] = set()

        def backtrack_pitched(p_pos: int, min_non_open: int | None, max_non_open: int | None) -> None:
            if p_pos == len(pitched_indices):
                p_results.append(list(p_chosen))
                return
            n_idx = pitched_indices[p_pos]
            for s_idx, fret in per_note_options[n_idx]:
                if s_idx in p_used:
                    continue
                new_min = min_non_open
                new_max = max_non_open
                if fret > 0:
                    new_min = fret if new_min is None else min(new_min, fret)
                    new_max = fret if new_max is None else max(new_max, fret)
                    if new_max - new_min > max_span:
                        continue
                p_used.add(s_idx)
                p_chosen.append((s_idx, fret))
                backtrack_pitched(p_pos + 1, new_min, new_max)
                p_chosen.pop()
                p_used.remove(s_idx)

        backtrack_pitched(0, None, None)

        results = []
        m_order = sorted(muted_indices, key=lambda mi: len(per_note_options[mi]))
        for p_pl in p_results:
            p_strings = {s for s, _ in p_pl}
            p_s_min = min(p_strings)
            p_s_max = max(p_strings)
            inner_gap_s = {s for s in range(p_s_min + 1, p_s_max) if s not in p_strings}
            best_m_score: tuple[int, int, int] | None = None
            best_m_map: dict[int, tuple[int, int]] | None = None
            cur_m_map: dict[int, tuple[int, int]] = {}
            m_used = set(p_strings)

            def assign_muted(m_pos: int, moved_cnt: int, fret_sum: int) -> None:
                nonlocal best_m_score, best_m_map
                if m_pos == len(m_order):
                    uncovered = len(inner_gap_s - m_used)
                    sc = (uncovered, moved_cnt, fret_sum)
                    if best_m_score is None or sc < best_m_score:
                        best_m_score = sc
                        best_m_map = dict(cur_m_map)
                    return
                if best_m_score == (0, 0, 0):
                    return
                mi = m_order[m_pos]
                orig_s = notes[mi].string_idx
                opts_mi = sorted(
                    per_note_options[mi],
                    key=lambda sf: (
                        0 if sf[0] in inner_gap_s else (1 if sf[0] == orig_s else 2),
                        0 if sf[0] == orig_s else 1,
                        sf[1],
                    ),
                )
                for s_m, f_m in opts_mi:
                    if s_m in m_used:
                        continue
                    nxt_moved = moved_cnt + (0 if s_m == orig_s else 1)
                    nxt_fsum = fret_sum + f_m
                    if best_m_score is not None and best_m_score[0] == 0 and (0, nxt_moved, nxt_fsum) >= best_m_score:
                        continue
                    m_used.add(s_m)
                    cur_m_map[mi] = (s_m, f_m)
                    assign_muted(m_pos + 1, nxt_moved, nxt_fsum)
                    del cur_m_map[mi]
                    m_used.remove(s_m)

            assign_muted(0, 0, 0)
            if best_m_map is not None:
                full_v: list[tuple[int, int]] = [(0, 0)] * len(notes)
                for p_pos, ni in enumerate(pitched_indices):
                    full_v[ni] = p_pl[p_pos]
                for mi, sf_m in best_m_map.items():
                    full_v[mi] = sf_m
                results.append(tuple(full_v))

        if not results:
            return [original], True
        return results, False

    results = []
    chosen: list[tuple[int, int]] = []
    used_strings: set[int] = set()

    def backtrack(idx: int, min_non_open: int | None, max_non_open: int | None) -> None:
        if idx == len(per_note_options):
            results.append(tuple(chosen))
            return
        is_muted_note = notes[idx].muted
        for s_idx, fret in per_note_options[idx]:
            if s_idx in used_strings:
                continue
            new_min = min_non_open
            new_max = max_non_open
            if not is_muted_note and fret > 0:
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
    box_single_positions: set[tuple[int, int]] | None = None,
    *,
    tuning: Sequence[int] | None = None,
    capo: int = 0,
) -> float:
    cost = weights.fallback_penalty if is_fallback else 0.0

    p_voicing, p_notes = pitched_voicing_and_notes(voicing, notes)
    muted_count = len(voicing) - len(p_voicing)
    if muted_count > 0 and len(p_voicing) >= 2:
        # Mixed pitched + muted `x` beat:
        # penalize a misplaced muted damper ONLY when an inner string gap inside `p_s_min..p_s_max`
        # was left uncovered while an available `x` damper sat outside `p_s_min..p_s_max`
        # (e.g. Hendrix `s1:f7 + s3:f9 + s4:x`); outer funk-strum `x` dampers (`x-7-x-7-x-x`) are valid.
        p_strings_set = {s for s, _ in p_voicing}
        m_strings_set = {s_v for (s_v, _), n_v in zip(voicing, notes) if n_v.muted}
        p_s_min = min(p_strings_set)
        p_s_max = max(p_strings_set)
        uncovered_inner = {
            s_mid
            for s_mid in range(p_s_min + 1, p_s_max)
            if s_mid not in p_strings_set and s_mid not in m_strings_set
        }
        if uncovered_inner:
            for (s_v, _), n_v in zip(voicing, notes):
                if n_v.muted and not (p_s_min < s_v < p_s_max):
                    cost += 4.5
    if not weights.is_bass_profile and muted_count >= 2:
        # Percussive multi-string funk rake (`>= 2` simultaneous `x` mutes):
        # open treble strings (`G/B/e`, `s >= 3`) cannot ring cleanly through a flat muting hand
        # (backed symmetrically by `funk_strum_open_string` in `analyze_track_ergonomics`).
        for s_p, f_p in p_voicing:
            if f_p == 0 and s_p >= 3:
                cost += 8.5

    non_open = [f for _, f in p_voicing if f > 0]
    span = (max(non_open) - min(non_open)) if len(non_open) > 1 else 0
    blues_shuffle_sixth = is_blues_shuffle_sixth_voicing(
        p_voicing, p_notes, is_bass=weights.is_bass_profile
    )
    # 1-2 fret spans (power chords, standard octaves, barre shapes) are zero-strain;
    # 3-4 fret stretches incur steep stretch penalties, except idiomatic index-to-pinky
    # guitar blues 6th shuffles (`1-5`, `x-3-7`, `8-12-10`) which stay on contiguous strings
    # during `5 <-> 6` boogie riffs while still yielding to compact `span=1` grips when isolated.
    cost += weights.span_weight * span
    if span > 2:
        if blues_shuffle_sixth:
            cost += 0.45 * weights.wide_span_weight
        else:
            cost += weights.wide_span_weight * (span - 2) * (span - 1)
    if len(non_open) >= 2 and min(non_open) <= 2 and span >= 4 and not blues_shuffle_sixth:
        cost += weights.nut_wide_span_weight

    if non_open:
        avg_phys_fret = (sum(non_open) / len(non_open)) + capo
        if avg_phys_fret > weights.high_neck_start_fret:
            cost += weights.high_neck_weight * (avg_phys_fret - weights.high_neck_start_fret)
        if avg_phys_fret > 12.0:
            cost += weights.above_12_weight * (avg_phys_fret - 12.0)

    # Discourage muddy high-fret single notes on thick low bass strings (E1 >= 10, A1 >= 12)
    # and upper-neck thick wound guitar strings (physical fret Low E >= 14, A >= 15, D >= 18) when cleaner
    # mid-neck or plain-string boxes exist (explicit connected slides/ties still override cleanly).
    if weights.low_string_mud_weight > 0.0:
        for s_idx, f_val in p_voicing:
            phys_f = (f_val + capo) if f_val > 0 else 0
            if s_idx == 0 and phys_f >= 10:
                cost += weights.low_string_mud_weight * (phys_f - 9)
            elif s_idx == 1 and phys_f >= 12:
                cost += weights.low_string_mud_weight * (phys_f - 11)
    elif not weights.is_bass_profile and len(p_voicing) <= 2:
        is_single = len(p_voicing) == 1
        has_b = is_single and bool(p_notes) and p_notes[0].has_bend
        for s_idx, f_val in p_voicing:
            phys_f = (f_val + capo) if f_val > 0 else 0
            if weights.is_acoustic_profile:
                if is_single:
                    if s_idx == 0 and phys_f >= 12:
                        cost += 8.5 + 0.55 * (phys_f - 12)
                    elif s_idx == 1 and phys_f >= 13:
                        cost += 8.5 + 0.55 * (phys_f - 13)
                    elif s_idx == 2 and phys_f >= 15:
                        cost += 8.5 + 0.50 * (phys_f - 15)
                    elif phys_f >= 16:
                        cost += 1.6 + 0.65 * (phys_f - 15)
                else:
                    if s_idx == 0 and phys_f >= 12:
                        cost += 2.2 + 0.55 * (phys_f - 12)
                    elif s_idx == 1 and phys_f >= 13:
                        cost += 2.2 + 0.55 * (phys_f - 13)
                    elif s_idx == 2 and phys_f >= 15:
                        cost += 2.0 + 0.50 * (phys_f - 15)
                continue
            if s_idx == 0 and phys_f >= 14:
                cost += 0.45 * (phys_f - 13)
                if is_single and phys_f >= 16:
                    cost += (2.8 if has_b else 1.8) + 0.40 * (phys_f - 16)
            elif s_idx == 1 and phys_f >= 15:
                cost += 0.45 * (phys_f - 14)
                if is_single and phys_f >= 17:
                    cost += (2.8 if has_b else 1.8) + 0.40 * (phys_f - 17)
            elif s_idx == 2 and phys_f >= 18:
                cost += 0.35 * (phys_f - 17)
                if is_single and phys_f >= 20:
                    cost += 1.5 + 0.35 * (phys_f - 20)
            elif is_single and s_idx == 3 and phys_f >= 20:
                cost += 0.85 * (phys_f - 19)
            elif is_single and s_idx == 4 and phys_f >= 20:
                cost += 1.25 * (phys_f - 19)

    # Non-cutaway acoustic guitars (`steelGuitar`/`nylonGuitar`) join the body at fret 14:
    # penalize multi-note dyads/chords reaching physical fret >= 15 over the body heel when
    # upper-string <= 14th-fret voicings exist (e.g. `B:12 + e:14` instead of `G:16 + B:19`).
    if weights.is_acoustic_profile and len(non_open) >= 2:
        for f_val in non_open:
            phys_fa = f_val + capo
            if phys_fa >= 15:
                cost += 3.5 + 1.8 * (phys_fa - 14)

    # Encourage open strings when the chord itself sits in open position
    # (never reward open strings on awkward multi-skip dyads like s1:f2 + s4:f0,
    # and heavily penalize combining an open string with frets >= 5 like s1:f0 + s2:f7)
    max_internal_gap = 0
    if len(p_voicing) > 1:
        strings = sorted(s for s, _ in p_voicing)
        gaps = [max(0, (strings[k + 1] - strings[k]) - 1) for k in range(len(strings) - 1)]
        max_internal_gap = max(gaps, default=0)
        compact_shell = is_compact_shell_voicing(p_voicing, p_notes, tuning=tuning, capo=capo)
        for gap in gaps:
            if gap == 1:
                cost += weights.chord_string_gap_weight
            elif gap >= 2:
                if compact_shell:
                    cost += 2.0 * weights.chord_string_gap_weight
                else:
                    # Skipping 2+ inner strings inside a non-shell dyad/chord (e.g. s0:f4 + s3:f1)
                    # is unergonomic and nearly impossible to mute cleanly on electric guitar
                    cost += weights.chord_string_gap_weight + weights.chord_multi_gap_weight * (gap - 1)

        if is_split_block_chord_gap(p_voicing, p_notes):
            cost += weights.chord_split_block_gap_weight
        if is_unmutable_open_skip_chord(p_voicing, p_notes):
            cost += 6.5

        # Close-interval dyads (<= 7 semitones: 3rds, 4ths, tritones, power chords) belong
        # on adjacent strings (e.g. x/5/3 instead of 0/x/3); 6ths/7ths/octaves (>= 8 st)
        # naturally skip 1 string and are unaffected.
        if len(p_voicing) == 2 and len(p_notes) == 2 and max_internal_gap >= 1:
            interval = abs(p_notes[0].midi - p_notes[1].midi)
            if interval <= 7 and not is_open_chord_damped_fifth_dyad(
                p_voicing,
                p_notes,
                is_bass=weights.is_bass_profile,
                is_acoustic=weights.is_acoustic_profile,
            ):
                cost += weights.chord_close_dyad_skip_weight * max_internal_gap

        # Penalize backwards/inverted wide reaches (higher fret on a lower string across >=2 strings,
        # e.g. Low E fret 4 + G string fret 1, or E:13/A:12/D:10/G:10), while exempting standard
        # compact upper-string F-shape major triads (D-G-B-e like x-x-7-6-5-5 where span <= 2).
        by_string = sorted((s, f) for s, f in p_voicing if f > 0)
        min_f = min(non_open) if non_open else 0
        index_barre = is_index_rooted_barre(by_string, min_f, span)
        upper_f_chord = is_contiguous_upper_f_shape_chord(by_string, min_f, span)
        caged_inner_chord = is_movable_caged_inner_chord(by_string, min_f, span)
        if not index_barre and not caged_inner_chord:
            is_two_note_dyad = len(by_string) == 2
            for i_lo in range(len(by_string)):
                s_lo, f_lo = by_string[i_lo]
                for i_hi in range(i_lo + 1, len(by_string)):
                    s_hi, f_hi = by_string[i_hi]
                    if (s_hi - s_lo) >= 2 and (f_lo - f_hi) >= 2:
                        if is_two_note_dyad and (s_hi - s_lo) == 2 and (f_lo - f_hi) == 2:
                            # Compact 2-finger `span=2, gap=1` shell dyad (e.g. Drop-D `5-x-3` `A7`):
                            # playable with index+ring, mild preference for same-string-set grip when free
                            cost += 0.65
                        elif not is_upper_f_shape_inversion(s_lo, f_lo, f_hi, span):
                            cost += 5.5 + weights.chord_inverted_reach_weight * max(0, (f_lo - f_hi) - 2)

        # Penalize muddy high-fret 3+ note chords on thick wound low strings (Low E / A at fret >= 10,
        # especially backwards inversions like E:13/A:12/D:10/G:10 or A:12/D:10/G:10 where the wound
        # bass string sits higher up the neck than the upper strings instead of a normal barre root,
        # inner-4-string E-shape grip `x-10-10-9-8-x` / `x-14-14-12-12-x`, C-AGED C-shape, or `8-12-10` blues shuffle).
        if len(non_open) >= 3 and not upper_f_chord and not caged_inner_chord and not blues_shuffle_sixth:
            for s_idx, f_val in by_string:
                phys_fw = f_val + capo
                if s_idx <= 1 and phys_fw >= 10:
                    if f_val > min_f and not index_barre:
                        cost += weights.chord_high_wound_weight * (phys_fw - 8)
                    elif phys_fw >= 11:
                        cost += 0.5 * weights.chord_high_wound_weight * (phys_fw - 10)
                elif s_idx == 2 and phys_fw >= 13 and f_val > min_f and span >= 3:
                    cost += 0.5 * weights.chord_high_wound_weight * (phys_fw - 12)

    num_str_em = len(tuning) if tuning else 6
    # Unconnected exit/entry slides (`4 | 8 | 16 | 32`) cannot be articulated by a fretting finger on fret 0
    for (s_sl, f_sl), n_sl in zip(p_voicing, p_notes):
        if f_sl == 0 and n_sl.slide_flags is not None and (n_sl.slide_flags & 0b111100) != 0:
            cost += 14.0
    open_count = sum(1 for _, f in p_voicing if f == 0)
    non_pm_open_count = sum(
        1
        for (s_o, f_o), n_o in zip(p_voicing, p_notes)
        if f_o == 0 and not (n_o.palm_muted and s_o >= 1)
    )
    if open_count > 0:
        if non_open and max(non_open) > weights.open_position_max_fret:
            if is_open_string_unison_dyad(p_voicing, p_notes) or is_open_high_e_bend_drone(
                p_voicing, p_notes, num_strings=num_str_em
            ):
                pass
            elif is_open_bass_pedal_voicing(p_voicing):
                cost += 2.5
            else:
                cost += weights.open_with_high_fret_weight * (max(non_open) - 3.0) * open_count
        elif (
            non_pm_open_count > 0
            and muted_count < 2
            and max_internal_gap <= 1
            and not is_unmutable_open_skip_chord(p_voicing, p_notes)
        ):
            bonus = weights.open_string_bonus * (
                weights.chord_open_bonus_scale if len(p_voicing) > 1 else 1.0
            )
            cost -= bonus * non_pm_open_count

    # Gentle ergonomic preference against bending at fret 1 (preserving genuine open-position `e:1b`
    # curls while preferring mid-neck `B`/`G` boxes when unanchored) plus decisive penalties against
    # cramped low-fret / wound-string oblique double-stop bend collisions (`e:3 + B:3b`, `G:12 + D:12b`).
    is_multi_pitched = len(p_voicing) >= 2
    for note, (s_b, f) in zip(p_notes, p_voicing):
        if note.has_bend:
            if is_stiff_low_fret_single_bend(s_b, f, note.bend_semitones, is_bass=weights.is_bass_profile):
                cost += 16.0 * weights.bend_nut_proximity_cost
            elif f == 1:
                if not weights.is_bass_profile and is_multi_pitched:
                    cost += 16.0 * weights.bend_nut_proximity_cost
                else:
                    cost += weights.bend_nut_proximity_cost
            elif not weights.is_bass_profile:
                if s_b == 5 and 2 <= f <= 5:
                    cost += (1.35 if f == 2 else 0.85) * weights.bend_nut_proximity_cost
                elif s_b == 4 and 2 <= f <= 3:
                    cost += (1.15 if f == 2 else 0.75) * weights.bend_nut_proximity_cost
                elif s_b == 3 and f == 2:
                    cost += 0.85 * weights.bend_nut_proximity_cost
            if not weights.is_bass_profile and is_multi_pitched:
                if f <= 3:
                    cost += 16.0 * weights.bend_nut_proximity_cost
                elif f == 4:
                    cost += 2.5 * weights.bend_nut_proximity_cost
                if (f <= 6 or s_b <= 2) and any(
                    s_o == s_b + 1 and f_o == f and not n_o.has_bend
                    for (s_o, f_o), n_o in zip(p_voicing, p_notes)
                ):
                    cost += 16.0 * weights.bend_nut_proximity_cost
                elif any(
                    f_o > 0
                    and not n_o.has_bend
                    and s_b > s_o
                    and ((s_b - s_o) >= 2 or f > f_o)
                    for (s_o, f_o), n_o in zip(p_voicing, p_notes)
                ):
                    cost += 16.0 * weights.bend_nut_proximity_cost

    # Reward single-note arpeggio tones that trace the exact (string, fret) grip of an
    # adjacent chord in the same phrase (e.g. holding B:3 / G:4 / D:3 across Bars 53-59
    # leading into a G7 chord instead of bouncing B:3 -> B:0 -> D:3).
    if (
        preferred_single_positions
        and len(p_voicing) == 1
        and p_voicing[0] in preferred_single_positions
    ):
        cost -= weights.arpeggio_chord_grip_bonus

    if (
        box_single_positions
        and 1 <= len(p_voicing) <= 2
        and len(set(p_voicing)) == len(p_voicing)
        and all(sf in box_single_positions for sf in p_voicing)
    ):
        cost -= weights.single_bar_box_bonus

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
    *,
    tuning: Sequence[int] | None = None,
    capo: int = 0,
    max_fret: int = 22,
    carry_open_anchor: tuple[float, float] | None = None,
    prev_duration_quarters: float = 1.0,
    exempt_open_dive_slide: bool = False,
) -> float:
    # 1. Hard lock for tied notes
    for prev_i, cur_j in tied_pairs:
        if prev_voicing[prev_i] != cur_voicing[cur_j]:
            return math.inf

    cost = 0.0

    # 2. Attenuate shift weight across long rests (phrase boundaries; >= 2 full 4/4 bars resets anchor)
    if rest_quarters >= 8.0:
        rest_factor = 0.0
    elif rest_quarters >= 4.0:
        rest_factor = 0.18
    elif rest_quarters >= 1.0:
        rest_factor = 0.55
    else:
        rest_factor = 1.0

    p_prev_v, p_prev_n = pitched_voicing_and_notes(prev_voicing, prev_notes)
    p_cur_v, p_cur_n = pitched_voicing_and_notes(cur_voicing, cur_notes)

    a_prev = (
        (float(min(f for _, f in p_prev_v if f > 0)) + 1.0)
        if is_blues_shuffle_sixth_voicing(p_prev_v, p_prev_n, is_bass=weights.is_bass_profile)
        else voicing_anchor(p_prev_v)
    )
    a_cur = (
        (float(min(f for _, f in p_cur_v if f > 0)) + 1.0)
        if is_blues_shuffle_sixth_voicing(p_cur_v, p_cur_n, is_bass=weights.is_bass_profile)
        else voicing_anchor(p_cur_v)
    )

    if a_prev is not None and a_cur is not None:
        dist = abs(a_cur - a_prev)
        # Cross-string index-to-ring pentatonic alternation inside one stationary hand box
        # (e.g. `G:7 <-> D:9`, `E:7 <-> D:9+G:9`, `e:15 <-> B:17`) keeps the hand stationary,
        # provided neither beat is already HOPO-anchored outside `[min(a_prev, a_cur), max(a_prev, a_cur)]`
        # (e.g. `B:3h5 -> G:7h9` is a real +4-fret box shift `3..5 -> 7..9`, not a stationary `5..7` step).
        prev_fs_set = {s for s, f in p_prev_v if f > 0}
        cur_fs_set = {s for s, f in p_cur_v if f > 0}
        same_single_str = (
            len(p_prev_v) == 1
            and len(p_cur_v) == 1
            and bool(prev_fs_set)
            and prev_fs_set == cur_fs_set
            and min(prev_fs_set) >= 3
            and (min(a_prev, a_cur) + capo) >= 7.0
        )
        adj_cross_str = bool(
            prev_fs_set
            and cur_fs_set
            and prev_fs_set != cur_fs_set
            and min(abs(sp - sc) for sp in prev_fs_set for sc in cur_fs_set) == 1
            and not (max(cur_fs_set) < min(prev_fs_set) and a_cur > a_prev and (a_cur + capo) >= 17.0)
        )
        is_connected_same_str_hopo = (
            rest_quarters == 0.0
            and len(p_prev_v) == 1
            and len(p_cur_v) == 1
            and bool(prev_fs_set)
            and prev_fs_set == cur_fs_set
            and bool(p_prev_n)
            and bool(p_cur_n)
            and p_prev_n[0].hopo_origin
            and p_cur_n[0].hopo_destination
            and is_reachable_hopo_span(
                p_prev_v[0][1], p_cur_v[0][1], is_bass=weights.is_bass_profile
            )
        )
        hopo_shifts_box = (
            not is_connected_same_str_hopo
            and prev_fs_set != cur_fs_set
            and len(p_prev_v) == 1
            and len(p_cur_v) == 1
            and bool(p_prev_n)
            and bool(p_cur_n)
            and (
                (a_prev < a_cur and (p_prev_n[0].hopo_destination or p_cur_n[0].hopo_origin))
                or (a_cur < a_prev and (p_prev_n[0].hopo_origin or p_cur_n[0].hopo_destination))
            )
        )
        if is_connected_same_str_hopo:
            # Connected same-string hammer-on/pull-off within reachable span keeps the wrist stationary
            dist *= 0.25
        elif (
            rest_quarters <= 0.50
            and min(a_prev, a_cur) >= (3.0 if weights.is_bass_profile else 4.0)
            and abs(dist - 2.0) < 1e-6
            and (adj_cross_str or (not weights.is_bass_profile and same_single_str))
            and not hopo_shifts_box
        ):
            dist = 1.1
        elif (
            not weights.is_bass_profile
            and rest_quarters <= 0.50
            and (min(a_prev, a_cur) + capo) >= 10.0
            and abs(dist - 3.0) < 1e-6
            and (adj_cross_str or same_single_str)
            and not hopo_shifts_box
        ):
            # Upper-neck index-to-pinky 3-fret pentatonic box alternation (e.g. `e:12 <-> B:15`, `e:12 <-> e:15`)
            dist = 1.45
        shift_c = weights.shift_weight * dist
        if dist > weights.large_shift_threshold:
            excess = dist - weights.large_shift_threshold
            shift_c += weights.large_shift_quadratic * (excess * excess)
        cost += rest_factor * shift_c
        if dist >= 7.0 and rest_quarters < 4.0:
            has_same_str_slide = bool(
                rest_quarters == 0.0
                and any(
                    is_s and p_prev_v[ip][0] == p_cur_v[jc][0]
                    for ip, jc, _ih, is_s in _match_articulated_legato_pairs(p_prev_n, p_cur_n)
                )
            )
            if not has_same_str_slide:
                cost += 2.6 + 0.5 * (dist - 6.5)
    elif a_prev is not None and a_cur is None:
        # Playing an open string leaves the fretting hand hovering near `a_prev`; avoid gratuitous
        # mid-neck open-string bounces (especially un-articulated open treble drops `G:0/B:0/e:0`
        # from `>= 6th`-fret lead boxes, while keeping `E/A/D` open-bass pedal gallops gentle).
        cur_has_non_pm_open = any(not (n_o.palm_muted and s_o >= 1) for (s_o, _), n_o in zip(p_cur_v, p_cur_n))
        if a_prev <= weights.open_position_max_fret:
            if cur_has_non_pm_open:
                cost -= 0.15 * weights.open_string_bonus
        else:
            cost += rest_factor * 0.22 * weights.shift_weight * a_prev
    elif a_prev is None and a_cur is not None:
        prev_has_non_pm_open = any(not (n_o.palm_muted and s_o >= 1) for (s_o, _), n_o in zip(p_prev_v, p_prev_n))
        base_open_exit = (
            (-0.15 * weights.open_string_bonus if prev_has_non_pm_open else 0.0)
            if a_cur <= weights.open_position_max_fret
            else rest_factor * 0.22 * weights.shift_weight * a_cur
        )
        if carry_open_anchor is not None:
            c_anc, c_quarters = carry_open_anchor
            dist = abs(a_cur - c_anc)
            is_open_hopo_entry = (
                rest_quarters == 0.0
                and any(n.hopo_origin for n in prev_notes)
                and any(n.hopo_destination for n in cur_notes)
            )
            pivot_factor = (
                0.0
                if c_quarters >= 8.0
                else (
                    0.18
                    if c_quarters >= 4.0
                    else (
                        0.45
                        if c_quarters >= 1.5
                        else (0.95 if is_open_hopo_entry else 0.72)
                    )
                )
            )
            shift_c = weights.shift_weight * dist
            if dist > weights.large_shift_threshold:
                excess = dist - weights.large_shift_threshold
                shift_c += weights.large_shift_quadratic * (excess * excess)
            cost += max(base_open_exit, pivot_factor * shift_c)
        else:
            cost += base_open_exit

    # 3. String-skip penalty on adjacent single-note lines (including staccato 16th/8th-rest & funk-rake lines)
    if rest_quarters <= 0.50 and len(p_prev_v) == 1 and len(p_cur_v) == 1:
        s_prev, f_prev = p_prev_v[0]
        s_cur, f_cur = p_cur_v[0]
        if (s_prev, f_prev) != (s_cur, f_cur):
            string_skip = max(0, abs(s_cur - s_prev) - 1)
            skip_scale = 1.0 if rest_quarters == 0.0 else 0.75
            # Plucking between an open string (`f == 0`) and an open-position note (`f <= open_position_max_fret`)
            # in either direction uses thumb-to-finger PIMA right-hand motion with zero left-hand shift
            # when unanchored or already anchored in open position (e.g. `E:3 -> open B:0` in open G).
            if (
                not weights.is_bass_profile
                and (
                    (f_prev == 0 and 0 <= f_cur <= weights.open_position_max_fret)
                    or (0 <= f_prev <= weights.open_position_max_fret and f_cur == 0)
                )
                and (carry_open_anchor is None or carry_open_anchor[0] <= weights.open_position_max_fret)
            ):
                skip_scale *= 0.20
            cost += skip_scale * weights.string_skip_weight * string_skip
            # On non-acoustic electric guitar & bass, chaining consecutive fast (`<= 0.50` qtr, 0-rest)
            # open single notes across DIFFERENT strings (`D:0 -> G:0 -> D:0` or bass `A:0 -> D:0 -> G:0`)
            # leaves un-damped open strings ringing into each other unless actively cross-muted.
            if (
                not weights.is_acoustic_profile
                and rest_quarters == 0.0
                and prev_duration_quarters <= 0.50
                and f_prev == 0
                and f_cur == 0
                and s_prev != s_cur
            ):
                cost += 0.55

    # 3b. Unison-pitch string-hopping penalty: when consecutive beats (`rest_quarters <= 0.50`)
    #     repeat an active pitch into or out of a single-note beat (e.g. `[B:15b, e:15] <-> [D5b]`
    #     or `[D:14] -> [E4]`), avoid jumping strings/frets on the exact same pitch mid-phrase.
    if rest_quarters <= 0.50 and len(p_cur_v) == 1 and p_cur_n:
        cur_m = p_cur_n[0].midi
        cur_sf = p_cur_v[0]
        for pn, p_sf in zip(p_prev_n, p_prev_v):
            if pn.midi == cur_m:
                if p_sf != cur_sf:
                    is_direct_fretted_single_hop = (
                        rest_quarters == 0.0
                        and len(p_prev_v) == 1
                        and p_sf[1] > 0
                        and cur_sf[1] > 0
                    )
                    cost += 9.5 if is_direct_fretted_single_hop else (2.2 * (1.0 if rest_quarters == 0.0 else 0.75))
                break
    elif rest_quarters <= 0.50 and len(p_prev_v) == 1 and p_prev_n and len(p_cur_v) >= 2:
        prev_m = p_prev_n[0].midi
        prev_sf = p_prev_v[0]
        prev_b = p_prev_n[0].has_bend
        for cn, c_sf in zip(p_cur_n, p_cur_v):
            if cn.midi == prev_m:
                if c_sf != prev_sf:
                    is_held_bend_hop = (
                        rest_quarters == 0.0
                        and prev_b
                        and cn.has_bend
                        and prev_sf[1] > 0
                        and c_sf[1] > 0
                    )
                    cost += 9.5 if is_held_bend_hop else (2.2 * (1.0 if rest_quarters == 0.0 else 0.75))
                break

    # 3c. Sequential (arpeggiated) same-fret adjacent oblique unison-bend collision:
    #     e.g. `e:3 -> B:3b -> e:3` (cramming/rolling on nut-zone fret <= 4 or wound string `s <= 2`)
    #     when mid-neck `B:8 -> G:7b -> B:8` exists.
    if (
        not weights.is_bass_profile
        and rest_quarters <= 0.25
        and len(p_prev_v) == 1
        and len(p_cur_v) == 1
        and p_prev_n
        and p_cur_n
    ):
        (sp0, fp0), (sc0, fc0) = p_prev_v[0], p_cur_v[0]
        np0, nc0 = p_prev_n[0], p_cur_n[0]
        if fp0 > 0 and fp0 == fc0 and np0.has_bend != nc0.has_bend:
            s_bent = sp0 if np0.has_bend else sc0
            s_held = sc0 if np0.has_bend else sp0
            if s_held == s_bent + 1 and s_bent >= 1 and (fp0 <= 4 or s_bent <= 2):
                cost += 6.5 * weights.bend_nut_proximity_cost

    # 4. Keep reachable hammer-ons/pull-offs and connected slides on the same string(s)
    #    across both single-note lines and dyads/chords, while preventing impossible >=5-6 fret HOPOs
    #    and open-string slide origins.
    if rest_quarters == 0.0:
        legato_pairs = _match_articulated_legato_pairs(prev_notes, cur_notes)
        if legato_pairs:
            for i_p, j_c, is_hopo, is_connected_slide in legato_pairs:
                s_p, f_p = prev_voicing[i_p]
                s_c, f_c = cur_voicing[j_c]
                pn, cn = prev_notes[i_p], cur_notes[j_c]
                if is_connected_slide:
                    if (f_p == 0 or f_c == 0) and cn.midi != pn.midi and not (
                        exempt_open_dive_slide and f_p > 0 and f_c == 0 and s_c == s_p
                    ):
                        if len(legato_pairs) == 1 and (
                            tuning is None
                            or can_play_fretted_slide_on_any_string(
                                pn, cn, tuning, capo=capo, max_fret=max_fret
                            )
                        ):
                            # Strictly below cross-string broken slide penalty so Viterbi never
                            # breaks a connected slide chain across strings to dodge fret 0.
                            cost += max(18.0, weights.hopo_slide_string_change_penalty - 6.0)
                        elif f_p == 0:
                            cost += 2.5 if len(legato_pairs) == 1 else 0.5
                    if s_c != s_p:
                        if tuning is not None:
                            can_slide_same = can_play_slide_on_any_string(
                                pn, cn, tuning, capo=capo, max_fret=max_fret
                            )
                        else:
                            can_slide_same = abs(cn.midi - pn.midi) <= 10
                        if can_slide_same:
                            cost += weights.hopo_slide_string_change_penalty + 8.0
                elif is_hopo:
                    eff_bass = weights.is_bass_profile or (
                        tuning is not None and is_bass_tuning_or_instrument(tuning)
                    )
                    if s_c == s_p:
                        if not is_reachable_hopo_span(f_p, f_c, is_bass=eff_bass):
                            lo_f = min(f_p, f_c)
                            lim = (3 if lo_f < 5 else (4 if lo_f < 12 else 5)) if eff_bass else (5 if lo_f >= 10 else 4)
                            excess = max(1, abs(f_c - f_p) - lim)
                            cost += weights.hopo_slide_string_change_penalty + 4.0 * excess
                    else:
                        if tuning is not None:
                            can_hopo_same = can_play_hopo_on_any_string(
                                pn, cn, tuning, capo=capo, max_fret=max_fret, is_bass=eff_bass
                            )
                        else:
                            can_hopo_same = abs(cn.midi - pn.midi) <= (3 if eff_bass else 4)
                        if can_hopo_same:
                            cost += weights.hopo_slide_string_change_penalty

    # 5. String-set & movable-shape continuity across consecutive chords/dyads (e.g. sliding octaves/power chords)
    if rest_quarters < 2.0 and len(p_prev_v) > 1 and len(p_cur_v) > 1:
        prev_strings = tuple(sorted(s for s, _ in p_prev_v))
        cur_strings = tuple(sorted(s for s, _ in p_cur_v))
        if prev_strings != cur_strings:
            prev_all_open_adj = (
                a_prev is None and (prev_strings[-1] - prev_strings[0]) == (len(prev_strings) - 1)
            )
            cur_all_open_adj = (
                a_cur is None and (cur_strings[-1] - cur_strings[0]) == (len(cur_strings) - 1)
            )
            if prev_all_open_adj and cur_all_open_adj:
                # Both chords are 100% open adjacent strings (e.g. Drop-D `x-0-0 -> 0-0`):
                # zero fretting-hand grip change, only a tiny pick-plane shift tie-breaker.
                cost += rest_factor * 0.15
            elif (
                cur_all_open_adj
                and cur_strings[0] <= 2
                and a_prev is not None
                and a_prev <= weights.open_position_max_fret
            ) or (
                prev_all_open_adj
                and prev_strings[0] <= 2
                and a_cur is not None
                and a_cur <= weights.open_position_max_fret
            ):
                # Open-position bass/lower-mid riff lifting off to (or landing from) adjacent open strings
                # (e.g. Drop-D `3-3 -> 4-4 -> x-0-0 -> 0-0`): avoid forcing an artificial `7-5` jump.
                cost += rest_factor * 0.25 * weights.chord_string_set_change_weight
            else:
                prev_closed = all(f > 0 for _, f in p_prev_v)
                cur_closed = all(f > 0 for _, f in p_cur_v)
                same_index_adj_power = (
                    prev_closed
                    and cur_closed
                    and len(prev_strings) == len(cur_strings)
                    and len(prev_strings) in (2, 3)
                    and (prev_strings[-1] - prev_strings[0]) == (len(prev_strings) - 1)
                    and (cur_strings[-1] - cur_strings[0]) == (len(cur_strings) - 1)
                    and abs(prev_strings[0] - cur_strings[0]) == 1
                    and min(f for _, f in p_prev_v) == min(f for _, f in p_cur_v)
                )
                if same_index_adj_power:
                    # Stationary index-finger step across adjacent string sets (e.g. `x-5-7 <-> x-x-5-7` `D5 <-> G5`)
                    cost += rest_factor * 0.35 * weights.chord_string_set_change_weight
                else:
                    cost += rest_factor * weights.chord_string_set_change_weight
                # Extra penalty if switching from a closed movable shape to an open-string shape mid-riff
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
            # Avoid 2+-string internal gaps between adjacent chord tones, except above
            # open bass thumb pedal(s) (`s <= 2, f == 0`) in open-position fingerpicking
            if prev_s >= 0 and (s_idx - prev_s) > 2:
                is_open_pedal_root = (
                    bool(chosen)
                    and all(cf == 0 and cs <= 2 for cs, cf in chosen)
                    and (fret == 0 or fret <= open_position_max_fret)
                )
                if not is_open_pedal_root:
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
    # Allow up to 1 open bass-string thumb pedal (`E/A/D`, `s <= 2`) below an upper
    # `<= 16`-semitone fingerpicked chord grip (e.g. `E:0 -> D:2 -> B:3 -> e:2`).
    open_bass_pitches = {tuning[s] + capo for s in range(min(3, len(tuning)))}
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
            non_pedal_u = [x for x in new_u if x not in open_bass_pitches]
            open_pedal_cnt = len(new_u) - len(non_pedal_u)
            has_open_pedal = (1 <= open_pedal_cnt <= 2) and bool(non_pedal_u)
            max_u_len = (4 + open_pedal_cnt) if has_open_pedal else 4
            eff_span = (
                (max(non_pedal_u) - min(non_pedal_u))
                if (has_open_pedal and len(non_pedal_u) >= 2)
                else (0 if has_open_pedal else (max(new_u) - min(new_u)))
            )
            if len(new_u) > max_u_len or eff_span > 16:
                break
            u_set = new_u
            j += 1

        seg_len = j - i
        if seg_len >= 5 and 3 <= len(u_set) <= 6:
            u_sorted = sorted(u_set)
            non_pedal_sorted = [x for x in u_sorted if x not in open_bass_pitches]
            is_open_pedal_seg = (1 <= (len(u_sorted) - len(non_pedal_sorted)) <= 2) and bool(non_pedal_sorted)
            # Reject stepwise scalar melodies over an open drone (e.g. `3p2-0` / `5p3-2` / `7-5-3`
            # over open `D:0` where the non-pedal tones cluster within <= 4 semitones).
            if is_open_pedal_seg and (
                len(non_pedal_sorted) < 2 or (non_pedal_sorted[-1] - non_pedal_sorted[0]) < 5
            ):
                i += 1
                continue
            pitch_span = u_sorted[-1] - u_sorted[0]
            seq = [active_beats[k][0].notes[0].midi for k in range(i, j)]
            steps = [abs(seq[k + 1] - seq[k]) for k in range(len(seq) - 1) if seq[k + 1] != seq[k]]
            if pitch_span >= 5 and steps:
                leap_frac = sum(1 for st in steps if st >= 3) / len(steps)
                mean_step = sum(steps) / len(steps)
                upper_ok = True
                if is_open_pedal_seg:
                    u_only = [m_v for m_v in seq if m_v not in open_bass_pitches]
                    u_steps = [abs(u_only[k + 1] - u_only[k]) for k in range(len(u_only) - 1) if u_only[k + 1] != u_only[k]]
                    if u_steps and (sum(1 for st in u_steps if st >= 3) / len(u_steps)) < 0.34:
                        upper_ok = False
                if upper_ok and leap_frac >= 0.50 and mean_step >= 2.5:
                    cells.append((i, j, u_sorted, seq))
                    i = j
                    continue
        i += 1

    if not cells:
        return {}

    def cell_pass1_metrics(c_start: int, c_end: int) -> tuple[int, bool, int]:
        """Return `(same_string_leaps, has_open_high_clash, non_open_span)` for Pass 1 on `[c_start, c_end)`."""
        p1_sfs = [pass1_voicings[k][0] for k in range(c_start, c_end)]
        p1_notes = [active_beats[k][0].notes[0] for k in range(c_start, c_end)]
        p1_midis = [n_v.midi for n_v in p1_notes]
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
            and (
                not is_open_bass_pedal_voicing(p1_sfs)
                or all(
                    any(
                        (1 if n_v.has_bend else 0) <= (n_v.midi - tuning[s_o] - capo) <= 3
                        and (
                            not n_v.has_bend
                            or not is_stiff_low_fret_single_bend(
                                s_o, n_v.midi - tuning[s_o] - capo, n_v.bend_semitones, is_bass=weights.is_bass_profile
                            )
                        )
                        for s_o in range(len(tuning))
                    )
                    for n_v in p1_notes
                )
            )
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


def _resolve_bar_boundary_constraints(
    active_items: Sequence[tuple[BeatRecord, Voicing, float]],
    tied_pairs_list: Sequence[Sequence[tuple[int, int]]],
    t_list: Sequence[int],
    *,
    tuning: Sequence[int],
    capo: int,
    max_fret: int,
    existing_box_prefs: Mapping[int, set[tuple[int, int]]] | None = None,
) -> tuple[
    set[tuple[int, int]] | None,
    set[tuple[int, int]] | None,
    list[int],
    list[int],
    float | None,
    float | None,
]:
    """Resolve cross-bar tie & legato boundary constraints and context anchors for `t_list`."""
    n_beats = len(active_items)
    first_t, last_t = t_list[0], t_list[-1]
    first_bt, _, first_rq = active_items[first_t]
    last_bt, _, _ = active_items[last_t]

    allowed_first: set[tuple[int, int]] | None = None
    allowed_last: set[tuple[int, int]] | None = None
    ext_first_ties: list[int] = []
    ext_last_ties: list[int] = []

    first_pitched = [n for n in first_bt.notes if not n.muted]
    last_pitched = [n for n in last_bt.notes if not n.muted]

    # 1. Entering cross-bar tie or cross-bar HOPO/slide at `first_t`
    prev_ctx_idx = first_t - 1
    if first_t > 0 and tied_pairs_list[first_t]:
        p = first_t - 1
        locked_sf: tuple[int, int] | None = None
        tied_midi_f = first_pitched[0].midi if len(first_pitched) == 1 else None
        while p >= 0:
            bt_p, v_p, _ = active_items[p]
            p_pitched = [n for n in bt_p.notes if not n.muted]
            if existing_box_prefs and p in existing_box_prefs and len(existing_box_prefs[p]) == 1:
                locked_sf = next(iter(existing_box_prefs[p]))
                break
            if len(p_pitched) != 1 or len(v_p) != 1:
                pi, _ = tied_pairs_list[p + 1][0]
                if pi < len(bt_p.notes) and not bt_p.notes[pi].muted:
                    p_only_idx = sum(1 for k_i in range(pi) if not bt_p.notes[k_i].muted)
                    if p_only_idx < len(v_p):
                        locked_sf = v_p[p_only_idx]
                break
            ext_first_ties.append(p)
            if p == 0 or not tied_pairs_list[p]:
                break
            p -= 1
        # If any external bar containing `ext_first_ties` also plays `tied_midi_f` on another
        # non-tied beat in that bar, keep `locked_sf` fixed so we never induce unison drift there.
        if locked_sf is None and ext_first_ties and tied_midi_f is not None:
            ext_Set = set(ext_first_ties)
            ext_bars = {active_items[idx_e][0].bar_index for idx_e in ext_first_ties}
            for idx_scan, (bt_s, v_s, _) in enumerate(active_items):
                if bt_s.bar_index in ext_bars and idx_scan not in ext_Set:
                    for n_s, sf_s in zip([n for n in bt_s.notes if not n.muted], v_s):
                        if n_s.midi == tied_midi_f and sf_s[1] > 0:
                            locked_sf = sf_s
                            break
                if locked_sf is not None:
                    break
        if locked_sf is not None:
            allowed_first = {locked_sf}
            ext_first_ties = []
        else:
            prev_ctx_idx = (min(ext_first_ties) - 1) if ext_first_ties else (first_t - 1)
    elif first_t > 0 and first_rq == 0.0:
        prev_bt, prev_v, _ = active_items[first_t - 1]
        prev_pitched_f = [n for n in prev_bt.notes if not n.muted]
        leg = _match_articulated_legato_pairs(prev_pitched_f, first_pitched)
        if leg and len(first_pitched) in (1, 2):
            allowed_f_acc: set[tuple[int, int]] = set()
            eff_b = is_bass_tuning_or_instrument(tuning)
            for ip, jc, is_h, is_s in leg:
                if ip < len(prev_v) and jc < len(first_pitched):
                    s_p, f_p = prev_v[ip]
                    n0 = first_pitched[jc]
                    min_f0 = 1 if n0.has_bend else 0
                    f_same = n0.midi - tuning[s_p] - capo
                    if min_f0 <= f_same <= max_fret and (not is_h or is_reachable_hopo_span(f_p, f_same, is_bass=eff_b)):
                        if is_h or (is_s and abs(f_same - f_p) <= 10):
                            allowed_f_acc.add((s_p, f_same))
            if allowed_f_acc:
                allowed_first = allowed_f_acc

    # 2. Exiting cross-bar tie or cross-bar HOPO/slide at `last_t`
    next_ctx_idx = last_t + 1
    if last_t + 1 < n_beats and tied_pairs_list[last_t + 1]:
        q = last_t + 1
        locked_sf_l: tuple[int, int] | None = None
        tied_midi_l = last_pitched[0].midi if len(last_pitched) == 1 else None
        while q < n_beats:
            bt_q, v_q, _ = active_items[q]
            q_pitched = [n for n in bt_q.notes if not n.muted]
            if existing_box_prefs and q in existing_box_prefs and len(existing_box_prefs[q]) == 1:
                locked_sf_l = next(iter(existing_box_prefs[q]))
                break
            if len(q_pitched) != 1 or len(v_q) != 1:
                _pi, cj = tied_pairs_list[q][0]
                if cj < len(bt_q.notes) and not bt_q.notes[cj].muted:
                    q_only_idx = sum(1 for k_i in range(cj) if not bt_q.notes[k_i].muted)
                    if q_only_idx < len(v_q):
                        locked_sf_l = v_q[q_only_idx]
                break
            ext_last_ties.append(q)
            if q + 1 >= n_beats or not tied_pairs_list[q + 1]:
                break
            q += 1
        if locked_sf_l is None and ext_last_ties and tied_midi_l is not None:
            ext_l_set = set(ext_last_ties)
            ext_l_bars = {active_items[idx_e][0].bar_index for idx_e in ext_last_ties}
            for idx_scan, (bt_s, v_s, _) in enumerate(active_items):
                if bt_s.bar_index in ext_l_bars and idx_scan not in ext_l_set:
                    for n_s, sf_s in zip([n for n in bt_s.notes if not n.muted], v_s):
                        if n_s.midi == tied_midi_l and sf_s[1] > 0:
                            locked_sf_l = sf_s
                            break
                if locked_sf_l is not None:
                    break
        if locked_sf_l is not None:
            allowed_last = {locked_sf_l}
            ext_last_ties = []
        else:
            next_ctx_idx = (max(ext_last_ties) + 1) if ext_last_ties else (last_t + 1)
    elif last_t + 1 < n_beats and active_items[last_t + 1][2] == 0.0:
        next_bt, next_v, _ = active_items[last_t + 1]
        next_pitched_l = [n for n in next_bt.notes if not n.muted]
        leg = _match_articulated_legato_pairs(last_pitched, next_pitched_l)
        if leg and len(last_pitched) in (1, 2):
            allowed_l_acc: set[tuple[int, int]] = set()
            eff_b = is_bass_tuning_or_instrument(tuning)
            for ip, jc, is_h, is_s in leg:
                if jc < len(next_v) and ip < len(last_pitched):
                    s_n, f_n = next_v[jc]
                    nl = last_pitched[ip]
                    min_fl = 1 if nl.has_bend else 0
                    f_same = nl.midi - tuning[s_n] - capo
                    if min_fl <= f_same <= max_fret and (not is_h or is_reachable_hopo_span(f_same, f_n, is_bass=eff_b)):
                        if is_h or (is_s and abs(f_n - f_same) <= 10):
                            allowed_l_acc.add((s_n, f_same))
            if allowed_l_acc:
                allowed_last = allowed_l_acc

    prev_anc: float | None = None
    if prev_ctx_idx >= 0 and active_items[prev_ctx_idx + 1][2] < 8.0:
        prev_anc = voicing_anchor(active_items[prev_ctx_idx][1])
    next_anc: float | None = None
    if next_ctx_idx < n_beats and active_items[next_ctx_idx][2] < 8.0:
        next_anc = voicing_anchor(active_items[next_ctx_idx][1])

    return allowed_first, allowed_last, ext_first_ties, ext_last_ties, prev_anc, next_anc


def _find_single_bar_box_solution(
    bar_beats: Sequence[tuple[BeatRecord, Voicing, float]],
    *,
    tuning: Sequence[int],
    capo: int,
    max_fret: int,
    max_span: int,
    weights: FretboardWeights,
    locked_first_sf: tuple[int, int] | None = None,
    locked_last_sf: tuple[int, int] | None = None,
    allowed_first_sfs: set[tuple[int, int]] | None = None,
    allowed_last_sfs: set[tuple[int, int]] | None = None,
    prev_anchor: float | None = None,
    next_anchor: float | None = None,
    next_rest_q: float = 0.0,
    prev_single_midi_sf: tuple[int, tuple[int, int]] | None = None,
    next_single_midi_sf: tuple[int, tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, list[tuple[int, int]]]]] | None:
    """Detect avoidable intra-bar unison position drift or single-string crawl and solve a single box.

    Returns `(optimal_sfs, drifted_midis)` when:
    - Every active beat in `bar_beats` (`len >= 3`) is a single non-muted note (`len(beat.notes) == 1`);
    - No note in the bar carries an explicit connected slide (`slide_flags & 0b11`);
    - Either:
      1. **Unison position drift:** at least one MIDI pitch in the bar is fretted at `>= 2` positions
         `>= 4` frets apart while all beats fit inside one `<= max_span`-fret hand box; OR
      2. **Non-monotonic single-string crawl:** `>= 5` all-fretted beats bounce up and down across
         `>= 6` frets on a single string (e.g. `G:8->6->8->6->3->1`) while all pitches fit in a
         compact `<= 3`-fret multi-string box with less or equal intra-bar fret movement.
    """
    if len(bar_beats) < 3:
        return None
    beat_notes: list[list[NoteRecord]] = []
    beat_cur_sfs: list[Voicing] = []
    rests: list[float] = []
    muted_counts: list[int] = []
    realizable_single_by_beat: list[set[tuple[int, int]] | None] = []
    realizable_dyad_by_beat: list[set[tuple[tuple[int, int], tuple[int, int]]] | None] = []
    single_beat_cnt = 0
    dyad_beat_cnt = 0
    for bt, v, rq in bar_beats:
        p_ns_b = [n for n in bt.notes if not n.muted]
        p_v_b = v if len(v) == len(p_ns_b) else pitched_voicing_and_notes(v, bt.notes)[0]
        if len(p_ns_b) not in (1, 2) or len(p_v_b) != len(p_ns_b):
            return None
        if any(nx.slide_flags is not None and (nx.slide_flags & 0b11) for nx in p_ns_b):
            return None
        m_cnt = len(bt.notes) - len(p_ns_b)
        if len(p_ns_b) == 1:
            single_beat_cnt += 1
            if m_cnt > 0:
                cands_b, _ = enumerate_beat_voicings(
                    bt.notes, tuning=tuning, capo=capo, max_fret=max_fret, max_span=max_span
                )
                p_idx_in_bt = next(i_n for i_n, n_x in enumerate(bt.notes) if not n_x.muted)
                realizable_single_by_beat.append({cv_b[p_idx_in_bt] for cv_b in cands_b})
            else:
                realizable_single_by_beat.append(None)
            realizable_dyad_by_beat.append(None)
        else:
            dyad_beat_cnt += 1
            na, nb = p_ns_b[0], p_ns_b[1]
            if na.midi == nb.midi or any(
                nx.has_bend
                or nx.tie_origin
                or nx.tie_destination
                or nx.hopo_origin
                or nx.hopo_destination
                or bool(nx.slide_flags and (nx.slide_flags & 0b11))
                for nx in p_ns_b
            ):
                return None
            cands_d, fb_d = enumerate_beat_voicings(
                bt.notes, tuning=tuning, capo=capo, max_fret=max_fret, max_span=max_span
            )
            if fb_d:
                return None
            p_idxs_d = [i_n for i_n, n_x in enumerate(bt.notes) if not n_x.muted]
            m_idxs_d = [i_n for i_n, n_x in enumerate(bt.notes) if n_x.muted]
            valid_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
            is_funk_d = (not weights.is_bass_profile) and m_cnt >= 2
            top_s_d = max(0, len(tuning) - 1)
            for cv_d in cands_d:
                sf0, sf1 = cv_d[p_idxs_d[0]], cv_d[p_idxs_d[1]]
                if is_funk_d and ((sf0[1] == 0 and sf0[0] >= 3) or (sf1[1] == 0 and sf1[0] >= 3)):
                    continue
                pair_v = (sf0, sf1)
                non_open_d = [f_d for _, f_d in pair_v if f_d > 0]
                span_d = (max(non_open_d) - min(non_open_d)) if len(non_open_d) >= 2 else 0
                if span_d > max_span:
                    continue
                if (
                    len(non_open_d) == 2
                    and min(non_open_d) <= 2
                    and span_d >= 4
                    and not is_blues_shuffle_sixth_voicing(pair_v, p_ns_b, is_bass=weights.is_bass_profile)
                ):
                    continue
                gap_d = abs(sf1[0] - sf0[0]) - 1
                if gap_d >= 2 and not is_compact_shell_voicing(pair_v, p_ns_b, tuning=tuning, capo=capo):
                    continue
                if is_unmutable_open_skip_chord(pair_v, p_ns_b):
                    continue
                if (
                    gap_d >= 1
                    and abs(na.midi - nb.midi) <= 7
                    and not is_open_chord_damped_fifth_dyad(
                        pair_v, p_ns_b, is_bass=weights.is_bass_profile, is_acoustic=weights.is_acoustic_profile
                    )
                ):
                    continue
                if len(non_open_d) == 2:
                    (s_lo_d, f_lo_d), (s_hi_d, f_hi_d) = sorted(pair_v)
                    if (
                        (s_hi_d - s_lo_d) >= 2
                        and (f_lo_d - f_hi_d) >= 2
                        and not ((s_hi_d - s_lo_d) == 2 and (f_lo_d - f_hi_d) == 2)
                        and not is_upper_f_shape_inversion(s_lo_d, f_lo_d, f_hi_d, span_d)
                    ):
                        continue
                if m_idxs_d and gap_d >= 1:
                    p_s_min_d = min(sf0[0], sf1[0])
                    p_s_max_d = max(sf0[0], sf1[0])
                    m_strings_d = {cv_d[i_m][0] for i_m in m_idxs_d}
                    uncovered_d = [
                        s_mid
                        for s_mid in range(p_s_min_d + 1, p_s_max_d)
                        if s_mid not in m_strings_d
                    ]
                    if uncovered_d and any(
                        not (p_s_min_d < cv_d[i_m][0] < p_s_max_d)
                        and any(0 <= (bt.notes[i_m].midi - tuning[s_mid] - capo) <= max_fret for s_mid in uncovered_d)
                        for i_m in m_idxs_d
                    ):
                        continue
                if (
                    any(f_d == 0 for _, f_d in pair_v)
                    and non_open_d
                    and max(non_open_d) > weights.open_position_max_fret
                    and not is_open_bass_pedal_voicing(pair_v)
                    and not is_open_string_unison_dyad(pair_v, p_ns_b)
                ):
                    continue
                if weights.is_acoustic_profile and non_open_d and (max(non_open_d) + capo) >= 15:
                    continue
                if (
                    not weights.is_bass_profile
                    and max(sf0[0], sf1[0]) < top_s_d
                    and abs(sf0[0] - sf1[0]) == 1
                    and len(non_open_d) == 2
                    and (min(non_open_d) + capo) >= 18
                ):
                    continue
                valid_pairs.add(pair_v)
            if not valid_pairs:
                return None
            realizable_single_by_beat.append(None)
            realizable_dyad_by_beat.append(valid_pairs)
        beat_notes.append(p_ns_b)
        beat_cur_sfs.append(p_v_b)
        rests.append(rq)
        muted_counts.append(m_cnt)

    distinct_bar_midis = {nx.midi for p_ns_b in beat_notes for nx in p_ns_b}
    if (
        (dyad_beat_cnt > 2 and len(distinct_bar_midis) > 3)
        or (dyad_beat_cnt <= 2 and single_beat_cnt < max(3, 2 * dyad_beat_cnt))
        or (dyad_beat_cnt > 2 and len(beat_notes) < 4)
    ):
        return None

    k_len = len(beat_notes)
    by_midi: dict[int, set[tuple[int, int]]] = defaultdict(set)
    open_occ_by_midi: dict[int, list[tuple[int, tuple[int, int], bool]]] = defaultdict(list)
    fretted_occ_by_midi: dict[int, list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    for b_pos_i, (p_ns_b, p_v_b) in enumerate(zip(beat_notes, beat_cur_sfs)):
        for n_x, (s0, f0) in zip(p_ns_b, p_v_b):
            if f0 > 0:
                by_midi[n_x.midi].add((s0, f0))
                fretted_occ_by_midi[n_x.midi].append((b_pos_i, (s0, f0)))
            else:
                has_hopo_tie = bool(
                    n_x.hopo_origin or n_x.hopo_destination or n_x.tie_origin or n_x.tie_destination
                )
                open_occ_by_midi[n_x.midi].append((b_pos_i, (s0, 0), has_hopo_tie))

    drifted = [
        (m, sorted(sfs))
        for m, sfs in sorted(by_midi.items())
        if len(sfs) >= 2 and (max(f for _, f in sfs) - min(f for _, f in sfs)) >= 4
    ]
    if not drifted and k_len >= 4:
        for m_u in sorted(open_occ_by_midi.keys()):
            f_occs = fretted_occ_by_midi.get(m_u, [])
            if not f_occs:
                continue
            max_fu = max(sf_u[1] for _, sf_u in f_occs)
            if max_fu < 5:
                continue
            min_open_drift_str = 2 if weights.is_bass_profile else 3
            o_occs = [it for it in open_occ_by_midi[m_u] if not it[2] and it[1][0] >= min_open_drift_str]
            if not o_occs:
                continue
            f_positions = [idx_u for idx_u, sf_u in f_occs if sf_u[1] >= 5]
            if not f_positions:
                continue
            min_f_pos, max_f_pos = min(f_positions), max(f_positions)
            is_sandwiched = any(min_f_pos < idx_o < max_f_pos for idx_o, _, _ in o_occs)
            has_6f_adj_jump = any(
                (idx_o > 0 and max((f_adj for _, f_adj in beat_cur_sfs[idx_o - 1]), default=0) >= 6)
                or ((idx_o + 1) < k_len and max((f_adj for _, f_adj in beat_cur_sfs[idx_o + 1]), default=0) >= 6)
                for idx_o, _, _ in o_occs
            )
            if max_fu >= 7 or is_sandwiched or has_6f_adj_jump:
                all_sfs_u = sorted({sf_u for _, sf_u in f_occs} | {sf_o for _, sf_o, _ in o_occs})
                drifted.append((m_u, all_sfs_u))

    is_single_string_crawl = False
    is_open_trill_bounce = False
    cur_intra_travel = 0.0
    if not drifted:
        if dyad_beat_cnt == 0 and k_len >= 5:
            cur_sfs_only = [v_b[0] for v_b in beat_cur_sfs]
            if all(f > 0 for _, f in cur_sfs_only) and len({s for s, _ in cur_sfs_only}) == 1:
                cur_frets = [f for _, f in cur_sfs_only]
                crawl_min_span = 5 if (weights.is_bass_profile and min(cur_frets) < 5) else 6
                if (max(cur_frets) - min(cur_frets)) >= crawl_min_span:
                    steps = [cur_frets[i + 1] - cur_frets[i] for i in range(k_len - 1) if cur_frets[i + 1] != cur_frets[i]]
                    has_up = any(d > 0 for d in steps)
                    has_down = any(d < 0 for d in steps)
                    if has_up and has_down:
                        is_single_string_crawl = True
                        cur_intra_travel = float(sum(abs(d) for d in steps))
            elif (
                not weights.is_bass_profile
                and k_len >= 8
                and all(rq_t == 0.0 for rq_t in rests[1:])
                and any(f == 0 and s >= 3 for s, f in cur_sfs_only)
            ):
                # Detect fast 0-rest single-string open-HOPO trill position bounces
                # (e.g. `e:0h2p0... -> e:5h7p5... -> e:0h2p0...`) when all notes fit a single stationary fretted box.
                fretted_seq = [f for _, f in cur_sfs_only if f > 0]
                if fretted_seq and min(fretted_seq) <= 3 and max(fretted_seq) >= 5:
                    f_jumps = [
                        fretted_seq[i + 1] - fretted_seq[i]
                        for i in range(len(fretted_seq) - 1)
                        if abs(fretted_seq[i + 1] - fretted_seq[i]) >= 3
                    ]
                    if len(f_jumps) >= 2 and any(d > 0 for d in f_jumps) and any(d < 0 for d in f_jumps):
                        is_open_trill_bounce = True
                        cur_intra_travel = float(
                            sum(abs(fretted_seq[i + 1] - fretted_seq[i]) for i in range(len(fretted_seq) - 1))
                        )
        if not is_single_string_crawl and not is_open_trill_bounce and dyad_beat_cnt == 0 and k_len >= 4:
            cur_sfs_only = [v_b[0] for v_b in beat_cur_sfs]
            # Detect same-string open-to-high-fret (`0 <-> >=7`) un-articulated ping-pong
            # (e.g. Bass `G:0 -> G:7 -> G:0` instead of `D:5 -> G:7 -> D:5` inside a `3..7` box).
            for idx_b in range(1, k_len - 1):
                (s_a, f_a), (s_b, f_b), (s_c, f_c) = (
                    cur_sfs_only[idx_b - 1],
                    cur_sfs_only[idx_b],
                    cur_sfs_only[idx_b + 1],
                )
                n_a, n_b, n_c = (
                    beat_notes[idx_b - 1][0],
                    beat_notes[idx_b][0],
                    beat_notes[idx_b + 1][0],
                )
                if any(
                    nx.hopo_origin or nx.hopo_destination or nx.tie_origin or nx.tie_destination
                    for nx in (n_a, n_b, n_c)
                ):
                    continue
                is_0_hi_0 = s_a == s_b == s_c and f_a == 0 and f_b >= 7 and f_c == 0
                is_hi_0_hi = s_a == s_b == s_c and f_a >= 7 and f_b == 0 and f_c >= 7
                if is_0_hi_0 or is_hi_0_hi:
                    is_open_trill_bounce = True
                    cur_intra_travel = float(max(f_a, f_b, f_c) * 2)
                    break
        if not is_single_string_crawl and not is_open_trill_bounce:
            return None

    eff_first_sfs = (
        allowed_first_sfs
        if allowed_first_sfs is not None
        else ({locked_first_sf} if locked_first_sf is not None else None)
    )
    eff_last_sfs = (
        allowed_last_sfs
        if allowed_last_sfs is not None
        else ({locked_last_sf} if locked_last_sf is not None else None)
    )
    eff_span = min(max_span, 3) if is_single_string_crawl else max_span

    best_total = math.inf
    best_path: list[Voicing] | None = None

    max_box_lo = max(1, max_fret - eff_span)
    crawl_hi_pad = 3 if weights.is_bass_profile else 1
    all_cur_frets = [f_x for v_b in beat_cur_sfs for _, f_x in v_b]
    crawl_max_hi = (max(all_cur_frets) + crawl_hi_pad) if is_single_string_crawl else max_fret
    for box_lo in range(1, max_box_lo + 1):
        box_hi = min(max_fret, box_lo + eff_span)
        if box_hi > crawl_max_hi:
            continue
        allow_open = (box_lo <= 2) and not is_single_string_crawl and not is_open_trill_bounce

        # Enumerate per-MIDI options inside `[box_lo .. box_hi]` so identical pitches stay consistent
        distinct_midis = sorted({n_x.midi for p_ns_b in beat_notes for n_x in p_ns_b})
        common_by_midi: dict[int, set[tuple[int, int]] | None] = {m: None for m in distinct_midis}
        possible = True
        for idx, p_ns_b in enumerate(beat_notes):
            is_funk_rake_bt = (not weights.is_bass_profile) and muted_counts[idx] >= 2
            r_single = realizable_single_by_beat[idx]
            r_dyad = realizable_dyad_by_beat[idx]
            for pos_in_bt, n0 in enumerate(p_ns_b):
                has_unconn_slide = n0.slide_flags is not None and (n0.slide_flags & 0b111100) != 0
                has_fretted_for_slide = has_unconn_slide and any(
                    1 <= (n0.midi - om_chk - capo) <= max_fret for om_chk in tuning
                )
                min_f = 1 if (n0.has_bend or has_fretted_for_slide) else 0
                opts = [
                    (si, n0.midi - open_m - capo)
                    for si, open_m in enumerate(tuning)
                    if min_f <= (n0.midi - open_m - capo) <= max_fret
                    and not (is_funk_rake_bt and si >= 3 and (n0.midi - open_m - capo) == 0)
                    and (
                        box_lo <= (n0.midi - open_m - capo) <= box_hi
                        or (
                            not is_single_string_crawl
                            and not is_open_trill_bounce
                            and (allow_open or si <= 2)
                            and (n0.midi - open_m - capo) == 0
                        )
                    )
                ]
                if r_single is not None:
                    opts = [sf for sf in opts if sf in r_single]
                elif r_dyad is not None:
                    opts = [sf for sf in opts if any(pair[pos_in_bt] == sf for pair in r_dyad)]
                if idx == 0 and eff_first_sfs is not None:
                    matching_f = {
                        sf_ef
                        for sf_ef in eff_first_sfs
                        if 0 <= sf_ef[0] < len(tuning) and (tuning[sf_ef[0]] + sf_ef[1] + capo) == n0.midi
                    }
                    if matching_f or len(p_ns_b) == 1:
                        opts = [sf for sf in opts if sf in (matching_f or eff_first_sfs)]
                if idx == k_len - 1 and eff_last_sfs is not None:
                    matching_l = {
                        sf_el
                        for sf_el in eff_last_sfs
                        if 0 <= sf_el[0] < len(tuning) and (tuning[sf_el[0]] + sf_el[1] + capo) == n0.midi
                    }
                    if matching_l or len(p_ns_b) == 1:
                        opts = [sf for sf in opts if sf in (matching_l or eff_last_sfs)]
                if not opts:
                    possible = False
                    break
                s_opts = set(opts)
                prev_common = common_by_midi[n0.midi]
                common_by_midi[n0.midi] = s_opts if prev_common is None else (prev_common & s_opts)
                if not common_by_midi[n0.midi]:
                    possible = False
                    break
            if not possible:
                break
        if not possible:
            continue

        midi_opts: list[list[tuple[int, int]]] = []
        for m in distinct_midis:
            cm = common_by_midi[m]
            if not cm:
                possible = False
                break
            midi_opts.append(sorted(cm))
        if not possible:
            continue

        cur_first_anc = voicing_anchor(beat_cur_sfs[0])
        cur_last_anc = voicing_anchor(beat_cur_sfs[-1])
        prev_rq0 = rests[0] if rests else 0.0
        cur_has_prev_jump = (
            prev_anchor is not None
            and prev_rq0 < 4.0
            and cur_first_anc is not None
            and abs(cur_first_anc - prev_anchor) >= 7.0
        )
        cur_has_next_jump = (
            next_anchor is not None
            and next_rest_q < 4.0
            and cur_last_anc is not None
            and abs(next_anchor - cur_last_anc) >= 7.0
        )

        chosen_map: dict[int, tuple[int, int]] = {}

        def score_assignment() -> tuple[float, list[Voicing]] | None:
            path: list[Voicing] = [tuple(chosen_map[nx.midi] for nx in p_ns_b) for p_ns_b in beat_notes]
            for idx_d, r_dyad in enumerate(realizable_dyad_by_beat):
                if r_dyad is not None and (path[idx_d][0], path[idx_d][1]) not in r_dyad:
                    return None
            if (is_single_string_crawl or is_open_trill_bounce) and len({v_b[0][0] for v_b in path}) < 2:
                return None
            p_first_anc = voicing_anchor(path[0])
            p_last_anc = voicing_anchor(path[-1])
            if (
                not cur_has_prev_jump
                and prev_anchor is not None
                and prev_rq0 < 4.0
                and p_first_anc is not None
                and abs(p_first_anc - prev_anchor) >= 7.0
            ):
                return None
            if (
                not cur_has_next_jump
                and next_anchor is not None
                and next_rest_q < 4.0
                and p_last_anc is not None
                and abs(next_anchor - p_last_anc) >= 7.0
            ):
                return None
            c = 0.0
            intra_tr = 0.0
            non_open_f = [f for v_b in path for _, f in v_b if f > 0]
            if non_open_f and max(non_open_f) > weights.open_position_max_fret:
                # Never mix open treble strings (`s >= 3, f == 0`) or same-string `0 <-> >=5` leaps inside a >=5th-fret box
                used_fretted_strings = {s_x for v_b in path for s_x, f_x in v_b if f_x >= 5}
                for v_b in path:
                    for s_x, f_x in v_b:
                        if f_x == 0 and (s_x >= 3 or s_x in used_fretted_strings):
                            return None
            top_cutaway_box_midi = (max(tuning) + 17) if tuning else 81
            bar_fits_below_cutaway = max(nx.midi for p_ns_b in beat_notes for nx in p_ns_b) <= top_cutaway_box_midi
            if (
                not weights.is_bass_profile
                and bar_fits_below_cutaway
                and sum(1 for v_b in path for s_x, f_x in v_b if s_x == 3 and (f_x + capo) >= 21) >= 2
            ):
                return None
            if (
                prev_single_midi_sf is not None
                and len(beat_notes[0]) == 1
                and beat_notes[0][0].midi == prev_single_midi_sf[0]
                and path[0][0][1] > 0
                and path[0][0] != prev_single_midi_sf[1]
            ):
                return None
            if (
                next_single_midi_sf is not None
                and len(beat_notes[-1]) == 1
                and beat_notes[-1][0].midi == next_single_midi_sf[0]
                and path[-1][0][1] > 0
                and path[-1][0] != next_single_midi_sf[1]
            ):
                return None
            neck_scale = min(4.0, float(k_len)) / float(k_len)
            prev_anc_bt: float | None = None
            for idx in range(k_len):
                v_i = path[idx]
                ns_i = beat_notes[idx]
                for (s_i, f_i), n_cur in zip(v_i, ns_i):
                    eff_ns = neck_scale if (f_i + capo) <= 15 else 1.0
                    if f_i == 0 and box_lo > 2:
                        c += 2.5
                    if f_i > weights.high_neck_start_fret:
                        c += eff_ns * weights.high_neck_weight * (f_i - weights.high_neck_start_fret)
                    if f_i > 12:
                        c += eff_ns * weights.above_12_weight * (f_i - 12)
                    if weights.low_string_mud_weight > 0.0:
                        if s_i == 0 and f_i >= 10:
                            c += weights.low_string_mud_weight * (f_i - 9)
                        elif s_i == 1 and f_i >= 12:
                            c += weights.low_string_mud_weight * (f_i - 11)
                    elif weights.is_acoustic_profile:
                        phys_box_f = (f_i + capo) if f_i > 0 else 0
                        if s_i == 0 and phys_box_f >= 12:
                            c += 2.2 + 0.55 * (phys_box_f - 12)
                        elif s_i == 1 and phys_box_f >= 13:
                            c += 2.2 + 0.55 * (phys_box_f - 13)
                        elif s_i == 2 and phys_box_f >= 15:
                            c += 2.0 + 0.50 * (phys_box_f - 15)
                        elif phys_box_f >= 16:
                            c += 1.6 + 0.65 * (phys_box_f - 15)
                    elif not weights.is_bass_profile:
                        if s_i == 0 and f_i >= 14:
                            c += 0.45 * (f_i - 13)
                        elif s_i == 1 and f_i >= 15:
                            c += 0.45 * (f_i - 14)
                        elif s_i == 2 and f_i >= 18:
                            c += 0.35 * (f_i - 17)
                        elif s_i == 3 and (f_i + capo) >= 20:
                            c += 0.85 * ((f_i + capo) - 19)
                        elif s_i == 4 and (f_i + capo) >= 21:
                            c += 0.55 * ((f_i + capo) - 20)
                    if n_cur.has_bend:
                        if is_stiff_low_fret_single_bend(
                            s_i, f_i, n_cur.bend_semitones, is_bass=weights.is_bass_profile
                        ):
                            has_clean_bend = any(
                                1 <= (n_cur.midi - open_m - capo) <= max_fret
                                and not is_stiff_low_fret_single_bend(
                                    si_alt,
                                    n_cur.midi - open_m - capo,
                                    n_cur.bend_semitones,
                                    is_bass=weights.is_bass_profile,
                                )
                                for si_alt, open_m in enumerate(tuning)
                            )
                            if has_clean_bend:
                                return None
                            c += 11.0 * weights.bend_nut_proximity_cost
                        elif f_i == 1:
                            c += weights.bend_nut_proximity_cost
                        elif not weights.is_bass_profile:
                            if s_i == 5 and 2 <= f_i <= 5:
                                c += (1.35 if f_i == 2 else 0.85) * weights.bend_nut_proximity_cost
                            elif s_i == 4 and 2 <= f_i <= 3:
                                c += (1.15 if f_i == 2 else 0.75) * weights.bend_nut_proximity_cost
                            elif s_i == 3 and f_i == 2:
                                c += 0.85 * weights.bend_nut_proximity_cost
                cur_anc_bt = voicing_anchor(v_i)
                if idx > 0:
                    v_p = path[idx - 1]
                    ns_p = beat_notes[idx - 1]
                    rq = rests[idx]
                    if len(v_p) == 1 and len(v_i) == 1:
                        s_p, f_p = v_p[0]
                        s_i, f_i = v_i[0]
                        pn, cn = ns_p[0], ns_i[0]
                        if rq == 0.0 and pn.tie_origin and cn.tie_destination and pn.midi == cn.midi:
                            if (s_p, f_p) != (s_i, f_i):
                                return None
                        if rq == 0.0 and pn.hopo_origin and cn.hopo_destination:
                            eff_b_box = weights.is_bass_profile or is_bass_tuning_or_instrument(tuning)
                            if s_p != s_i or not is_reachable_hopo_span(f_p, f_i, is_bass=eff_b_box):
                                return None
                        if (s_p, f_p) != (s_i, f_i):
                            if (
                                not weights.is_bass_profile
                                and rq <= 0.25
                                and f_p > 0
                                and f_p == f_i
                                and pn.has_bend != cn.has_bend
                            ):
                                sb_box = s_p if pn.has_bend else s_i
                                sh_box = s_i if pn.has_bend else s_p
                                if sh_box == sb_box + 1 and sb_box >= 1 and (f_p <= 4 or sb_box <= 2):
                                    return None
                            skip = max(0, abs(s_i - s_p) - 1)
                            c += weights.string_skip_weight * skip
                            if f_p > 0 and f_i > 0:
                                df = abs(f_i - f_p)
                                intra_tr += df
                                c += 0.55 * df
                                if s_p == s_i and df >= 3:
                                    c += 1.8
                            elif cur_anc_bt is not None and prev_anc_bt is not None:
                                df_o = abs(cur_anc_bt - prev_anc_bt)
                                intra_tr += df_o
                                c += 0.55 * df_o
                    elif prev_anc_bt is not None and cur_anc_bt is not None:
                        df_d = abs(cur_anc_bt - prev_anc_bt)
                        intra_tr += df_d
                        c += 0.55 * df_d
                if cur_anc_bt is not None:
                    prev_anc_bt = cur_anc_bt
            if (is_single_string_crawl or is_open_trill_bounce) and intra_tr > cur_intra_travel + 1e-6:
                return None
            if non_open_f:
                sp = max(non_open_f) - min(non_open_f)
                c += 0.25 * sp
                box_anc = 0.5 * (min(non_open_f) + max(non_open_f))
                prev_rq = rests[0] if rests else 0.0

                def _box_rf(rq_val: float) -> float:
                    if rq_val >= 8.0:
                        return 0.0
                    if rq_val >= 4.0:
                        return 0.18
                    if rq_val >= 1.0:
                        return 0.55
                    return 1.0

                def _box_shift(dist_val: float) -> float:
                    sc = dist_val
                    if dist_val > weights.large_shift_threshold:
                        ex = dist_val - weights.large_shift_threshold
                        sc += weights.large_shift_quadratic * (ex * ex)
                    return sc

                if (
                    not weights.is_bass_profile
                    and box_anc > 9.5
                    and (
                        (prev_anchor is not None and prev_rq <= 0.50 and abs(box_anc - prev_anchor) <= 2.5)
                        or (next_anchor is not None and next_rest_q <= 0.50 and abs(box_anc - next_anchor) <= 2.5)
                    )
                ):
                    neighbor_hi = max(
                        prev_anchor if (prev_anchor is not None and prev_rq <= 0.50) else 0.0,
                        next_anchor if (next_anchor is not None and next_rest_q <= 0.50) else 0.0,
                    )
                    allow_above_12_refund = neighbor_hi >= 12.0
                    for f_val in non_open_f:
                        eff_ns_r = neck_scale if (f_val + capo) <= 15 else 1.0
                        capped_f = min(float(f_val), 17.0)
                        c -= eff_ns_r * weights.high_neck_weight * max(0.0, capped_f - 9.5)
                        if allow_above_12_refund:
                            c -= eff_ns_r * weights.above_12_weight * max(0.0, capped_f - 12.0)

                if prev_anchor is not None:
                    c += 0.65 * _box_rf(prev_rq) * _box_shift(abs(box_anc - prev_anchor))
                if next_anchor is not None:
                    c += 0.65 * _box_rf(next_rest_q) * _box_shift(abs(box_anc - next_anchor))
            return c, path

        def search_midis(m_i: int) -> None:
            nonlocal best_total, best_path
            if m_i == len(distinct_midis):
                res = score_assignment()
                if res is not None and res[0] < best_total:
                    best_total, best_path = res
                return
            m_val = distinct_midis[m_i]
            for sf in midi_opts[m_i]:
                chosen_map[m_val] = sf
                search_midis(m_i + 1)

        search_midis(0)

    if best_path is None:
        return None
    if not drifted:
        # Synthesize diagnostic entry describing the single-string crawl span
        crawl_sfs = sorted({v_b[0] for v_b in beat_cur_sfs}, key=lambda sf: sf[1])
        return best_path, [(beat_notes[0][0].midi, [crawl_sfs[0], crawl_sfs[-1]])]
    return best_path, drifted


def _extract_single_bar_box_grips(
    active_beats: Sequence[tuple[BeatRecord, float]],
    cur_voicings: Sequence[Voicing],
    tied_pairs_list: Sequence[Sequence[tuple[int, int]]],
    *,
    tuning: Sequence[int],
    capo: int,
    max_fret: int,
    max_span: int,
    weights: FretboardWeights,
) -> dict[int, set[tuple[int, int]]]:
    """Solve single-box `(string, fret)` grips for bars exhibiting avoidable unison drift or single-string crawl."""
    active_items = [
        (
            active_beats[t][0],
            pitched_voicing_and_notes(cur_voicings[t], active_beats[t][0].notes)[0],
            active_beats[t][1],
        )
        for t in range(len(active_beats))
    ]
    by_bar: dict[int, list[int]] = defaultdict(list)
    for t, (bt, _) in enumerate(active_beats):
        by_bar[bt.bar_index].append(t)

    box_prefs: dict[int, set[tuple[int, int]]] = {}
    for _bar_idx, t_list in sorted(by_bar.items()):
        if len(t_list) < 3:
            continue
        allowed_f, allowed_l, ext_f_ties, ext_l_ties, prev_anc, next_anc = _resolve_bar_boundary_constraints(
            active_items,
            tied_pairs_list,
            t_list,
            tuning=tuning,
            capo=capo,
            max_fret=max_fret,
            existing_box_prefs=box_prefs,
        )
        bar_items = [active_items[t] for t in t_list]
        next_rq = active_items[t_list[-1] + 1][2] if (t_list[-1] + 1) < len(active_items) else 8.0
        prev_m_sf: tuple[int, tuple[int, int]] | None = None
        first_t_b, last_t_b = t_list[0], t_list[-1]
        if first_t_b > 0 and active_items[first_t_b][2] == 0.0 and not tied_pairs_list[first_t_b]:
            p_bt_b, p_v_b, _ = active_items[first_t_b - 1]
            p_ns_b = [n for n in p_bt_b.notes if not n.muted]
            p_sf_b = (
                next(iter(box_prefs[first_t_b - 1]))
                if (first_t_b - 1) in box_prefs and len(box_prefs[first_t_b - 1]) == 1
                else (p_v_b[0] if len(p_v_b) == 1 else None)
            )
            if len(p_ns_b) == 1 and p_sf_b is not None and p_sf_b[1] > 0:
                prev_m_sf = (p_ns_b[0].midi, p_sf_b)
        next_m_sf: tuple[int, tuple[int, int]] | None = None
        if (last_t_b + 1) < len(active_items) and next_rq == 0.0 and not tied_pairs_list[last_t_b + 1]:
            n_bt_b, n_v_b, _ = active_items[last_t_b + 1]
            n_ns_b = [n for n in n_bt_b.notes if not n.muted]
            if len(n_ns_b) == 1 and len(n_v_b) == 1 and n_v_b[0][1] > 0:
                next_m_sf = (n_ns_b[0].midi, n_v_b[0])
        sol = _find_single_bar_box_solution(
            bar_items,
            tuning=tuning,
            capo=capo,
            max_fret=max_fret,
            max_span=max_span,
            weights=weights,
            allowed_first_sfs=allowed_f,
            allowed_last_sfs=allowed_l,
            prev_anchor=prev_anc,
            next_anchor=next_anc,
            next_rest_q=next_rq,
            prev_single_midi_sf=prev_m_sf,
            next_single_midi_sf=next_m_sf,
        )
        if sol is not None:
            opt_path, _ = sol
            for t, v_box in zip(t_list, opt_path):
                box_prefs[t] = set(v_box)
            if len(opt_path[0]) == 1:
                for t_ext in ext_f_ties:
                    box_prefs[t_ext] = set(opt_path[0])
            if len(opt_path[-1]) == 1:
                for t_ext in ext_l_ties:
                    box_prefs[t_ext] = set(opt_path[-1])

    # Consolidate back-to-back identical 2-note single-note HOPO motifs `(m0 -> m1) == (m0 -> m1)`
    # that hopped across different fretted strings/boxes (e.g. `B:3h5 -> G:7h9` across a barline).
    n_act = len(active_items)
    for k in range(3, n_act):
        bt0, v0, _ = active_items[k - 3]
        bt1, v1, rq1 = active_items[k - 2]
        bt2, v2, rq2 = active_items[k - 1]
        bt3, v3, rq3 = active_items[k]
        if bt3.bar_index - bt0.bar_index > 1 or rq1 > 0.0 or rq2 > 0.50 or rq3 > 0.0:
            continue
        if any(idx_k in box_prefs for idx_k in (k - 3, k - 2, k - 1, k)):
            continue
        if tied_pairs_list[k - 3] or (k + 1 < n_act and tied_pairs_list[k + 1]):
            continue
        ns_quad = [[n for n in b_x.notes if not n.muted] for b_x in (bt0, bt1, bt2, bt3)]
        if not all(len(x) == 1 for x in ns_quad) or not all(len(vx) == 1 for vx in (v0, v1, v2, v3)):
            continue
        n0, n1, n2, n3 = (x[0] for x in ns_quad)
        if not ((n0.hopo_origin or n1.hopo_destination) and (n2.hopo_origin or n3.hopo_destination)):
            continue
        if (n0.midi, n1.midi) != (n2.midi, n3.midi) or n0.midi == n1.midi:
            continue
        sf0, sf1, sf2, sf3 = v0[0], v1[0], v2[0], v3[0]
        if min(sf0[1], sf1[1], sf2[1], sf3[1]) <= 0 or (sf0, sf1) == (sf2, sf3):
            continue
        if sf0[0] != sf1[0] or sf2[0] != sf3[0]:
            continue
        # Pick whichever single-string HOPO pair sits closer to the surrounding phrase anchor
        ctx_anchors: list[float] = []
        if k - 4 >= 0 and active_items[k - 3][2] < 4.0:
            pa = voicing_anchor(active_items[k - 4][1])
            if pa is not None:
                ctx_anchors.append(pa)
        if k + 1 < n_act and active_items[k + 1][2] < 4.0:
            na = voicing_anchor(active_items[k + 1][1])
            if na is not None:
                ctx_anchors.append(na)
        ref_anc = (sum(ctx_anchors) / len(ctx_anchors)) if ctx_anchors else min(0.5 * (sf0[1] + sf1[1]), 0.5 * (sf2[1] + sf3[1]))
        pair_a = (sf0, sf1)
        pair_b = (sf2, sf3)
        chosen_pair = (
            pair_a
            if abs(0.5 * (pair_a[0][1] + pair_a[1][1]) - ref_anc) <= abs(0.5 * (pair_b[0][1] + pair_b[1][1]) - ref_anc)
            else pair_b
        )
        box_prefs[k - 3] = {chosen_pair[0]}
        box_prefs[k - 2] = {chosen_pair[1]}
        box_prefs[k - 1] = {chosen_pair[0]}
        box_prefs[k] = {chosen_pair[1]}

    return box_prefs


def _run_viterbi_pass(
    active_beats: Sequence[tuple[BeatRecord, float]],
    originals: Sequence[Voicing],
    candidates: list[list[tuple[Voicing, bool]]],
    tied_pairs_list: Sequence[Sequence[tuple[int, int]]],
    weights: FretboardWeights,
    grip_prefs: dict[int, set[tuple[int, int]]] | None = None,
    box_prefs: dict[int, set[tuple[int, int]]] | None = None,
    *,
    tuning: Sequence[int] | None = None,
    capo: int = 0,
    max_fret: int = 22,
) -> list[int]:
    """Run a single forward-backward Viterbi DP pass and return chosen candidate indices."""
    n_beats = len(active_beats)
    dp: list[list[float]] = []
    backptr: list[list[int]] = []
    carry_anchors: list[list[tuple[float | None, float]]] = []

    prefs0 = grip_prefs.get(0) if grip_prefs else None
    bprefs0 = box_prefs.get(0) if box_prefs else None
    beat0 = active_beats[0][0]
    dp0 = [
        _emission_cost(v, originals[0], beat0.notes, is_fb, weights, prefs0, bprefs0, tuning=tuning, capo=capo)
        for v, is_fb in candidates[0]
    ]
    carry0: list[tuple[float | None, float]] = []
    for v, _ in candidates[0]:
        a0 = voicing_anchor(v, beat0.notes)
        carry0.append((a0, 0.0) if a0 is not None else (None, beat0.duration_quarters))
    dp.append(dp0)
    backptr.append([-1] * len(candidates[0]))
    carry_anchors.append(carry0)

    for t in range(1, n_beats):
        prev_beat = active_beats[t - 1][0]
        cur_beat, rest_q = active_beats[t]
        prev_cands = candidates[t - 1]
        cur_cands = candidates[t]
        prev_dp = dp[t - 1]
        prev_carry = carry_anchors[t - 1]
        tied_pairs = tied_pairs_list[t]
        prefs_t = grip_prefs.get(t) if grip_prefs else None
        bprefs_t = box_prefs.get(t) if box_prefs else None
        is_exempt_dive_t = bool(
            tuning is not None
            and t >= 2
            and rest_q == 0.0
            and active_beats[t - 1][1] == 0.0
            and is_chained_descending_slide_dive(
                active_beats[t - 2][0].notes,
                prev_beat.notes,
                cur_beat.notes,
                tuning,
                capo=capo,
                max_fret=max_fret,
            )
        )

        cur_dp = [math.inf] * len(cur_cands)
        cur_bp = [-1] * len(cur_cands)
        cur_carry: list[tuple[float | None, float]] = [(None, 0.0)] * len(cur_cands)

        for j, (cur_v, cur_fb) in enumerate(cur_cands):
            em = _emission_cost(
                cur_v,
                originals[t],
                cur_beat.notes,
                cur_fb,
                weights,
                prefs_t,
                bprefs_t,
                tuning=tuning,
                capo=capo,
            )
            p_cur_vj, p_cur_nj = pitched_voicing_and_notes(cur_v, cur_beat.notes)
            a_cur_v = (
                (float(min(f for _, f in p_cur_vj if f > 0)) + 1.0)
                if is_blues_shuffle_sixth_voicing(p_cur_vj, p_cur_nj, is_bass=weights.is_bass_profile)
                else voicing_anchor(p_cur_vj)
            )
            cur_high_neck_tax = 0.0
            cur_above_12_tax = 0.0
            cur_treble_open_repeat_bonus = 0.0
            if rest_q <= 0.50:
                if not weights.is_bass_profile and len(p_cur_vj) == 1 and p_cur_vj[0][1] == 0 and p_cur_vj[0][0] >= 3:
                    cur_treble_open_repeat_bonus = weights.open_string_bonus
                elif a_cur_v is not None:
                    non_open_cur = [f for _, f in p_cur_vj if f > 0]
                    if non_open_cur:
                        avg_phys_f = (sum(non_open_cur) / len(non_open_cur)) + capo
                        if weights.is_bass_profile:
                            if avg_phys_f > weights.high_neck_start_fret and max(non_open_cur) + capo <= 9:
                                capped_bass_f = min(avg_phys_f, 9.0)
                                cur_high_neck_tax = weights.high_neck_weight * max(
                                    0.0, capped_bass_f - weights.high_neck_start_fret
                                )
                        elif avg_phys_f > 9.5:
                            capped_box_f = min(avg_phys_f, 17.0)
                            cur_high_neck_tax = weights.high_neck_weight * max(0.0, capped_box_f - 9.5)
                            if (min(non_open_cur) + capo) >= 10:
                                cur_above_12_tax = weights.above_12_weight * max(0.0, capped_box_f - 12.0)
            best_cost = math.inf
            best_i = -1
            for i, (prev_v, _) in enumerate(prev_cands):
                if math.isinf(prev_dp[i]):
                    continue
                c_anc, c_q = prev_carry[i]
                a_prev_v = voicing_anchor(prev_v, prev_beat.notes)
                open_pivot = (
                    (c_anc, c_q + rest_q)
                    if (a_prev_v is None and c_anc is not None)
                    else None
                )
                tr = _transition_cost(
                    prev_v,
                    cur_v,
                    prev_beat.notes,
                    cur_beat.notes,
                    tied_pairs,
                    rest_q,
                    weights,
                    tuning=tuning,
                    capo=capo,
                    max_fret=max_fret,
                    carry_open_anchor=open_pivot,
                    prev_duration_quarters=prev_beat.duration_quarters,
                    exempt_open_dive_slide=is_exempt_dive_t,
                )
                if math.isinf(tr):
                    continue
                # Once the hand is already anchored inside a mid/upper-neck box (`|a_cur - a_prev| <= 2.5`),
                # treat `high_neck` as a phrase-entry preference rather than re-taxing every connected
                # 8th/16th note across all boxes (`frets 7-17` on guitar, `5-9` on bass gallops),
                # and avoid accumulating multi-bar open-string bonuses on repeated treble-string (`G/B/e`)
                # tremolo drones or fast open-HOPO trills (`0h2p0h2p0...`) so solos never crawl to `s5:f0`.
                eff_em = em
                box_step_limit = (
                    2.0
                    if weights.is_bass_profile
                    else (
                        3.0
                        if (
                            a_prev_v is not None
                            and a_cur_v is not None
                            and (min(a_prev_v, a_cur_v) + capo) >= 12.0
                        )
                        else 2.5
                    )
                )
                if (
                    cur_high_neck_tax > 0.0
                    and a_prev_v is not None
                    and a_cur_v is not None
                    and abs(a_cur_v - a_prev_v) <= box_step_limit
                ):
                    eff_em -= cur_high_neck_tax
                    if cur_above_12_tax > 0.0 and (a_prev_v + capo) >= 12.0:
                        eff_em -= cur_above_12_tax
                elif cur_treble_open_repeat_bonus > 0.0 and (
                    cur_v == prev_v
                    or (
                        rest_q == 0.0
                        and len(prev_v) == 1
                        and prev_v[0][0] == p_cur_vj[0][0]
                        and bool(p_cur_nj)
                        and (p_cur_nj[0].hopo_origin or p_cur_nj[0].hopo_destination)
                    )
                ):
                    eff_em += 0.95 * cur_treble_open_repeat_bonus
                total = prev_dp[i] + tr + eff_em
                if total < best_cost:
                    best_cost = total
                    best_i = i
            cur_dp[j] = best_cost
            cur_bp[j] = best_i
            a_cur_j = voicing_anchor(p_cur_vj)
            if a_cur_j is not None:
                cur_carry[j] = (a_cur_j, 0.0)
            elif best_i >= 0:
                p_anc, p_q = prev_carry[best_i]
                cur_carry[j] = (p_anc, p_q + rest_q + cur_beat.duration_quarters)

        # Defensive safeguard: if every path became inf (e.g. pathological chord+tie),
        # fall back to the original Songsterr voicing for beat t.
        if all(math.isinf(c) for c in cur_dp):
            orig_v = originals[t]
            if not any(v == orig_v for v, _ in cur_cands):
                cur_cands.append((orig_v, True))
                cur_dp.append(math.inf)
                cur_bp.append(-1)
                cur_carry.append((voicing_anchor(orig_v), 0.0))
            orig_idx = next(idx for idx, (v, _) in enumerate(cur_cands) if v == orig_v)
            best_prev = min(range(len(prev_dp)), key=lambda i: prev_dp[i])
            cur_dp[orig_idx] = prev_dp[best_prev] + weights.fallback_penalty
            cur_bp[orig_idx] = best_prev
            a_orig = voicing_anchor(orig_v)
            if a_orig is not None:
                cur_carry[orig_idx] = (a_orig, 0.0)
            else:
                p_anc, p_q = prev_carry[best_prev]
                cur_carry[orig_idx] = (p_anc, p_q + rest_q + cur_beat.duration_quarters)

        dp.append(cur_dp)
        backptr.append(cur_bp)
        carry_anchors.append(cur_carry)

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
    chosen_indices = _run_viterbi_pass(
        active_beats, originals, candidates, tied_pairs_list, weights, tuning=tuning, capo=capo, max_fret=max_fret
    )

    # Pass 2: propagate resolved 3+ note chord shapes, standalone cyclic arpeggio grips,
    # AND single-bar unison box consolidations into single-note runs
    grip_prefs: dict[int, set[tuple[int, int]]] = {}
    if weights.arpeggio_chord_grip_bonus > 0.0:
        for _g_iter in range(2):
            cur_g_voicings = [candidates[t][chosen_indices[t]][0] for t in range(n_beats)]
            cur_g_fallbacks = [candidates[t][chosen_indices[t]][1] for t in range(n_beats)]
            chord_grips = _extract_arpeggio_chord_grips(active_beats, cur_g_voicings, cur_g_fallbacks)
            new_grips: dict[int, set[tuple[int, int]]] = dict(chord_grips)
            standalone_prefs = _extract_standalone_arpeggio_grips(
                active_beats,
                cur_g_voicings,
                tuning=tuning,
                capo=capo,
                max_fret=22 if max_fret < 1 else max_fret,
                max_span=max_span,
                claimed_beats=set(grip_prefs.keys()) | set(new_grips.keys()),
                weights=weights,
            )
            for b_idx, sfs in standalone_prefs.items():
                if b_idx not in new_grips:
                    new_grips[b_idx] = sfs
            added = False
            for b_idx, sfs in new_grips.items():
                if b_idx not in grip_prefs:
                    grip_prefs[b_idx] = sfs
                    added = True
            if not added:
                break
            chosen_indices = _run_viterbi_pass(
                active_beats,
                originals,
                candidates,
                tied_pairs_list,
                weights,
                grip_prefs=grip_prefs,
                tuning=tuning,
                capo=capo,
                max_fret=max_fret,
            )

    if weights.single_bar_box_bonus > 0.0:
        acc_box_prefs: dict[int, set[tuple[int, int]]] = {}
        for _iter in range(4):
            cur_voicings = [candidates[t][chosen_indices[t]][0] for t in range(n_beats)]
            new_box = _extract_single_bar_box_grips(
                active_beats,
                cur_voicings,
                tied_pairs_list,
                tuning=tuning,
                capo=capo,
                max_fret=max_fret,
                max_span=max_span,
                weights=weights,
            )
            if not new_box or all(acc_box_prefs.get(k) == v for k, v in new_box.items()):
                break
            acc_box_prefs.update(new_box)
            chosen_indices = _run_viterbi_pass(
                active_beats,
                originals,
                candidates,
                tied_pairs_list,
                weights,
                grip_prefs=grip_prefs or None,
                box_prefs=acc_box_prefs,
                tuning=tuning,
                capo=capo,
                max_fret=max_fret,
            )

    assignments: list[tuple[BeatRecord, Voicing, Voicing, float]] = []
    for t in range(n_beats):
        beat_t, rest_q = active_beats[t]
        opt_v = candidates[t][chosen_indices[t]][0]
        assignments.append((beat_t, originals[t], opt_v, rest_q))

    # Measure total physical fretting-hand travel before vs after (carrying fretted anchors across
    # all-open beats while resetting phrase anchors across >= 2 full 4/4 bars of rest).
    travel_before = 0.0
    travel_after = 0.0
    last_ab: float | None = None
    last_aa: float | None = None
    rest_b = 0.0
    rest_a = 0.0
    for t in range(n_beats):
        bt_t, cur_orig, cur_opt, rq = assignments[t]
        rest_b += rq
        rest_a += rq
        if rest_b >= 8.0:
            last_ab = None
        if rest_a >= 8.0:
            last_aa = None
        p_orig_t, p_notes_t = pitched_voicing_and_notes(cur_orig, bt_t.notes)
        p_opt_t, _ = pitched_voicing_and_notes(cur_opt, bt_t.notes)
        ab = (
            (float(min(f for _, f in p_orig_t if f > 0)) + 1.0)
            if is_blues_shuffle_sixth_voicing(p_orig_t, p_notes_t, is_bass=weights.is_bass_profile)
            else voicing_anchor(p_orig_t)
        )
        aa = (
            (float(min(f for _, f in p_opt_t if f > 0)) + 1.0)
            if is_blues_shuffle_sixth_voicing(p_opt_t, p_notes_t, is_bass=weights.is_bass_profile)
            else voicing_anchor(p_opt_t)
        )
        if ab is not None:
            if last_ab is not None:
                travel_before += abs(ab - last_ab)
            last_ab = ab
            rest_b = 0.0
        else:
            rest_b += bt_t.duration_quarters
        if aa is not None:
            if last_aa is not None:
                travel_after += abs(aa - last_aa)
            last_aa = aa
            rest_a = 0.0
        else:
            rest_a += bt_t.duration_quarters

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

    w = weights or default_weights_for_track(
        track.tuning, instrument_type=track.instrument_type, track_name=track.name
    )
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

    w = weights or default_weights_for_track(
        track.tuning, instrument_type=track.instrument_type, track_name=track.name
    )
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

        eff_max_f = max(1, max_fret - track.capo)
        for n, (s_i, f_i) in zip(ns, voicing):
            if f_i < 0 or f_i > eff_max_f:
                found.append(
                    (
                        "out_of_range_fret",
                        f"s{s_i}:f{f_i} outside [0..{eff_max_f}] (physical fret {f_i + track.capo} > {max_fret})",
                    )
                )
            if f_i == 0 and n.slide_flags is not None and (n.slide_flags & 0b111100) != 0:
                found.append(
                    (
                        "open_string_slide",
                        f"unconnected slide (flags={n.slide_flags}) on open string s{s_i}:f0 (MIDI {n.midi})",
                    )
                )
            if n.has_bend:
                if f_i == 0:
                    found.append(("open_string_bend", f"open-string bend on s{s_i}:f0 (MIDI {n.midi})"))
                elif is_stiff_low_fret_single_bend(
                    s_i, f_i, n.bend_semitones, is_bass=w.is_bass_profile
                ):
                    if f_i == 1:
                        found.append(("nut_bend", f"stiff fret-1 bend on s{s_i}:f1 (MIDI {n.midi})"))
                    else:
                        found.append(
                            ("nut_bend", f"stiff low-fret full-step bend on s{s_i}:f{f_i} (MIDI {n.midi})")
                        )
                elif not w.is_bass_profile and len(voicing) >= 2:
                    if f_i <= 3:
                        found.append(
                            ("nut_bend", f"cramped low-fret oblique/double-stop bend on s{s_i}:f{f_i} (MIDI {n.midi})")
                        )
                    elif (f_i <= 6 or s_i <= 2) and any(
                        s_o == s_i + 1 and f_o == f_i and not n_o.has_bend
                        for (s_o, f_o), n_o in zip(voicing, ns)
                    ):
                        found.append(
                            ("nut_bend", f"same-fret adjacent oblique bend collision s{s_i}:f{f_i}b + s{s_i + 1}:f{f_i}")
                        )
                    elif any(
                        f_o > 0
                        and not n_o.has_bend
                        and s_i > s_o
                        and ((s_i - s_o) >= 2 or f_i > f_o)
                        for (s_o, f_o), n_o in zip(voicing, ns)
                    ):
                        found.append(
                            ("nut_bend", f"awkward upper-string oblique bend on s{s_i}:f{f_i}b over held lower string")
                        )

        if len(voicing) >= 2:
            blues_shuffle_v = is_blues_shuffle_sixth_voicing(
                voicing, ns, is_bass=w.is_bass_profile
            )
            if span_v > max_span:
                found.append(("wide_span_chord", f"non-open fret span {span_v} > {max_span}"))
            elif len(non_open_v) >= 2 and min(non_open_v) <= 2 and span_v >= 4 and not blues_shuffle_v:
                found.append(
                    ("wide_span_chord", f"nut-position {span_v}-fret stretch (frets {min(non_open_v)}..{max(non_open_v)})")
                )

            strings = sorted(s for s, _ in voicing)
            gaps = [max(0, (strings[k + 1] - strings[k]) - 1) for k in range(len(strings) - 1)]
            max_gap = max(gaps, default=0)
            if max_gap >= 2 and not is_compact_shell_voicing(
                voicing, ns, tuning=track.tuning, capo=track.capo
            ):
                found.append(("multi_string_skip_chord", f"internal string gap {max_gap} >= 2"))
            elif is_split_block_chord_gap(voicing, ns):
                found.append(("split_block_chord", "muted inner string splits 3+ note chord block"))
            elif is_unmutable_open_skip_chord(voicing, ns):
                found.append(("split_block_chord", "two open strings straddle un-mutable skipped inner string"))
            elif (
                len(voicing) == 2
                and max_gap >= 1
                and abs(ns[0].midi - ns[1].midi) <= 7
                and not is_open_chord_damped_fifth_dyad(
                    voicing, ns, is_bass=w.is_bass_profile, is_acoustic=w.is_acoustic_profile
                )
            ):
                found.append(
                    ("close_dyad_skip", f"close dyad ({abs(ns[0].midi - ns[1].midi)} st) skips {max_gap} string(s)")
                )

            by_string = sorted((s, f) for s, f in voicing if f > 0)
            min_f = min(non_open_v) if non_open_v else 0
            index_barre = is_index_rooted_barre(by_string, min_f, span_v)
            upper_f_v = is_contiguous_upper_f_shape_chord(by_string, min_f, span_v)
            caged_inner_v = is_movable_caged_inner_chord(by_string, min_f, span_v)
            if not index_barre and not caged_inner_v:
                is_two_note_v = len(by_string) == 2
                found_inv = False
                for i_lo in range(len(by_string)):
                    s_lo, f_lo = by_string[i_lo]
                    for i_hi in range(i_lo + 1, len(by_string)):
                        s_hi, f_hi = by_string[i_hi]
                        if (s_hi - s_lo) >= 2 and (f_lo - f_hi) >= 2:
                            if is_two_note_v and (s_hi - s_lo) == 2 and (f_lo - f_hi) == 2:
                                continue
                            if not is_upper_f_shape_inversion(s_lo, f_lo, f_hi, span_v):
                                found.append(
                                    ("inverted_reach_chord", f"inverted reach s{s_lo}:f{f_lo} vs s{s_hi}:f{f_hi}")
                                )
                                found_inv = True
                                break
                    if found_inv:
                        break

            if w.is_acoustic_profile and len(non_open_v) >= 2:
                max_phys_ac = max(f_val + track.capo for f_val in non_open_v)
                if max_phys_ac >= 15:
                    found.append(
                        (
                            "high_wound_chord",
                            f"acoustic over-body chord/dyad reaches physical fret {max_phys_ac} (> 14th-fret neck joint)",
                        )
                    )
            if len(non_open_v) >= 3 and not upper_f_v and not caged_inner_v and not blues_shuffle_v:
                for s_idx, f_val in by_string:
                    phys_fw = f_val + track.capo
                    is_bad_wound = (
                        (s_idx <= 1 and phys_fw >= 10 and f_val > min_f and not index_barre)
                        or (s_idx == 2 and phys_fw >= 13 and f_val > min_f and span_v >= 3)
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
                and not is_open_string_unison_dyad(voicing, ns)
                and not is_open_high_e_bend_drone(voicing, ns, num_strings=len(track.tuning))
            ):
                found.append(("open_high_clash", f"open string combined with high fret {max(non_open_v)}"))

        return found

    clean_alt_cache: dict[tuple[tuple[int, bool, bool, bool], ...], bool] = {}

    def _has_defect_free_alternative(ns: Sequence[NoteRecord]) -> bool:
        sig = tuple(
            sorted(
                (
                    n.midi,
                    n.has_bend,
                    n.bend_semitones >= 1.5,
                    bool(n.slide_flags is not None and (n.slide_flags & 0b111100) != 0),
                )
                for n in ns
            )
        )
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
        last_fretted_anchor: float | None = None
        last_fretted_bar: int = 0
        fretted_rest_q = 0.0
        had_open_pivot = False
        accum_rest = 0.0
        voice_active: list[tuple[BeatRecord, Voicing, float]] = []

        for beat in beats_by_voice[v_slot]:
            if beat.is_rest:
                accum_rest += beat.duration_quarters
                fretted_rest_q += beat.duration_quarters
                continue
            if all(n.muted and not n.tie_origin and not n.tie_destination for n in beat.notes):
                accum_rest += 0.25 * beat.duration_quarters
                fretted_rest_q += 0.25 * beat.duration_quarters
                continue

            ns = [n for n in beat.notes if not n.muted]
            if not ns:
                accum_rest += 0.25 * beat.duration_quarters
                fretted_rest_q += 0.25 * beat.duration_quarters
                continue

            if fretted_rest_q >= 8.0:
                last_fretted_anchor = None
                had_open_pivot = False

            active_count += 1
            voicing: Voicing = tuple((n.string_idx, n.fret) for n in ns)
            voice_active.append((beat, voicing, accum_rest))
            cur_anchor = (
                (float(min(f for _, f in voicing if f > 0)) + 1.0)
                if is_blues_shuffle_sixth_voicing(voicing, ns, is_bass=w.is_bass_profile)
                else voicing_anchor(voicing)
            )

            for n in ns:
                if (
                    n.has_bend
                    and n.fret == 1
                    and n.string_idx == 0
                    and last_fretted_anchor is not None
                    and last_fretted_anchor > w.open_position_max_fret
                    and _has_defect_free_alternative(ns)
                ):
                    report.nut_bends.append(
                        ErgonomicIssue(
                            beat.bar_index,
                            beat.beat_index_in_voice,
                            "nut_bend",
                            voicing,
                            f"fret-1 bend on s{n.string_idx}:f1 after mid-neck anchor {last_fretted_anchor:.1f}",
                        )
                    )

            # Check mixed pitched + muted `x` beats:
            # 1. `misplaced_muted_damper`: an inner string gap inside `p_s_min..p_s_max` was left uncovered
            #    while an available `x` damper sat outside `p_s_min..p_s_max` (outer funk-rake `x` dampers are valid).
            # 2. `funk_strum_open_string`: `>= 2` simultaneous `x` mutes combined with an open treble string (`s >= 3`)
            #    when a clean all-fretted voicing exists.
            muted_in_beat = [n for n in beat.notes if n.muted]
            if muted_in_beat and len(voicing) >= 2:
                p_strings_a = {s for s, _ in voicing}
                m_strings_a = {mn.string_idx for mn in muted_in_beat}
                p_s_min = min(p_strings_a)
                p_s_max = max(p_strings_a)
                uncovered_a = [
                    s_mid
                    for s_mid in range(p_s_min + 1, p_s_max)
                    if s_mid not in p_strings_a and s_mid not in m_strings_a
                ]
                if uncovered_a:
                    for mn in muted_in_beat:
                        if not (p_s_min < mn.string_idx < p_s_max):
                            can_place_inside = any(
                                0 <= (mn.midi - track.tuning[s_mid] - track.capo) <= max_fret
                                for s_mid in uncovered_a
                            )
                            if can_place_inside:
                                report.split_block_chords.append(
                                    ErgonomicIssue(
                                        beat.bar_index,
                                        beat.beat_index_in_voice,
                                        "misplaced_muted_damper",
                                        voicing,
                                        f"muted damper s{mn.string_idx}:x sits outside uncovered pitched gap s{p_s_min}..s{p_s_max}",
                                    )
                                )
                                break
            if not w.is_bass_profile and len(muted_in_beat) >= 2:
                open_treble = next(((s_p, f_p) for s_p, f_p in voicing if f_p == 0 and s_p >= 3), None)
                if open_treble is not None:
                    cands_f, fb_f = enumerate_beat_voicings(
                        beat.notes,
                        tuning=track.tuning,
                        capo=track.capo,
                        max_fret=max_fret,
                        max_span=max_span,
                    )
                    has_fretted_funk_alt = (not fb_f) and any(
                        all(
                            not (sf_c[1] == 0 and sf_c[0] >= 3)
                            for sf_c, n_c in zip(cv_f, beat.notes)
                            if not n_c.muted
                        )
                        and not _classify_voicing_issues(
                            pitched_voicing_and_notes(cv_f, beat.notes)[0], ns
                        )
                        for cv_f in cands_f
                    )
                    if has_fretted_funk_alt:
                        report.open_high_clashes.append(
                            ErgonomicIssue(
                                beat.bar_index,
                                beat.beat_index_in_voice,
                                "funk_strum_open_string",
                                voicing,
                                f"open treble string s{open_treble[0]}:f0 inside {len(muted_in_beat)}-mute funk rake",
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
                    elif cat == "nut_bend":
                        report.nut_bends.append(iss)
                    elif cat == "out_of_range_fret":
                        report.out_of_range_frets.append(iss)
                    elif cat == "wide_span_chord":
                        report.wide_span_chords.append(iss)
                    elif cat == "multi_string_skip_chord":
                        report.multi_string_skip_chords.append(iss)
                    elif cat == "split_block_chord":
                        report.split_block_chords.append(iss)
                    elif cat == "close_dyad_skip":
                        report.close_dyad_skips.append(iss)
                    elif cat == "inverted_reach_chord":
                        report.inverted_reach_chords.append(iss)
                    elif cat == "high_wound_chord":
                        report.high_wound_chords.append(iss)
                    elif cat == "open_high_clash":
                        report.open_high_clashes.append(iss)
                    elif cat == "open_string_slide":
                        report.broken_legato_transitions.append(iss)

            legato_pairs_here = (
                _match_articulated_legato_pairs(prev_notes, ns)
                if (prev_voicing is not None and prev_beat is not None and accum_rest == 0.0)
                else []
            )
            is_written_same_string_slide = bool(
                prev_voicing is not None
                and legato_pairs_here
                and any(
                    is_s and prev_voicing[i_p][0] == voicing[j_c][0]
                    for i_p, j_c, _is_h, is_s in legato_pairs_here
                )
            )

            if cur_anchor is not None:
                if last_fretted_anchor is not None:
                    dist = abs(cur_anchor - last_fretted_anchor)
                    total_travel += dist
                    eff_shift_limit = (
                        (large_shift_frets + 2.0)
                        if (had_open_pivot and fretted_rest_q >= 0.5)
                        else (
                            (large_shift_frets + 1.0)
                            if had_open_pivot
                            else large_shift_frets
                        )
                    )
                    if fretted_rest_q < 4.0 and dist >= eff_shift_limit and not is_written_same_string_slide:
                        pivot_lbl = " across open pivot" if had_open_pivot else ""
                        report.large_shifts.append(
                            ErgonomicIssue(
                                beat.bar_index,
                                beat.beat_index_in_voice,
                                "large_shift",
                                voicing,
                                f"jump {dist:.1f} frets{pivot_lbl} from bar {last_fretted_bar + 1} ({last_fretted_anchor:.1f} -> {cur_anchor:.1f})",
                            )
                        )
                last_fretted_anchor = cur_anchor
                last_fretted_bar = beat.bar_index
                fretted_rest_q = 0.0
                had_open_pivot = False
            else:
                fretted_rest_q += beat.duration_quarters
                had_open_pivot = True

            if legato_pairs_here and prev_voicing is not None:
                for i_p, j_c, is_hopo, is_slide in legato_pairs_here:
                    s_p, f_p = prev_voicing[i_p]
                    s_c, f_c = voicing[j_c]
                    pn, cn = prev_notes[i_p], ns[j_c]
                    if is_slide:
                        if s_c != s_p:
                            if can_play_slide_on_any_string(
                                pn, cn, track.tuning, capo=track.capo, max_fret=max_fret
                            ):
                                report.broken_legato_transitions.append(
                                    ErgonomicIssue(
                                        beat.bar_index,
                                        beat.beat_index_in_voice,
                                        "broken_legato",
                                        voicing,
                                        f"slide switched string s{s_p} -> s{s_c}",
                                    )
                                )
                                break
                        elif (
                            len(legato_pairs_here) == 1
                            and (f_p == 0 or f_c == 0)
                            and pn.midi != cn.midi
                            and not (
                                f_p > 0
                                and f_c == 0
                                and s_c == s_p
                                and len(voice_active) >= 3
                                and voice_active[-2][2] == 0.0
                                and is_chained_descending_slide_dive(
                                    [n_pp for n_pp in voice_active[-3][0].notes if not n_pp.muted],
                                    prev_notes,
                                    ns,
                                    track.tuning,
                                    capo=track.capo,
                                    max_fret=max_fret,
                                )
                            )
                            and can_play_fretted_slide_on_any_string(
                                pn, cn, track.tuning, capo=track.capo, max_fret=max_fret
                            )
                        ):
                            report.broken_legato_transitions.append(
                                ErgonomicIssue(
                                    beat.bar_index,
                                    beat.beat_index_in_voice,
                                    "open_string_slide",
                                    voicing,
                                    f"connected slide used open string s{s_p}:f{f_p}->f{f_c}",
                                )
                            )
                            break
                    elif is_hopo:
                        if s_c == s_p and not is_reachable_hopo_span(f_p, f_c, is_bass=w.is_bass_profile):
                            report.broken_legato_transitions.append(
                                ErgonomicIssue(
                                    beat.bar_index,
                                    beat.beat_index_in_voice,
                                    "overstretched_hopo",
                                    voicing,
                                    f"over-stretched HOPO on s{s_p}:f{f_p}->f{f_c} ({abs(f_c - f_p)} frets)",
                                )
                            )
                            break
                        if s_c != s_p and can_play_hopo_on_any_string(
                            pn,
                            cn,
                            track.tuning,
                            capo=track.capo,
                            max_fret=max_fret,
                            max_interval_semitones=(3 if w.is_bass_profile else 4),
                            is_bass=w.is_bass_profile,
                        ):
                            report.broken_legato_transitions.append(
                                ErgonomicIssue(
                                    beat.bar_index,
                                    beat.beat_index_in_voice,
                                    "broken_legato",
                                    voicing,
                                    f"HOPO switched string s{s_p} -> s{s_c}",
                                )
                            )
                            break

            if (
                not w.is_bass_profile
                and prev_voicing is not None
                and prev_beat is not None
                and accum_rest <= 0.25
                and len(prev_voicing) == 1
                and len(voicing) == 1
                and len(prev_notes) == 1
                and len(ns) == 1
            ):
                (sp_o, fp_o), (sc_o, fc_o) = prev_voicing[0], voicing[0]
                np_o, nc_o = prev_notes[0], ns[0]
                if fp_o > 0 and fp_o == fc_o and np_o.has_bend != nc_o.has_bend:
                    s_bent_o = sp_o if np_o.has_bend else sc_o
                    s_held_o = sc_o if np_o.has_bend else sp_o
                    if s_held_o == s_bent_o + 1 and s_bent_o >= 1 and (fp_o <= 4 or s_bent_o <= 2):
                        if not (
                            np_o.tie_origin
                            or nc_o.tie_destination
                            or _match_articulated_legato_pairs(prev_notes, ns)
                        ):
                            report.nut_bends.append(
                                ErgonomicIssue(
                                    beat.bar_index,
                                    beat.beat_index_in_voice,
                                    "sequential_oblique_bend",
                                    voicing,
                                    f"sequential same-fret oblique bend collision s{sp_o}:f{fp_o} -> s{sc_o}:f{fc_o}",
                                )
                            )

            prev_beat = beat
            prev_notes = ns
            prev_voicing = voicing
            accum_rest = 0.0

        # Audit single-bar unison position drifts using the exact same box solver as `_optimize_voice_beats`
        if voice_active:
            va_len = len(voice_active)
            va_ties: list[list[tuple[int, int]]] = [[] for _ in range(va_len)]
            for idx_a in range(1, va_len):
                if voice_active[idx_a][2] == 0.0:
                    prev_bt_a, prev_v_a, _ = voice_active[idx_a - 1]
                    cur_bt_a, cur_v_a, _ = voice_active[idx_a]
                    va_ties[idx_a] = _match_tied_pairs(prev_bt_a.notes, cur_bt_a.notes)
                    p_ns_a = [n for n in prev_bt_a.notes if not n.muted]
                    c_ns_a = [n for n in cur_bt_a.notes if not n.muted]
                    if (
                        len(p_ns_a) == 1
                        and len(c_ns_a) == 1
                        and len(prev_v_a) == 1
                        and len(cur_v_a) == 1
                        and p_ns_a[0].midi == c_ns_a[0].midi
                        and prev_v_a[0][1] > 0
                        and cur_v_a[0][1] > 0
                        and prev_v_a[0] != cur_v_a[0]
                        and not va_ties[idx_a]
                        and not _match_articulated_legato_pairs(p_ns_a, c_ns_a)
                    ):
                        s_pa, f_pa = prev_v_a[0]
                        s_ca, f_ca = cur_v_a[0]
                        report.unison_position_drifts.append(
                            ErgonomicIssue(
                                cur_bt_a.bar_index,
                                cur_bt_a.beat_index_in_voice,
                                "unison_string_hop",
                                cur_v_a,
                                f"consecutive unison MIDI {c_ns_a[0].midi} hopped s{s_pa}:f{f_pa} -> s{s_ca}:f{f_ca}",
                            )
                        )
                    elif (
                        len(p_ns_a) == 1
                        and len(prev_v_a) == 1
                        and len(c_ns_a) >= 2
                        and len(cur_v_a) == len(c_ns_a)
                        and p_ns_a[0].has_bend
                        and prev_v_a[0][1] > 0
                        and not va_ties[idx_a]
                    ):
                        for cn_a, csf_a in zip(c_ns_a, cur_v_a):
                            if cn_a.midi == p_ns_a[0].midi and cn_a.has_bend and csf_a[1] > 0 and csf_a != prev_v_a[0]:
                                s_pa, f_pa = prev_v_a[0]
                                s_ca, f_ca = csf_a
                                report.unison_position_drifts.append(
                                    ErgonomicIssue(
                                        cur_bt_a.bar_index,
                                        cur_bt_a.beat_index_in_voice,
                                        "unison_string_hop",
                                        cur_v_a,
                                        f"consecutive bent unison MIDI {cn_a.midi} hopped s{s_pa}:f{f_pa}b -> s{s_ca}:f{f_ca}b",
                                    )
                                )
                                break
            by_bar_va: dict[int, list[int]] = defaultdict(list)
            for idx_a, (bt_a, _, _) in enumerate(voice_active):
                by_bar_va[bt_a.bar_index].append(idx_a)

            for bar_idx_w, idxs_w in sorted(by_bar_va.items()):
                chord_sfs_in_bar: set[tuple[int, int]] = set()
                bar_midis_w: list[int] = []
                for idx_w in idxs_w:
                    bt_w, v_w, _ = voice_active[idx_w]
                    ns_w = [n for n in bt_w.notes if not n.muted]
                    bar_midis_w.extend(n.midi for n in ns_w)
                    if len(v_w) >= 2:
                        chord_sfs_in_bar.update(v_w)

                for idx_w in idxs_w:
                    bt_w, v_w, rq_w = voice_active[idx_w]
                    ns_w = [n for n in bt_w.notes if not n.muted]
                    if len(v_w) != 1 or len(ns_w) != 1:
                        continue
                    s_w, f_w = v_w[0]
                    phys_w = (f_w + track.capo) if f_w > 0 else 0
                    n_w = ns_w[0]
                    if w.is_bass_profile:
                        is_extreme_wound = (s_w == 0 and phys_w >= 13) or (s_w == 1 and phys_w >= 15)
                    elif w.is_acoustic_profile:
                        is_extreme_wound = (
                            (s_w == 0 and phys_w >= 12)
                            or (s_w == 1 and phys_w >= 13)
                            or (s_w == 2 and phys_w >= 15)
                        )
                    else:
                        is_extreme_wound = (
                            (s_w == 0 and phys_w >= 16)
                            or (s_w == 1 and phys_w >= 17)
                            or (s_w == 2 and phys_w >= 20)
                        )
                    if not is_extreme_wound or (s_w, f_w) in chord_sfs_in_bar:
                        continue
                    if n_w.tie_origin or n_w.tie_destination:
                        continue
                    has_in_leg = bool(
                        idx_w > 0
                        and rq_w == 0.0
                        and _match_articulated_legato_pairs(
                            [n for n in voice_active[idx_w - 1][0].notes if not n.muted], ns_w
                        )
                    )
                    has_out_leg = bool(
                        (idx_w + 1) < va_len
                        and voice_active[idx_w + 1][2] == 0.0
                        and _match_articulated_legato_pairs(
                            ns_w, [n for n in voice_active[idx_w + 1][0].notes if not n.muted]
                        )
                    )
                    if has_in_leg or has_out_leg:
                        continue
                    # On 4-string bass, if the bar reaches above the 12th fret on the top string
                    # (e.g. `A1:15 -> G2:16 -> G2:14`), `A1:15` sits directly inside that upper box;
                    # on 6-string guitar, skip 2-octave (`>= 22 st`) sweeps up to `e:17..22`.
                    if w.is_bass_profile:
                        if bar_midis_w and max(bar_midis_w) > (max(track.tuning) + 12):
                            continue
                    elif bar_midis_w and (max(bar_midis_w) - n_w.midi) >= 22:
                        continue
                    eff_max_w = max(1, max_fret - track.capo)
                    has_clean_single = any(
                        0 <= (n_w.midi - track.tuning[s_alt] - track.capo) <= eff_max_w
                        and not (n_w.has_bend and (n_w.midi - track.tuning[s_alt] - track.capo) == 0)
                        and not (
                            (
                                (s_alt == 0 and (n_w.midi - track.tuning[s_alt]) >= 13)
                                or (s_alt == 1 and (n_w.midi - track.tuning[s_alt]) >= 15)
                            )
                            if w.is_bass_profile
                            else (
                                (
                                    (s_alt == 0 and (n_w.midi - track.tuning[s_alt]) >= 12)
                                    or (s_alt == 1 and (n_w.midi - track.tuning[s_alt]) >= 13)
                                    or (s_alt == 2 and (n_w.midi - track.tuning[s_alt]) >= 15)
                                )
                                if w.is_acoustic_profile
                                else (
                                    (s_alt == 0 and (n_w.midi - track.tuning[s_alt]) >= 16)
                                    or (s_alt == 1 and (n_w.midi - track.tuning[s_alt]) >= 17)
                                    or (s_alt == 2 and (n_w.midi - track.tuning[s_alt]) >= 20)
                                )
                            )
                        )
                        for s_alt in range(len(track.tuning))
                    )
                    if has_clean_single:
                        report.high_wound_chords.append(
                            ErgonomicIssue(
                                bar_idx_w,
                                bt_w.beat_index_in_voice,
                                "high_wound_single_note",
                                v_w,
                                f"muddy upper-neck wound single note s{s_w}:f{f_w} (physical fret {phys_w}, MIDI {n_w.midi})",
                            )
                        )
                        break

                if not w.is_bass_profile:
                    # Check avoidable cutaway-crowded physical `G >= 21` solo boxes when all notes in the bar
                    # fit at physical `<= 17` frets (`max_midi <= max(tuning) + 17`) without locked ties/slides/HOPOs
                    top_cutaway_midi = (max(track.tuning) + 17) if track.tuning else 81
                    if (
                        len(idxs_w) >= 4
                        and bar_midis_w
                        and max(bar_midis_w) <= top_cutaway_midi
                        and all(len(voice_active[k][1]) == 1 for k in idxs_w)
                    ):
                        g21_hits = [
                            k for k in idxs_w
                            if voice_active[k][1][0][0] == 3 and (voice_active[k][1][0][1] + track.capo) >= 21
                        ]
                        if len(g21_hits) >= 2:
                            locked_hi = any(
                                n_k.tie_origin
                                or n_k.tie_destination
                                or n_k.hopo_origin
                                or n_k.hopo_destination
                                or bool(n_k.slide_flags and (n_k.slide_flags & 0b11))
                                for k in idxs_w
                                for n_k in voice_active[k][0].notes
                                if not n_k.muted
                            )
                            prev_hi = (
                                idxs_w[0] > 0
                                and voice_active[idxs_w[0]][2] < 1.0
                                and (voicing_anchor(voice_active[idxs_w[0] - 1][1]) or 0.0) >= 19.5
                            )
                            if not locked_hi and not prev_hi:
                                bt_g, v_g, _ = voice_active[g21_hits[0]]
                                report.unison_position_drifts.append(
                                    ErgonomicIssue(
                                        bar_idx_w,
                                        bt_g.beat_index_in_voice,
                                        "cutaway_crowded_box",
                                        v_g,
                                        f"cramped G-string cutaway voicing s{v_g[0][0]}:f{v_g[0][1]} when bar fits <= 17 frets",
                                    )
                                )
                    # Also flag inner-string (`max_s < top_string`) close dyads/chords stair-stepping to
                    # physical fret `>= 18` (e.g. `e:13b -> B:15 -> G:17 -> G:19+B:18`) when every note in
                    # the bar fits cleanly at physical fret `<= 15` (`B:15 + e:13`) and the bar already
                    # anchors at `<= 15` without locked slides/ties or a `>= 17.5` entry neighbor.
                    top_15_midi = (max(track.tuning) + 15) if track.tuning else 79
                    top_str_idx = max(0, len(track.tuning) - 1)
                    if (
                        len(idxs_w) >= 3
                        and bar_midis_w
                        and max(bar_midis_w) <= top_15_midi
                    ):
                        bar_phys_frets = [
                            f_x + track.capo
                            for k in idxs_w
                            for _s_x, f_x in voice_active[k][1]
                            if f_x > 0
                        ]
                        inner_cutaway_dyads = [
                            k
                            for k in idxs_w
                            if len(voice_active[k][1]) >= 2
                            and max(s_x for s_x, _ in voice_active[k][1]) < top_str_idx
                            and (
                                max(s_x for s_x, _ in voice_active[k][1])
                                - min(s_x for s_x, _ in voice_active[k][1])
                                + 1
                            )
                            == len(voice_active[k][1])
                            and all(f_x > 0 and (f_x + track.capo) >= 18 for _, f_x in voice_active[k][1])
                        ]
                        if inner_cutaway_dyads and bar_phys_frets and min(bar_phys_frets) <= 15:
                            locked_dyad = any(
                                n_k.tie_origin
                                or n_k.tie_destination
                                or n_k.hopo_origin
                                or n_k.hopo_destination
                                or bool(n_k.slide_flags and (n_k.slide_flags & 0b11))
                                for k in idxs_w
                                for n_k in voice_active[k][0].notes
                                if not n_k.muted
                            )
                            prev_hi_15 = (
                                idxs_w[0] > 0
                                and voice_active[idxs_w[0]][2] < 1.0
                                and ((voicing_anchor(voice_active[idxs_w[0] - 1][1]) or 0.0) + track.capo) >= 17.5
                            )
                            next_hi_15 = (
                                (idxs_w[-1] + 1) < va_len
                                and voice_active[idxs_w[-1] + 1][2] < 1.0
                                and ((voicing_anchor(voice_active[idxs_w[-1] + 1][1]) or 0.0) + track.capo) >= 17.5
                            )
                            if not locked_dyad and not prev_hi_15 and not next_hi_15:
                                bt_cd, v_cd, _ = voice_active[inner_cutaway_dyads[0]]
                                v_lbl = "+".join(f"s{sx}:f{fx}" for sx, fx in v_cd)
                                report.unison_position_drifts.append(
                                    ErgonomicIssue(
                                        bar_idx_w,
                                        bt_cd.beat_index_in_voice,
                                        "cutaway_crowded_box",
                                        v_cd,
                                        f"cramped inner-string cutaway dyad {v_lbl} when bar fits <= 15 frets",
                                    )
                                )

            for bar_idx_a, idxs_a in sorted(by_bar_va.items()):
                if len(idxs_a) < 3:
                    continue
                allowed_f, allowed_l, _, _, prev_anc_a, next_anc_a = _resolve_bar_boundary_constraints(
                    voice_active,
                    va_ties,
                    idxs_a,
                    tuning=track.tuning,
                    capo=track.capo,
                    max_fret=max_fret,
                )
                bar_items_a = [voice_active[i] for i in idxs_a]
                next_rq_a = voice_active[idxs_a[-1] + 1][2] if (idxs_a[-1] + 1) < va_len else 8.0
                prev_m_sf_a: tuple[int, tuple[int, int]] | None = None
                first_i_a, last_i_a = idxs_a[0], idxs_a[-1]
                if first_i_a > 0 and voice_active[first_i_a][2] == 0.0 and not va_ties[first_i_a]:
                    p_bt_a, p_v_a, _ = voice_active[first_i_a - 1]
                    p_ns_a = [n for n in p_bt_a.notes if not n.muted]
                    if len(p_ns_a) == 1 and len(p_v_a) == 1 and p_v_a[0][1] > 0:
                        prev_m_sf_a = (p_ns_a[0].midi, p_v_a[0])
                next_m_sf_a: tuple[int, tuple[int, int]] | None = None
                if (last_i_a + 1) < va_len and next_rq_a == 0.0 and not va_ties[last_i_a + 1]:
                    n_bt_a, n_v_a, _ = voice_active[last_i_a + 1]
                    n_ns_a = [n for n in n_bt_a.notes if not n.muted]
                    if len(n_ns_a) == 1 and len(n_v_a) == 1 and n_v_a[0][1] > 0:
                        next_m_sf_a = (n_ns_a[0].midi, n_v_a[0])
                sol_a = _find_single_bar_box_solution(
                    bar_items_a,
                    tuning=track.tuning,
                    capo=track.capo,
                    max_fret=max_fret,
                    max_span=max_span,
                    weights=w,
                    allowed_first_sfs=allowed_f,
                    allowed_last_sfs=allowed_l,
                    prev_anchor=prev_anc_a,
                    next_anchor=next_anc_a,
                    next_rest_q=next_rq_a,
                    prev_single_midi_sf=prev_m_sf_a,
                    next_single_midi_sf=next_m_sf_a,
                )
                if sol_a is not None:
                    _, drifted_a = sol_a
                    m0, sfs0 = drifted_a[0]
                    sfs_lbl = ", ".join(f"s{s}:f{f}" for s, f in sfs0)
                    same_str_crawl = len({s for s, _ in sfs0}) == 1
                    detail_msg = (
                        f"single-string crawl across [{sfs_lbl}] in one bar despite compact 3-fret box"
                        if same_str_crawl
                        else f"MIDI {m0} relocated across [{sfs_lbl}] in one bar despite compact {max_span}-fret box"
                    )
                    report.unison_position_drifts.append(
                        ErgonomicIssue(
                            bar_idx_a,
                            bar_items_a[0][0].beat_index_in_voice,
                            "unison_position_drift",
                            bar_items_a[0][1],
                            detail_msg,
                        )
                    )

            # Audit back-to-back identical 2-note single-note HOPO motifs that hopped strings/boxes
            # (e.g. `B:3h5` immediately followed by `G:7h9` for the same `D4->E4` hammer-on)
            for k_h in range(3, va_len):
                bt0_h, v0_h, _ = voice_active[k_h - 3]
                bt1_h, v1_h, rq1_h = voice_active[k_h - 2]
                bt2_h, v2_h, rq2_h = voice_active[k_h - 1]
                bt3_h, v3_h, rq3_h = voice_active[k_h]
                if bt3_h.bar_index - bt0_h.bar_index > 1 or rq1_h > 0.0 or rq2_h > 0.50 or rq3_h > 0.0:
                    continue
                if va_ties[k_h - 3] or (k_h + 1 < va_len and va_ties[k_h + 1]):
                    continue
                ns_h = [[n for n in bx.notes if not n.muted] for bx in (bt0_h, bt1_h, bt2_h, bt3_h)]
                if not all(len(x) == 1 for x in ns_h) or not all(len(vx) == 1 for vx in (v0_h, v1_h, v2_h, v3_h)):
                    continue
                n0_h, n1_h, n2_h, n3_h = (x[0] for x in ns_h)
                if not ((n0_h.hopo_origin or n1_h.hopo_destination) and (n2_h.hopo_origin or n3_h.hopo_destination)):
                    continue
                if (n0_h.midi, n1_h.midi) != (n2_h.midi, n3_h.midi) or n0_h.midi == n1_h.midi:
                    continue
                sf0_h, sf1_h, sf2_h, sf3_h = v0_h[0], v1_h[0], v2_h[0], v3_h[0]
                if min(sf0_h[1], sf1_h[1], sf2_h[1], sf3_h[1]) <= 0 or (sf0_h, sf1_h) == (sf2_h, sf3_h):
                    continue
                if sf0_h[0] == sf1_h[0] and sf2_h[0] == sf3_h[0]:
                    report.unison_position_drifts.append(
                        ErgonomicIssue(
                            bt2_h.bar_index,
                            bt2_h.beat_index_in_voice,
                            "repeated_hopo_string_hop",
                            v2_h,
                            f"repeated HOPO MIDI {n0_h.midi}->{n1_h.midi} hopped s{sf0_h[0]}:f{sf0_h[1]}h{sf1_h[1]} -> s{sf2_h[0]}:f{sf2_h[1]}h{sf3_h[1]}",
                        )
                    )

            # Audit open-bass-pedal single-note arpeggio bars reaching unnecessarily to frets >= 5
            # when every note in the bar fits cleanly in open position (frets 0..3)
            if not w.is_bass_profile:
                for bar_idx_op, idxs_op in sorted(by_bar_va.items()):
                    if len(idxs_op) < 4:
                        continue
                    items_op = [voice_active[i] for i in idxs_op]
                    p_notes_op = [[n for n in bt_x.notes if not n.muted] for bt_x, _, _ in items_op]
                    if not all(len(nl) == 1 for nl in p_notes_op) or not all(len(vx) == 1 for _, vx, _ in items_op):
                        continue
                    frets_op = [vx[0][1] for _, vx, _ in items_op]
                    non_open_op = [f for f in frets_op if f > 0]
                    open_bass_cnt = sum(1 for _, vx, _ in items_op if vx[0][1] == 0 and vx[0][0] <= 2)
                    if open_bass_cnt < 2 or not non_open_op or min(non_open_op) < 5:
                        continue
                    if any(nl[0].slide_flags and (nl[0].slide_flags & 0b11) for nl in p_notes_op):
                        continue
                    if any(nl[0].tie_destination or nl[0].tie_origin for nl in (p_notes_op[0], p_notes_op[-1])):
                        continue
                    if not all(
                        any(
                            (1 if nl[0].has_bend else 0) <= (nl[0].midi - o_m - track.capo) <= 3
                            and not (
                                (len(bt_op.notes) - len(nl)) >= 2
                                and s_o >= 3
                                and (nl[0].midi - o_m - track.capo) == 0
                            )
                            and (
                                not nl[0].has_bend
                                or not is_stiff_low_fret_single_bend(
                                    s_o, nl[0].midi - o_m - track.capo, nl[0].bend_semitones, is_bass=w.is_bass_profile
                                )
                            )
                            for s_o, o_m in enumerate(track.tuning)
                        )
                        for (bt_op, _, _), nl in zip(items_op, p_notes_op)
                    ):
                        continue
                    first_op = idxs_op[0]
                    prev_hi_op = False
                    if first_op > 0 and voice_active[first_op][2] < 4.0 and (items_op[0][0].bar_index - voice_active[first_op - 1][0].bar_index) <= 1:
                        pa_op = voicing_anchor(voice_active[first_op - 1][1])
                        if pa_op is not None and pa_op >= 4.5:
                            prev_hi_op = True
                    if not prev_hi_op:
                        bad_bt_op, bad_v_op, _ = next(it for it in items_op if it[1][0][1] >= 5)
                        report.open_high_clashes.append(
                            ErgonomicIssue(
                                bar_idx_op,
                                bad_bt_op.beat_index_in_voice,
                                "open_pedal_midneck_arpeggio",
                                bad_v_op,
                                f"open-bass-pedal arpeggio reached fret {max(non_open_op)} when all notes fit frets 0..3",
                            )
                        )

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


def assert_analyzer_backs_optimizer(
    doc: GPDocument,
    track_idx: int,
    defect_bar_indices: Sequence[int],
    *,
    include_large_shifts: bool = False,
    max_fret: int = 22,
    max_span: int = 4,
    weights: FretboardWeights | None = None,
) -> tuple[TrackErgonomicsReport, TrackErgonomicsReport]:
    """Enforce per-bar analyzer/optimizer symmetry: every tested bar MUST be flagged before optimization and clean after.

    Prevents optimizer-only rules (or multi-bar tests where one bar hides an un-flagged sibling bar)
    by verifying that `analyze_track_ergonomics` records at least one `ErgonomicIssue` on EACH bar in
    `defect_bar_indices` prior to running `optimize_tracks`, and `0` issues on those bars (plus `0`
    track-wide `hard_defect_count`) afterward.
    """
    if not defect_bar_indices:
        raise ValueError("defect_bar_indices must contain at least one bar index")
    rep_before = analyze_track_ergonomics(
        doc, track_idx, max_fret=max_fret, max_span=max_span, weights=weights
    )
    unflagged = [
        b_idx
        for b_idx in defect_bar_indices
        if not rep_before.issues_for_bar(b_idx, include_large_shifts=include_large_shifts)
    ]
    if unflagged:
        raise ValueError(
            f"Optimizer-only rule violation on track {track_idx}: bar(s) {unflagged} had 0 analyzer "
            "issues in analyze_track_ergonomics before optimization."
        )
    optimize_tracks(doc, [track_idx], max_fret=max_fret, max_span=max_span, weights=weights, apply=True)
    rep_after = analyze_track_ergonomics(
        doc, track_idx, max_fret=max_fret, max_span=max_span, weights=weights
    )
    remaining = [
        b_idx
        for b_idx in defect_bar_indices
        if rep_after.issues_for_bar(b_idx, include_large_shifts=include_large_shifts)
    ]
    if remaining or rep_after.hard_defect_count != 0:
        raise ValueError(
            f"Track {track_idx} still has analyzer defects after optimization: "
            f"hard_defect_count={rep_after.hard_defect_count}, remaining_bars={remaining}"
        )
    return rep_before, rep_after


@dataclass(frozen=True)
class TrackRetuneReport:
    """Summary of retuning a fretted track to an explicit `(tuning, capo)`."""

    track_idx: int
    track_name: str
    tuning: tuple[int, ...]
    capo: int
    label: str
    preserved_beats: int
    adapted_chord_beats: int
    deleted_redundant_notes: int


def _is_defect_free_chord_voicing(
    voicing: Voicing,
    tuning: Sequence[int],
    *,
    max_span: int = 3,
    open_position_max_fret: float = 4.5,
) -> bool:
    """Return True if `voicing` (sorted or unsorted `(string_idx, fret)`) has zero chord-ergonomics defects."""
    by_all = sorted(voicing)
    frets = [f for _, f in by_all if f > 0]
    span = (max(frets) - min(frets)) if len(frets) >= 2 else 0
    max_f = max(frets, default=0)
    min_f = min(frets, default=0)
    has_open = any(f == 0 for _, f in by_all)
    if span > max_span or (min_f <= 2 and span >= 4):
        return False
    if has_open and max_f > open_position_max_fret and not is_open_bass_pedal_voicing(by_all):
        return False
    if is_unmutable_open_skip_chord(by_all) or is_split_block_chord_gap(by_all, tuning):
        return False
    strings = [s for s, _ in by_all]
    max_gap = max((strings[i + 1] - strings[i] - 1 for i in range(len(strings) - 1)), default=0)
    if max_gap >= 2:
        return False
    if len(frets) > 4:
        lowest_min_s = min(s for s, f in by_all if f == min_f)
        can_barre = all((f >= min_f and f > 0) for s, f in by_all if s >= lowest_min_s)
        fingers_needed = sum(1 for _, f in by_all if f > min_f) + (
            1 if can_barre else sum(1 for _, f in by_all if f == min_f)
        )
        if not can_barre or fingers_needed > 4:
            return False
    by_fretted = [(s, f) for s, f in by_all if f > 0]
    if (
        len(by_fretted) >= 2
        and not is_index_rooted_barre(by_fretted, min_f, span)
        and not is_movable_caged_inner_chord(by_fretted, min_f, span)
    ):
        is_two_note_f = len(by_fretted) == 2
        for i in range(len(by_fretted)):
            s_lo, f_lo = by_fretted[i]
            for j in range(i + 1, len(by_fretted)):
                s_hi, f_hi = by_fretted[j]
                if (s_hi - s_lo) >= 2 and (f_lo - f_hi) >= 2:
                    if is_two_note_f and (s_hi - s_lo) == 2 and (f_lo - f_hi) == 2:
                        continue
                    if not is_upper_f_shape_inversion(s_lo, f_lo, f_hi, span):
                        return False
    return True


def _adapt_chord_midis_for_tuning(
    midis: Sequence[int],
    tuning: Sequence[int],
    capo: int,
    *,
    max_fret: int = 15,
) -> tuple[tuple[int, ...], Voicing]:
    """Adapt an unplayable/behind-the-capo Standard-E chord multiset to `(tuning, capo)`.

    Prioritizes pure subsets (`added_notes == 0`, pruning redundant doubled octave strings while
    preserving the bass root and chord pitch classes) ahead of `+12` octave folds.
    """
    open_s = [int(t) + int(capo) for t in tuning]
    min_open = min(open_s)
    max_pitch = max(open_s) + max_fret

    folded_in: list[int] = []
    for m in midis:
        mm = int(m)
        while mm < min_open:
            mm += 12
        while mm > max_pitch and (mm - 12) >= min_open:
            mm -= 12
        folded_in.append(mm)

    pcs = {m % 12 for m in folded_in}
    bass = min(folded_in)
    uniq = sorted(set(folded_in))
    pool = set(uniq)
    for m in uniq:
        if (m + 12) <= min(74, max_pitch):
            pool.add(m + 12)
    pool_list = sorted(pool)

    for allow_span in (3, 4):
        candidates: list[tuple[int, int, int, int, int, int, int, tuple[int, ...], Voicing]] = []
        max_k = min(len(tuning), len(pool_list))
        for k in range(max_k, 0, -1):
            for sub in combinations(pool_list, k):
                if sub[0] != bass:
                    continue
                added = len(set(sub) - set(uniq))
                missing_pcs = len(pcs - {m % 12 for m in sub})

                best_v_key: tuple[int, int, int, int, Voicing] | None = None

                def rec(idx: int, used_s: set[int], cur: list[tuple[int, int]]) -> None:
                    nonlocal best_v_key
                    if idx == len(sub):
                        v_cand = tuple(cur)
                        if not _is_defect_free_chord_voicing(v_cand, tuning, max_span=allow_span):
                            return
                        frets = [f for _, f in v_cand if f > 0]
                        span = (max(frets) - min(frets)) if len(frets) >= 2 else 0
                        max_f = max(frets, default=0)
                        strings = sorted(s for s, _ in v_cand)
                        max_gap = max((strings[i + 1] - strings[i] - 1 for i in range(len(strings) - 1)), default=0)
                        key = (max_gap, 0 if max_f <= 8 else 1, span, max_f, v_cand)
                        if best_v_key is None or key < best_v_key:
                            best_v_key = key
                        return
                    m_cur = sub[idx]
                    for s_i, o_m in enumerate(open_s):
                        if s_i in used_s:
                            continue
                        f_i = m_cur - o_m
                        if 0 <= f_i <= max_fret:
                            rec(idx + 1, used_s | {s_i}, cur + [(s_i, f_i)])

                rec(0, set(), [])
                if best_v_key is not None:
                    # Prefer pure subsets (`added == 0`) with >= 3 chord notes before any octave synthesis
                    pure_subset_rank = 0 if (added == 0 and (missing_pcs == 0 or len(sub) >= 4)) else (1 + added)
                    candidates.append(
                        (
                            pure_subset_rank,
                            missing_pcs,
                            best_v_key[0],
                            best_v_key[1],
                            -len(sub),
                            best_v_key[2],
                            best_v_key[3],
                            sub,
                            best_v_key[4],
                        )
                    )
        if candidates:
            candidates.sort()
            best = candidates[0]
            return best[7], best[8]

    # Ultimate single-note bass fallback if a chord exceeded physical instrument bounds
    f_b = max(0, min(max_fret, bass - open_s[0]))
    return (open_s[0] + f_b,), ((0, f_b),)


def retune_track_to_tuning_and_capo(
    doc: GPDocument,
    track_idx: int,
    tuning: Sequence[int],
    capo: int = 0,
    label: str | None = None,
    *,
    max_fret: int = 22,
    max_span: int = 4,
    optimize_after: bool = True,
) -> TrackRetuneReport:
    """Set `track_idx` to `(tuning, capo)`, preserving exact MIDI pitches wherever playable and
    cleanly adapting behind-the-capo Standard-E open chord voicings into defect-free grips.
    """
    info = doc.get_track(track_idx)
    if not info.is_fretted:
        raise ValueError(f"Track {track_idx} ({info.name!r}) is not a fretted instrument.")
    target_tuning = [int(x) for x in tuning]
    target_capo = int(capo)
    eff_label = label if label is not None else tuning_label_for_pitches(target_tuning)
    w = default_weights_for_track(target_tuning, instrument_type=info.instrument_type, track_name=info.name)

    def _clean_exact_voicings(pitched_notes: Sequence[NoteRecord]) -> list[Voicing]:
        cands, used_fb = enumerate_beat_voicings(
            pitched_notes,
            tuning=target_tuning,
            capo=target_capo,
            max_fret=max_fret,
            max_span=max_span,
        )
        if used_fb:
            return []
        if len(pitched_notes) == 1:
            return list(cands)
        clean = [
            v
            for v in cands
            if _is_defect_free_chord_voicing(
                v,
                target_tuning,
                max_span=max_span,
                open_position_max_fret=w.open_position_max_fret,
            )
            or is_compact_shell_voicing(v, pitched_notes, tuning=target_tuning, capo=target_capo)
            or is_blues_shuffle_sixth_voicing(v, pitched_notes, is_bass=w.is_bass_profile)
        ]
        return clean

    # 1. Delete surplus notes on behind-the-capo / reverse-barre chords BEFORE updating the staff header
    adapt_memo: dict[tuple[int, ...], tuple[tuple[int, ...], Voicing]] = {}
    deletions: list[tuple[int, int, int, int]] = []
    preserved_beats = 0
    adapted_beats = 0

    for bt in doc.get_track_beats(track_idx, include_rests=False):
        pitched = [n for n in bt.notes if not n.muted]
        if not pitched:
            continue
        if _clean_exact_voicings(pitched):
            preserved_beats += 1
            continue
        adapted_beats += 1
        mkey = tuple(sorted(n.midi for n in pitched))
        if mkey not in adapt_memo:
            adapt_memo[mkey] = _adapt_chord_midis_for_tuning(mkey, target_tuning, target_capo)
        target_midis, _ = adapt_memo[mkey]
        p_sorted = sorted(pitched, key=lambda x: (x.midi, x.note_index_in_beat))
        rem_t = list(target_midis)
        matched_occs: set[tuple[int, int, int, int]] = set()
        for n in p_sorted:
            if n.midi in rem_t:
                rem_t.remove(n.midi)
                matched_occs.add(n.occurrence_key)
        unmatched = [n for n in p_sorted if n.occurrence_key not in matched_occs]
        for n in unmatched[len(rem_t) :]:
            deletions.append(n.occurrence_key)

    if deletions:
        doc.apply_note_deletions(deletions, track_idx=track_idx)

    # Snapshot true sounding `BeatRecord`/`NoteRecord`s BEFORE updating `<CapoFret>`/`<Tuning>`,
    # because native GP8 XML stores `<Property name='Midi'>` as `tuning[s] + fret` (un-capoed).
    orig_beats = doc.get_track_beats(track_idx, include_rests=False)

    # 2. Update `<Staff><Properties>` (`Tuning` + `CapoFret`) and relocate/adapt note occurrences
    doc.set_track_tuning_and_capo(track_idx, target_tuning, capo=target_capo, label=eff_label)

    pitch_updates: list[NotePitchUpdate] = []
    for bt in orig_beats:
        for n in bt.notes:
            if n.muted:
                s_m = min(max(0, n.string_idx), len(target_tuning) - 1)
                f_m = max(0, n.fret)
                pitch_updates.append(
                    NotePitchUpdate(
                        occurrence_key=n.occurrence_key,
                        new_midi=target_tuning[s_m] + f_m + target_capo,
                        new_string=s_m,
                        new_fret=f_m,
                    )
                )
        pitched = [n for n in bt.notes if not n.muted]
        if not pitched:
            continue
        clean_v = _clean_exact_voicings(pitched)
        if clean_v:
            v_seed = min(clean_v, key=lambda v: max((f for _, f in v), default=0))
            for n, (s_new, f_new) in zip(pitched, v_seed):
                pitch_updates.append(
                    NotePitchUpdate(
                        occurrence_key=n.occurrence_key,
                        new_midi=n.midi,
                        new_string=s_new,
                        new_fret=f_new,
                    )
                )
        else:
            mkey = tuple(sorted(n.midi for n in pitched))
            if mkey not in adapt_memo:
                adapt_memo[mkey] = _adapt_chord_midis_for_tuning(mkey, target_tuning, target_capo)
            target_midis, target_sfs = adapt_memo[mkey]
            p_sorted = sorted(pitched, key=lambda x: (x.midi, x.note_index_in_beat))
            rem_pairs = list(zip(target_midis, target_sfs))
            matched_occs = set()
            for n in p_sorted:
                for idx_p, (tm, tsf) in enumerate(rem_pairs):
                    if tm == n.midi:
                        pitch_updates.append(
                            NotePitchUpdate(
                                occurrence_key=n.occurrence_key,
                                new_midi=tm,
                                new_string=tsf[0],
                                new_fret=tsf[1],
                            )
                        )
                        matched_occs.add(n.occurrence_key)
                        rem_pairs.pop(idx_p)
                        break
            unmatched = [n for n in p_sorted if n.occurrence_key not in matched_occs]
            for n, (tm, tsf) in zip(unmatched, rem_pairs):
                pitch_updates.append(
                    NotePitchUpdate(
                        occurrence_key=n.occurrence_key,
                        new_midi=tm,
                        new_string=tsf[0],
                        new_fret=tsf[1],
                    )
                )

    if pitch_updates:
        doc.apply_note_pitch_updates(pitch_updates, track_idx=track_idx)

    if optimize_after:
        opt = optimize_track(doc, track_idx, max_fret=max_fret, max_span=max_span)
        if opt.updates:
            doc.apply_fingering_updates(opt.updates, track_idx=track_idx)

    return TrackRetuneReport(
        track_idx=track_idx,
        track_name=info.name,
        tuning=tuple(target_tuning),
        capo=target_capo,
        label=eff_label,
        preserved_beats=preserved_beats,
        adapted_chord_beats=adapted_beats,
        deleted_redundant_notes=len(deletions),
    )


def apply_track_tuning_overrides(
    doc: GPDocument,
    specs: Sequence[str],
    *,
    max_fret: int = 22,
    max_span: int = 4,
    optimize_after: bool = True,
) -> list[TrackRetuneReport]:
    """Resolve and apply all `--track-tuning` overrides against `doc`."""
    resolved = resolve_track_tuning_overrides(doc, specs)
    reports: list[TrackRetuneReport] = []
    for tidx in sorted(resolved.keys()):
        pitches, capo_val, lbl = resolved[tidx]
        reports.append(
            retune_track_to_tuning_and_capo(
                doc,
                tidx,
                pitches,
                capo=capo_val,
                label=lbl,
                max_fret=max_fret,
                max_span=max_span,
                optimize_after=optimize_after,
            )
        )
    return reports

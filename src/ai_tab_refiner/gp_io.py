"""Lossless Guitar Pro 7/8 (.gp) archive reader, GPIF XML parser, and updater.

A `.gp` file is a ZIP archive containing `Content/score.gpif` (XML) alongside
binary/JSON companion files. This module preserves every companion file
byte-for-byte untouched and updates only `Content/score.gpif`.

Important Songsterr/GP8 schema details verified against real exports:
- String index `0` is the lowest-pitched string (e.g. Low E = MIDI 40 in standard
  guitar tuning `40 45 50 55 59 64`) and `N-1` is the highest string (High E = 64).
  For every fretted note: `tuning[string_idx] + fret + capo == midi`.
- Songsterr aggressively deduplicates `<Beat>` and `<Note>` elements by ID within
  a track (multiple bars/beats point to the same `<Beat id>` or `<Note id>`).
  To safely apply per-occurrence fingering optimizations without corrupting other
  bars or breaking ties, `apply_fingering_updates` uses copy-on-write cloning of
  `<Note>` (and `<Beat>` / `<Voice>` when shared) while preserving all other XML
  tags, articulations, ties, and MIDI/pitch elements untouched.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
import zipfile

from lxml import etree

SCORE_GPIF_PATH = "Content/score.gpif"

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

_NOTE_VALUE_QUARTERS: dict[str, float] = {
    "Whole": 4.0,
    "Half": 2.0,
    "Quarter": 1.0,
    "Eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}


def midi_to_note_name(midi: int) -> str:
    """Convert a MIDI pitch number (e.g. 40) to scientific pitch notation (E2)."""
    octave = (midi // 12) - 1
    return f"{_NOTE_NAMES[midi % 12]}{octave}"


KNOWN_TUNING_LABELS: dict[tuple[int, ...], str] = {
    (40, 45, 50, 55, 59, 64): "Standard",
    (38, 45, 50, 55, 59, 64): "Drop D",
    (38, 45, 50, 55, 59, 62): "Double Drop D",
    (38, 45, 50, 55, 57, 62): "DADGAD",
    (38, 43, 50, 55, 59, 62): "Open G",
    (38, 45, 50, 54, 57, 62): "Open D",
    (40, 47, 52, 56, 59, 64): "Open E",
    (39, 44, 49, 54, 58, 63): "Eb Standard",
    (38, 43, 48, 53, 57, 62): "D Standard",
    (37, 44, 49, 54, 58, 63): "Drop Db",
    (36, 43, 48, 53, 57, 62): "Drop C",
    (28, 33, 38, 43): "Standard",
    (26, 33, 38, 43): "Drop D",
    (27, 32, 37, 42): "Eb Standard",
    (26, 31, 36, 41): "D Standard",
}

_PRESET_TUNINGS_6: dict[str, tuple[list[int], str]] = {
    "standard": ([40, 45, 50, 55, 59, 64], "Standard"),
    "estandard": ([40, 45, 50, 55, 59, 64], "Standard"),
    "eadgbe": ([40, 45, 50, 55, 59, 64], "Standard"),
    "dropd": ([38, 45, 50, 55, 59, 64], "Drop D"),
    "dadgbe": ([38, 45, 50, 55, 59, 64], "Drop D"),
    "doubledropd": ([38, 45, 50, 55, 59, 62], "Double Drop D"),
    "dadgbd": ([38, 45, 50, 55, 59, 62], "Double Drop D"),
    "dadgad": ([38, 45, 50, 55, 57, 62], "DADGAD"),
    "openg": ([38, 43, 50, 55, 59, 62], "Open G"),
    "dgdgbd": ([38, 43, 50, 55, 59, 62], "Open G"),
    "opend": ([38, 45, 50, 54, 57, 62], "Open D"),
    "dadf#ad": ([38, 45, 50, 54, 57, 62], "Open D"),
    "opene": ([40, 47, 52, 56, 59, 64], "Open E"),
    "ebeg#be": ([40, 47, 52, 56, 59, 64], "Open E"),
    "eb": ([39, 44, 49, 54, 58, 63], "Eb Standard"),
    "ebstandard": ([39, 44, 49, 54, 58, 63], "Eb Standard"),
    "halfstepdown": ([39, 44, 49, 54, 58, 63], "Eb Standard"),
    "dstandard": ([38, 43, 48, 53, 57, 62], "D Standard"),
    "fullstepdown": ([38, 43, 48, 53, 57, 62], "D Standard"),
    "dgcfad": ([38, 43, 48, 53, 57, 62], "D Standard"),
    "dropdb": ([37, 44, 49, 54, 58, 63], "Drop Db"),
    "dropc#": ([37, 44, 49, 54, 58, 63], "Drop Db"),
    "dropc": ([36, 43, 48, 53, 57, 62], "Drop C"),
    "cgcfad": ([36, 43, 48, 53, 57, 62], "Drop C"),
}

_PRESET_TUNINGS_4: dict[str, tuple[list[int], str]] = {
    "standard": ([28, 33, 38, 43], "Standard"),
    "estandard": ([28, 33, 38, 43], "Standard"),
    "eadg": ([28, 33, 38, 43], "Standard"),
    "dropd": ([26, 33, 38, 43], "Drop D"),
    "dadg": ([26, 33, 38, 43], "Drop D"),
    "eb": ([27, 32, 37, 42], "Eb Standard"),
    "ebstandard": ([27, 32, 37, 42], "Eb Standard"),
    "halfstepdown": ([27, 32, 37, 42], "Eb Standard"),
    "dstandard": ([26, 31, 36, 41], "D Standard"),
    "fullstepdown": ([26, 31, 36, 41], "D Standard"),
    "dgcf": ([26, 31, 36, 41], "D Standard"),
}

_PITCH_CLASS_BY_NAME: dict[str, int] = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "FB": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "CB": 11,
}


def tuning_label_for_pitches(tuning: Sequence[int]) -> str:
    """Return a human-readable GP8 tuning label (e.g. `'Double Drop D'`) for `tuning`."""
    t_tup = tuple(int(x) for x in tuning)
    if t_tup in KNOWN_TUNING_LABELS:
        return KNOWN_TUNING_LABELS[t_tup]
    if not t_tup or all(x == 0 for x in t_tup):
        return ""
    return " ".join(_NOTE_NAMES[x % 12] for x in t_tup)


def parse_tuning_spec(
    spec: str,
    *,
    num_strings: int = 6,
    default_tuning: Sequence[int] | None = None,
) -> tuple[list[int], int | None, str]:
    """Parse a tuning/capo specification string into `(pitches, capo_or_none, label)`.

    Examples:
    - `'double-drop-d+capo2'` / `'double-drop-d:2'` / `'DADGBD+capo2'`
    - `'38,45,50,55,59,62:2'` / `'D2 A2 D3 G3 B3 D4+c2'`
    - `'eb'` / `'drop-d'` / `'capo2'` (keeps `default_tuning` and sets `capo=2`)
    """
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty tuning specification")

    capo_val: int | None = None
    m_capo = re.search(r"(?:[+:,;\s]+capo\s*=?\s*(\d+)|[+]\s*c(\d+)|:\s*(\d+))\s*$", raw, re.I)
    if m_capo:
        capo_str = m_capo.group(1) or m_capo.group(2) or m_capo.group(3)
        capo_val = int(capo_str)
        raw = raw[: m_capo.start()].strip()
    elif re.fullmatch(r"capo\s*=?\s*(\d+)", raw, re.I):
        capo_val = int(re.findall(r"\d+", raw)[0])
        raw = ""

    if not raw:
        base = list(default_tuning) if default_tuning else ([28, 33, 38, 43] if num_strings == 4 else [40, 45, 50, 55, 59, 64])
        return base, capo_val, tuning_label_for_pitches(base)

    key = re.sub(r"[\s_\-]+", "", raw.lower())
    presets = _PRESET_TUNINGS_4 if num_strings == 4 else _PRESET_TUNINGS_6
    if key in presets:
        pitches, lbl = presets[key]
        return list(pitches), capo_val, lbl

    # Check space/comma-separated MIDI numbers (e.g. `38,45,50,55,59,62`)
    toks = [t for t in re.split(r"[\s,]+", raw) if t]
    if len(toks) >= 4 and all(re.fullmatch(r"\d{2,3}", t) for t in toks):
        pitches = [int(t) for t in toks]
        return pitches, capo_val, tuning_label_for_pitches(pitches)

    # Check explicit scientific note names (e.g. `D2 A2 D3 G3 B3 D4`)
    if len(toks) >= 4 and all(re.fullmatch(r"[A-Ga-g][#bB]?-?\d", t) for t in toks):
        pitches = []
        for t in toks:
            m_n = re.fullmatch(r"([A-Ga-g][#bB]?)(-?\d)", t)
            assert m_n is not None
            pc = _PITCH_CLASS_BY_NAME[m_n.group(1).upper()]
            oct_n = int(m_n.group(2))
            pitches.append((oct_n + 1) * 12 + pc)
        return pitches, capo_val, tuning_label_for_pitches(pitches)

    # Check compact pitch-class letters without octave numbers (e.g. `DADGBD` or `D A D G B D`)
    note_tokens = re.findall(r"[A-Ga-g][#b]?", raw)
    if len(note_tokens) == num_strings and "".join(note_tokens).lower() == re.sub(r"[\s,]+", "", raw.lower()):
        ref = list(default_tuning) if (default_tuning and len(default_tuning) == num_strings) else (
            [28, 33, 38, 43] if num_strings == 4 else [40, 45, 50, 55, 59, 64]
        )
        pitches = []
        for idx_s, nt in enumerate(note_tokens):
            pc = _PITCH_CLASS_BY_NAME[nt.upper()]
            ref_m = ref[idx_s]
            best_m = min(range(ref_m - 6, ref_m + 7), key=lambda cand: (0 if cand % 12 == pc else 99, abs(cand - ref_m)))
            pitches.append(best_m)
        return pitches, capo_val, tuning_label_for_pitches(pitches)

    raise ValueError(
        f"Unrecognized tuning spec {spec!r}. Use a preset (e.g. 'double-drop-d+capo2', 'drop-d', 'dadgad', 'eb'), "
        "scientific notes ('D2 A2 D3 G3 B3 D4:2'), or MIDI numbers ('38,45,50,55,59,62:2')."
    )


def resolve_track_tuning_overrides(
    doc: GPDocument,
    specs: Sequence[str],
) -> dict[int, tuple[list[int], int, str]]:
    """Resolve CLI/manifest `--track-tuning` specs against `doc`'s fretted tracks.

    Format: `'<target>:<tuning>[+capo<N>|:<capo>]'` (or `'<tuning>[+capo<N>]'` for all guitars),
    where `<target>` is a 0-based track index (`'0'`, `'1'`), role (`'lead'`, `'rhythm'`,
    `'bass'`, `'guitar'`, `'all-guitars'`), or track-name substring.
    """
    tracks = [t for t in doc.list_tracks() if t.is_fretted]
    if not tracks or not specs:
        return {}

    def _is_bass(t: TrackInfo) -> bool:
        return "bass" in t.instrument_type.lower() or "bass" in t.name.lower() or (bool(t.tuning) and min(t.tuning) < 36)

    guitars = [t for t in tracks if not _is_bass(t)]
    basses = [t for t in tracks if _is_bass(t)]
    resolved: dict[int, tuple[list[int], int, str]] = {}

    for raw in specs:
        s = raw.strip()
        if not s:
            continue
        target_str = "all-guitars"
        body = s
        if ":" in s:
            head, tail = s.split(":", 1)
            head_clean = head.strip().lower()
            # Distinguish `<target>:<spec>` from `<tuning>:<capo>` (where tail is pure integer / `capo=...`)
            is_tuning_capo_only = bool(re.fullmatch(r"(?:capo\s*=?\s*)?\d+", tail.strip(), re.I)) and not head_clean.isdigit()
            if not is_tuning_capo_only:
                target_str = head.strip()
                body = tail.strip()

        tl = target_str.lower()
        matched_tracks: list[TrackInfo] = []
        if tl.isdigit():
            idx = int(tl)
            tr = doc.get_track(idx)
            if not tr.is_fretted:
                raise ValueError(f"Track {idx} ({tr.name!r}) is not a fretted instrument.")
            matched_tracks = [tr]
        elif tl in {"all-guitars", "guitars", "guitar", "gtr"}:
            matched_tracks = list(guitars)
        elif tl in {"all", "all-fretted"}:
            matched_tracks = list(tracks)
        elif tl == "bass":
            matched_tracks = list(basses[:1])
        elif tl in {"lead", "solo"}:
            lead_hits = [t for t in guitars if ("lead" in t.name.lower() or "solo" in t.name.lower()) and "rhythm" not in t.name.lower()]
            matched_tracks = [lead_hits[0]] if lead_hits else ([guitars[0]] if guitars else [])
        elif tl in {"rhythm", "rhy", "acoustic"}:
            rhy_hits = [
                t for t in guitars
                if ("rhythm" in t.name.lower() or "rhy" in t.name.lower() or "acoustic" in t.name.lower()) and "lead" not in t.name.lower()
            ]
            if rhy_hits:
                matched_tracks = [rhy_hits[0]]
            elif len(guitars) >= 2:
                matched_tracks = [guitars[1]]
            elif len(guitars) == 1:
                matched_tracks = [guitars[0]]
        else:
            sub_hits = [t for t in tracks if tl in t.name.lower()]
            if not sub_hits:
                raise ValueError(f"No fretted track matched tuning target {target_str!r} in {[t.name for t in tracks]}.")
            matched_tracks = sub_hits

        if not matched_tracks:
            raise ValueError(f"No fretted track available for tuning override {raw!r}.")

        for tr in matched_tracks:
            pitches, capo_opt, lbl = parse_tuning_spec(
                body,
                num_strings=len(tr.tuning) or 6,
                default_tuning=tr.tuning,
            )
            if len(pitches) != len(tr.tuning):
                raise ValueError(
                    f"Tuning {pitches} ({len(pitches)} strings) does not match Track {tr.track_index} "
                    f"({tr.name!r}, {len(tr.tuning)} strings)."
                )
            eff_capo = tr.capo if capo_opt is None else capo_opt
            if eff_capo < 0 or eff_capo > 14:
                raise ValueError(f"Capo fret {eff_capo} out of valid range 0..14.")
            resolved[tr.track_index] = (pitches, eff_capo, lbl)

    return resolved


def format_tuning(tuning: Sequence[int]) -> str:
    """Format a tuning list (low-to-high MIDI pitches) as note names."""
    if not tuning or all(p == 0 for p in tuning):
        return "Percussion / Unpitched"
    return " ".join(midi_to_note_name(p) for p in tuning)


@dataclass(frozen=True)
class TempoEvent:
    """Tempo automation entry from MasterTrack/Automations."""

    bar_index: int
    position: float
    bpm: float
    beat_unit: int = 2  # 2 = quarter note in GP7/8

    @property
    def quarter_bpm(self) -> float:
        """Convert GP beat-unit tempo to quarter-note BPM."""
        unit_to_quarters = {
            1: 0.5,   # eighth
            2: 1.0,   # quarter
            3: 1.5,   # dotted quarter
            4: 2.0,   # half
            5: 3.0,   # dotted half
        }
        return self.bpm * unit_to_quarters.get(self.beat_unit, 1.0)


@dataclass(frozen=True)
class TrackInfo:
    """Metadata and tuning summary for a single track."""

    track_index: int
    track_id: int
    name: str
    short_name: str
    instrument_type: str
    instrument_name: str
    tuning: list[int]
    capo: int
    fret_count: int
    is_percussion: bool
    note_count: int
    unique_note_count: int
    transpose_octave: int = 0
    transpose_chromatic: int = 0

    @property
    def is_fretted(self) -> bool:
        """True if this track is a pitched fretted instrument (guitar/bass/etc.)."""
        if self.is_percussion or not self.tuning or not any(p > 0 for p in self.tuning):
            return False
        non_fretted_tokens = (
            "saxophone",
            "piano",
            "keyboard",
            "synth",
            "orchestra",
            "brass",
            "woodwind",
            "voice",
            "vocal",
            "choir",
            "organ",
            "flute",
            "trumpet",
            "trombone",
            "clarinet",
            "oboe",
            "violin",
            "viola",
            "cello",
            "accordion",
            "harmonica",
            "harpsichord",
            "clavinet",
            "celesta",
            "marimba",
            "vibraphone",
            "xylophone",
        )
        inst_type_l = self.instrument_type.lower()
        if any(tok in inst_type_l for tok in non_fretted_tokens):
            return False
        name_l = self.name.strip().lower()
        if name_l in {"vocals", "vocal", "lead vocals", "backing vocals", "voice", "lyrics"}:
            return False
        if any(name_l.startswith(pfx) for pfx in ("piano", "synth", "organ", "keyboard")):
            return False
        return True

    @property
    def is_keyboard(self) -> bool:
        """True if this track is a keyboard, piano, organ, or synth instrument."""
        if self.is_percussion or self.is_fretted:
            return False
        keyboard_tokens = (
            "piano",
            "keyboard",
            "synth",
            "organ",
            "harpsichord",
            "clavinet",
            "celesta",
            "accordion",
        )
        inst_l = self.instrument_type.lower()
        name_l = self.name.strip().lower()
        return any(tok in inst_l or tok in name_l for tok in keyboard_tokens)


@dataclass(frozen=True)
class BarInfo:
    """MasterBar metadata for a single measure."""

    bar_index: int
    time_signature: tuple[int, int]
    bar_ids: list[int]

    @property
    def quarter_length(self) -> float:
        num, den = self.time_signature
        return num * (4.0 / den)


@dataclass(frozen=True)
class NoteRecord:
    """A single chronological note occurrence within a track."""

    occurrence_key: tuple[int, int, int, int]  # (bar_index, voice_slot, beat_idx_in_voice, note_idx_in_beat)
    note_id: int
    beat_id: int
    bar_id: int
    voice_id: int
    bar_index: int
    voice_slot: int
    beat_index_in_voice: int
    note_index_in_beat: int
    string_idx: int
    fret: int
    midi: int
    tie_origin: bool = False
    tie_destination: bool = False
    has_bend: bool = False
    bend_semitones: float = 0.0
    slide_flags: int | None = None
    palm_muted: bool = False
    muted: bool = False
    hopo_origin: bool = False
    hopo_destination: bool = False
    vibrato: str | None = None
    accent: int | None = None
    rhythm_ref: int | None = None
    dynamic: str | None = None


@dataclass
class BeatRecord:
    """A chronological beat occurrence within a track voice."""

    bar_index: int
    voice_slot: int
    beat_index_in_voice: int
    bar_id: int
    voice_id: int
    beat_id: int
    rhythm_ref: int | None
    duration_quarters: float
    dynamic: str | None
    notes: list[NoteRecord] = field(default_factory=list)

    @property
    def is_rest(self) -> bool:
        return len(self.notes) == 0


@dataclass(frozen=True)
class FingeringUpdate:
    """Requested (string, fret) relocation for a specific note occurrence."""

    occurrence_key: tuple[int, int, int, int]
    new_string: int
    new_fret: int
    old_string: int | None = None
    old_fret: int | None = None
    midi: int | None = None


@dataclass(frozen=True)
class NotePitchUpdate:
    """Audio-grounded pitch + fingering update for a specific note occurrence."""

    occurrence_key: tuple[int, int, int, int]
    new_midi: int
    new_string: int
    new_fret: int


@dataclass(frozen=True)
class BendInsertion:
    """Audio-grounded bend annotation to add to a specific note occurrence."""

    occurrence_key: tuple[int, int, int, int]
    bend_semitones: float  # 1.0 = half-step (GP value 50.0), 2.0 = full-step (100.0)


@dataclass(frozen=True)
class BarFillNote:
    """Single note to place inside a synthesized bar-fill beat."""

    midi: int
    string_idx: int
    fret: int


@dataclass(frozen=True)
class BarFillBeat:
    """Single beat (note(s) or rest) inside a bar fill."""

    duration_quarters: float
    notes: tuple[BarFillNote, ...] = ()


@dataclass(frozen=True)
class BarFill:
    """Complete replacement beat sequence for an empty bar."""

    bar_index: int
    voice_slot: int = 0
    beats: tuple[BarFillBeat, ...] = ()


def _midi_to_gp_pitch(midi: int) -> tuple[str, str, int]:
    """Convert MIDI number to GP8 `(Step, Accidental, Octave)` tuple (`Octave = midi // 12`)."""
    name = _NOTE_NAMES[midi % 12]
    step = name[0]
    accidental = name[1:] if len(name) > 1 else ""
    octave = midi // 12
    return step, accidental, octave


class GPDocument:
    """In-memory representation of a Guitar Pro 7/8 (.gp) archive."""

    def __init__(
        self,
        source_path: Path | None,
        zip_entries: list[tuple[str, bytes, int]],
        root: etree._Element,
    ) -> None:
        self.source_path = source_path
        self._zip_entries = zip_entries
        self.root = root
        self._reindex()

    def __deepcopy__(self, memo: dict[int, Any]) -> GPDocument:
        """Clone `root` once and reindex so all element lookup maps stay attached to the cloned tree."""
        cloned = GPDocument(
            source_path=self.source_path,
            zip_entries=list(self._zip_entries),
            root=deepcopy(self.root),
        )
        memo[id(self)] = cloned
        return cloned

    @classmethod
    def load(cls, path: str | Path) -> GPDocument:
        """Unpack a `.gp` ZIP archive into memory and parse `Content/score.gpif`."""
        gp_path = Path(path)
        if not gp_path.exists():
            raise FileNotFoundError(f"GP file not found: {gp_path}")

        zip_entries: list[tuple[str, bytes, int]] = []
        gpif_bytes: bytes | None = None

        with zipfile.ZipFile(gp_path, "r") as zf:
            for info in zf.infolist():
                raw = zf.read(info.filename)
                zip_entries.append((info.filename, raw, info.compress_type))
                if info.filename == SCORE_GPIF_PATH:
                    gpif_bytes = raw

        if gpif_bytes is None:
            raise ValueError(f"Archive {gp_path} does not contain {SCORE_GPIF_PATH}")

        parser = etree.XMLParser(remove_blank_text=False, resolve_entities=False)
        root = etree.fromstring(gpif_bytes, parser=parser)
        return cls(source_path=gp_path, zip_entries=zip_entries, root=root)

    def _reindex(self) -> None:
        """Build fast ID lookup maps over GPIF XML collections."""
        self._tracks_by_id: dict[int, etree._Element] = {
            int(el.attrib["id"]): el for el in self.root.findall("Tracks/Track")
        }
        self._bars_by_id: dict[int, etree._Element] = {
            int(el.attrib["id"]): el for el in self.root.findall("Bars/Bar")
        }
        self._voices_by_id: dict[int, etree._Element] = {
            int(el.attrib["id"]): el for el in self.root.findall("Voices/Voice")
        }
        self._beats_by_id: dict[int, etree._Element] = {
            int(el.attrib["id"]): el for el in self.root.findall("Beats/Beat")
        }
        self._notes_by_id: dict[int, etree._Element] = {
            int(el.attrib["id"]): el for el in self.root.findall("Notes/Note")
        }
        self._rhythms_by_id: dict[int, etree._Element] = {
            int(el.attrib["id"]): el for el in self.root.findall("Rhythms/Rhythm")
        }
        self._master_bars_els: list[etree._Element] = self.root.findall("MasterBars/MasterBar")

        mt_tracks = self.root.findtext("MasterTrack/Tracks")
        if mt_tracks and mt_tracks.strip():
            self._track_order: list[int] = [int(tok) for tok in mt_tracks.split()]
        else:
            self._track_order = sorted(self._tracks_by_id.keys())

        self._rhythm_q_cache: dict[int, float] = {}
        self._beats_cache: dict[tuple, list[BeatRecord]] = {}
        self._notes_cache: dict[tuple, list[NoteRecord]] = {}
        self._id_hwm_cache: dict[str, tuple[int, int]] = {}
        self._cache_rev: int = getattr(self, "_cache_rev", 0) + 1

    def next_free_id(self, table_name: str, id_map: dict[int, etree._Element]) -> int:
        """Return `max(id_map) + 1` in O(1) amortized time across sequential allocations."""
        prev = self._id_hwm_cache.get(table_name)
        cur_len = len(id_map)
        if prev is not None and prev[0] == cur_len:
            return prev[1] + 1
        mx = max(id_map.keys(), default=-1)
        self._id_hwm_cache[table_name] = (cur_len, mx)
        return mx + 1

    def record_allocated_id(self, table_name: str, id_map: dict[int, etree._Element], allocated_id: int) -> None:
        """Update O(1) high-water-mark tracker after inserting `allocated_id` into `id_map`."""
        prev = self._id_hwm_cache.get(table_name)
        mx = max(allocated_id, prev[1]) if prev is not None else max(id_map.keys(), default=allocated_id)
        self._id_hwm_cache[table_name] = (len(id_map), mx)

    def invalidate_cache(self) -> None:
        """Invalidate cached per-track BeatRecord / NoteRecord views after in-place XML edits."""
        self._rhythm_q_cache = {}
        self._beats_cache = {}
        self._notes_cache = {}
        self._cache_rev = getattr(self, "_cache_rev", 0) + 1

    @property
    def companion_files(self) -> dict[str, bytes]:
        """Return mapping of all non-score.gpif ZIP entries to their raw bytes."""
        return {
            name: data
            for name, data, _ in self._zip_entries
            if name != SCORE_GPIF_PATH
        }

    @property
    def num_bars(self) -> int:
        return len(self.root.findall("MasterBars/MasterBar"))

    def get_master_bars(self) -> list[BarInfo]:
        """Extract all MasterBars in chronological order."""
        result: list[BarInfo] = []
        for idx, mb in enumerate(self.root.findall("MasterBars/MasterBar")):
            time_text = (mb.findtext("Time") or "4/4").strip()
            parts = time_text.split("/")
            if len(parts) == 2:
                time_sig = (int(parts[0]), int(parts[1]))
            else:
                time_sig = (4, 4)
            bar_ids = [int(tok) for tok in (mb.findtext("Bars") or "").split()]
            result.append(BarInfo(bar_index=idx, time_signature=time_sig, bar_ids=bar_ids))
        return result

    def get_tempo_automations(self) -> list[TempoEvent]:
        """Extract tempo automations from MasterTrack/Automations."""
        events: list[TempoEvent] = []
        for auto in self.root.findall("MasterTrack/Automations/Automation"):
            if (auto.findtext("Type") or "").strip() != "Tempo":
                continue
            bar_idx = int((auto.findtext("Bar") or "0").strip())
            pos = float((auto.findtext("Position") or "0").strip())
            val_tokens = (auto.findtext("Value") or "120 2").split()
            bpm = float(val_tokens[0])
            beat_unit = int(val_tokens[1]) if len(val_tokens) > 1 else 2
            events.append(TempoEvent(bar_index=bar_idx, position=pos, bpm=bpm, beat_unit=beat_unit))
        events.sort(key=lambda e: (e.bar_index, e.position))
        return events

    def _rhythm_quarters(self, rhythm_ref: int | None) -> float:
        if rhythm_ref is None or rhythm_ref not in self._rhythms_by_id:
            return 1.0
        cached_q = self._rhythm_q_cache.get(rhythm_ref)
        if cached_q is not None:
            return cached_q
        r_el = self._rhythms_by_id[rhythm_ref]
        note_val = (r_el.findtext("NoteValue") or "Quarter").strip()
        base = _NOTE_VALUE_QUARTERS.get(note_val, 1.0)
        dot_el = r_el.find("AugmentationDot")
        if dot_el is not None:
            dots = int(dot_el.attrib.get("count", "1"))
            mult = 1.0
            add = 0.5
            for _ in range(dots):
                mult += add
                add *= 0.5
            base *= mult
        tup_el = r_el.find("PrimaryTuplet")
        if tup_el is not None:
            num = int(tup_el.attrib.get("num", "1"))
            den = int(tup_el.attrib.get("den", "1"))
            if num > 0:
                base *= den / num
        self._rhythm_q_cache[rhythm_ref] = base
        return base

    def _parse_track_metadata(self, track_idx: int) -> TrackInfo:
        if track_idx < 0 or track_idx >= len(self._track_order):
            raise IndexError(f"Track index {track_idx} out of range (0..{len(self._track_order) - 1})")
        tid = self._track_order[track_idx]
        tr = self._tracks_by_id[tid]

        name = (tr.findtext("Name") or f"Track {track_idx}").strip()
        short_name = (tr.findtext("ShortName") or "").strip()
        inst_type = (tr.findtext("InstrumentSet/Type") or "").strip()
        inst_name = (tr.findtext("InstrumentSet/Name") or "").strip()

        tuning: list[int] = []
        capo = 0
        fret_count = 24
        for prop in tr.findall(".//Staves/Staff/Properties/Property"):
            pname = prop.attrib.get("name")
            if pname == "Tuning":
                pitches_text = (prop.findtext("Pitches") or "").strip()
                if pitches_text:
                    tuning = [int(tok) for tok in pitches_text.split()]
            elif pname == "CapoFret":
                capo = int((prop.findtext("Fret") or "0").strip())
            elif pname == "FretCount":
                fret_count = int((prop.findtext("Number") or "24").strip())

        is_percussion = (
            inst_type.lower() in {"drumkit", "percussion", "drums"}
            or (len(tuning) > 0 and all(p == 0 for p in tuning))
        )
        transp_oct = int((tr.findtext(".//Transpose/Octave") or "0").strip())
        transp_chr = int((tr.findtext(".//Transpose/Chromatic") or "0").strip())

        # Count occurrences and unique Note IDs
        total_notes = 0
        unique_notes: set[int] = set()
        for mb in self.root.findall("MasterBars/MasterBar"):
            bar_tokens = (mb.findtext("Bars") or "").split()
            if track_idx >= len(bar_tokens):
                continue
            bar_id = int(bar_tokens[track_idx])
            bar_el = self._bars_by_id.get(bar_id)
            if bar_el is None:
                continue
            for vid_tok in (bar_el.findtext("Voices") or "").split():
                vid = int(vid_tok)
                if vid < 0 or vid not in self._voices_by_id:
                    continue
                for bid_tok in (self._voices_by_id[vid].findtext("Beats") or "").split():
                    bid = int(bid_tok)
                    beat_el = self._beats_by_id.get(bid)
                    if beat_el is None:
                        continue
                    for nid_tok in (beat_el.findtext("Notes") or "").split():
                        nid = int(nid_tok)
                        total_notes += 1
                        unique_notes.add(nid)

        return TrackInfo(
            track_index=track_idx,
            track_id=tid,
            name=name,
            short_name=short_name,
            instrument_type=inst_type,
            instrument_name=inst_name,
            tuning=tuning,
            capo=capo,
            fret_count=fret_count,
            is_percussion=is_percussion,
            note_count=total_notes,
            unique_note_count=len(unique_notes),
            transpose_octave=transp_oct,
            transpose_chromatic=transp_chr,
        )

    def list_tracks(self) -> list[TrackInfo]:
        """Return metadata for all tracks in score order."""
        return [self._parse_track_metadata(i) for i in range(len(self._track_order))]

    def get_track(self, track_idx: int) -> TrackInfo:
        """Return metadata for a specific 0-based track index."""
        return self._parse_track_metadata(track_idx)

    def set_track_tuning_and_capo(
        self,
        track_idx: int,
        tuning: Sequence[int],
        capo: int = 0,
        label: str | None = None,
    ) -> None:
        """Update `<Property name='Tuning'>` and `<Property name='CapoFret'>` on `track_idx`."""
        if track_idx < 0 or track_idx >= len(self._track_order):
            raise IndexError(f"Track index {track_idx} out of range")
        tid = self._track_order[track_idx]
        tr = self._tracks_by_id[tid]
        pitches_list = [int(x) for x in tuning]
        eff_label = label if label is not None else tuning_label_for_pitches(pitches_list)
        display_label = "" if eff_label == "Standard" else eff_label

        staves = tr.findall(".//Staves/Staff")
        for staff in staves:
            props = staff.find("Properties")
            if props is None:
                props = etree.SubElement(staff, "Properties")

            capo_prop = props.find("Property[@name='CapoFret']")
            if capo_prop is None:
                capo_prop = etree.SubElement(props, "Property", name="CapoFret")
            fret_el = capo_prop.find("Fret")
            if fret_el is None:
                fret_el = etree.SubElement(capo_prop, "Fret")
            fret_el.text = str(int(capo))

            tuning_prop = props.find("Property[@name='Tuning']")
            if tuning_prop is None:
                tuning_prop = etree.SubElement(props, "Property", name="Tuning")
            p_el = tuning_prop.find("Pitches")
            if p_el is None:
                p_el = etree.SubElement(tuning_prop, "Pitches")
            p_el.text = " ".join(str(x) for x in pitches_list)
            inst_el = tuning_prop.find("Instrument")
            if inst_el is None:
                inst_el = etree.SubElement(tuning_prop, "Instrument")
                inst_el.text = "Bass" if len(pitches_list) <= 5 and min(pitches_list) < 36 else "Guitar"
            lbl_el = tuning_prop.find("Label")
            if lbl_el is None:
                lbl_el = etree.SubElement(tuning_prop, "Label")
            lbl_el.text = display_label
            vis_el = tuning_prop.find("LabelVisible")
            if vis_el is None:
                vis_el = etree.SubElement(tuning_prop, "LabelVisible")
            vis_el.text = "true"

            name_el = props.find("Name")
            if name_el is not None:
                name_el.text = eff_label or "Standard"

        self.invalidate_cache()

    @staticmethod
    def _parse_note_element(
        note_el: etree._Element,
        *,
        occurrence_key: tuple[int, int, int, int],
        note_id: int,
        beat_id: int,
        bar_id: int,
        voice_id: int,
        rhythm_ref: int | None,
        dynamic: str | None,
    ) -> NoteRecord | None:
        props_el = note_el.find("Properties")
        if props_el is None:
            return None

        string_idx: int | None = None
        fret: int | None = None
        midi: int | None = None
        has_bend = False
        bend_vals: list[float] = []
        slide_flags: int | None = None
        palm_muted = False
        muted = False
        hopo_origin = False
        hopo_destination = False

        for prop in props_el.findall("Property"):
            pname = prop.attrib.get("name")
            if pname == "String":
                txt = prop.findtext("String")
                if txt is not None:
                    string_idx = int(txt.strip())
            elif pname == "Fret":
                txt = prop.findtext("Fret")
                if txt is not None:
                    fret = int(txt.strip())
            elif pname == "Midi":
                txt = prop.findtext("Number")
                if txt is not None:
                    midi = int(txt.strip())
            elif pname == "Bended":
                has_bend = prop.find("Enable") is not None
            elif pname in {"BendDestinationValue", "BendMiddleValue"}:
                txt = prop.findtext("Float")
                if txt is not None:
                    try:
                        bend_vals.append(float(txt.strip()))
                    except ValueError:
                        pass
            elif pname == "Slide":
                txt = prop.findtext("Flags")
                if txt is not None:
                    slide_flags = int(txt.strip())
            elif pname == "PalmMuted":
                palm_muted = prop.find("Enable") is not None
            elif pname == "Muted":
                muted = prop.find("Enable") is not None
            elif pname == "HopoOrigin":
                hopo_origin = prop.find("Enable") is not None
            elif pname == "HopoDestination":
                hopo_destination = prop.find("Enable") is not None

        if string_idx is None or fret is None or midi is None:
            return None

        bend_semitones = round(max(bend_vals) / 50.0, 2) if (has_bend and bend_vals) else 0.0

        tie_el = note_el.find("Tie")
        tie_origin = tie_el is not None and tie_el.attrib.get("origin") == "true"
        tie_destination = tie_el is not None and tie_el.attrib.get("destination") == "true"

        vib_el = note_el.find("Vibrato")
        vibrato = vib_el.text.strip() if (vib_el is not None and vib_el.text) else None

        acc_el = note_el.find("Accent")
        accent = int(acc_el.text.strip()) if (acc_el is not None and acc_el.text) else None

        bar_index, voice_slot, beat_idx_in_voice, note_idx_in_beat = occurrence_key
        return NoteRecord(
            occurrence_key=occurrence_key,
            note_id=note_id,
            beat_id=beat_id,
            bar_id=bar_id,
            voice_id=voice_id,
            bar_index=bar_index,
            voice_slot=voice_slot,
            beat_index_in_voice=beat_idx_in_voice,
            note_index_in_beat=note_idx_in_beat,
            string_idx=string_idx,
            fret=fret,
            midi=midi,
            tie_origin=tie_origin,
            tie_destination=tie_destination,
            has_bend=has_bend,
            bend_semitones=bend_semitones,
            slide_flags=slide_flags,
            palm_muted=palm_muted,
            muted=muted,
            hopo_origin=hopo_origin,
            hopo_destination=hopo_destination,
            vibrato=vibrato,
            accent=accent,
            rhythm_ref=rhythm_ref,
            dynamic=dynamic,
        )

    def _get_track_tuning_capo_fast(self, track_idx: int) -> tuple[list[int], int, bool]:
        """Fast O(1) lookup of `(tuning, capo, is_fretted)` for `track_idx` without scanning bars."""
        tid = self._track_order[track_idx]
        tr = self._tracks_by_id[tid]
        name = (tr.findtext("Name") or "").strip()
        inst_type = (tr.findtext("InstrumentSet/Type") or "").strip()
        inst_name = (tr.findtext("InstrumentSet/Name") or "").strip()
        tuning: list[int] = []
        capo = 0
        for prop in tr.findall(".//Staves/Staff/Properties/Property"):
            pname = prop.attrib.get("name")
            if pname == "Tuning":
                pitches_text = (prop.findtext("Pitches") or "").strip()
                if pitches_text:
                    tuning = [int(tok) for tok in pitches_text.split()]
            elif pname == "CapoFret":
                capo = int((prop.findtext("Fret") or "0").strip())
        is_perc = (
            inst_type.lower() in {"drumkit", "percussion", "drums"}
            or (len(tuning) > 0 and all(p == 0 for p in tuning))
        )
        dummy = TrackInfo(
            track_index=track_idx,
            track_id=tid,
            name=name,
            short_name="",
            instrument_type=inst_type,
            instrument_name=inst_name,
            tuning=tuning,
            capo=capo,
            fret_count=24,
            is_percussion=is_perc,
            note_count=0,
            unique_note_count=0,
        )
        return tuning, capo, dummy.is_fretted

    @staticmethod
    def resolve_sounding_midi(
        raw_xml_midi: int,
        string_idx: int,
        fret: int,
        tuning: Sequence[int],
        capo: int,
        *,
        is_fretted: bool = True,
    ) -> int:
        """Resolve true sounding concert MIDI pitch from GP8 XML `<Property name='Midi'>`.

        Native Guitar Pro 7/8 and Songsterr `.gp` exports store `<Property name='Midi'>`
        as the capo-relative pitch `tuning[string_idx] + fret` when `<CapoFret>` is `> 0`,
        while playback (`alphaTab` `realValue`, GP8 RSE) sounds at `tuning[string_idx] + fret + capo`.
        Accepts both native GP8 un-capoed XML and already-sounding XML while preserving
        corrupt values so `verify_tuning_midi_invariance` still flags genuine mismatches.
        """
        if is_fretted and capo > 0 and 0 <= string_idx < len(tuning):
            uncapoed = tuning[string_idx] + fret
            if raw_xml_midi == uncapoed:
                return uncapoed + capo
        return raw_xml_midi

    def _track_cache_signature(
        self,
        track_idx: int,
        mbs: list[etree._Element],
        tuning: Sequence[int] = (),
        capo: int = 0,
    ) -> tuple:
        bar_ids: list[int] = []
        for mb in mbs:
            btoks = (mb.findtext("Bars") or "").split()
            bar_ids.append(int(btoks[track_idx]) if track_idx < len(btoks) else -1)
        return (
            self._cache_rev,
            len(self._track_order),
            len(self._bars_by_id),
            len(self._voices_by_id),
            len(self._beats_by_id),
            len(self._notes_by_id),
            tuple(tuning),
            capo,
            tuple(bar_ids),
        )

    @staticmethod
    def _parse_note_intrinsic(
        note_el: etree._Element,
    ) -> tuple[int, int, int, bool, bool, bool, float, int | None, bool, bool, bool, bool, str | None, int | None] | None:
        props_el = note_el.find("Properties")
        if props_el is None:
            return None

        string_idx: int | None = None
        fret: int | None = None
        midi: int | None = None
        has_bend = False
        bend_vals: list[float] = []
        slide_flags: int | None = None
        palm_muted = False
        muted = False
        hopo_origin = False
        hopo_destination = False

        for prop in props_el.findall("Property"):
            pname = prop.attrib.get("name")
            if pname == "String":
                txt = prop.findtext("String")
                if txt is not None:
                    string_idx = int(txt.strip())
            elif pname == "Fret":
                txt = prop.findtext("Fret")
                if txt is not None:
                    fret = int(txt.strip())
            elif pname == "Midi":
                txt = prop.findtext("Number")
                if txt is not None:
                    midi = int(txt.strip())
            elif pname == "Bended":
                has_bend = prop.find("Enable") is not None
            elif pname in {"BendDestinationValue", "BendMiddleValue"}:
                txt = prop.findtext("Float")
                if txt is not None:
                    try:
                        bend_vals.append(float(txt.strip()))
                    except ValueError:
                        pass
            elif pname == "Slide":
                txt = prop.findtext("Flags")
                if txt is not None:
                    slide_flags = int(txt.strip())
            elif pname == "PalmMuted":
                palm_muted = prop.find("Enable") is not None
            elif pname == "Muted":
                muted = prop.find("Enable") is not None
            elif pname == "HopoOrigin":
                hopo_origin = prop.find("Enable") is not None
            elif pname == "HopoDestination":
                hopo_destination = prop.find("Enable") is not None

        if string_idx is None or fret is None or midi is None:
            return None

        bend_semitones = round(max(bend_vals) / 50.0, 2) if (has_bend and bend_vals) else 0.0
        tie_el = note_el.find("Tie")
        tie_origin = tie_el is not None and tie_el.attrib.get("origin") == "true"
        tie_destination = tie_el is not None and tie_el.attrib.get("destination") == "true"
        vib_el = note_el.find("Vibrato")
        vibrato = vib_el.text.strip() if (vib_el is not None and vib_el.text) else None
        acc_el = note_el.find("Accent")
        accent = int(acc_el.text.strip()) if (acc_el is not None and acc_el.text) else None
        return (
            string_idx,
            fret,
            midi,
            tie_origin,
            tie_destination,
            has_bend,
            bend_semitones,
            slide_flags,
            palm_muted,
            muted,
            hopo_origin,
            hopo_destination,
            vibrato,
            accent,
        )

    def get_track_beats(
        self,
        track_idx: int,
        voice_slot: int | None = None,
        include_rests: bool = False,
    ) -> list[BeatRecord]:
        """Extract chronological BeatRecords for a track."""
        if track_idx < 0 or track_idx >= len(self._track_order):
            raise IndexError(f"Track index {track_idx} out of range")

        mbs = self.root.findall("MasterBars/MasterBar")
        tr_tuning, tr_capo, tr_is_fretted = self._get_track_tuning_capo_fast(track_idx)
        sig = self._track_cache_signature(track_idx, mbs, tuning=tr_tuning, capo=tr_capo)
        cache_key = (track_idx, voice_slot, include_rests, sig)
        cached_beats = self._beats_cache.get(cache_key)
        if cached_beats is not None:
            return list(cached_beats)

        note_intrinsic_memo: dict[int, tuple | None] = {}
        beats_out: list[BeatRecord] = []
        for mb_idx, mb in enumerate(mbs):
            bar_tokens = (mb.findtext("Bars") or "").split()
            if track_idx >= len(bar_tokens):
                continue
            bar_id = int(bar_tokens[track_idx])
            bar_el = self._bars_by_id.get(bar_id)
            if bar_el is None:
                continue

            voice_tokens = (bar_el.findtext("Voices") or "").split()
            for v_slot, vid_tok in enumerate(voice_tokens):
                if voice_slot is not None and v_slot != voice_slot:
                    continue
                vid = int(vid_tok)
                if vid < 0 or vid not in self._voices_by_id:
                    continue
                v_el = self._voices_by_id[vid]
                beat_tokens = (v_el.findtext("Beats") or "").split()
                for b_pos, bid_tok in enumerate(beat_tokens):
                    bid = int(bid_tok)
                    b_el = self._beats_by_id.get(bid)
                    if b_el is None:
                        continue
                    rhythm_el = b_el.find("Rhythm")
                    rhythm_ref = int(rhythm_el.attrib["ref"]) if (rhythm_el is not None and "ref" in rhythm_el.attrib) else None
                    duration_q = self._rhythm_quarters(rhythm_ref)
                    dynamic_txt = b_el.findtext("Dynamic")
                    dynamic = dynamic_txt.strip() if dynamic_txt else None

                    note_records: list[NoteRecord] = []
                    for n_pos, nid_tok in enumerate((b_el.findtext("Notes") or "").split()):
                        nid = int(nid_tok)
                        n_el = self._notes_by_id.get(nid)
                        if n_el is None:
                            continue
                        if nid in note_intrinsic_memo:
                            intr = note_intrinsic_memo[nid]
                        else:
                            intr = self._parse_note_intrinsic(n_el)
                            note_intrinsic_memo[nid] = intr
                        if intr is not None:
                            (
                                string_idx,
                                fret,
                                raw_midi,
                                tie_origin,
                                tie_destination,
                                has_bend,
                                bend_semitones,
                                slide_flags,
                                palm_muted,
                                muted,
                                hopo_origin,
                                hopo_destination,
                                vibrato,
                                accent,
                            ) = intr
                            midi = self.resolve_sounding_midi(
                                raw_midi,
                                string_idx,
                                fret,
                                tr_tuning,
                                tr_capo,
                                is_fretted=tr_is_fretted,
                            )
                            occ = (mb_idx, v_slot, b_pos, n_pos)
                            note_records.append(
                                NoteRecord(
                                    occurrence_key=occ,
                                    note_id=nid,
                                    beat_id=bid,
                                    bar_id=bar_id,
                                    voice_id=vid,
                                    bar_index=mb_idx,
                                    voice_slot=v_slot,
                                    beat_index_in_voice=b_pos,
                                    note_index_in_beat=n_pos,
                                    string_idx=string_idx,
                                    fret=fret,
                                    midi=midi,
                                    tie_origin=tie_origin,
                                    tie_destination=tie_destination,
                                    has_bend=has_bend,
                                    bend_semitones=bend_semitones,
                                    slide_flags=slide_flags,
                                    palm_muted=palm_muted,
                                    muted=muted,
                                    hopo_origin=hopo_origin,
                                    hopo_destination=hopo_destination,
                                    vibrato=vibrato,
                                    accent=accent,
                                    rhythm_ref=rhythm_ref,
                                    dynamic=dynamic,
                                )
                            )

                    if not note_records and not include_rests:
                        continue

                    beats_out.append(
                        BeatRecord(
                            bar_index=mb_idx,
                            voice_slot=v_slot,
                            beat_index_in_voice=b_pos,
                            bar_id=bar_id,
                            voice_id=vid,
                            beat_id=bid,
                            rhythm_ref=rhythm_ref,
                            duration_quarters=duration_q,
                            dynamic=dynamic,
                            notes=note_records,
                        )
                    )
        self._beats_cache[cache_key] = beats_out
        return list(beats_out)

    def get_track_notes(self, track_idx: int) -> list[NoteRecord]:
        """Extract all chronological NoteRecords for a track."""
        if track_idx < 0 or track_idx >= len(self._track_order):
            raise IndexError(f"Track index {track_idx} out of range")
        mbs = self.root.findall("MasterBars/MasterBar")
        tr_tuning, tr_capo, _ = self._get_track_tuning_capo_fast(track_idx)
        sig = self._track_cache_signature(track_idx, mbs, tuning=tr_tuning, capo=tr_capo)
        n_key = (track_idx, sig)
        cached_notes = self._notes_cache.get(n_key)
        if cached_notes is not None:
            return list(cached_notes)
        notes: list[NoteRecord] = []
        for beat in self.get_track_beats(track_idx, include_rests=False):
            notes.extend(beat.notes)
        self._notes_cache[n_key] = notes
        return list(notes)

    def verify_tuning_midi_invariance(self, track_idx: int) -> list[str]:
        """Assert `tuning[string_idx] + fret + capo == midi` for every fretted note.

        Returns a list of violation descriptions (empty list means 100% invariant).
        """
        track = self.get_track(track_idx)
        if not track.is_fretted:
            return []

        violations: list[str] = []
        for note in self.get_track_notes(track_idx):
            if note.string_idx < 0 or note.string_idx >= len(track.tuning):
                violations.append(
                    f"Bar {note.bar_index} note_id={note.note_id}: string_idx={note.string_idx} "
                    f"out of range for {len(track.tuning)}-string tuning"
                )
                continue
            expected_midi = track.tuning[note.string_idx] + note.fret + track.capo
            if expected_midi != note.midi:
                violations.append(
                    f"Bar {note.bar_index} occ={note.occurrence_key} note_id={note.note_id}: "
                    f"tuning[{note.string_idx}]({track.tuning[note.string_idx]}) + fret({note.fret}) "
                    f"+ capo({track.capo}) = {expected_midi} != midi({note.midi})"
                )
        return violations

    def verify_tie_consistency(self, track_idx: int) -> list[str]:
        """Verify that every tied destination note stays on the exact same (string, fret) as its origin."""
        violations: list[str] = []
        beats_by_voice: dict[int, list[BeatRecord]] = defaultdict(list)
        for beat in self.get_track_beats(track_idx, include_rests=True):
            beats_by_voice[beat.voice_slot].append(beat)

        for v_slot, v_beats in beats_by_voice.items():
            prev_origins: dict[int, list[tuple[int, int]]] = {}
            for beat in v_beats:
                cur_origins: dict[int, list[tuple[int, int]]] = defaultdict(list)
                for note in beat.notes:
                    if note.tie_destination:
                        origin_positions = prev_origins.get(note.midi, [])
                        if (note.string_idx, note.fret) not in origin_positions:
                            violations.append(
                                f"Track {track_idx} voice {v_slot} bar {beat.bar_index} "
                                f"occ={note.occurrence_key}: tied note midi={note.midi} at "
                                f"(s={note.string_idx}, f={note.fret}) does not match previous origin {origin_positions}"
                            )
                    if note.tie_origin:
                        cur_origins[note.midi].append((note.string_idx, note.fret))
                prev_origins = dict(cur_origins)
        return violations

    @staticmethod
    def _set_note_string_fret(note_el: etree._Element, string_idx: int, fret: int) -> None:
        s_el = note_el.find("Properties/Property[@name='String']/String")
        f_el = note_el.find("Properties/Property[@name='Fret']/Fret")
        if s_el is None or f_el is None:
            raise ValueError(f"Note id={note_el.attrib.get('id')} is missing String or Fret element")
        s_el.text = str(string_idx)
        f_el.text = str(fret)

    @staticmethod
    def _set_pitch_element(pitch_el: etree._Element, midi: int) -> None:
        step, acc, octave = _midi_to_gp_pitch(midi)
        step_el = pitch_el.find("Step")
        acc_el = pitch_el.find("Accidental")
        oct_el = pitch_el.find("Octave")
        if step_el is None:
            step_el = etree.SubElement(pitch_el, "Step")
        if acc_el is None:
            acc_el = etree.SubElement(pitch_el, "Accidental")
        if oct_el is None:
            oct_el = etree.SubElement(pitch_el, "Octave")
        step_el.text = step
        acc_el.text = acc if acc else None
        oct_el.text = str(octave)

    @classmethod
    def _set_note_pitch(
        cls,
        note_el: etree._Element,
        midi: int,
        string_idx: int,
        fret: int,
        transpose_octave: int = 0,
        transpose_chromatic: int = 0,
        capo: int = 0,
    ) -> None:
        cls._set_note_string_fret(note_el, string_idx, fret)
        xml_midi = midi - max(0, int(capo))
        m_el = note_el.find("Properties/Property[@name='Midi']/Number")
        if m_el is None:
            raise ValueError(f"Note id={note_el.attrib.get('id')} is missing Midi/Number")
        m_el.text = str(xml_midi)

        cp_el = note_el.find("Properties/Property[@name='ConcertPitch']/Pitch")
        if cp_el is not None:
            cls._set_pitch_element(cp_el, xml_midi)

        transposed_midi = xml_midi - (12 * transpose_octave) - transpose_chromatic
        tp_el = note_el.find("Properties/Property[@name='TransposedPitch']/Pitch")
        if tp_el is not None:
            cls._set_pitch_element(tp_el, transposed_midi)

    @staticmethod
    def _set_note_bend(note_el: etree._Element, bend_semitones: float) -> None:
        props_el = note_el.find("Properties")
        if props_el is None:
            props_el = etree.SubElement(note_el, "Properties")

        gp_val = round(bend_semitones * 50.0, 6)
        # Remove any pre-existing bend properties before writing fresh ones
        for prop in list(props_el.findall("Property")):
            if (prop.attrib.get("name") or "").startswith("Bend"):
                props_el.remove(prop)

        def add_prop(name: str, child_tag: str, text: str | None = None) -> None:
            p = etree.SubElement(props_el, "Property", name=name)
            c = etree.SubElement(p, child_tag)
            if text is not None:
                c.text = text

        add_prop("Bended", "Enable")
        add_prop("BendOriginOffset", "Float", "0.000000")
        add_prop("BendOriginValue", "Float", "0.000000")
        add_prop("BendDestinationOffset", "Float", "100.000000")
        add_prop("BendDestinationValue", "Float", f"{gp_val:.6f}")

    def _collect_reference_counts(self) -> tuple[Counter[int], Counter[int], Counter[int]]:
        """Count how many times each Voice, Beat, and Note ID is referenced across the entire score."""
        voice_refs: Counter[int] = Counter()
        beat_refs: Counter[int] = Counter()
        note_refs: Counter[int] = Counter()

        for mb in self.root.findall("MasterBars/MasterBar"):
            for bar_tok in (mb.findtext("Bars") or "").split():
                bar_el = self._bars_by_id.get(int(bar_tok))
                if bar_el is None:
                    continue
                for vid_tok in (bar_el.findtext("Voices") or "").split():
                    vid = int(vid_tok)
                    if vid < 0 or vid not in self._voices_by_id:
                        continue
                    voice_refs[vid] += 1
                    for bid_tok in (self._voices_by_id[vid].findtext("Beats") or "").split():
                        bid = int(bid_tok)
                        beat_el = self._beats_by_id.get(bid)
                        if beat_el is None:
                            continue
                        beat_refs[bid] += 1
                        for nid_tok in (beat_el.findtext("Notes") or "").split():
                            note_refs[int(nid_tok)] += 1
        return voice_refs, beat_refs, note_refs

    def apply_fingering_updates(
        self,
        updates: Iterable[FingeringUpdate] | Mapping[int, tuple[int, int]],
        track_idx: int | None = None,
    ) -> int:
        """Apply `(string, fret)` updates while enforcing MIDI invariance and tie integrity.

        Supports two modes:
        1. Occurrence-level updates (`Iterable[FingeringUpdate]` with `track_idx` specified):
           Safely handles Songsterr's shared `<Beat>` and `<Note>` IDs via copy-on-write
           cloning so relocating a note in one bar never corrupts other bars or tracks.
        2. Direct note-ID updates (`Mapping[int, tuple[int, int]]`):
           Updates `<Note id="...">` directly in place (also pitch-checked if `track_idx`
           is given).

        Returns the number of note occurrences (or note IDs in mapping mode) actually changed.
        """
        if isinstance(updates, Mapping):
            return self._apply_note_id_updates(updates, track_idx=track_idx)

        if track_idx is None:
            raise ValueError("track_idx is required when applying occurrence-level FingeringUpdate items")

        update_list = list(updates)
        if not update_list:
            return 0

        track = self.get_track(track_idx)
        if not track.is_fretted:
            raise ValueError(f"Track {track_idx} ({track.name}) is not a fretted instrument")

        # Map occurrence_key -> (new_string, new_fret)
        occ_updates: dict[tuple[int, int, int, int], tuple[int, int]] = {}
        for u in update_list:
            occ_updates[u.occurrence_key] = (u.new_string, u.new_fret)

        # Validate every requested update against original MIDI pitch BEFORE mutating XML
        current_notes = {n.occurrence_key: n for n in self.get_track_notes(track_idx)}
        actual_changes: dict[tuple[int, int, int, int], tuple[int, int]] = {}

        for occ_key, (new_s, new_f) in occ_updates.items():
            if occ_key not in current_notes:
                raise KeyError(f"Occurrence {occ_key} not found in track {track_idx}")
            note_rec = current_notes[occ_key]
            if new_s < 0 or new_s >= len(track.tuning):
                raise ValueError(f"Invalid string index {new_s} for track {track_idx}")
            if new_f < 0:
                raise ValueError(f"Invalid negative fret {new_f} for occurrence {occ_key}")
            new_midi = track.tuning[new_s] + new_f + track.capo
            if new_midi != note_rec.midi:
                raise ValueError(
                    f"MIDI pitch invariance violated at occ={occ_key}: "
                    f"original midi={note_rec.midi}, requested (s={new_s}, f={new_f}) -> midi={new_midi}"
                )
            if (new_s, new_f) != (note_rec.string_idx, note_rec.fret):
                actual_changes[occ_key] = (new_s, new_f)

        if not actual_changes:
            return 0

        # Group changes by (bar_index, voice_slot, beat_idx_in_voice)
        changes_by_beat: dict[tuple[int, int, int], dict[int, tuple[int, int]]] = defaultdict(dict)
        for (bar_i, v_slot, b_pos, n_pos), sf in actual_changes.items():
            changes_by_beat[(bar_i, v_slot, b_pos)][n_pos] = sf

        voice_refs, beat_refs, _ = self._collect_reference_counts()

        notes_container = self.root.find("Notes")
        beats_container = self.root.find("Beats")
        voices_container = self.root.find("Voices")
        assert notes_container is not None and beats_container is not None and voices_container is not None

        next_note_id = max(self._notes_by_id.keys(), default=-1) + 1
        next_beat_id = max(self._beats_by_id.keys(), default=-1) + 1
        next_voice_id = max(self._voices_by_id.keys(), default=-1) + 1

        # Deduplication caches for cloned nodes
        note_clone_cache: dict[tuple[int, int, int], int] = {}
        beat_clone_cache: dict[tuple[int, tuple[int, ...]], int] = {}

        def get_or_clone_note(orig_nid: int, new_s: int, new_f: int) -> int:
            nonlocal next_note_id
            cache_key = (orig_nid, new_s, new_f)
            if cache_key in note_clone_cache:
                return note_clone_cache[cache_key]
            orig_el = self._notes_by_id[orig_nid]
            cloned = deepcopy(orig_el)
            new_id = next_note_id
            next_note_id += 1
            cloned.attrib["id"] = str(new_id)
            self._set_note_string_fret(cloned, new_s, new_f)
            # Match indentation of siblings
            cloned.tail = orig_el.tail if orig_el.tail is not None else "\n    "
            notes_container.append(cloned)
            self._notes_by_id[new_id] = cloned
            note_clone_cache[cache_key] = new_id
            return new_id

        def get_or_clone_beat(orig_bid: int, new_note_ids: tuple[int, ...]) -> int:
            nonlocal next_beat_id
            cache_key = (orig_bid, new_note_ids)
            if cache_key in beat_clone_cache:
                return beat_clone_cache[cache_key]
            orig_el = self._beats_by_id[orig_bid]
            if beat_refs[orig_bid] == 1:
                notes_el = orig_el.find("Notes")
                if notes_el is not None:
                    notes_el.text = " ".join(str(x) for x in new_note_ids)
                beat_clone_cache[cache_key] = orig_bid
                return orig_bid
            cloned = deepcopy(orig_el)
            new_id = next_beat_id
            next_beat_id += 1
            cloned.attrib["id"] = str(new_id)
            notes_el = cloned.find("Notes")
            if notes_el is None:
                notes_el = etree.SubElement(cloned, "Notes")
            notes_el.text = " ".join(str(x) for x in new_note_ids)
            cloned.tail = orig_el.tail if orig_el.tail is not None else "\n    "
            beats_container.append(cloned)
            self._beats_by_id[new_id] = cloned
            beat_clone_cache[cache_key] = new_id
            return new_id

        # Walk affected master bars and apply CoW updates
        master_bars = self.root.findall("MasterBars/MasterBar")
        affected_voices: dict[tuple[int, int], list[tuple[int, dict[int, tuple[int, int]]]]] = defaultdict(list)
        for (bar_i, v_slot, b_pos), note_map in changes_by_beat.items():
            affected_voices[(bar_i, v_slot)].append((b_pos, note_map))

        for (bar_i, v_slot), beat_edits in affected_voices.items():
            mb = master_bars[bar_i]
            bar_id = int((mb.findtext("Bars") or "").split()[track_idx])
            bar_el = self._bars_by_id[bar_id]
            voice_ids = [int(x) for x in (bar_el.findtext("Voices") or "").split()]
            orig_vid = voice_ids[v_slot]
            v_el = self._voices_by_id[orig_vid]

            # If this Voice is shared across bars, clone it before editing its Beats list
            if voice_refs[orig_vid] > 1:
                cloned_v = deepcopy(v_el)
                new_vid = next_voice_id
                next_voice_id += 1
                cloned_v.attrib["id"] = str(new_vid)
                cloned_v.tail = v_el.tail if v_el.tail is not None else "\n    "
                voices_container.append(cloned_v)
                self._voices_by_id[new_vid] = cloned_v
                voice_refs[orig_vid] -= 1
                voice_refs[new_vid] = 1
                voice_ids[v_slot] = new_vid
                bar_el.find("Voices").text = " ".join(str(x) for x in voice_ids)
                v_el = cloned_v

            beats_el = v_el.find("Beats")
            assert beats_el is not None and beats_el.text is not None
            beat_id_list = [int(x) for x in beats_el.text.split()]

            for b_pos, note_map in beat_edits:
                orig_bid = beat_id_list[b_pos]
                b_el = self._beats_by_id[orig_bid]
                orig_note_ids = [int(x) for x in (b_el.findtext("Notes") or "").split()]
                new_note_ids = list(orig_note_ids)
                for n_pos, (new_s, new_f) in note_map.items():
                    new_note_ids[n_pos] = get_or_clone_note(orig_note_ids[n_pos], new_s, new_f)
                new_bid = get_or_clone_beat(orig_bid, tuple(new_note_ids))
                beat_id_list[b_pos] = new_bid

            beats_el.text = " ".join(str(x) for x in beat_id_list)

        self.invalidate_cache()
        # Post-update invariants
        midi_violations = self.verify_tuning_midi_invariance(track_idx)
        if midi_violations:
            raise RuntimeError(f"Post-update MIDI invariance failed: {midi_violations[:3]}")

        tie_violations = self.verify_tie_consistency(track_idx)
        if tie_violations:
            raise ValueError(f"Fingering updates broke tied notes: {tie_violations[:3]}")

        return len(actual_changes)

    def _apply_note_id_updates(
        self,
        updates: Mapping[int, tuple[int, int]],
        track_idx: int | None = None,
    ) -> int:
        track = self.get_track(track_idx) if track_idx is not None else None
        changed = 0
        for nid, (new_s, new_f) in updates.items():
            if nid not in self._notes_by_id:
                raise KeyError(f"Note id={nid} not found in score.gpif")
            note_el = self._notes_by_id[nid]
            cur_s = int(note_el.findtext("Properties/Property[@name='String']/String"))
            cur_f = int(note_el.findtext("Properties/Property[@name='Fret']/Fret"))
            raw_midi = int(note_el.findtext("Properties/Property[@name='Midi']/Number"))
            if track is not None and track.is_fretted:
                midi = self.resolve_sounding_midi(
                    raw_midi, cur_s, cur_f, track.tuning, track.capo, is_fretted=True
                )
                if new_s < 0 or new_s >= len(track.tuning):
                    raise ValueError(f"Invalid string index {new_s} for track {track_idx}")
                if track.tuning[new_s] + new_f + track.capo != midi:
                    raise ValueError(
                        f"MIDI pitch invariance violated for note_id={nid}: "
                        f"midi={midi} != tuning[{new_s}]+{new_f}+{track.capo}"
                    )
            if (cur_s, cur_f) != (new_s, new_f):
                self._set_note_string_fret(note_el, new_s, new_f)
                changed += 1
        if changed:
            self.invalidate_cache()
        if track_idx is not None:
            tie_violations = self.verify_tie_consistency(track_idx)
            if tie_violations:
                raise ValueError(f"Fingering updates broke tied notes: {tie_violations[:3]}")
        return changed

    def _ensure_unshared_voice(
        self,
        bar_index: int,
        voice_slot: int,
        track_idx: int,
        voice_refs: Counter[int],
    ) -> etree._Element:
        master_bars = self.root.findall("MasterBars/MasterBar")
        mb = master_bars[bar_index]
        bar_id = int((mb.findtext("Bars") or "").split()[track_idx])
        bar_el = self._bars_by_id[bar_id]
        voice_ids = [int(x) for x in (bar_el.findtext("Voices") or "").split()]
        orig_vid = voice_ids[voice_slot]
        v_el = self._voices_by_id[orig_vid]
        if voice_refs[orig_vid] > 1:
            voices_container = self.root.find("Voices")
            assert voices_container is not None
            new_vid = max(self._voices_by_id.keys(), default=-1) + 1
            cloned_v = deepcopy(v_el)
            cloned_v.attrib["id"] = str(new_vid)
            cloned_v.tail = v_el.tail if v_el.tail is not None else "\n    "
            voices_container.append(cloned_v)
            self._voices_by_id[new_vid] = cloned_v
            voice_refs[orig_vid] -= 1
            voice_refs[new_vid] = 1
            voice_ids[voice_slot] = new_vid
            bar_el.find("Voices").text = " ".join(str(x) for x in voice_ids)
            return cloned_v
        return v_el

    def _clone_beat_with_notes(
        self,
        orig_bid: int,
        new_note_ids: list[int],
        beat_refs: Counter[int],
    ) -> int:
        beats_container = self.root.find("Beats")
        assert beats_container is not None
        orig_el = self._beats_by_id[orig_bid]

        def write_notes(beat_el: etree._Element) -> None:
            notes_el = beat_el.find("Notes")
            if new_note_ids:
                if notes_el is None:
                    notes_el = etree.SubElement(beat_el, "Notes")
                notes_el.text = " ".join(str(x) for x in new_note_ids)
            elif notes_el is not None:
                beat_el.remove(notes_el)

        if beat_refs[orig_bid] == 1:
            write_notes(orig_el)
            return orig_bid

        new_bid = max(self._beats_by_id.keys(), default=-1) + 1
        cloned = deepcopy(orig_el)
        cloned.attrib["id"] = str(new_bid)
        write_notes(cloned)
        cloned.tail = orig_el.tail if orig_el.tail is not None else "\n    "
        beats_container.append(cloned)
        self._beats_by_id[new_bid] = cloned
        beat_refs[orig_bid] -= 1
        beat_refs[new_bid] = 1
        return new_bid

    def apply_note_pitch_updates(
        self,
        updates: Iterable[NotePitchUpdate],
        track_idx: int,
    ) -> int:
        """Apply audio-grounded pitch updates `(new_midi, new_string, new_fret)` via CoW cloning."""
        update_list = list(updates)
        if not update_list:
            return 0

        track = self.get_track(track_idx)
        if not track.is_fretted:
            raise ValueError(f"Track {track_idx} ({track.name}) is not a fretted instrument")

        current_notes = {n.occurrence_key: n for n in self.get_track_notes(track_idx)}
        changes_by_beat: dict[tuple[int, int, int], dict[int, NotePitchUpdate]] = defaultdict(dict)
        count = 0

        for u in update_list:
            if u.occurrence_key not in current_notes:
                raise KeyError(f"Occurrence {u.occurrence_key} not found in track {track_idx}")
            if u.new_string < 0 or u.new_string >= len(track.tuning) or u.new_fret < 0:
                raise ValueError(f"Invalid (string={u.new_string}, fret={u.new_fret}) for track {track_idx}")
            if track.tuning[u.new_string] + u.new_fret + track.capo != u.new_midi:
                raise ValueError(
                    f"Inconsistent pitch update at {u.occurrence_key}: "
                    f"tuning[{u.new_string}]+{u.new_fret}+{track.capo} != {u.new_midi}"
                )
            cur = current_notes[u.occurrence_key]
            raw_cur_m_txt = self._notes_by_id[cur.note_id].findtext("Properties/Property[@name='Midi']/Number")
            raw_cur_m = int(raw_cur_m_txt.strip()) if raw_cur_m_txt is not None else cur.midi
            expected_xml_m = u.new_midi - max(0, int(track.capo))
            if (
                (cur.midi, cur.string_idx, cur.fret) != (u.new_midi, u.new_string, u.new_fret)
                or raw_cur_m != expected_xml_m
            ):
                bar_i, v_slot, b_pos, n_pos = u.occurrence_key
                changes_by_beat[(bar_i, v_slot, b_pos)][n_pos] = u
                count += 1

        if count == 0:
            return 0

        voice_refs, beat_refs, _ = self._collect_reference_counts()
        notes_container = self.root.find("Notes")
        assert notes_container is not None
        next_note_id = max(self._notes_by_id.keys(), default=-1) + 1

        affected_voices: dict[tuple[int, int], list[tuple[int, dict[int, NotePitchUpdate]]]] = defaultdict(list)
        for (bar_i, v_slot, b_pos), nmap in changes_by_beat.items():
            affected_voices[(bar_i, v_slot)].append((b_pos, nmap))

        for (bar_i, v_slot), beat_edits in affected_voices.items():
            v_el = self._ensure_unshared_voice(bar_i, v_slot, track_idx, voice_refs)
            beats_el = v_el.find("Beats")
            assert beats_el is not None and beats_el.text is not None
            beat_id_list = [int(x) for x in beats_el.text.split()]

            for b_pos, nmap in beat_edits:
                orig_bid = beat_id_list[b_pos]
                orig_note_ids = [int(x) for x in (self._beats_by_id[orig_bid].findtext("Notes") or "").split()]
                new_note_ids = list(orig_note_ids)
                for n_pos, upd in nmap.items():
                    orig_nid = orig_note_ids[n_pos]
                    orig_n_el = self._notes_by_id[orig_nid]
                    cloned_n = deepcopy(orig_n_el)
                    new_nid = next_note_id
                    next_note_id += 1
                    cloned_n.attrib["id"] = str(new_nid)
                    self._set_note_pitch(
                        cloned_n,
                        upd.new_midi,
                        upd.new_string,
                        upd.new_fret,
                        transpose_octave=track.transpose_octave,
                        transpose_chromatic=track.transpose_chromatic,
                        capo=track.capo,
                    )
                    cloned_n.tail = orig_n_el.tail if orig_n_el.tail is not None else "\n    "
                    notes_container.append(cloned_n)
                    self._notes_by_id[new_nid] = cloned_n
                    new_note_ids[n_pos] = new_nid
                beat_id_list[b_pos] = self._clone_beat_with_notes(orig_bid, new_note_ids, beat_refs)

            beats_el.text = " ".join(str(x) for x in beat_id_list)

        self.invalidate_cache()
        violations = self.verify_tuning_midi_invariance(track_idx)
        if violations:
            raise RuntimeError(f"Post-pitch-update tuning invariant failed: {violations[:3]}")
        return count

    def apply_bend_insertions(
        self,
        insertions: Iterable[BendInsertion],
        track_idx: int,
    ) -> int:
        """Insert audio-grounded `<Property name="Bended">` annotations via CoW cloning."""
        ins_list = list(insertions)
        if not ins_list:
            return 0

        current_notes = {n.occurrence_key: n for n in self.get_track_notes(track_idx)}
        changes_by_beat: dict[tuple[int, int, int], dict[int, BendInsertion]] = defaultdict(dict)
        count = 0

        for ins in ins_list:
            if ins.occurrence_key not in current_notes:
                raise KeyError(f"Occurrence {ins.occurrence_key} not found in track {track_idx}")
            if ins.bend_semitones <= 0:
                raise ValueError(f"bend_semitones must be > 0, got {ins.bend_semitones}")
            bar_i, v_slot, b_pos, n_pos = ins.occurrence_key
            changes_by_beat[(bar_i, v_slot, b_pos)][n_pos] = ins
            count += 1

        voice_refs, beat_refs, _ = self._collect_reference_counts()
        notes_container = self.root.find("Notes")
        assert notes_container is not None
        next_note_id = max(self._notes_by_id.keys(), default=-1) + 1

        affected_voices: dict[tuple[int, int], list[tuple[int, dict[int, BendInsertion]]]] = defaultdict(list)
        for (bar_i, v_slot, b_pos), nmap in changes_by_beat.items():
            affected_voices[(bar_i, v_slot)].append((b_pos, nmap))

        for (bar_i, v_slot), beat_edits in affected_voices.items():
            v_el = self._ensure_unshared_voice(bar_i, v_slot, track_idx, voice_refs)
            beats_el = v_el.find("Beats")
            assert beats_el is not None and beats_el.text is not None
            beat_id_list = [int(x) for x in beats_el.text.split()]

            for b_pos, nmap in beat_edits:
                orig_bid = beat_id_list[b_pos]
                orig_note_ids = [int(x) for x in (self._beats_by_id[orig_bid].findtext("Notes") or "").split()]
                new_note_ids = list(orig_note_ids)
                for n_pos, ins in nmap.items():
                    orig_nid = orig_note_ids[n_pos]
                    orig_n_el = self._notes_by_id[orig_nid]
                    cloned_n = deepcopy(orig_n_el)
                    new_nid = next_note_id
                    next_note_id += 1
                    cloned_n.attrib["id"] = str(new_nid)
                    self._set_note_bend(cloned_n, ins.bend_semitones)
                    cloned_n.tail = orig_n_el.tail if orig_n_el.tail is not None else "\n    "
                    notes_container.append(cloned_n)
                    self._notes_by_id[new_nid] = cloned_n
                    new_note_ids[n_pos] = new_nid
                beat_id_list[b_pos] = self._clone_beat_with_notes(orig_bid, new_note_ids, beat_refs)

            beats_el.text = " ".join(str(x) for x in beat_id_list)

        self.invalidate_cache()
        return count

    def apply_note_deletions(
        self,
        occurrence_keys: Iterable[tuple[int, int, int, int]],
        track_idx: int,
    ) -> int:
        """Delete ghost/hallucinated note occurrences via CoW cloning (empty beats become rests)."""
        keys = list(dict.fromkeys(occurrence_keys))
        if not keys:
            return 0

        current_notes = {n.occurrence_key: n for n in self.get_track_notes(track_idx)}
        deletes_by_beat: dict[tuple[int, int, int], set[int]] = defaultdict(set)
        for key in keys:
            if key not in current_notes:
                raise KeyError(f"Occurrence {key} not found in track {track_idx}")
            bar_i, v_slot, b_pos, n_pos = key
            deletes_by_beat[(bar_i, v_slot, b_pos)].add(n_pos)

        voice_refs, beat_refs, _ = self._collect_reference_counts()
        affected_voices: dict[tuple[int, int], list[tuple[int, set[int]]]] = defaultdict(list)
        for (bar_i, v_slot, b_pos), nset in deletes_by_beat.items():
            affected_voices[(bar_i, v_slot)].append((b_pos, nset))

        deleted = 0
        for (bar_i, v_slot), beat_edits in affected_voices.items():
            v_el = self._ensure_unshared_voice(bar_i, v_slot, track_idx, voice_refs)
            beats_el = v_el.find("Beats")
            assert beats_el is not None and beats_el.text is not None
            beat_id_list = [int(x) for x in beats_el.text.split()]

            for b_pos, nset in beat_edits:
                orig_bid = beat_id_list[b_pos]
                orig_note_ids = [int(x) for x in (self._beats_by_id[orig_bid].findtext("Notes") or "").split()]
                kept_ids = [nid for idx, nid in enumerate(orig_note_ids) if idx not in nset]
                deleted += len(orig_note_ids) - len(kept_ids)
                beat_id_list[b_pos] = self._clone_beat_with_notes(orig_bid, kept_ids, beat_refs)

            beats_el.text = " ".join(str(x) for x in beat_id_list)

        self.invalidate_cache()
        return deleted

    def _get_or_create_rhythm(self, duration_quarters: float) -> int:
        """Find an existing `<Rhythm>` matching `duration_quarters` or create one."""
        for rid, r_el in self._rhythms_by_id.items():
            if abs(self._rhythm_quarters(rid) - duration_quarters) < 1e-4:
                return rid

        # Standard non-tuplet mapping (including double-dotted values and 32nd notes)
        mapping: dict[float, tuple[str, int]] = {
            4.0: ("Whole", 0),
            3.5: ("Half", 2),
            3.0: ("Half", 1),
            2.0: ("Half", 0),
            1.75: ("Quarter", 2),
            1.5: ("Quarter", 1),
            1.0: ("Quarter", 0),
            0.875: ("Eighth", 2),
            0.75: ("Eighth", 1),
            0.5: ("Eighth", 0),
            0.375: ("16th", 1),
            0.25: ("16th", 0),
            0.125: ("32nd", 0),
        }
        closest = min(mapping.keys(), key=lambda k: abs(k - duration_quarters))
        note_val, dots = mapping[closest]

        rhythms_container = self.root.find("Rhythms")
        assert rhythms_container is not None
        new_rid = max(self._rhythms_by_id.keys(), default=-1) + 1
        r_el = etree.SubElement(rhythms_container, "Rhythm", id=str(new_rid))
        nv = etree.SubElement(r_el, "NoteValue")
        nv.text = note_val
        if dots > 0:
            etree.SubElement(r_el, "AugmentationDot", count=str(dots))
        r_el.tail = "\n    "
        self._rhythms_by_id[new_rid] = r_el
        return new_rid

    def apply_bar_fills(
        self,
        bar_fills: Iterable[BarFill],
        track_idx: int,
    ) -> int:
        """Populate empty bars with audio-grounded beats and notes, returning total notes inserted."""
        fills = list(bar_fills)
        if not fills:
            return 0

        track = self.get_track(track_idx)
        if not track.is_fretted:
            raise ValueError(f"Track {track_idx} ({track.name}) is not a fretted instrument")

        voice_refs, _, _ = self._collect_reference_counts()
        notes_container = self.root.find("Notes")
        beats_container = self.root.find("Beats")
        assert notes_container is not None and beats_container is not None

        next_note_id = max(self._notes_by_id.keys(), default=-1) + 1
        next_beat_id = max(self._beats_by_id.keys(), default=-1) + 1
        inserted_notes = 0

        for fill in fills:
            if not fill.beats:
                continue
            v_el = self._ensure_unshared_voice(fill.bar_index, fill.voice_slot, track_idx, voice_refs)
            new_beat_ids: list[int] = []

            for bf_beat in fill.beats:
                rid = self._get_or_create_rhythm(bf_beat.duration_quarters)
                beat_note_ids: list[int] = []

                for n in bf_beat.notes:
                    if n.string_idx < 0 or n.string_idx >= len(track.tuning) or n.fret < 0:
                        raise ValueError(f"Invalid bar-fill note (s={n.string_idx}, f={n.fret})")
                    if track.tuning[n.string_idx] + n.fret + track.capo != n.midi:
                        raise ValueError(
                            f"Bar-fill note MIDI mismatch: tuning[{n.string_idx}]+{n.fret}+{track.capo} != {n.midi}"
                        )
                    nid = next_note_id
                    next_note_id += 1
                    note_el = etree.SubElement(notes_container, "Note", id=str(nid))
                    ia = etree.SubElement(note_el, "InstrumentArticulation")
                    ia.text = "0"
                    props = etree.SubElement(note_el, "Properties")

                    xml_midi = n.midi - max(0, int(track.capo))
                    cp_prop = etree.SubElement(props, "Property", name="ConcertPitch")
                    cp_pitch = etree.SubElement(cp_prop, "Pitch")
                    self._set_pitch_element(cp_pitch, xml_midi)

                    f_prop = etree.SubElement(props, "Property", name="Fret")
                    f_val = etree.SubElement(f_prop, "Fret")
                    f_val.text = str(n.fret)

                    s_prop = etree.SubElement(props, "Property", name="String")
                    s_val = etree.SubElement(s_prop, "String")
                    s_val.text = str(n.string_idx)

                    tp_prop = etree.SubElement(props, "Property", name="TransposedPitch")
                    tp_pitch = etree.SubElement(tp_prop, "Pitch")
                    self._set_pitch_element(
                        tp_pitch,
                        xml_midi - (12 * track.transpose_octave) - track.transpose_chromatic,
                    )

                    m_prop = etree.SubElement(props, "Property", name="Midi")
                    m_val = etree.SubElement(m_prop, "Number")
                    m_val.text = str(xml_midi)

                    note_el.tail = "\n    "
                    self._notes_by_id[nid] = note_el
                    beat_note_ids.append(nid)
                    inserted_notes += 1

                bid = next_beat_id
                next_beat_id += 1
                beat_el = etree.SubElement(beats_container, "Beat", id=str(bid))
                etree.SubElement(beat_el, "Rhythm", ref=str(rid))
                b_props = etree.SubElement(beat_el, "Properties")
                for pname in ("PrimaryPickupVolume", "PrimaryPickupTone"):
                    bp = etree.SubElement(b_props, "Property", name=pname)
                    bf = etree.SubElement(bp, "Float")
                    bf.text = "0.500000"
                dyn = etree.SubElement(beat_el, "Dynamic")
                dyn.text = "F"
                if beat_note_ids:
                    n_el = etree.SubElement(beat_el, "Notes")
                    n_el.text = " ".join(str(x) for x in beat_note_ids)
                beat_el.tail = "\n    "
                self._beats_by_id[bid] = beat_el
                new_beat_ids.append(bid)

            beats_el = v_el.find("Beats")
            if beats_el is None:
                beats_el = etree.SubElement(v_el, "Beats")
            beats_el.text = " ".join(str(x) for x in new_beat_ids)

        self.invalidate_cache()
        violations = self.verify_tuning_midi_invariance(track_idx)
        if violations:
            raise RuntimeError(f"Post-bar-fill tuning invariant failed: {violations[:3]}")
        return inserted_notes

    def detect_halftime_tempo_octave_error(self, max_bpm: float = 110.0) -> bool:
        """Return `True` when Songsterr AI committed a half-time tempo-octave error (e.g. `88 BPM` for `176 BPM`).

        Detects scores written in 4/4 at `<= max_bpm` where the Drum track's snare backbeats
        (MIDI 38/40) land predominantly on the 8th-note off-beats (`0.5, 1.5, 2.5, 3.5` quarters)
        rather than the standard quarter-note backbeats (`1.0, 3.0`), while leaving genuine
        slow/mid-tempo grooves (e.g. `93 BPM` with snares on beats `1.0` and `3.0`) untouched.
        """
        if self.num_bars < 8:
            return False

        tempos = self.get_tempo_automations()
        if not tempos:
            return False
        if any(t.bpm > max_bpm or t.bpm < 45.0 for t in tempos):
            return False

        master_bars = self.get_master_bars()
        if not master_bars or any(abs(mb.quarter_length - 4.0) > 1e-4 for mb in master_bars):
            return False

        drum_indices = [
            t.track_index
            for t in self.list_tracks()
            if "drum" in t.instrument_type.lower() or (bool(t.tuning) and all(v == 0 for v in t.tuning))
        ]
        if not drum_indices:
            return False

        by_bar: dict[int, list[BeatRecord]] = defaultdict(list)
        for bt in self.get_track_beats(drum_indices[0], include_rests=True):
            by_bar[bt.bar_index].append(bt)

        offbeat_snares = 0
        onbeat_snares = 0
        snare_bars = 0
        pure_offbeat_bars = 0
        nonroll_offbeat_snares = 0
        nonroll_backbeat_24_snares = 0
        for bl in by_bar.values():
            q = 0.0
            bar_has_snare = False
            bar_off = 0
            bar_24 = 0
            bar_13 = 0
            bar_snare_total = 0
            for bt in bl:
                for n in bt.notes:
                    pitch = n.fret if n.midi == 0 else n.midi
                    if pitch in (38, 40):
                        bar_has_snare = True
                        bar_snare_total += 1
                        mod = q % 1.0
                        if abs(mod - 0.5) <= 0.04:
                            offbeat_snares += 1
                            bar_off += 1
                        elif mod <= 0.04 or mod >= 0.96:
                            onbeat_snares += 1
                            if (round(q) % 4) in (1, 3):
                                bar_24 += 1
                            else:
                                bar_13 += 1
                q += bt.duration_quarters
            if bar_has_snare:
                snare_bars += 1
                if bar_off >= 2 and bar_24 == 0 and bar_13 == 0:
                    pure_offbeat_bars += 1
                # Exclude dense >=8-hit 16th-note snare build rolls and 4-quarter `[0,1,2,3]`
                # half-time chorus stomps when comparing 8th-offbeat vs true 2-and-4 backbeats.
                is_four_beat_stomp = bar_24 >= 2 and bar_13 >= 2 and bar_off == 0
                if bar_snare_total < 8 and not is_four_beat_stomp:
                    nonroll_offbeat_snares += bar_off
                    nonroll_backbeat_24_snares += bar_24

        if snare_bars < 12 or offbeat_snares < 24:
            return False
        if offbeat_snares >= max(1, onbeat_snares) * 1.6:
            return True
        return (
            pure_offbeat_bars >= 12
            and nonroll_offbeat_snares >= 24
            and nonroll_offbeat_snares >= max(1, nonroll_backbeat_24_snares) * 1.6
        )

    def unhalve_halftime_grid(self) -> tuple[int, int, list[tuple[float, float]]]:
        """Losslessly expand a half-time 4/4 score (`N` bars at `B` BPM -> `2N` bars at `2B` BPM).

        Splits every 4/4 `<MasterBar>` at the `2.0`-quarter midpoint into two 4/4 `<MasterBar>`s,
        doubles every beat's rhythmic value (`16th -> 8th`, `32nd -> 16th`, preserving tuplets and
        dots), splits & ties pitched notes crossing the `2.0`-quarter midpoint (converting midpoint
        overhang on unpitched `drumKit` tracks into trailing rests so percussion hits never double-fire),
        allocates unique `<Bar id>` and `<Voice id>` per measure, and doubles all Tempo automations.

        Returns `(old_bars, new_bars, [(old_bpm, new_bpm), ...])`.
        """
        master_bars_c = self.root.find("MasterBars")
        bars_c = self.root.find("Bars")
        voices_c = self.root.find("Voices")
        beats_c = self.root.find("Beats")
        notes_c = self.root.find("Notes")
        rhythms_c = self.root.find("Rhythms")
        assert (
            master_bars_c is not None
            and bars_c is not None
            and voices_c is not None
            and beats_c is not None
            and notes_c is not None
            and rhythms_c is not None
        )

        orig_mbs = list(master_bars_c.findall("MasterBar"))
        old_num_bars = len(orig_mbs)
        if old_num_bars == 0:
            return 0, 0, []
        for mb_info in self.get_master_bars():
            if abs(mb_info.quarter_length - 4.0) > 1e-4:
                raise ValueError("unhalve_halftime_grid requires 4/4 (4.0-quarter) bars")

        tracks = self.list_tracks()
        is_percussion_track = {
            t.track_index: (
                "drum" in t.instrument_type.lower()
                or (bool(t.tuning) and all(v == 0 for v in t.tuning))
            )
            for t in tracks
        }

        next_bar_id = max(self._bars_by_id.keys(), default=-1) + 1
        next_voice_id = max(self._voices_by_id.keys(), default=-1) + 1
        next_beat_id = max(self._beats_by_id.keys(), default=-1) + 1
        next_note_id = max(self._notes_by_id.keys(), default=-1) + 1
        next_rhythm_id = max(self._rhythms_by_id.keys(), default=-1) + 1

        double_note_val = {
            "64th": "32nd",
            "32nd": "16th",
            "16th": "Eighth",
            "Eighth": "Quarter",
            "Quarter": "Half",
            "Half": "Whole",
        }
        doubled_rhythm_cache: dict[int, int] = {}

        def get_doubled_rhythm_id(orig_rid: int) -> int:
            nonlocal next_rhythm_id
            if orig_rid in doubled_rhythm_cache:
                return doubled_rhythm_cache[orig_rid]
            orig_r = self._rhythms_by_id[orig_rid]
            nv_text = (orig_r.findtext("NoteValue") or "").strip()
            if nv_text in double_note_val and orig_r.find("PrimaryTuplet") is not None:
                cloned_r = deepcopy(orig_r)
                nid = next_rhythm_id
                next_rhythm_id += 1
                cloned_r.attrib["id"] = str(nid)
                nv_el = cloned_r.find("NoteValue")
                assert nv_el is not None
                nv_el.text = double_note_val[nv_text]
                cloned_r.tail = "\n    "
                rhythms_c.append(cloned_r)
                self._rhythms_by_id[nid] = cloned_r
                doubled_rhythm_cache[orig_rid] = nid
                return nid
            if nv_text in double_note_val:
                target_q = 2.0 * self._rhythm_quarters(orig_rid)
                if target_q <= 4.0 + 1e-4:
                    cloned_r = deepcopy(orig_r)
                    nid = next_rhythm_id
                    next_rhythm_id += 1
                    cloned_r.attrib["id"] = str(nid)
                    nv_el = cloned_r.find("NoteValue")
                    assert nv_el is not None
                    nv_el.text = double_note_val[nv_text]
                    cloned_r.tail = "\n    "
                    rhythms_c.append(cloned_r)
                    self._rhythms_by_id[nid] = cloned_r
                    doubled_rhythm_cache[orig_rid] = nid
                    return nid
            rid = self._get_or_create_rhythm(min(4.0, 2.0 * self._rhythm_quarters(orig_rid)))
            doubled_rhythm_cache[orig_rid] = rid
            return rid

        valid_chunks = (4.0, 3.5, 3.0, 2.0, 1.75, 1.5, 1.0, 0.875, 0.75, 0.5, 0.375, 0.25, 0.125)

        def split_quarters(dur_q: float) -> list[float]:
            out: list[float] = []
            rem = round(dur_q, 5)
            while rem > 1e-4:
                ch = next((c for c in valid_chunks if c <= rem + 1e-4), 0.125)
                out.append(ch)
                rem = round(rem - ch, 5)
            return out

        def make_beat_clone(template_beat: etree._Element, rid: int, note_ids: list[int] | None) -> int:
            nonlocal next_beat_id
            bid = next_beat_id
            next_beat_id += 1
            b_el = deepcopy(template_beat)
            b_el.attrib["id"] = str(bid)
            r_el = b_el.find("Rhythm")
            if r_el is None:
                r_el = etree.SubElement(b_el, "Rhythm")
            r_el.attrib["ref"] = str(rid)
            n_el = b_el.find("Notes")
            if note_ids:
                if n_el is None:
                    n_el = etree.SubElement(b_el, "Notes")
                n_el.text = " ".join(str(x) for x in note_ids)
            elif n_el is not None:
                b_el.remove(n_el)
            b_el.tail = "\n    "
            beats_c.append(b_el)
            self._beats_by_id[bid] = b_el
            return bid

        def make_rest_beat(dur_q: float) -> int:
            nonlocal next_beat_id
            rid = self._get_or_create_rhythm(dur_q)
            bid = next_beat_id
            next_beat_id += 1
            b_el = etree.SubElement(beats_c, "Beat", id=str(bid))
            etree.SubElement(b_el, "Rhythm", ref=str(rid))
            dyn = etree.SubElement(b_el, "Dynamic")
            dyn.text = "MF"
            b_el.tail = "\n    "
            self._beats_by_id[bid] = b_el
            return bid

        def split_voice_xml(orig_vid: int, is_perc: bool) -> tuple[int, int]:
            nonlocal next_voice_id, next_note_id
            if orig_vid < 0:
                return -1, -1
            orig_v = self._voices_by_id[orig_vid]
            beat_toks = (orig_v.findtext("Beats") or "").split()
            if not beat_toks:
                va_id = next_voice_id
                vb_id = next_voice_id + 1
                next_voice_id += 2
                for nvid in (va_id, vb_id):
                    nv = deepcopy(orig_v)
                    nv.attrib["id"] = str(nvid)
                    nv.tail = "\n    "
                    voices_c.append(nv)
                    self._voices_by_id[nvid] = nv
                return va_id, vb_id

            beats_a: list[int] = []
            beats_b: list[int] = []
            q = 0.0
            for b_tok in beat_toks:
                orig_bid = int(b_tok)
                orig_b = self._beats_by_id[orig_bid]
                r_el = orig_b.find("Rhythm")
                orig_rid = int(r_el.attrib["ref"]) if (r_el is not None and "ref" in r_el.attrib) else 0
                dq = self._rhythm_quarters(orig_rid)
                q_end = q + dq
                orig_nids = [int(x) for x in (orig_b.findtext("Notes") or "").split()]

                if q_end <= 2.0 + 1e-4:
                    new_rid = get_doubled_rhythm_id(orig_rid)
                    beats_a.append(make_beat_clone(orig_b, new_rid, orig_nids if orig_nids else None))
                elif q >= 2.0 - 1e-4:
                    new_rid = get_doubled_rhythm_id(orig_rid)
                    beats_b.append(make_beat_clone(orig_b, new_rid, orig_nids if orig_nids else None))
                else:
                    # Crosses the 2.0-quarter midpoint -> split into Half-Bar A and Half-Bar B
                    left_chunks = split_quarters(2.0 * (2.0 - q))
                    right_chunks = split_quarters(2.0 * (q_end - 2.0))
                    if not orig_nids:
                        for ch in left_chunks:
                            beats_a.append(make_beat_clone(orig_b, self._get_or_create_rhythm(ch), None))
                        for ch in right_chunks:
                            beats_b.append(make_beat_clone(orig_b, self._get_or_create_rhythm(ch), None))
                    elif is_perc:
                        # Unpitched percussion hits trigger once at q; right overhang becomes rest(s)
                        for ci, ch in enumerate(left_chunks):
                            beats_a.append(
                                make_beat_clone(
                                    orig_b,
                                    self._get_or_create_rhythm(ch),
                                    orig_nids if ci == 0 else None,
                                )
                            )
                        for ch in right_chunks:
                            beats_b.append(make_beat_clone(orig_b, self._get_or_create_rhythm(ch), None))
                    else:
                        all_chunks = [(0, ch) for ch in left_chunks] + [(1, ch) for ch in right_chunks]
                        total_k = len(all_chunks)
                        per_chunk_nids: list[list[int]] = [[] for _ in range(total_k)]
                        for onid in orig_nids:
                            orig_n = self._notes_by_id[onid]
                            orig_tie = orig_n.find("Tie")
                            was_orig = orig_tie is not None and orig_tie.attrib.get("origin") == "true"
                            was_dest = orig_tie is not None and orig_tie.attrib.get("destination") == "true"
                            for ck in range(total_k):
                                cn = deepcopy(orig_n)
                                nnid = next_note_id
                                next_note_id += 1
                                cn.attrib["id"] = str(nnid)
                                c_orig = True if (ck < total_k - 1) else was_orig
                                c_dest = True if (ck > 0) else was_dest
                                t_el = cn.find("Tie")
                                if c_orig or c_dest:
                                    if t_el is None:
                                        t_el = etree.SubElement(cn, "Tie")
                                    t_el.attrib["origin"] = "true" if c_orig else "false"
                                    t_el.attrib["destination"] = "true" if c_dest else "false"
                                elif t_el is not None:
                                    cn.remove(t_el)
                                if ck > 0:
                                    acc = cn.find("Accent")
                                    if acc is not None:
                                        cn.remove(acc)
                                    leg = cn.find("Legato")
                                    if leg is not None and leg.attrib.get("destination") == "true":
                                        leg.attrib["destination"] = "false"
                                if ck < total_k - 1:
                                    leg = cn.find("Legato")
                                    if leg is not None and leg.attrib.get("origin") == "true":
                                        leg.attrib["origin"] = "false"
                                cn.tail = "\n    "
                                notes_c.append(cn)
                                self._notes_by_id[nnid] = cn
                                per_chunk_nids[ck].append(nnid)

                        for ck, (half_idx, ch) in enumerate(all_chunks):
                            nbid = make_beat_clone(orig_b, self._get_or_create_rhythm(ch), per_chunk_nids[ck])
                            if half_idx == 0:
                                beats_a.append(nbid)
                            else:
                                beats_b.append(nbid)
                q = q_end

            if beats_a and not beats_b:
                beats_b.append(make_rest_beat(4.0))
            elif beats_b and not beats_a:
                beats_a.append(make_rest_beat(4.0))

            va_id = next_voice_id
            vb_id = next_voice_id + 1
            next_voice_id += 2
            for nvid, b_list in ((va_id, beats_a), (vb_id, beats_b)):
                nv = etree.SubElement(voices_c, "Voice", id=str(nvid))
                be = etree.SubElement(nv, "Beats")
                be.text = " ".join(str(x) for x in b_list)
                nv.tail = "\n    "
                self._voices_by_id[nvid] = nv
            return va_id, vb_id

        new_mbs: list[etree._Element] = []
        for orig_mb in orig_mbs:
            orig_bar_ids = [int(x) for x in (orig_mb.findtext("Bars") or "").split()]
            bar_ids_a: list[int] = []
            bar_ids_b: list[int] = []

            for t_pos, obar_id in enumerate(orig_bar_ids):
                orig_bar_el = self._bars_by_id[obar_id]
                v_toks = (orig_bar_el.findtext("Voices") or "-1 -1 -1 -1").split()
                vids_a: list[int] = []
                vids_b: list[int] = []
                is_perc = is_percussion_track.get(t_pos, False)
                for v_tok in v_toks:
                    va, vb = split_voice_xml(int(v_tok), is_perc)
                    vids_a.append(va)
                    vids_b.append(vb)

                ba_id = next_bar_id
                bb_id = next_bar_id + 1
                next_bar_id += 2
                for nbid, v_list in ((ba_id, vids_a), (bb_id, vids_b)):
                    nb_el = deepcopy(orig_bar_el)
                    nb_el.attrib["id"] = str(nbid)
                    ve = nb_el.find("Voices")
                    if ve is None:
                        ve = etree.SubElement(nb_el, "Voices")
                    ve.text = " ".join(str(x) for x in v_list)
                    nb_el.tail = "\n    "
                    bars_c.append(nb_el)
                    self._bars_by_id[nbid] = nb_el
                bar_ids_a.append(ba_id)
                bar_ids_b.append(bb_id)

            mb_a = deepcopy(orig_mb)
            mb_b = deepcopy(orig_mb)
            # Keep section labels on Half-Bar A only; split repeat start/end cleanly
            sec_b = mb_b.find("Section")
            if sec_b is not None:
                mb_b.remove(sec_b)
            rep_a = mb_a.find("Repeat")
            if rep_a is not None and rep_a.attrib.get("end") == "true":
                rep_a.attrib["end"] = "false"
            rep_b = mb_b.find("Repeat")
            if rep_b is not None and rep_b.attrib.get("start") == "true":
                rep_b.attrib["start"] = "false"

            mb_a_bars = mb_a.find("Bars")
            mb_b_bars = mb_b.find("Bars")
            assert mb_a_bars is not None and mb_b_bars is not None
            mb_a_bars.text = " ".join(str(x) for x in bar_ids_a)
            mb_b_bars.text = " ".join(str(x) for x in bar_ids_b)
            mb_a.tail = "\n    "
            mb_b.tail = "\n    "
            new_mbs.append(mb_a)
            new_mbs.append(mb_b)

        for old_mb in orig_mbs:
            master_bars_c.remove(old_mb)
        for nmb in new_mbs:
            master_bars_c.append(nmb)

        # Update all <Automation> bar indices/positions and double Tempo BPMs
        tempo_changes: list[tuple[float, float]] = []
        for auto_el in self.root.findall(".//Automations/Automation"):
            bar_el = auto_el.find("Bar")
            pos_el = auto_el.find("Position")
            if bar_el is not None and bar_el.text is not None:
                old_b = int(bar_el.text.strip())
                old_p = float((pos_el.text or "0").strip()) if pos_el is not None else 0.0
                if old_p >= 0.5:
                    new_b = 2 * old_b + 1
                    new_p = max(0.0, 2.0 * (old_p - 0.5))
                else:
                    new_b = 2 * old_b
                    new_p = 2.0 * old_p
                bar_el.text = str(new_b)
                if pos_el is not None:
                    pos_el.text = "0" if abs(new_p) < 1e-6 else f"{new_p:g}"

            if (auto_el.findtext("Type") or "").strip() == "Tempo":
                val_el = auto_el.find("Value")
                if val_el is not None and val_el.text:
                    parts = val_el.text.strip().split()
                    if parts:
                        old_bpm = float(parts[0])
                        unit = parts[1] if len(parts) > 1 else "2"
                        new_bpm = round(2.0 * old_bpm, 3)
                        bpm_str = str(int(new_bpm)) if abs(new_bpm - round(new_bpm)) < 1e-6 else f"{new_bpm:g}"
                        val_el.text = f"{bpm_str} {unit}"
                        tempo_changes.append((old_bpm, new_bpm))

        self._reindex()
        for t in self.list_tracks():
            if t.is_fretted:
                inv = self.verify_tuning_midi_invariance(t.track_index)
                if inv:
                    raise RuntimeError(f"Unhalved track {t.track_index} failed MIDI invariance: {inv[:3]}")
                ties = self.verify_tie_consistency(t.track_index)
                if ties:
                    raise RuntimeError(f"Unhalved track {t.track_index} failed tie consistency: {ties[:3]}")

        return old_num_bars, len(new_mbs), tempo_changes

    def auto_unhalve_halftime_grid(self, max_bpm: float = 110.0) -> tuple[int, int, list[tuple[float, float]]] | None:
        """Detect and automatically fix a half-time tempo-octave error (`88 -> 176 BPM`), or return `None`."""
        if not self.detect_halftime_tempo_octave_error(max_bpm=max_bpm):
            return None
        return self.unhalve_halftime_grid()

    def serialize_gpif(self) -> bytes:
        """Serialize the in-memory GPIF XML tree to UTF-8 bytes."""
        return etree.tostring(
            self.root,
            xml_declaration=True,
            encoding="utf-8",
            pretty_print=False,
        )

    def save(self, output_path: str | Path) -> Path:
        """Repack the updated `Content/score.gpif` and all untouched companion files to a `.gp` ZIP."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gpif_bytes = self.serialize_gpif()

        with zipfile.ZipFile(out_path, "w") as zf:
            for filename, raw_bytes, compress_type in self._zip_entries:
                payload = gpif_bytes if filename == SCORE_GPIF_PATH else raw_bytes
                zf.writestr(filename, payload, compress_type=compress_type)

        return out_path

"""Tests for GPDocument lossless I/O, MIDI invariance, tie preservation, fretboard DP, and ears seams."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import soundfile as sf

from ai_tab_refiner.ears import (
    AuditReport,
    BarAudioFeatures,
    TranscribedNote,
    compare_tab_and_audio_bars,
    extract_youtube_video_id,
    load_bar_windows,
    parse_track_indices,
)
from ai_tab_refiner.fretboard import enumerate_beat_voicings, optimize_track, optimize_tracks
from ai_tab_refiner.gp_io import (
    SCORE_GPIF_PATH,
    BarFill,
    BarFillBeat,
    BarFillNote,
    BendInsertion,
    FingeringUpdate,
    GPDocument,
    NotePitchUpdate,
    NoteRecord,
)
from ai_tab_refiner.merge import (
    TrackMergeSpec,
    merge_stem_tracks,
    parse_append_spec,
    parse_replace_spec,
)
from ai_tab_refiner.refine import (
    RefineConfig,
    apply_refinements,
    propose_refinements,
    write_refine_diff_markdown,
)
from ai_tab_refiner.report import (
    find_hotspot_clusters,
    format_timestamp,
    write_html_report,
    write_markdown_report,
    youtube_timestamp_url,
)
from ai_tab_refiner.stems import prep_moises_stems

def _resolve_workspace_master(filename: str) -> Path:
    ws = Path(__file__).resolve().parents[1] / "workspace"
    cand = ws / "masters" / filename
    return cand if cand.exists() else (ws / filename)


WORKSPACE_GP = _resolve_workspace_master("Aqueous-Triangle-12-13-2026.gp")


@pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
class TestRealGPFile:
    def test_parse_tracks_and_tuning_orientation(self) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        tracks = doc.list_tracks()
        assert len(tracks) == 5
        assert doc.num_bars == 364

        lead = tracks[0]
        assert lead.name == "Lead Guitar"
        assert lead.tuning == [40, 45, 50, 55, 59, 64]  # string 0 = low E2, string 5 = high E4
        assert lead.is_fretted
        assert lead.note_count == 1203

        rhythm = tracks[1]
        assert rhythm.name == "Rhythm Guitar"
        assert rhythm.tuning == [40, 45, 50, 55, 59, 64]
        assert rhythm.note_count == 2752

        bass = tracks[2]
        assert bass.tuning == [28, 33, 38, 43]
        assert bass.is_fretted

        drums = tracks[3]
        assert drums.is_percussion
        assert not drums.is_fretted

        # Verify tuning[string_idx] + fret + capo == midi across all fretted guitar/bass tracks
        for tidx in (0, 1, 2):
            assert doc.verify_tuning_midi_invariance(tidx) == []
            assert doc.verify_tie_consistency(tidx) == []

        tempos = doc.get_tempo_automations()
        assert len(tempos) == 4
        assert tempos[0].bar_index == 0
        assert tempos[0].bpm == 145.0

    def test_lossless_zip_roundtrip_companion_files_byte_identical(self, tmp_path: Path) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        out_gp = tmp_path / "roundtrip.gp"
        doc.save(out_gp)

        with zipfile.ZipFile(WORKSPACE_GP, "r") as z_orig, zipfile.ZipFile(out_gp, "r") as z_new:
            orig_names = [i.filename for i in z_orig.infolist()]
            new_names = [i.filename for i in z_new.infolist()]
            assert new_names == orig_names

            for name in orig_names:
                if name == SCORE_GPIF_PATH:
                    continue
                assert z_new.read(name) == z_orig.read(name), f"Companion file {name} was altered!"

        # Reload saved file and confirm structural equality
        reloaded = GPDocument.load(out_gp)
        assert reloaded.num_bars == doc.num_bars
        assert [t.note_count for t in reloaded.list_tracks()] == [t.note_count for t in doc.list_tracks()]

    @pytest.mark.parametrize("track_idx", [0, 1, 2])
    def test_optimize_preserves_midi_pitches_ties_articulations_and_other_tracks(
        self,
        tmp_path: Path,
        track_idx: int,
    ) -> None:
        orig_doc = GPDocument.load(WORKSPACE_GP)
        orig_notes_by_track = {
            t.track_index: orig_doc.get_track_notes(t.track_index)
            for t in orig_doc.list_tracks()
        }

        doc = GPDocument.load(WORKSPACE_GP)
        res = optimize_track(doc, track_idx)
        assert res.total_notes == len(orig_notes_by_track[track_idx])
        assert res.total_fret_travel_after <= res.total_fret_travel_before

        changed = doc.apply_fingering_updates(res.updates, track_idx=track_idx)
        assert changed == res.relocated_notes

        out_gp = tmp_path / f"optimized_track_{track_idx}.gp"
        doc.save(out_gp)

        # Verify companion files remain byte-for-byte untouched after optimization
        with zipfile.ZipFile(WORKSPACE_GP, "r") as z_orig, zipfile.ZipFile(out_gp, "r") as z_new:
            for info in z_orig.infolist():
                if info.filename != SCORE_GPIF_PATH:
                    assert z_new.read(info.filename) == z_orig.read(info.filename)

        # Reload and verify EVERY invariant
        reloaded = GPDocument.load(out_gp)
        assert reloaded.verify_tuning_midi_invariance(track_idx) == []
        assert reloaded.verify_tie_consistency(track_idx) == []

        opt_notes = reloaded.get_track_notes(track_idx)
        orig_notes = orig_notes_by_track[track_idx]
        assert len(opt_notes) == len(orig_notes)

        # 1. Exact MIDI pitch invariance & articulation preservation per occurrence
        for before, after in zip(orig_notes, opt_notes):
            assert after.occurrence_key == before.occurrence_key
            assert after.midi == before.midi
            assert after.tie_origin == before.tie_origin
            assert after.tie_destination == before.tie_destination
            assert after.has_bend == before.has_bend
            assert after.slide_flags == before.slide_flags
            assert after.palm_muted == before.palm_muted
            assert after.muted == before.muted
            assert after.hopo_origin == before.hopo_origin
            assert after.hopo_destination == before.hopo_destination

        # 2. Every other track must be 100% untouched (no cross-track ID leakage)
        for other_idx, other_orig in orig_notes_by_track.items():
            if other_idx == track_idx:
                continue
            other_after = reloaded.get_track_notes(other_idx)
            assert [(n.string_idx, n.fret, n.midi) for n in other_after] == [
                (n.string_idx, n.fret, n.midi) for n in other_orig
            ]

    def test_pitch_altering_update_is_rejected(self) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        first_note = doc.get_track_notes(0)[0]
        bad_update = FingeringUpdate(
            occurrence_key=first_note.occurrence_key,
            new_string=first_note.string_idx,
            new_fret=first_note.fret + 1,  # alters MIDI pitch by +1 semitone!
        )
        with pytest.raises(ValueError, match="MIDI pitch invariance violated"):
            doc.apply_fingering_updates([bad_update], track_idx=0)

    def test_drum_track_cannot_be_optimized(self) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        with pytest.raises(ValueError, match="not a fretted instrument"):
            optimize_track(doc, 3)

    def test_multitrack_all_fretted_optimize_in_single_gp(self, tmp_path: Path) -> None:
        orig_doc = GPDocument.load(WORKSPACE_GP)
        fretted_indices = [t.track_index for t in orig_doc.list_tracks() if t.is_fretted]
        # Lead Guitar (0), Rhythm Guitar (1), Bass (2) — skips Drums (3) and Vocals (4)
        assert fretted_indices == [0, 1, 2]

        orig_by_track = {
            t.track_index: orig_doc.get_track_notes(t.track_index)
            for t in orig_doc.list_tracks()
        }

        doc = GPDocument.load(WORKSPACE_GP)
        results = optimize_tracks(doc, fretted_indices, apply=True)
        assert [r.track_idx for r in results] == [0, 1, 2]
        assert all(r.total_fret_travel_after <= r.total_fret_travel_before for r in results)

        out_gp = tmp_path / "all_fretted_optimized.gp"
        doc.save(out_gp)

        with zipfile.ZipFile(WORKSPACE_GP, "r") as z_orig, zipfile.ZipFile(out_gp, "r") as z_new:
            for info in z_orig.infolist():
                if info.filename != SCORE_GPIF_PATH:
                    assert z_new.read(info.filename) == z_orig.read(info.filename)

        reloaded = GPDocument.load(out_gp)
        for tidx in fretted_indices:
            assert reloaded.verify_tuning_midi_invariance(tidx) == []
            assert reloaded.verify_tie_consistency(tidx) == []
            assert [n.midi for n in reloaded.get_track_notes(tidx)] == [
                n.midi for n in orig_by_track[tidx]
            ]

        # Drums (3) and Vocals (4) remain 100% untouched
        for non_fretted in (3, 4):
            assert [(n.string_idx, n.fret, n.midi) for n in reloaded.get_track_notes(non_fretted)] == [
                (n.string_idx, n.fret, n.midi) for n in orig_by_track[non_fretted]
            ]


class TestFretboardAndEarsUnits:
    def test_enumerate_voicings_fallback_for_high_fret(self) -> None:
        tuning = [40, 45, 50, 55, 59, 64]
        note_fret_24 = NoteRecord(
            occurrence_key=(0, 0, 0, 0),
            note_id=1,
            beat_id=1,
            bar_id=0,
            voice_id=0,
            bar_index=0,
            voice_slot=0,
            beat_index_in_voice=0,
            note_index_in_beat=0,
            string_idx=5,
            fret=24,
            midi=88,
        )
        voicings, used_fb = enumerate_beat_voicings([note_fret_24], tuning=tuning, max_fret=22)
        assert used_fb is True
        assert voicings == [((5, 24),)]

    def test_sliding_octave_riff_never_uses_inverted_two_string_skip(self) -> None:
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BeatRecord

        tuning = [40, 45, 50, 55, 59, 64]

        def mk_beat(idx: int, pairs: list[tuple[int, int, int]], muted: bool = False) -> BeatRecord:
            notes = [
                NoteRecord(
                    occurrence_key=(0, 0, idx, k),
                    note_id=idx * 10 + k,
                    beat_id=idx,
                    bar_id=0,
                    voice_id=0,
                    bar_index=0,
                    voice_slot=0,
                    beat_index_in_voice=idx,
                    note_index_in_beat=k,
                    string_idx=s,
                    fret=f,
                    midi=m,
                    muted=muted,
                )
                for k, (s, f, m) in enumerate(pairs)
            ]
            return BeatRecord(
                beat_id=idx,
                bar_id=0,
                voice_id=0,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=idx,
                rhythm_ref=0,
                duration_quarters=0.5,
                dynamic="F",
                notes=notes,
            )

        # Classic sliding octave riff with muted dead-note chugs AND a repeated A-octave bar:
        # F#(2/4) -> x -> G#(4/6) -> x -> A(5/7)x8 -> B(7/9) -> G#(4/6) -> F#(2/4)
        beats = [
            mk_beat(0, [(0, 2, 42), (2, 4, 54)]),
            mk_beat(1, [(0, 0, 40), (2, 0, 50)], muted=True),
            mk_beat(2, [(0, 4, 44), (2, 6, 56)]),
            mk_beat(3, [(0, 0, 40), (2, 0, 50)], muted=True),
            *[mk_beat(4 + k, [(0, 5, 45), (2, 7, 57)]) for k in range(8)],
            mk_beat(12, [(0, 7, 47), (2, 9, 59)]),
            mk_beat(13, [(0, 4, 44), (2, 6, 56)]),
            mk_beat(14, [(0, 2, 42), (2, 4, 54)]),
        ]
        assignments, _, _ = _optimize_voice_beats(
            beats, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        by_bid = {b.beat_id: opt_v for b, _, opt_v, _ in assignments}
        # G# octave MUST be (s0:f4, s2:f6) — NEVER inverted 2-skip (s0:f4, s3:f1)!
        assert by_bid[2] == ((0, 4), (2, 6))
        assert by_bid[13] == ((0, 4), (2, 6))
        # Repeated A octaves MUST stay on (0, 5)+(2, 7) — NEVER (1, 0)+(2, 7) or jumping to (1, 0)+(3, 2)!
        for k in range(8):
            assert by_bid[4 + k] == ((0, 5), (2, 7))
        assert by_bid[12] == ((0, 7), (2, 9))
        # Muted dead-note beats stay untouched
        assert by_bid[1] == ((0, 0), (2, 0))
        assert by_bid[3] == ((0, 0), (2, 0))

    def test_close_dyad_prefers_adjacent_strings_over_open_string_skip(self) -> None:
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BeatRecord

        tuning = [40, 45, 50, 55, 59, 64]

        def mk_beat(idx: int, pairs: list[tuple[int, int, int]]) -> BeatRecord:
            notes = [
                NoteRecord(
                    occurrence_key=(0, 0, idx, k),
                    note_id=idx * 10 + k,
                    beat_id=idx,
                    bar_id=0,
                    voice_id=0,
                    bar_index=0,
                    voice_slot=0,
                    beat_index_in_voice=idx,
                    note_index_in_beat=k,
                    string_idx=s,
                    fret=f,
                    midi=m,
                )
                for k, (s, f, m) in enumerate(pairs)
            ]
            return BeatRecord(
                beat_id=idx,
                bar_id=0,
                voice_id=0,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=idx,
                rhythm_ref=0,
                duration_quarters=0.5,
                dynamic="F",
                notes=notes,
            )

        # Mosquito Valley Bar 21 pattern: C3 (s1:f3) -> A#3+E4 tritone (MUST be s3:f3 + s4:f5, NOT s3:f3 + s5:f0!) -> B2 (s1:f2)
        beats = [
            mk_beat(0, [(1, 2, 47)]),
            mk_beat(1, [(3, 2, 57), (4, 4, 63)]),
            mk_beat(2, [(1, 3, 48)]),
            mk_beat(3, [(3, 3, 58), (5, 0, 64)]),  # intentionally fed bad 0/x/3 input!
            mk_beat(4, [(3, 3, 58), (5, 0, 64)]),
            mk_beat(5, [(1, 2, 47)]),
            # G5 power chord (G2 + D3): MUST be s0:f3 + s1:f5, NOT s0:f3 + s2:f0!
            mk_beat(6, [(0, 3, 43), (2, 0, 50)]),
        ]
        assignments, _, _ = _optimize_voice_beats(
            beats, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        by_bid = {b.beat_id: opt_v for b, _, opt_v, _ in assignments}
        assert by_bid[3] == ((3, 3), (4, 5))
        assert by_bid[4] == ((3, 3), (4, 5))
        assert by_bid[6] == ((0, 3), (1, 5))

    def test_arpeggio_traces_adjacent_chord_shape_instead_of_open_string_hop(self) -> None:
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BeatRecord

        tuning = [40, 45, 50, 55, 59, 64]

        def mk_beat(bar: int, idx: int, pairs: list[tuple[int, int, int]]) -> BeatRecord:
            notes = [
                NoteRecord(
                    occurrence_key=(bar, 0, idx, k),
                    note_id=bar * 100 + idx * 10 + k,
                    beat_id=bar * 100 + idx,
                    bar_id=bar,
                    voice_id=bar,
                    bar_index=bar,
                    voice_slot=0,
                    beat_index_in_voice=idx,
                    note_index_in_beat=k,
                    string_idx=s,
                    fret=f,
                    midi=m,
                )
                for k, (s, f, m) in enumerate(pairs)
            ]
            return BeatRecord(
                beat_id=bar * 100 + idx,
                bar_id=bar,
                voice_id=bar,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=idx,
                rhythm_ref=0,
                duration_quarters=0.5,
                dynamic="F",
                notes=notes,
            )

        # Goose Madhuvan Bars 54-59 pattern: repeated D4 (B:3) -> B3 -> F3 (D:3) arpeggio
        # with occasional low G2 (E:3) bass pedal, resolving to G7 chord [D:3, G:4, B:3].
        # Even if raw input placed B3 on open B:0, optimizer must trace G7's grip (G:4)!
        beats = [
            mk_beat(0, 0, [(0, 3, 43)]),          # low G2 bass pedal
            mk_beat(0, 1, [(4, 3, 62)]),          # D4 (B:3)
            mk_beat(0, 2, [(4, 0, 59)]),          # B3 (intentionally fed as B:0!) -> MUST become G:4
            mk_beat(0, 3, [(4, 3, 62)]),          # D4 (B:3)
            mk_beat(1, 0, [(4, 3, 62)]),          # D4
            mk_beat(1, 1, [(4, 0, 59)]),          # B3 -> MUST become G:4
            mk_beat(1, 2, [(2, 3, 53)]),          # F3 (D:3)
            mk_beat(1, 3, [(4, 3, 62)]),          # D4
            mk_beat(2, 0, [(0, 3, 43)]),          # low G2 bass pedal
            mk_beat(2, 1, [(4, 3, 62), (3, 4, 59), (2, 3, 53)]),  # G7 block chord (x-x-3-4-3-x)
        ]
        assignments, _, _ = _optimize_voice_beats(
            beats, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        by_bid = {b.beat_id: opt_v for b, _, opt_v, _ in assignments}
        assert by_bid[2] == ((3, 4),), f"Expected B3 on G:4 to trace G7 chord shape, got {by_bid[2]}"
        assert by_bid[101] == ((3, 4),), f"Expected B3 on G:4 to trace G7 chord shape, got {by_bid[101]}"
        assert sorted(by_bid[201]) == [(2, 3), (3, 4), (4, 3)]

    def test_standalone_arpeggio_without_chord_block_prefers_compact_ringing_grip(self) -> None:
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BeatRecord

        tuning = [40, 45, 50, 55, 59, 64]

        def mk_single(bar: int, bi: int, s: int, f: int, m: int) -> BeatRecord:
            bid = bar * 100 + bi
            n = NoteRecord(
                occurrence_key=(bar, 0, bi, 0),
                note_id=bid,
                beat_id=bid,
                bar_id=bar,
                voice_id=0,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=bi,
                note_index_in_beat=0,
                string_idx=s,
                fret=f,
                midi=m,
            )
            return BeatRecord(
                beat_id=bid,
                bar_id=bar,
                voice_id=0,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=bi,
                duration_quarters=0.25,
                rhythm_ref=0,
                dynamic="F",
                notes=[n],
            )

        # Case 1: Random Company Lead Bars 170-172 pattern — NO 3-note chord block anywhere!
        # Entry at fret 13 (B:13), followed by C6 (60,64,67,69) + Cm6 (63,67,69,72) arpeggio cells,
        # exiting to fret 10 (G:10). Must stay in compact mid-neck box (frets 8-10) with 0 same-string
        # leaps >= 3 st instead of collapsing into B:1 / e:0 / e:3 / e:5 / e:8!
        c6_seq = [60, 64, 67, 69, 67, 64, 60, 64]
        cm6_seq = [63, 67, 69, 72, 69, 67, 63, 67]
        beats = [
            mk_single(0, 0, 4, 13, 72),  # entry anchor at fret 13
            *[mk_single(1, idx, 4, 1, m) if m == 60 else mk_single(1, idx, 5, m - 64, m) if m >= 64 else mk_single(1, idx, 4, m - 59, m) for idx, m in enumerate(c6_seq)],
            *[mk_single(1, 8 + idx, 5, m - 64, m) if m >= 64 else mk_single(1, 8 + idx, 4, m - 59, m) for idx, m in enumerate(cm6_seq)],
            mk_single(2, 0, 3, 10, 65),  # exit anchor at fret 10
        ]
        assignments, _, _ = _optimize_voice_beats(
            beats, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        arp_voicings = [opt_v[0] for _, _, opt_v, _ in assignments[1:-1]]
        arp_midis = c6_seq + cm6_seq
        # Zero open-string hops and zero same-string leaps >= 3 st across both arpeggio cells!
        assert all(f > 0 for _, f in arp_voicings), f"Arpeggio dropped to open string: {arp_voicings}"
        same_str_leaps = [
            (arp_voicings[k], arp_voicings[k + 1])
            for k in range(len(arp_voicings) - 1)
            if arp_voicings[k][0] == arp_voicings[k + 1][0] and abs(arp_midis[k + 1] - arp_midis[k]) >= 3
        ]
        assert same_str_leaps == [], f"Unexpected same-string arpeggio leaps: {same_str_leaps}"
        frets = [f for _, f in arp_voicings]
        assert min(frets) >= 8 and max(frets) <= 10, f"Expected compact frets 8-10 box, got {arp_voicings}"

        # Case 2: Standalone E5 arpeggio (B3-E4-B4 = 59, 64, 71) must hold 1-note-per-string grip
        # (G:4 / B:5 / e:7) instead of bouncing e:7 -> e:0 -> B:0 -> e:7!
        e5_seq = [71, 64, 59, 71, 71, 64, 59, 71]
        e5_beats = [
            mk_single(0, idx, 5 if m >= 64 else 4, m - (64 if m >= 64 else 59), m)
            for idx, m in enumerate(e5_seq)
        ]
        e5_assign, _, _ = _optimize_voice_beats(
            e5_beats, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        e5_sfs = [opt_v[0] for _, _, opt_v, _ in e5_assign]
        assert all(f > 0 for _, f in e5_sfs), f"E5 arpeggio bounced to open strings: {e5_sfs}"
        assert len({s for s, _ in e5_sfs}) == 3, f"Expected 3 distinct strings for E5 arpeggio, got {e5_sfs}"

    def test_bended_note_is_never_placed_on_open_string(self) -> None:
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BeatRecord

        tuning = [40, 45, 50, 55, 59, 64]

        def mk_bend_note(idx: int, s: int, f: int, m: int, bend: float = 1.0) -> BeatRecord:
            n = NoteRecord(
                occurrence_key=(0, 0, idx, 0),
                note_id=idx,
                beat_id=idx,
                bar_id=0,
                voice_id=0,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=idx,
                note_index_in_beat=0,
                string_idx=s,
                fret=f,
                midi=m,
                has_bend=bend > 0.0,
                bend_semitones=bend,
            )
            return BeatRecord(
                beat_id=idx,
                bar_id=0,
                voice_id=0,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=idx,
                rhythm_ref=0,
                duration_quarters=1.0,
                dynamic="F",
                notes=[n],
            )

        # Even if raw input placed a bended B3 (59) on open B string (s4:f0) or E4 (64) on open e (s5:f0),
        # optimizer MUST relocate them to fretted strings (fret >= 1), while keeping a legitimate fret-1 bend valid!
        beats = [
            mk_bend_note(0, 4, 0, 59, bend=1.0),  # B3 bent +1 st -> must not be s4:f0
            mk_bend_note(1, 5, 0, 64, bend=1.0),  # E4 bent +1 st -> must not be s5:f0
            mk_bend_note(2, 4, 1, 60, bend=1.0),  # C4 bent +1 st at fret 1 -> still allowed as candidate
        ]
        for bt in beats:
            voicings, used_fb = enumerate_beat_voicings(bt.notes, tuning=tuning)
            assert not used_fb
            assert all(f >= 1 for v in voicings for _, f in v)
        c4_voicings, _ = enumerate_beat_voicings(beats[2].notes, tuning=tuning)
        assert ((4, 1),) in c4_voicings

        assignments, _, _ = _optimize_voice_beats(
            beats[:2], tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        by_bid = {b.beat_id: opt_v for b, _, opt_v, _ in assignments}
        assert by_bid[0][0][1] >= 1
        assert by_bid[1][0][1] >= 1

        # Gentle fret-1 bend preference: standalone/mid-neck F5 bend prefers B:6 over e:1,
        # while an open-position riff (e:0 -> e:1b -> e:0 -> B:3) keeps genuine e:1b!
        standalone_f5 = [mk_bend_note(10, 5, 1, 65, bend=1.0)]
        sa, _, _ = _optimize_voice_beats(
            standalone_f5, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        assert sa[0][2] == ((4, 6),)

        open_riff = [
            mk_bend_note(20, 5, 0, 64, bend=0.0),  # e:0
            mk_bend_note(21, 5, 1, 65, bend=1.0),  # e:1b (surrounded by open/low frets!)
            mk_bend_note(22, 5, 0, 64, bend=0.0),  # e:0
            mk_bend_note(23, 4, 3, 62, bend=0.0),  # B:3
        ]
        oa, _, _ = _optimize_voice_beats(
            open_riff, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        assert oa[1][2] == ((5, 1),)

    def test_load_bar_windows_sync_map_and_fallback(self, tmp_path: Path) -> None:
        sync_file = tmp_path / "sync_map.json"
        sync_file.write_text(
            json.dumps(
                {
                    "bars": [
                        {"bar_index": 0, "start_sec": 0.42, "end_sec": 2.41},
                        {"bar_index": 1, "start_sec": 2.41, "end_sec": 4.39},
                    ]
                }
            ),
            encoding="utf-8",
        )
        windows = load_bar_windows(sync_file, num_bars=2)
        assert len(windows) == 2
        assert windows[0].start_sec == pytest.approx(0.42)
        assert windows[1].end_sec == pytest.approx(4.39)

        # Constant BPM fallback (120 BPM in 4/4 => 2.0 sec/bar)
        fb = load_bar_windows(None, num_bars=3, default_bpm=120.0)
        assert [(w.bar_index, w.start_sec, w.end_sec) for w in fb] == [
            (0, 0.0, 2.0),
            (1, 2.0, 4.0),
            (2, 4.0, 6.0),
        ]

    def test_compare_tab_and_audio_bars_flags(self) -> None:
        def make_tab_note(bar: int, midi: int) -> NoteRecord:
            return NoteRecord(
                occurrence_key=(bar, 0, 0, 0),
                note_id=0,
                beat_id=0,
                bar_id=bar,
                voice_id=bar,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=0,
                note_index_in_beat=0,
                string_idx=0,
                fret=0,
                midi=midi,
            )

        windows = load_bar_windows(None, num_bars=4, default_bpm=120.0)
        tab_by_bar = {
            0: [make_tab_note(0, 64), make_tab_note(0, 67)],  # E, G (matches audio)
            1: [],                                             # empty tab, active audio
            2: [make_tab_note(2, 64)],                         # active tab, silent audio
            3: [make_tab_note(3, 60)],                         # C vs audio F# -> mismatch
        }
        audio_notes = [
            TranscribedNote(0.1, 0.9, 64, 0.9, False),
            TranscribedNote(1.0, 1.8, 67, 0.8, True),
            TranscribedNote(2.2, 3.0, 69, 0.85, False),
            TranscribedNote(6.1, 7.2, 66, 0.8, False),
        ]
        audits = compare_tab_and_audio_bars(tab_by_bar, audio_notes, windows)
        assert audits[0].jaccard == 1.0 and audits[0].flags == [] and audits[0].audio_has_bends
        assert audits[1].flags == ["empty_tab_active_audio"]
        assert audits[2].flags == ["silent_audio_active_tab"]
        assert audits[3].flags == ["pitch_mismatch"]

    def test_extract_youtube_video_id(self) -> None:
        assert extract_youtube_video_id("https://www.youtube.com/watch?v=ZHXq7d8Jlts") == "ZHXq7d8Jlts"
        assert extract_youtube_video_id("https://youtu.be/ZHXq7d8Jlts?t=12") == "ZHXq7d8Jlts"
        assert extract_youtube_video_id("ZHXq7d8Jlts") == "ZHXq7d8Jlts"
        with pytest.raises(ValueError):
            extract_youtube_video_id("https://example.com/not-youtube")

    def test_parse_track_indices(self) -> None:
        assert parse_track_indices("0") == [0]
        assert parse_track_indices("0,1") == [0, 1]
        assert parse_track_indices(" 1, 0, 1 ") == [1, 0]
        with pytest.raises(ValueError):
            parse_track_indices("")
        with pytest.raises(ValueError):
            parse_track_indices("-1")
        with pytest.raises(ValueError):
            parse_track_indices("abc")

    def test_multitrack_union_and_reports(self, tmp_path: Path) -> None:
        def make_tab_note(bar: int, midi: int) -> NoteRecord:
            return NoteRecord(
                occurrence_key=(bar, 0, 0, 0),
                note_id=0,
                beat_id=0,
                bar_id=bar,
                voice_id=bar,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=0,
                note_index_in_beat=0,
                string_idx=0,
                fret=0,
                midi=midi,
            )

        windows = load_bar_windows(None, num_bars=4, default_bpm=120.0)
        # Bar 0: Lead silent, Rhythm plays E+G -> union matches audio E+G (Jaccard 1.0)
        # Bar 1 & 2: Both empty, audio plays A -> missing cluster
        # Bar 3: Tab plays C, audio plays F# -> pitch mismatch
        tab_union = {
            0: [make_tab_note(0, 64), make_tab_note(0, 67)],
            1: [],
            2: [],
            3: [make_tab_note(3, 60)],
        }
        track_counts = {
            0: {0: 0, 1: 2},
            1: {0: 0, 1: 0},
            2: {0: 0, 1: 0},
            3: {0: 1, 1: 0},
        }
        audio_notes = [
            TranscribedNote(0.1, 0.9, 64, 0.9, False),
            TranscribedNote(1.0, 1.8, 67, 0.85, False),
            TranscribedNote(2.1, 2.9, 69, 0.8, False),
            TranscribedNote(4.1, 4.9, 69, 0.8, False),
            TranscribedNote(6.1, 6.9, 66, 0.85, True),
        ]
        bars = compare_tab_and_audio_bars(
            tab_union,
            audio_notes,
            windows,
            track_note_counts_by_bar=track_counts,
        )
        assert bars[0].jaccard == 1.0 and bars[0].flags == []
        assert bars[0].track_note_counts == {0: 0, 1: 2}
        assert bars[1].flags == ["empty_tab_active_audio"]
        assert bars[3].missing_pitch_classes == ["F#"]
        assert bars[3].extra_pitch_classes == ["C"]

        clusters = find_hotspot_clusters(bars)
        assert len(clusters) == 1
        assert clusters[0].start_bar == 2 and clusters[0].end_bar == 4

        report = AuditReport(
            gp_file="workspace/Aqueous-Triangle-12-13-2026.gp",
            audio_file=".cache/youtube/ZHXq7d8Jlts.wav",
            track_idx=0,
            track_indices=[0, 1],
            track_name="Lead Guitar + Rhythm Guitar",
            track_names=["Lead Guitar", "Rhythm Guitar"],
            youtube_video_id="ZHXq7d8Jlts",
            sync_source="sync_map:test.json",
            num_bars=4,
            mean_jaccard=0.25,
            flagged_count=3,
            flag_counts={"empty_tab_active_audio": 2, "pitch_mismatch": 1},
            bars=bars,
        )

        html_path = write_html_report(report, tmp_path / "review.html")
        md_path = write_markdown_report(report, tmp_path / "review.md")

        html_text = html_path.read_text(encoding="utf-8")
        md_text = md_path.read_text(encoding="utf-8")

        assert "https://www.youtube.com/watch?v=ZHXq7d8Jlts&amp;t=2s" in html_text
        assert "Lead Guitar + Rhythm Guitar" in html_text
        assert "https://www.youtube.com/watch?v=ZHXq7d8Jlts&t=2s" in md_text
        assert format_timestamp(196.4) == "3:16"
        assert youtube_timestamp_url("ZHXq7d8Jlts", 196.9) == "https://www.youtube.com/watch?v=ZHXq7d8Jlts&t=196s"

    def test_waveform_chroma_rms_bend_and_bleed_filtering(self) -> None:
        def mk(bar: int, midi: int, bend: float = 0.0) -> NoteRecord:
            return NoteRecord(
                occurrence_key=(bar, 0, 0, 0),
                note_id=0,
                beat_id=0,
                bar_id=bar,
                voice_id=bar,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=0,
                note_index_in_beat=0,
                string_idx=3,
                fret=4,
                midi=midi,
                has_bend=bend > 0,
                bend_semitones=bend,
            )

        windows = load_bar_windows(None, num_bars=4, default_bpm=120.0)
        # Bar 0: C#4 bent +2 st -> sounds as D#4 (PC 3) -> MUST NOT flag!
        # Bar 1: Empty guitar tab during -28dB bass break -> MUST NOT flag!
        # Bar 2: G#4 (PC 8) with loud C (PC 0) vocal bleed -> MUST NOT flag!
        # Bar 3: E4 (PC 4) while loud pure guitar plays F#4 (PC 6) -> MUST flag!
        tab_by_bar = {
            0: [mk(0, 61, bend=2.0)],
            1: [],
            2: [mk(2, 68)],
            3: [mk(3, 64)],
        }
        c_dsharp = tuple(0.95 if i == 3 else 0.05 for i in range(12))
        c_quiet = tuple(0.90 if i == 4 else 0.05 for i in range(12))
        c_vocal_bleed = tuple(0.65 if i == 0 else (0.55 if i == 8 else 0.05) for i in range(12))
        c_fsharp = tuple(0.92 if i == 6 else 0.05 for i in range(12))

        features = {
            0: BarAudioFeatures(0, c_dsharp, rms_db=-3.0),
            1: BarAudioFeatures(1, c_quiet, rms_db=-28.0),
            2: BarAudioFeatures(2, c_vocal_bleed, rms_db=-8.0, bleed_pcs=frozenset({0})),
            3: BarAudioFeatures(3, c_fsharp, rms_db=-5.0),
        }
        audio_notes = [
            TranscribedNote(0.2, 1.5, 63, 0.70, False),  # D#4 (bent target of Bar 0)
            TranscribedNote(2.2, 3.0, 64, 0.60, False),  # faint bleed during -28dB Bar 1
            TranscribedNote(4.2, 5.2, 72, 0.65, False),  # C5 vocal bleed in Bar 2
            TranscribedNote(6.2, 7.4, 66, 0.80, False),  # F#4 genuine mismatch in Bar 3
        ]
        audits = compare_tab_and_audio_bars(
            tab_by_bar, audio_notes, windows, bar_features=features
        )
        assert audits[0].flags == []
        assert audits[1].flags == []
        assert audits[2].flags == []
        assert audits[3].flags == ["pitch_mismatch"]


@pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
class TestRefineMutationsAndProposals:
    def test_cow_pitch_bend_delete_and_bar_fill_roundtrip(self, tmp_path: Path) -> None:
        orig_doc = GPDocument.load(WORKSPACE_GP)
        orig_rhythm = [(n.string_idx, n.fret, n.midi) for n in orig_doc.get_track_notes(1)]

        doc = GPDocument.load(WORKSPACE_GP)
        lead_notes = doc.get_track_notes(0)
        # Pick a clean non-tied, non-bended note in bar 0
        n0 = next(n for n in lead_notes if n.bar_index == 0 and not n.tie_origin and not n.tie_destination and not n.has_bend)
        n1 = next(n for n in lead_notes if n.bar_index == 0 and n.occurrence_key != n0.occurrence_key and not n.tie_origin and not n.tie_destination and not n.has_bend)

        # 1. Pitch update (+1 semitone -> +1 fret on same string)
        changed_p = doc.apply_note_pitch_updates(
            [NotePitchUpdate(n0.occurrence_key, n0.midi + 1, n0.string_idx, n0.fret + 1)],
            track_idx=0,
        )
        assert changed_p == 1

        # 2. Bend insertion (+2 semitones full-step bend)
        changed_b = doc.apply_bend_insertions(
            [BendInsertion(n1.occurrence_key, bend_semitones=2.0)],
            track_idx=0,
        )
        assert changed_b == 1

        # 3. Bar fill on empty bar 135 (index 134)
        fill = BarFill(
            bar_index=134,
            voice_slot=0,
            beats=(
                BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=64, string_idx=5, fret=0),)),
                BarFillBeat(duration_quarters=1.0, notes=()),
                BarFillBeat(duration_quarters=2.0, notes=(BarFillNote(midi=66, string_idx=5, fret=2),)),
            ),
        )
        inserted = doc.apply_bar_fills([fill], track_idx=0)
        assert inserted == 2

        out_gp = tmp_path / "refined_roundtrip.gp"
        doc.save(out_gp)

        # Companion files remain byte-for-byte identical
        with zipfile.ZipFile(WORKSPACE_GP, "r") as z_orig, zipfile.ZipFile(out_gp, "r") as z_new:
            for info in z_orig.infolist():
                if info.filename != SCORE_GPIF_PATH:
                    assert z_new.read(info.filename) == z_orig.read(info.filename)

        reloaded = GPDocument.load(out_gp)
        assert reloaded.verify_tuning_midi_invariance(0) == []
        assert reloaded.verify_tie_consistency(0) == []

        by_occ = {n.occurrence_key: n for n in reloaded.get_track_notes(0)}
        assert by_occ[n0.occurrence_key].midi == n0.midi + 1
        assert by_occ[n0.occurrence_key].fret == n0.fret + 1
        assert by_occ[n1.occurrence_key].has_bend is True
        assert by_occ[n1.occurrence_key].bend_semitones == pytest.approx(2.0)

        bar135_notes = [n for n in reloaded.get_track_notes(0) if n.bar_index == 134]
        assert [n.midi for n in bar135_notes] == [64, 66]

        # Track 1 (Rhythm Guitar) must be 100% untouched
        assert [(n.string_idx, n.fret, n.midi) for n in reloaded.get_track_notes(1)] == orig_rhythm

    def test_propose_refinements_with_synthetic_audio_evidence(self, tmp_path: Path) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        windows = load_bar_windows(None, num_bars=doc.num_bars, default_bpm=145.0)
        # Pick a sustained (>= 0.25s), non-HOPO, non-bended, non-tied single note in Lead Guitar
        target_note = None
        target_start = 0.0
        for bt in doc.get_track_beats(0, include_rests=True):
            if len(bt.notes) == 1 and bt.duration_quarters >= 1.0:
                n = bt.notes[0]
                if not (n.hopo_origin or n.hopo_destination or n.has_bend or n.tie_origin or n.tie_destination or n.slide_flags):
                    bar_pcs = {x.midi % 12 for x in doc.get_track_notes(0) if x.bar_index == bt.bar_index}
                    if ((n.midi + 1) % 12) not in bar_pcs:
                        target_note = n
                        target_start = windows[bt.bar_index].start_sec
                        break
        assert target_note is not None

        win135 = windows[134]
        # Also include hostile bleed audio on Bar 1's 4h5 HOPO (beat 7: E4 @ 1.46s -> audio D#4)
        # and Bar 2's E4->D#4 ring-out (beat 4: D#4 -> audio E4) to assert guardrails reject them!
        audio_notes = [
            TranscribedNote(1.45, 1.70, 63, 0.90, False),  # Bar 1 4h5 HOPO bleed -> MUST be ignored
            TranscribedNote(2.50, 2.80, 64, 0.90, False),  # Bar 2 E4->D#4 ring-out -> MUST be ignored
            TranscribedNote(target_start, target_start + 0.35, target_note.midi + 1, 0.85, False),
            TranscribedNote(win135.start_sec + 0.05, win135.start_sec + 0.35, 64, 0.75, False),
            TranscribedNote(win135.start_sec + 0.60, win135.start_sec + 0.90, 66, 0.72, False),
        ]

        res = propose_refinements(
            doc,
            target_track=0,
            audio_notes=audio_notes,
            bar_windows=windows,
            context_tracks=[0, 1],
            config=RefineConfig(enable_ghost_deletion=False, enable_bend_insertion=False),
            youtube_video_id="ZHXq7d8Jlts",
        )
        # Guardrails: Bar 0 (1-based Bar 1) and Bar 1 (1-based Bar 2) must NOT be mutated!
        assert not any(c.bar_index in {0, 1} and c.kind == "pitch_correction" for c in res.changes)

        kinds = {c.kind for c in res.changes}
        assert "pitch_correction" in kinds
        assert "missing_bar_fill" in kinds

        counts = apply_refinements(doc, res)
        assert counts["pitch_correction"] >= 1
        assert counts["missing_bar_fill"] >= 2
        assert doc.verify_tuning_midi_invariance(0) == []

        diff_md = write_refine_diff_markdown(res, tmp_path / "diff.md")
        md_text = diff_md.read_text(encoding="utf-8")
        assert "pitch_correction" in md_text
        assert "missing_bar_fill" in md_text
        assert "https://www.youtube.com/watch?v=ZHXq7d8Jlts&t=" in md_text


class TestMoisesStemPrepAndMerge:
    def test_prep_moises_stems_mixes_drums_and_creates_mp4(self, tmp_path: Path) -> None:
        sr = 44100
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        lead = np.stack([0.4 * np.sin(2 * np.pi * 440 * t), 0.4 * np.sin(2 * np.pi * 440 * t)], axis=1)
        drums = np.stack([0.3 * np.sin(2 * np.pi * 100 * t), 0.3 * np.sin(2 * np.pi * 100 * t)], axis=1)

        in_dir = tmp_path / "moises"
        in_dir.mkdir()
        sf.write(str(in_dir / "lead_guitar.wav"), lead, sr)
        sf.write(str(in_dir / "drums.wav"), drums, sr)

        manifest = prep_moises_stems(in_dir, output_dir=tmp_path / "out", drums_gain_db=-6.0)
        assert len(manifest.assets) == 1
        asset = manifest.assets[0]
        assert asset.part == "lead"
        assert asset.drum_anchored is True
        assert asset.solo_wav is not None and Path(asset.solo_wav).exists()
        assert Path(asset.anchored_wav).exists()
        assert Path(asset.youtube_mp4).exists() and Path(asset.youtube_mp4).stat().st_size > 1000
        assert (tmp_path / "out" / "stems_manifest.json").exists()

        # Verify Moises 6-stem filenames with underscores in song title & YouTube video ID + Other/Vocals
        from ai_tab_refiner.stems import discover_moises_stems

        six_dir = tmp_path / "king-gizzard-float-along"
        six_dir.mkdir()
        for stem_part in ("Bass", "Drums", "Lead Guitars", "Other", "Rhythm Guitars", "Vocals"):
            sf.write(
                str(six_dir / f"Float Along _ Fill Your Lungs - VXQGIp_rMds - 48kHz-{stem_part}-D major-143bpm.wav"),
                drums[:4410],
                sr,
            )
        p_map, d_wav, is_mixed = discover_moises_stems(six_dir)
        assert is_mixed is False
        assert d_wav is not None and "48kHz-Drums-" in d_wav.name
        assert set(p_map.keys()) == {"bass", "lead", "rhythm"}

    def test_parse_replace_and_append_specs_windows_paths(self) -> None:
        r1 = parse_replace_spec(r"0=C:\tmp\lead.gp:1")
        assert r1.target_track_idx == 0 and r1.source_track_idx == 1 and str(r1.source_gp) == r"C:\tmp\lead.gp"
        r2 = parse_replace_spec(r"1=workspace\rhythm.gp")
        assert r2.target_track_idx == 1 and r2.source_track_idx is None
        a1 = parse_append_spec(r"C:\tmp\bass.gp")
        assert a1.target_track_idx is None and a1.source_track_idx is None

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_merge_exact_transplant_and_regrid_roundtrip(self, tmp_path: Path) -> None:
        # Build a modified source GP where Track 0 has a distinct pitch in bar 0
        src_doc = GPDocument.load(WORKSPACE_GP)
        first = src_doc.get_track_notes(0)[0]
        src_doc.apply_note_pitch_updates(
            [NotePitchUpdate(first.occurrence_key, first.midi + 2, first.string_idx, first.fret + 2)],
            track_idx=0,
        )
        src_gp = tmp_path / "lead_stem.gp"
        src_doc.save(src_gp)

        # 1. Exact transplant (matching grid): replace Track 0, preserve companion files & other tracks
        merged, res = merge_stem_tracks(
            WORKSPACE_GP,
            [TrackMergeSpec(source_gp=src_gp, source_track_idx=0, target_track_idx=0)],
        )
        assert res.tracks[0].mode == "exact_transplant"
        out_exact = tmp_path / "merged_exact.gp"
        merged.save(out_exact)

        with zipfile.ZipFile(WORKSPACE_GP, "r") as z_orig, zipfile.ZipFile(out_exact, "r") as z_new:
            for info in z_orig.infolist():
                if info.filename != SCORE_GPIF_PATH:
                    assert z_new.read(info.filename) == z_orig.read(info.filename)

        reloaded = GPDocument.load(out_exact)
        assert reloaded.verify_tuning_midi_invariance(0) == []
        assert reloaded.verify_tie_consistency(0) == []
        assert reloaded.get_track_notes(0)[0].midi == first.midi + 2

        # 2. Forced audio_regrid mode: projects notes onto master grid with 100% MIDI invariance
        regridded, res_rg = merge_stem_tracks(
            WORKSPACE_GP,
            [TrackMergeSpec(source_gp=src_gp, source_track_idx=0, target_track_idx=0)],
            force_regrid=True,
        )
        assert res_rg.tracks[0].mode == "audio_regrid"
        out_rg = tmp_path / "merged_regrid.gp"
        regridded.save(out_rg)
        reloaded_rg = GPDocument.load(out_rg)
        assert reloaded_rg.verify_tuning_midi_invariance(0) == []
        assert reloaded_rg.verify_tie_consistency(0) == []
        assert reloaded_rg.num_bars == 364
        assert len(reloaded_rg.get_track_notes(0)) > 1000

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_bar_mapped_transplant_allocates_unique_bars_and_sanitizes_ties(self, tmp_path: Path) -> None:
        from ai_tab_refiner.merge import _exact_transplant_track

        master = GPDocument.load(WORKSPACE_GP)
        src = GPDocument.load(WORKSPACE_GP)
        # Non-consecutive bar map that intentionally repeats bar 10 and jumps over bar boundaries
        bar_map = {i: (10 if i in (10, 11, 12) else i) for i in range(master.num_bars)}
        _exact_transplant_track(master, 0, src, 0, bar_index_map=bar_map)
        out_gp = tmp_path / "bar_mapped.gp"
        master.save(out_gp)

        reloaded = GPDocument.load(out_gp)
        assert reloaded.verify_tuning_midi_invariance(0) == []
        assert reloaded.verify_tie_consistency(0) == []

        # Every MasterBar must point to a distinct <Bar id> for track 0 (required by alphaTab)
        mbs = reloaded.root.findall("MasterBars/MasterBar")
        track0_bar_ids = [int((mb.findtext("Bars") or "").split()[0]) for mb in mbs]
        assert len(track0_bar_ids) == len(set(track0_bar_ids))

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_bend_insertion_skips_bass_track(self) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        windows = load_bar_windows(None, num_bars=doc.num_bars, default_bpm=145.0)
        # Synthesize a gliding low-frequency sine (F#1 -> G#1) on Bass track 2
        sr = 22050
        t = np.linspace(0, 4.0, 4 * sr, endpoint=False, dtype=np.float32)
        freq = np.linspace(46.25, 51.91, len(t), dtype=np.float32)
        y = 0.5 * np.sin(2 * np.pi * np.cumsum(freq) / sr)
        res = propose_refinements(
            doc,
            target_track=2,
            audio_notes=[],
            bar_windows=windows,
            audio_mono=y,
            sample_rate=sr,
            config=RefineConfig(
                enable_pitch_correction=False,
                enable_ghost_deletion=False,
                enable_bar_fills=False,
                enable_bend_insertion=True,
            ),
        )
        assert res.bend_insertions == []

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_condense_guitar_layers_folds_non_overlapping_and_preserves_articulations(self, tmp_path: Path) -> None:
        from ai_tab_refiner.merge import condense_guitar_layers

        orig_master = GPDocument.load(WORKSPACE_GP)
        # Create a secondary track (Track 5) copied from Track 0, but strip HOPOs on Bar 0
        # and clear Track 0 on Bar 0 so condense must fold Track 5 -> Track 0 and restore HOPOs!
        extra_src = GPDocument.load(WORKSPACE_GP)
        for n_el in extra_src.root.findall("Notes/Note"):
            for prop in list(n_el.findall("Properties/Property")):
                if prop.attrib.get("name") in ("HopoOrigin", "HopoDestination"):
                    n_el.find("Properties").remove(prop)
        extra_gp = tmp_path / "extra_layer.gp"
        extra_src.save(extra_gp)

        merged, _ = merge_stem_tracks(
            WORKSPACE_GP,
            [TrackMergeSpec(source_gp=extra_gp, source_track_idx=0, target_track_idx=None, track_name="Extra Guitar")],
        )
        assert len(merged.list_tracks()) == 6

        # Make Track 0 empty on Bar 0 (copy an empty bar from Track 1 Bar 0)
        mb0 = merged.root.findall("MasterBars/MasterBar")[0]
        bars_el = mb0.find("Bars")
        b_ids = bars_el.text.split()
        # Allocate a fresh empty bar for Track 0 Bar 0 by pointing it to a clone of Track 1 Bar 0
        b_ids[0] = b_ids[1]
        bars_el.text = " ".join(b_ids)
        merged._reindex()
        assert [n for n in merged.get_track_notes(0) if n.bar_index == 0] == []

        crep = condense_guitar_layers(
            merged,
            lead_track_idx=0,
            rhythm_track_idx=1,
            extra_track_indices=[5],
            original_master_doc=orig_master,
            preserve_master_articulations=True,
        )
        assert len(merged.list_tracks()) == 5
        assert crep.folded_to_lead_bars >= 1
        assert crep.dropped_duplicate_bars >= 1
        assert crep.preserved_master_articulation_bars >= 1

        out_gp = tmp_path / "condensed.gp"
        merged.save(out_gp)
        reloaded = GPDocument.load(out_gp)
        assert len(reloaded.list_tracks()) == 5
        assert reloaded.verify_tuning_midi_invariance(0) == []
        assert reloaded.verify_tie_consistency(0) == []
        assert reloaded.verify_tuning_midi_invariance(1) == []
        assert reloaded.verify_tie_consistency(1) == []
        # Bar 0 on Track 0 must have its original 4h5 HOPO restored!
        bar0_notes = [n for n in reloaded.get_track_notes(0) if n.bar_index == 0]
        assert any(n.hopo_origin for n in bar0_notes)
        assert any(n.hopo_destination for n in bar0_notes)

    def test_score_audit_report_prefers_higher_accuracy_candidate(self) -> None:
        from ai_tab_refiner.ears import BarAudit
        from ai_tab_refiner.merge import score_audit_report

        good_bars = [
            BarAudit(
                bar_index=i, start_sec=float(i), end_sec=float(i + 1),
                tab_note_count=4, audio_note_count=4,
                tab_pitch_classes=["B"], audio_pitch_classes=["B"],
                jaccard=0.90, audio_has_bends=False, flags=[], chroma_sim=0.92,
            )
            for i in range(10)
        ]
        weaker_bars = list(good_bars[:8]) + [
            BarAudit(
                bar_index=i, start_sec=float(i), end_sec=float(i + 1),
                tab_note_count=4, audio_note_count=4,
                tab_pitch_classes=["C"], audio_pitch_classes=["B"],
                jaccard=0.20, audio_has_bends=False, flags=["pitch_mismatch"], chroma_sim=0.40,
            )
            for i in (8, 9)
        ]
        rep_good = AuditReport(
            gp_file="a.gp", audio_file="b.wav", track_idx=2, track_indices=[2],
            track_name="Bass", track_names=["Bass"], youtube_video_id=None, sync_source="sync",
            num_bars=10, mean_jaccard=0.90, flagged_count=0, flag_counts={}, bars=good_bars,
        )
        rep_weak = AuditReport(
            gp_file="a.gp", audio_file="b.wav", track_idx=2, track_indices=[2],
            track_name="Bass", track_names=["Bass"], youtube_video_id=None, sync_source="sync",
            num_bars=10, mean_jaccard=0.76, flagged_count=2, flag_counts={"pitch_mismatch": 2}, bars=weaker_bars,
        )
        assert score_audit_report(rep_good) > score_audit_report(rep_weak)

    def test_is_fretted_excludes_gp8_camelcase_piano_organ_and_synth_types(self) -> None:
        from ai_tab_refiner.gp_io import TrackInfo

        guitar_tuning = [40, 45, 50, 55, 59, 64]
        for name, inst_type in [
            ("Piano (Upper Staff)", "acousticPiano"),
            ("Piano (Lower Staff)", "electricPiano"),
            ("Synth", "electricOrgan"),
            ("Synth", "leadSynthesizer"),
            ("Vocals", "saxophone"),
        ]:
            t = TrackInfo(
                track_index=0,
                track_id=0,
                name=name,
                short_name=name[:4],
                instrument_type=inst_type,
                instrument_name=name,
                tuning=guitar_tuning,
                capo=0,
                fret_count=24,
                is_percussion=False,
                note_count=100,
                unique_note_count=50,
            )
            assert not t.is_fretted, f"{name} ({inst_type}) should not be fretted"

        for name, inst_type in [
            ("Lead Guitar", "electricGuitar"),
            ("Rhythm Guitar", "steelGuitar"),
            ("Electric Bass (finger)", "electricBass"),
        ]:
            t = TrackInfo(
                track_index=0,
                track_id=0,
                name=name,
                short_name=name[:4],
                instrument_type=inst_type,
                instrument_name=name,
                tuning=guitar_tuning,
                capo=0,
                fret_count=24,
                is_percussion=False,
                note_count=100,
                unique_note_count=50,
            )
            assert t.is_fretted, f"{name} ({inst_type}) should be fretted"

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_bend_insertion_ignores_ascending_next_note_bleed_but_keeps_true_bends(self) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        windows = load_bar_windows(None, num_bars=doc.num_bars, default_bpm=80.0)
        beats = doc.get_track_beats(0, include_rests=True)
        # Find two consecutive single-note non-legato beats in the same bar:
        # 1) step_beat where next beat is +1 or +2 semitones higher (ascending scale step)
        # 2) true_beat where next beat is lower (so upward pitch rise cannot be next-note bleed)
        bar_q = {b.bar_index: b.quarter_length for b in doc.get_master_bars()}
        step_pair = None
        true_pair = None
        by_bar: dict[int, list] = {}
        for b in beats:
            by_bar.setdefault(b.bar_index, []).append(b)
        for b_idx, b_list in by_bar.items():
            win = windows[b_idx]
            tot_q = sum(b.duration_quarters for b in b_list) or bar_q.get(b_idx, 4.0)
            bar_dur = win.end_sec - win.start_sec
            cur_q = 0.0
            timed = []
            for b in b_list:
                s = win.start_sec + (cur_q / tot_q) * bar_dur
                cur_q += b.duration_quarters
                e = win.start_sec + (cur_q / tot_q) * bar_dur
                timed.append((b, s, e))
            for i in range(len(timed) - 1):
                b0, s0, e0 = timed[i]
                b1, s1, _ = timed[i + 1]
                if len(b0.notes) != 1 or len(b1.notes) != 1 or (e0 - s0) < 0.30:
                    continue
                n0, n1 = b0.notes[0], b1.notes[0]
                if n0.fret < 2 or n0.midi < 52 or n0.has_bend or n0.tie_origin or n0.tie_destination:
                    continue
                if n0.hopo_origin or n0.hopo_destination or (n0.slide_flags and n0.slide_flags != 0):
                    continue
                diff = n1.midi - n0.midi
                if step_pair is None and diff in (1, 2):
                    step_pair = (n0, s0, e0, n1.midi)
                elif true_pair is None and diff <= -2:
                    true_pair = (n0, s0, e0, n0.midi + 2)
            if step_pair and true_pair:
                break
        assert step_pair is not None and true_pair is not None

        sr = 22050
        max_t = max(step_pair[2], true_pair[2]) + 0.5
        audio = np.zeros(int(max_t * sr), dtype=np.float32)

        def synth_rise(s0: float, e0: float, m_start: int, m_end: int) -> None:
            i0 = int(s0 * sr)
            i1 = int(e0 * sr)
            n_samp = i1 - i0
            t_rel = np.linspace(0.0, 1.0, n_samp, endpoint=False)
            midi_curve = np.where(t_rel < 0.40, float(m_start), float(m_end))
            freqs = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
            phase = 2.0 * np.pi * np.cumsum(freqs) / sr
            audio[i0:i1] = 0.5 * np.sin(phase).astype(np.float32)

        synth_rise(step_pair[1], step_pair[2], step_pair[0].midi, step_pair[3])
        synth_rise(true_pair[1], true_pair[2], true_pair[0].midi, true_pair[3])

        res = propose_refinements(
            doc,
            target_track=0,
            audio_notes=[],
            bar_windows=windows,
            audio_mono=audio,
            sample_rate=sr,
            config=RefineConfig(
                enable_pitch_correction=False,
                enable_ghost_deletion=False,
                enable_bend_insertion=True,
                enable_bar_fills=False,
            ),
        )
        bent_keys = {b.occurrence_key for b in res.bend_insertions}
        assert step_pair[0].occurrence_key not in bent_keys, "Ascending scale step must not receive false bend!"
        assert true_pair[0].occurrence_key in bent_keys, "Genuine pitch bend must still be detected!"

    def test_measure_waveform_bend_rejects_flat_tail_bleed_and_yin_collapse(self) -> None:
        from ai_tab_refiner.refine import _measure_waveform_bend_semitones

        sr = 22050
        dur = 0.60
        n_samp = int(sr * dur)
        t_rel = np.linspace(0.0, 1.0, n_samp, endpoint=False)
        tab_midi = 65  # F4
        cfg = RefineConfig()

        def synth(midi_curve: np.ndarray) -> np.ndarray:
            freqs = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
            phase = 2.0 * np.pi * np.cumsum(freqs) / sr
            return (0.5 * np.sin(phase)).astype(np.float32)

        # 1. Flat note whose very tail bleeds into a +4 st next note (bimodal p85 illusion, p50 ~ 0)
        flat_bleed = synth(np.where(t_rel < 0.70, float(tab_midi), float(tab_midi + 4)))
        assert _measure_waveform_bend_semitones(flat_bleed, sr, 0.0, dur, tab_midi, cfg) is None

        # 2. Unstable pitch that drops -2 st for a large chunk of the tail
        collapsed = synth(
            np.where(t_rel < 0.30, float(tab_midi), np.where(t_rel < 0.60, float(tab_midi - 2), float(tab_midi + 2)))
        )
        assert _measure_waveform_bend_semitones(collapsed, sr, 0.0, dur, tab_midi, cfg) is None

        # 3. Genuine sustained full-step bend
        true_bend = synth(np.where(t_rel < 0.35, float(tab_midi), float(tab_midi + 2)))
        res = _measure_waveform_bend_semitones(true_bend, sr, 0.0, dur, tab_midi, cfg)
        assert res is not None and res[0] == 2.0

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_recover_empty_bars_from_master_recovers_only_verified_dropouts(self) -> None:
        from ai_tab_refiner.ears import AuditReport, BarAudit
        from ai_tab_refiner.merge import recover_empty_bars_from_master

        master_doc = GPDocument.load(WORKSPACE_GP)
        stem_doc = GPDocument.load(WORKSPACE_GP)

        # Pick 3 distinct active bars on track 0 and clear them in stem_doc
        active_bars = sorted({n.bar_index for n in master_doc.get_track_notes(0) if not n.muted})
        assert len(active_bars) >= 3
        bar_recover, bar_silent, bar_skip = active_bars[0], active_bars[1], active_bars[2]

        # Delete all notes in those 3 bars on stem_doc track 0
        to_delete = [
            n.occurrence_key
            for n in stem_doc.get_track_notes(0)
            if n.bar_index in (bar_recover, bar_silent, bar_skip)
        ]
        stem_doc.apply_note_deletions(to_delete, 0)
        stem_after_del = {n.bar_index for n in stem_doc.get_track_notes(0) if not n.muted}
        assert {bar_recover, bar_silent, bar_skip}.isdisjoint(stem_after_del)

        stem_audits: list[BarAudit] = []
        master_audits: list[BarAudit] = []
        for bi in range(master_doc.num_bars):
            s_flags = ["empty_tab_active_audio"] if bi in (bar_recover, bar_skip) else []
            stem_audits.append(
                BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=0 if bi in (bar_recover, bar_silent, bar_skip) else 4,
                    audio_note_count=4, tab_pitch_classes=[], audio_pitch_classes=["E"],
                    jaccard=0.0 if s_flags else 1.0, audio_has_bends=False,
                    flags=s_flags, chroma_sim=0.0 if s_flags else 1.0,
                )
            )
            master_audits.append(
                BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=4, audio_note_count=4,
                    tab_pitch_classes=["E"], audio_pitch_classes=["E"],
                    jaccard=0.80, audio_has_bends=False, flags=[], chroma_sim=0.95,
                )
            )

        rep_s = AuditReport(
            gp_file="s.gp", audio_file="s.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=master_doc.num_bars, mean_jaccard=0.90, flagged_count=2,
            bars=stem_audits,
        )
        rep_m = AuditReport(
            gp_file="m.gp", audio_file="s.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=master_doc.num_bars, mean_jaccard=0.80, flagged_count=0,
            bars=master_audits,
        )

        recovered = recover_empty_bars_from_master(
            stem_doc, 0, master_doc, 0, rep_s, rep_m, skip_bar_indices={bar_skip}
        )
        assert recovered == [bar_recover]
        final_active = {n.bar_index for n in stem_doc.get_track_notes(0) if not n.muted}
        assert bar_recover in final_active
        assert bar_silent not in final_active
        assert bar_skip not in final_active
        assert stem_doc.verify_tuning_midi_invariance(0) == []
        assert stem_doc.verify_tie_consistency(0) == []

    def test_high_wound_claw_chord_relocates_while_preserving_upper_f_shape_triad(self) -> None:
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BeatRecord

        tuning = [40, 45, 50, 55, 59, 64]

        def mk_chord(idx: int, sfs_midis: list[tuple[int, int, int]]) -> BeatRecord:
            notes = [
                NoteRecord(
                    occurrence_key=(0, 0, idx, ni),
                    note_id=idx * 10 + ni,
                    beat_id=idx,
                    bar_id=0,
                    voice_id=0,
                    bar_index=0,
                    voice_slot=0,
                    beat_index_in_voice=idx,
                    note_index_in_beat=ni,
                    string_idx=s,
                    fret=f,
                    midi=m,
                )
                for ni, (s, f, m) in enumerate(sfs_midis)
            ]
            return BeatRecord(
                beat_id=idx,
                bar_id=0,
                voice_id=0,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=idx,
                duration_quarters=0.5,
                rhythm_ref=0,
                dynamic="F",
                notes=notes,
            )

        # Even right after a 12th-fret triad (G:13, B:12, e:12 = G#4, B4, E5), an F major chord
        # (F3=53, A3=57, C4=60, F4=65) must NEVER be voiced as the muddy backwards wound-string
        # claw E:13 / A:12 / D:10 / G:10! Meanwhile a standard upper-string F-shape A major triad
        # (D:7=A3, G:6=C#4, B:5=E4, e:5=A4) must remain untouched.
        beats = [
            mk_chord(0, [(3, 13, 68), (4, 12, 71), (5, 12, 76)]),
            mk_chord(1, [(0, 13, 53), (1, 12, 57), (2, 10, 60), (3, 10, 65)]),
            mk_chord(2, [(2, 7, 57), (3, 6, 61), (4, 5, 64), (5, 5, 69)]),
        ]
        assign, _, _ = _optimize_voice_beats(
            beats, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        f_voicing = sorted(assign[1][2])
        a_voicing = sorted(assign[2][2])
        assert f_voicing != [(0, 13), (1, 12), (2, 10), (3, 10)], f"Kept muddy claw chord: {f_voicing}"
        assert all(not (s <= 1 and f >= 10) for s, f in f_voicing), f"Kept high wound bass string: {f_voicing}"
        assert a_voicing == [(2, 7), (3, 6), (4, 5), (5, 5)], f"Altered valid F-shape A major triad: {a_voicing}"

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_recover_degraded_onset_collapse_and_pitch_mismatch_bars_and_score_penalty(self) -> None:
        from ai_tab_refiner.ears import AuditReport, BarAudit
        from ai_tab_refiner.merge import recover_empty_bars_from_master, score_audit_report

        master_doc = GPDocument.load(WORKSPACE_GP)
        stem_doc = GPDocument.load(WORKSPACE_GP)
        active_bars = sorted({n.bar_index for n in master_doc.get_track_notes(0) if not n.muted})
        assert len(active_bars) >= 3
        b_collapse, b_mismatch, b_clean = active_bars[0], active_bars[1], active_bars[2]

        # Delete all notes in b_collapse and b_mismatch except the first note so stem_doc is active (non-empty)
        to_del = []
        for bi in (b_collapse, b_mismatch):
            b_notes = [n for n in stem_doc.get_track_notes(0) if n.bar_index == bi]
            if len(b_notes) > 1:
                to_del.extend(n.occurrence_key for n in b_notes[1:])
        if to_del:
            stem_doc.apply_note_deletions(to_del, 0)

        stem_audits: list[BarAudit] = []
        master_audits: list[BarAudit] = []
        for bi in range(master_doc.num_bars):
            if bi == b_collapse:
                stem_audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=2, audio_note_count=8, tab_pitch_classes=["D", "F"],
                        audio_pitch_classes=["D", "F", "A"], jaccard=0.50, flags=[],
                        chroma_sim=0.90, guitar_db=-3.0, tab_attack_count=2, audio_attack_count=8,
                    )
                )
                master_audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=8, audio_note_count=8, tab_pitch_classes=["D", "F", "A"],
                        audio_pitch_classes=["D", "F", "A"], jaccard=0.80, flags=[],
                        chroma_sim=0.88, guitar_db=-3.0, tab_attack_count=8, audio_attack_count=8,
                    )
                )
            elif bi == b_mismatch:
                stem_audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=8, audio_note_count=8, tab_pitch_classes=["C", "A"],
                        audio_pitch_classes=["C", "F", "A"], jaccard=0.67, flags=["pitch_mismatch"],
                        chroma_sim=0.54, guitar_db=-3.0, tab_attack_count=8, audio_attack_count=8,
                    )
                )
                master_audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=8, audio_note_count=8, tab_pitch_classes=["F", "A"],
                        audio_pitch_classes=["C", "F", "A"], jaccard=0.67, flags=[],
                        chroma_sim=0.86, guitar_db=-3.0, tab_attack_count=8, audio_attack_count=8,
                    )
                )
            else:
                ba = BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=4, audio_note_count=4, tab_pitch_classes=["E"],
                    audio_pitch_classes=["E"], jaccard=0.90, flags=[],
                    chroma_sim=0.92, guitar_db=-4.0, tab_attack_count=4, audio_attack_count=4,
                )
                stem_audits.append(ba)
                master_audits.append(ba)

        rep_s = AuditReport(
            gp_file="s.gp", audio_file="s.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=master_doc.num_bars, mean_jaccard=0.85, flagged_count=1, bars=stem_audits,
        )
        rep_m = AuditReport(
            gp_file="m.gp", audio_file="s.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=master_doc.num_bars, mean_jaccard=0.88, flagged_count=0, bars=master_audits,
        )
        assert score_audit_report(rep_m) > score_audit_report(rep_s)
        rec = recover_empty_bars_from_master(stem_doc, 0, master_doc, 0, rep_s, rep_m)
        assert rec == sorted([b_collapse, b_mismatch])
        assert stem_doc.verify_tuning_midi_invariance(0) == []
        assert stem_doc.verify_tie_consistency(0) == []

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_detect_and_unhalve_halftime_tempo_octave_grid(self, tmp_path: Path) -> None:
        doc = GPDocument.load(WORKSPACE_GP)
        # Triangle (145+ BPM, normal snares) must NOT be misclassified as half-time
        assert not doc.detect_halftime_tempo_octave_error()
        assert doc.auto_unhalve_halftime_grid() is None

        # If Random Company raw fixture is present, verify full detection + 88->176 BPM un-halving
        rc_raw = _resolve_workspace_master("Aqueous-Random_Company-12-14-2026.gp")
        if rc_raw.exists():
            rc_doc = GPDocument.load(rc_raw)
            assert rc_doc.detect_halftime_tempo_octave_error() is True
            old_drums = len(rc_doc.get_track_notes(3))
            res = rc_doc.auto_unhalve_halftime_grid()
            assert res is not None
            old_b, new_b, tcs = res
            assert old_b == 177 and new_b == 354
            assert tcs == [(88.0, 176.0)]
            assert rc_doc.num_bars == 354
            assert rc_doc.get_tempo_automations()[0].bpm == 176.0
            # Unpitched drum hits crossing 2.0 quarters must NOT be duplicated!
            assert len(rc_doc.get_track_notes(3)) == old_drums
            # After un-halving, it must NOT re-trigger half-time detection!
            assert rc_doc.detect_halftime_tempo_octave_error() is False
            for ti in (0, 1, 2):
                assert rc_doc.verify_tuning_midi_invariance(ti) == []
                assert rc_doc.verify_tie_consistency(ti) == []
            out_gp = tmp_path / "rc_unhalved.gp"
            rc_doc.save(out_gp)
            reloaded = GPDocument.load(out_gp)
            assert reloaded.num_bars == 354
            assert reloaded.get_tempo_automations()[0].bpm == 176.0

    def test_waveform_attack_estimation_separates_sustained_decay_from_fast_strumming(
        self, tmp_path: Path
    ) -> None:
        from ai_tab_refiner.ears import compute_bar_audio_features

        sr = 22050
        bar_dur = 2.0
        n_bar = int(sr * bar_dur)
        t_bar = np.linspace(0.0, bar_dur, n_bar, endpoint=False, dtype=np.float32)

        def chord_tone(t_arr: np.ndarray) -> np.ndarray:
            # Rich E5 guitar chord harmonics (E2=82.4, B2=123.5, E3=164.8 + upper harmonics)
            sig = np.zeros_like(t_arr)
            for f0 in (82.41, 123.47, 164.81):
                for h, amp in ((1, 0.35), (2, 0.22), (3, 0.14), (6, 0.06), (12, 0.03)):
                    sig += amp * np.sin(2.0 * np.pi * (f0 * h) * t_arr)
            return sig

        # Bar 0 (0..2s): Single chord strike on downbeat with smooth exponential sustain decay
        env0 = np.where(t_bar < 0.02, t_bar / 0.02, np.exp(-1.1 * (t_bar - 0.02)))
        y_bar0 = 0.6 * env0 * chord_tone(t_bar)

        # Bar 1 (2..4s): 12 genuine percussive chord strums across the bar
        y_bar1 = np.zeros(n_bar, dtype=np.float32)
        n_strums = 12
        strum_len = n_bar // n_strums
        rng = np.random.default_rng(42)
        for k in range(n_strums):
            s0 = k * strum_len
            s1 = min(n_bar, s0 + strum_len)
            tl = np.linspace(0.0, (s1 - s0) / sr, s1 - s0, endpoint=False, dtype=np.float32)
            env_k = np.where(tl < 0.008, tl / 0.008, np.exp(-14.0 * (tl - 0.008)))
            pick_burst = 0.25 * np.exp(-90.0 * tl) * rng.standard_normal(len(tl)).astype(np.float32)
            y_bar1[s0:s1] = 0.6 * env_k * chord_tone(tl) + pick_burst

        wav_path = tmp_path / "sustained_vs_strummed.wav"
        sf.write(str(wav_path), np.concatenate([y_bar0, y_bar1]), sr)

        windows = load_bar_windows(None, num_bars=2, default_bpm=120.0)
        feats = compute_bar_audio_features(wav_path, windows, include_sibling_bleed=False)
        assert feats[0].waveform_attack_count is not None
        assert feats[1].waveform_attack_count is not None
        assert feats[0].waveform_attack_count <= 2, f"Sustained chord had excess attacks: {feats[0].waveform_attack_count}"
        assert feats[1].waveform_attack_count >= 10, f"Fast strumming missed attacks: {feats[1].waveform_attack_count}"

        # Also verify compare_tab_and_audio_bars computes chord-attack, repeat-chord, and muted-attack counts
        def mk_note(bar: int, beat: int, ni: int, midi: int, muted: bool = False) -> NoteRecord:
            return NoteRecord(
                occurrence_key=(bar, 0, beat, ni),
                note_id=bar * 100 + beat * 10 + ni,
                beat_id=bar * 100 + beat,
                bar_id=bar,
                voice_id=bar,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=beat,
                note_index_in_beat=ni,
                string_idx=ni,
                fret=2,
                midi=midi,
                muted=muted,
            )

        # Bar 0: 12 machine-gun repeated E5 chords -> 12 chord attacks, 11 consecutive repeats
        bar0_notes = [n for b in range(12) for n in (mk_note(0, b, 0, 40), mk_note(0, b, 1, 47))]
        # Bar 1: Funk alternation E5 -> muted x -> E5 -> muted x (0 consecutive identical chord repeats!)
        bar1_notes = [
            mk_note(1, 0, 0, 40), mk_note(1, 0, 1, 47),
            mk_note(1, 1, 0, 40, muted=True), mk_note(1, 1, 1, 45, muted=True),
            mk_note(1, 2, 0, 40), mk_note(1, 2, 1, 47),
            mk_note(1, 3, 0, 40, muted=True), mk_note(1, 3, 1, 45, muted=True),
        ]
        audits = compare_tab_and_audio_bars({0: bar0_notes, 1: bar1_notes}, [], windows, bar_features=feats)
        assert audits[0].tab_attack_count == 12
        assert audits[0].tab_chord_attack_count == 12
        assert audits[0].tab_repeat_chord_count == 11
        assert audits[0].tab_muted_attack_count == 0
        assert audits[0].waveform_attack_count == feats[0].waveform_attack_count

        assert audits[1].tab_attack_count == 2
        assert audits[1].tab_chord_attack_count == 2
        assert audits[1].tab_repeat_chord_count == 0
        assert audits[1].tab_muted_attack_count == 2

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_recover_chord_chattering_bars_from_master_and_preserve_real_strumming(self) -> None:
        from ai_tab_refiner.ears import AuditReport, BarAudit
        from ai_tab_refiner.merge import recover_empty_bars_from_master, score_audit_report

        master_doc = GPDocument.load(WORKSPACE_GP)
        stem_doc = GPDocument.load(WORKSPACE_GP)
        active_bars = sorted({n.bar_index for n in master_doc.get_track_notes(1) if not n.muted})
        assert len(active_bars) >= 5
        b_chatter, b_real_strum, b_arpeggio, b_funk_muted, b_bad_master = active_bars[:5]

        # Mutate stem_doc on all 5 test bars so recovery actually changes XML only on b_chatter
        for bi in (b_chatter, b_real_strum, b_arpeggio, b_funk_muted, b_bad_master):
            first_n = next(n for n in stem_doc.get_track_notes(1) if n.bar_index == bi and not n.muted)
            new_fret = first_n.fret + 1 if first_n.fret < 20 else first_n.fret - 1
            new_midi = first_n.midi + (1 if first_n.fret < 20 else -1)
            stem_doc.apply_note_pitch_updates(
                [NotePitchUpdate(first_n.occurrence_key, new_midi, first_n.string_idx, new_fret)],
                track_idx=1,
            )

        stem_audits: list[BarAudit] = []
        master_audits: list[BarAudit] = []
        for bi in range(master_doc.num_bars):
            if bi == b_chatter:
                # 1. Machine-gun chattering (14 chord attacks, 12 repeats) over sustained audio (wav_atk=2) -> MUST recover!
                stem_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=56, audio_note_count=6, tab_pitch_classes=["F", "A", "C"],
                    audio_pitch_classes=["F", "A", "C"], jaccard=1.0, flags=[],
                    chroma_sim=0.84, guitar_db=-2.0, tab_attack_count=14, audio_attack_count=8,
                    waveform_attack_count=2, tab_chord_attack_count=14, tab_repeat_chord_count=12,
                ))
                master_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=10, audio_note_count=6, tab_pitch_classes=["F", "A", "C"],
                    audio_pitch_classes=["F", "A", "C"], jaccard=1.0, flags=[],
                    chroma_sim=0.85, guitar_db=-2.0, tab_attack_count=2, audio_attack_count=8,
                    waveform_attack_count=2, tab_chord_attack_count=2, tab_repeat_chord_count=0,
                ))
            elif bi == b_real_strum:
                # 2. Genuine fast 16th-note strumming (wav_atk=13) where Master collapsed to 2 -> MUST NOT overwrite!
                stem_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=56, audio_note_count=12, tab_pitch_classes=["F", "A", "C"],
                    audio_pitch_classes=["F", "A", "C"], jaccard=1.0, flags=[],
                    chroma_sim=0.88, guitar_db=-2.0, tab_attack_count=14, audio_attack_count=12,
                    waveform_attack_count=13, tab_chord_attack_count=14, tab_repeat_chord_count=12,
                ))
                master_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=10, audio_note_count=12, tab_pitch_classes=["F", "A", "C"],
                    audio_pitch_classes=["F", "A", "C"], jaccard=1.0, flags=[],
                    chroma_sim=0.86, guitar_db=-2.0, tab_attack_count=2, audio_attack_count=12,
                    waveform_attack_count=13, tab_chord_attack_count=2, tab_repeat_chord_count=0,
                ))
            elif bi == b_arpeggio:
                # 3. Single-note arpeggio (tab_chord_attack_count=1, tab_repeat_chord_count=0) -> MUST NOT overwrite!
                stem_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=10, audio_note_count=6, tab_pitch_classes=["D", "F#", "A"],
                    audio_pitch_classes=["D", "F#", "A"], jaccard=1.0, flags=[],
                    chroma_sim=0.92, guitar_db=-6.0, tab_attack_count=8, audio_attack_count=6,
                    waveform_attack_count=2, tab_chord_attack_count=1, tab_repeat_chord_count=0,
                ))
                master_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=5, audio_note_count=6, tab_pitch_classes=["D", "F#", "A"],
                    audio_pitch_classes=["D", "F#", "A"], jaccard=1.0, flags=[],
                    chroma_sim=0.89, guitar_db=-6.0, tab_attack_count=1, audio_attack_count=6,
                    waveform_attack_count=2, tab_chord_attack_count=1, tab_repeat_chord_count=0,
                ))
            elif bi == b_funk_muted:
                # 4. Master has 2 chord attacks + 10 muted funky scratches (eff_m_attacks=12) -> MUST NOT overwrite!
                stem_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=32, audio_note_count=6, tab_pitch_classes=["A", "C"],
                    audio_pitch_classes=["A", "C"], jaccard=1.0, flags=[],
                    chroma_sim=0.86, guitar_db=-4.0, tab_attack_count=8, audio_attack_count=6,
                    waveform_attack_count=3, tab_chord_attack_count=8, tab_repeat_chord_count=6,
                ))
                master_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=36, audio_note_count=6, tab_pitch_classes=["A", "C"],
                    audio_pitch_classes=["A", "C"], jaccard=1.0, flags=[],
                    chroma_sim=0.85, guitar_db=-4.0, tab_attack_count=2, audio_attack_count=6,
                    waveform_attack_count=3, tab_chord_attack_count=2, tab_repeat_chord_count=0,
                    tab_muted_attack_count=10,
                ))
            elif bi == b_bad_master:
                # 5. Master CQT < 0.80 (wrong chord in Master) -> MUST NOT overwrite!
                stem_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=40, audio_note_count=6, tab_pitch_classes=["F#", "C#"],
                    audio_pitch_classes=["F#", "C#"], jaccard=1.0, flags=[],
                    chroma_sim=0.89, guitar_db=-2.0, tab_attack_count=10, audio_attack_count=6,
                    waveform_attack_count=2, tab_chord_attack_count=10, tab_repeat_chord_count=8,
                ))
                master_audits.append(BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=3, audio_note_count=6, tab_pitch_classes=["E", "B"],
                    audio_pitch_classes=["F#", "C#"], jaccard=0.0, flags=[],
                    chroma_sim=0.65, guitar_db=-2.0, tab_attack_count=1, audio_attack_count=6,
                    waveform_attack_count=2, tab_chord_attack_count=1, tab_repeat_chord_count=0,
                ))
            else:
                ba = BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=4, audio_note_count=3, tab_pitch_classes=["E"],
                    audio_pitch_classes=["E"], jaccard=0.90, flags=[],
                    chroma_sim=0.92, guitar_db=-4.0, tab_attack_count=3, audio_attack_count=3,
                    waveform_attack_count=3, tab_chord_attack_count=3, tab_repeat_chord_count=0,
                )
                stem_audits.append(ba)
                master_audits.append(ba)

        rep_s = AuditReport(
            gp_file="s.gp", audio_file="s.wav", track_idx=1, track_indices=[1],
            track_name="Rhythm", track_names=["Rhythm"], youtube_video_id=None, sync_source="sync",
            num_bars=master_doc.num_bars, mean_jaccard=0.90, flagged_count=0, bars=stem_audits,
        )
        rep_m = AuditReport(
            gp_file="m.gp", audio_file="s.wav", track_idx=1, track_indices=[1],
            track_name="Rhythm", track_names=["Rhythm"], youtube_video_id=None, sync_source="sync",
            num_bars=master_doc.num_bars, mean_jaccard=0.90, flagged_count=0, bars=master_audits,
        )

        # Confirm chatter_penalty lowers score on chattering bar vs clean sustained bar
        rep_only_chatter = AuditReport(
            gp_file="s.gp", audio_file="s.wav", track_idx=1, track_indices=[1],
            track_name="Rhythm", track_names=["Rhythm"], youtube_video_id=None, sync_source="sync",
            num_bars=1, mean_jaccard=1.0, flagged_count=0, bars=[stem_audits[b_chatter]],
        )
        rep_only_clean = AuditReport(
            gp_file="m.gp", audio_file="s.wav", track_idx=1, track_indices=[1],
            track_name="Rhythm", track_names=["Rhythm"], youtube_video_id=None, sync_source="sync",
            num_bars=1, mean_jaccard=1.0, flagged_count=0, bars=[master_audits[b_chatter]],
        )
        assert score_audit_report(rep_only_clean) > score_audit_report(rep_only_chatter)

        rec = recover_empty_bars_from_master(stem_doc, 1, master_doc, 1, rep_s, rep_m)
        assert rec == [b_chatter]
        orig_chatter_midis = [n.midi for n in master_doc.get_track_notes(1) if n.bar_index == b_chatter]
        new_chatter_midis = [n.midi for n in stem_doc.get_track_notes(1) if n.bar_index == b_chatter]
        assert new_chatter_midis == orig_chatter_midis
        assert stem_doc.verify_tuning_midi_invariance(1) == []
        assert stem_doc.verify_tie_consistency(1) == []

    def test_track_info_is_keyboard_classification(self) -> None:
        from ai_tab_refiner.gp_io import TrackInfo

        dummy_tuning = [40, 45, 50, 55, 59, 64]

        def mk_info(name: str, inst_type: str, perc: bool = False) -> TrackInfo:
            return TrackInfo(
                track_index=0,
                track_id=0,
                name=name,
                short_name=name[:4],
                instrument_type=inst_type,
                instrument_name=name,
                tuning=[0, 0, 0, 0, 0, 0] if perc else dummy_tuning,
                capo=0,
                fret_count=24,
                is_percussion=perc,
                note_count=10,
                unique_note_count=10,
            )

        assert mk_info("Piano (Upper Staff)", "acousticPiano").is_keyboard is True
        assert mk_info("Piano (Lower Staff)", "electricPiano").is_keyboard is True
        assert mk_info("Synth", "electricOrgan").is_keyboard is True
        assert mk_info("Synth", "leadSynthesizer").is_keyboard is True
        assert mk_info("Lead Guitar", "electricGuitar").is_keyboard is False
        assert mk_info("Rhythm Guitar", "steelGuitar").is_keyboard is False
        assert mk_info("Electric Bass", "electricBass").is_keyboard is False
        assert mk_info("Vocals", "saxophone").is_keyboard is False
        assert mk_info("Drums", "drumKit", perc=True).is_keyboard is False

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_consolidate_single_guitar_keys_phrases_bidirectional_and_guardrails(
        self, tmp_path: Path
    ) -> None:
        from ai_tab_refiner.merge import (
            _append_new_track_slot,
            _exact_transplant_track,
            _move_single_bar_between_tracks,
            _replace_bar_with_empty_rest,
            consolidate_single_guitar_keys_phrases,
        )

        # 1. Without a keyboard track, consolidation MUST be a strict no-op even if Lead/Rhythm ping-pong
        no_keys_doc = GPDocument.load(WORKSPACE_GP)
        for b in range(20, 32):
            if b in (25, 26, 27):
                _replace_bar_with_empty_rest(no_keys_doc, 1, b, 4.0)
            else:
                _replace_bar_with_empty_rest(no_keys_doc, 0, b, 4.0)
        no_keys_doc._reindex()
        rep_noop = consolidate_single_guitar_keys_phrases(no_keys_doc, 0, 1)
        assert rep_noop.key_track_indices == []
        assert rep_noop.total_moved_bars == 0

        # 2. Add an active acousticPiano track and construct two ping-pong phrases + one keys-free phrase:
        #    - Phrase A (bars 20..31, Piano active): R x 5 (20..24) -> L x 3 (25..27) -> R x 4 (28..31)
        #      => must move bars [25, 26, 27] Lead -> Rhythm!
        #    - Bar 32: simultaneous 'B' bar (both Lead & Rhythm active) => MUST stay 'B' untouched!
        #    - Phrase B (bars 33..43, Piano active): L x 5 (33..37) -> R x 2 (38..39) -> L x 4 (40..43)
        #      => must move bars [38, 39] Rhythm -> Lead!
        #    - Phrase C (bars 60..69, Piano SILENT): R x 4 (60..63) -> L x 2 (64..65) -> R x 4 (66..69)
        #      => Piano inactive (0% keys coverage), MUST NOT move!
        doc = GPDocument.load(WORKSPACE_GP)
        src_piano = GPDocument.load(WORKSPACE_GP)
        key_idx = _append_new_track_slot(doc, src_piano, 1, track_name="Aux Track")
        _exact_transplant_track(doc, key_idx, src_piano, 1)
        key_tid = doc._track_order[key_idx]
        key_tr_el = doc._tracks_by_id[key_tid]
        inst_type_el = key_tr_el.find(".//InstrumentSet/Type")
        assert inst_type_el is not None
        inst_type_el.text = "acousticPiano"

        # Ensure Lead (0), Rhythm (1), and Piano (key_idx) all start with active notes in our test ranges
        # (Note: in Triangle, Lead is empty on bars 60..75 while Rhythm is active on bars 16..75,
        # so seed from src_piano Track 1 which is active across 20..43 and 60..69!)
        from ai_tab_refiner.merge import _copy_single_bar_xml

        for b in list(range(20, 44)) + list(range(60, 70)):
            for ti in (0, 1, key_idx):
                _copy_single_bar_xml(doc, ti, b, src_piano, 1)

        # Silence Piano outside 20..43 (specifically silence 55..75 for Phrase C)
        for b in range(55, 75):
            _replace_bar_with_empty_rest(doc, key_idx, b, 4.0)

        # Carve Phrase A (20..31): R-majority with L ping-pong at 25..27
        for b in range(20, 32):
            if b in (25, 26, 27):
                _replace_bar_with_empty_rest(doc, 1, b, 4.0)
            else:
                _replace_bar_with_empty_rest(doc, 0, b, 4.0)
        # Bar 32 stays 'B' (both 0 and 1 active!)

        # Carve Phrase B (33..43): L-majority with R ping-pong at 38..39
        for b in range(33, 44):
            if b in (38, 39):
                _replace_bar_with_empty_rest(doc, 0, b, 4.0)
            else:
                _replace_bar_with_empty_rest(doc, 1, b, 4.0)

        # Carve Phrase C (60..69, no Piano): R x 4 -> L x 2 -> R x 4
        for b in range(60, 70):
            if b in (64, 65):
                _replace_bar_with_empty_rest(doc, 1, b, 4.0)
            else:
                _replace_bar_with_empty_rest(doc, 0, b, 4.0)

        doc._reindex()
        before_notes_01 = [n for ti in (0, 1) for n in doc.get_track_notes(ti) if not n.muted]
        before_union_by_bar: dict[int, list[int]] = {b: [] for b in range(doc.num_bars)}
        for n in before_notes_01:
            before_union_by_bar[n.bar_index].append(n.midi)
        for b in before_union_by_bar:
            before_union_by_bar[b].sort()
        bar25_lead_before = [n.midi for n in doc.get_track_notes(0) if n.bar_index == 25]
        bar38_rhy_before = [n.midi for n in doc.get_track_notes(1) if n.bar_index == 38]
        assert len(bar25_lead_before) > 0 and len(bar38_rhy_before) > 0

        rep = consolidate_single_guitar_keys_phrases(doc, 0, 1)
        assert rep.key_track_indices == [key_idx]
        assert rep.consolidated_phrases == 2
        assert rep.moved_lead_to_rhythm_bars == [25, 26, 27]
        assert rep.moved_rhythm_to_lead_bars == [38, 39]

        # Phrase A (20..31) is now 100% on Rhythm (Track 1) and empty on Lead (Track 0)
        notes0_after = doc.get_track_notes(0)
        notes1_after = doc.get_track_notes(1)
        for b in range(20, 32):
            assert [n for n in notes0_after if n.bar_index == b] == []
            assert len([n for n in notes1_after if n.bar_index == b]) > 0
        assert [n.midi for n in notes1_after if n.bar_index == 25] == bar25_lead_before

        # Bar 32 ('B') still has both Lead and Rhythm untouched
        assert len([n for n in notes0_after if n.bar_index == 32]) > 0
        assert len([n for n in notes1_after if n.bar_index == 32]) > 0

        # Phrase B (33..43) is now 100% on Lead (Track 0) and empty on Rhythm (Track 1)
        for b in range(33, 44):
            assert len([n for n in notes0_after if n.bar_index == b]) > 0
            assert [n for n in notes1_after if n.bar_index == b] == []
        assert [n.midi for n in notes0_after if n.bar_index == 38] == bar38_rhy_before

        # Phrase C (60..69, Piano silent) was NOT altered
        assert len([n for n in notes0_after if n.bar_index == 64]) > 0
        assert [n for n in notes1_after if n.bar_index == 64] == []

        # Combined (Lead + Rhythm) MIDI pitch content per bar is 100% invariant across the entire song!
        after_union_by_bar: dict[int, list[int]] = {b: [] for b in range(doc.num_bars)}
        for n in notes0_after + notes1_after:
            if not n.muted:
                after_union_by_bar[n.bar_index].append(n.midi)
        for b in after_union_by_bar:
            after_union_by_bar[b].sort()
        assert after_union_by_bar == before_union_by_bar

        # Round-trip save, unique <Bar id> per MasterBar check, MIDI & tie invariants
        out_gp = tmp_path / "consolidated_keys_continuity.gp"
        doc.save(out_gp)
        reloaded = GPDocument.load(out_gp)
        for ti in (0, 1):
            assert reloaded.verify_tuning_midi_invariance(ti) == []
            assert reloaded.verify_tie_consistency(ti) == []
            mbs = reloaded.root.findall("MasterBars/MasterBar")
            bar_ids = [int((mb.findtext("Bars") or "").split()[ti]) for mb in mbs]
            assert len(bar_ids) == len(set(bar_ids)), f"Duplicate <Bar id> on track {ti}"

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_condense_guitar_layers_drops_duplicate_keys_rhythm_chords_on_empty_lead(self) -> None:
        from ai_tab_refiner.merge import (
            _append_new_track_slot,
            _copy_single_bar_xml,
            _exact_transplant_track,
            _replace_bar_with_empty_rest,
            condense_guitar_layers,
        )

        doc = GPDocument.load(WORKSPACE_GP)
        orig_master = GPDocument.load(WORKSPACE_GP)
        # Clear Lead (Track 0) on bar 16 in both doc and orig_master while Rhythm (Track 1) plays chords
        _replace_bar_with_empty_rest(doc, 0, 16, 4.0)
        _replace_bar_with_empty_rest(orig_master, 0, 16, 4.0)
        doc._reindex()
        orig_master._reindex()

        # Find a bar on Rhythm with a >= 4-note chord (or synthesize one onto bar 16)
        chord_bar = next(
            bt.bar_index
            for bt in doc.get_track_beats(1)
            if len([n for n in bt.notes if not n.muted]) >= 4
        )
        _copy_single_bar_xml(doc, 1, 16, orig_master, 1)
        if chord_bar != 16:
            # Copy chord_bar from orig_master Track 1 onto bar 16 of both doc and orig_master Track 1
            src_mb = orig_master.root.findall("MasterBars/MasterBar")[chord_bar]
            src_bid = int((src_mb.findtext("Bars") or "").split()[1])
            for target_d in (doc, orig_master):
                t_mb = target_d.root.findall("MasterBars/MasterBar")[16]
                b_el = t_mb.find("Bars")
                toks = b_el.text.split()
                toks[1] = str(src_bid)
                b_el.text = " ".join(toks)
                target_d._reindex()

        # Add an active Piano track on bar 16
        key_idx = _append_new_track_slot(doc, orig_master, 1, track_name="Piano (Upper Staff)")
        _exact_transplant_track(doc, key_idx, orig_master, 1)
        doc._tracks_by_id[doc._track_order[key_idx]].find(".//InstrumentSet/Type").text = "acousticPiano"

        # Add a secondary guitar track whose bar 16 has a 4+ note chord with identical pitch classes
        # (including an upper octave note so exact MIDI set differs while pitch-class set matches!)
        extra_idx = _append_new_track_slot(doc, doc, 1, track_name="Lead Guitar (Layer 2)")
        _exact_transplant_track(doc, extra_idx, doc, 1)
        for b in range(doc.num_bars):
            if b != 16:
                _replace_bar_with_empty_rest(doc, extra_idx, b, 4.0)
        doc._reindex()
        ex_n0 = [n for n in doc.get_track_notes(extra_idx) if n.bar_index == 16 and not n.muted][0]
        # Shift one note +12 semitones if playable on high string so ex_midis != r_midis while ex_pcs <= r_pcs
        if ex_n0.midi + 12 <= 86:
            for s_i, open_m in enumerate([40, 45, 50, 55, 59, 64]):
                f_i = (ex_n0.midi + 12) - open_m
                if 0 <= f_i <= 22:
                    doc.apply_note_pitch_updates(
                        [NotePitchUpdate(ex_n0.occurrence_key, ex_n0.midi + 12, s_i, f_i)],
                        track_idx=extra_idx,
                    )
                    break

        crep = condense_guitar_layers(
            doc,
            lead_track_idx=0,
            rhythm_track_idx=1,
            extra_track_indices=[extra_idx],
            original_master_doc=orig_master,
        )
        assert crep.dropped_duplicate_bars >= 1
        assert [n for n in doc.get_track_notes(0) if n.bar_index == 16] == []

    def test_real_random_company_single_guitar_keys_pingpong_consolidation(self) -> None:
        from ai_tab_refiner.merge import consolidate_single_guitar_keys_phrases

        rc_raw = _resolve_workspace_master("Aqueous-Random_Company-12-14-2026.gp")
        if not rc_raw.exists():
            pytest.skip("Random Company raw fixture not present")

        rc_doc = GPDocument.load(rc_raw)
        rc_doc.auto_unhalve_halftime_grid()
        assert rc_doc.num_bars == 354

        # Before consolidation: Bars 235-242 (0-based 234..241) jump onto Lead (T0)
        # in the middle of an active Piano/Synth section flanked by Rhythm (T1)!
        assert all(
            len([n for n in rc_doc.get_track_notes(0) if n.bar_index == b]) > 0
            and len([n for n in rc_doc.get_track_notes(1) if n.bar_index == b]) == 0
            for b in range(234, 242)
        )

        rep = consolidate_single_guitar_keys_phrases(rc_doc, 0, 1)
        assert rep.key_track_indices == [5, 6, 7]
        assert rep.moved_lead_to_rhythm_bars == list(range(234, 242))
        assert rep.moved_rhythm_to_lead_bars == []

        # Bars 235-242 are now continuous on Rhythm (T1); keys-free solo climax Bars 33-34 (32..33) stay on Lead (T0)!
        for b in range(234, 242):
            assert [n for n in rc_doc.get_track_notes(0) if n.bar_index == b] == []
            assert len([n for n in rc_doc.get_track_notes(1) if n.bar_index == b]) > 0
        for b in (32, 33):
            assert len([n for n in rc_doc.get_track_notes(0) if n.bar_index == b]) > 0

        for ti in (0, 1):
            assert rc_doc.verify_tuning_midi_invariance(ti) == []
            assert rc_doc.verify_tie_consistency(ti) == []

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_condense_guitar_layers_affinity_and_strict_silent_stem_crossfold_guards(
        self, tmp_path: Path
    ) -> None:
        from ai_tab_refiner.merge import (
            _append_new_track_slot,
            _copy_single_bar_xml,
            _replace_bar_with_empty_rest,
            condense_guitar_layers,
        )

        doc = GPDocument.load(WORKSPACE_GP)
        orig_master = GPDocument.load(WORKSPACE_GP)
        donor_bar = next(
            b
            for b in range(doc.num_bars)
            if len([n for n in doc.get_track_notes(1) if n.bar_index == b and not n.muted]) >= 2
        )

        # Bar 20: Both T0 (Lead) and T1 (Rhythm) are empty -> Rhythm Layer 2 MUST fold into T1 (Rhythm), NOT T0!
        # Bar 21: T1 (Rhythm) is occupied, T0 (Lead) is empty, lead_bar_rms_db[21] = -55 dB, EVEN WITH orig_master
        #         having bleed on T0[21] -> Rhythm Layer 2 MUST NOT cross-fold onto silent T0!
        for b in (20, 21):
            _replace_bar_with_empty_rest(doc, 0, b, 4.0)
        _replace_bar_with_empty_rest(doc, 1, 20, 4.0)
        _copy_single_bar_xml(doc, 1, 21, orig_master, 1)
        _copy_single_bar_xml(orig_master, 0, 21, orig_master, 1)  # simulate full-mix bleed on Master Lead

        rhy_extra = _append_new_track_slot(doc, orig_master, 1, track_name="Rhythm Guitar (Layer 2)")
        for b in range(doc.num_bars):
            _replace_bar_with_empty_rest(doc, rhy_extra, b, 4.0)
        _copy_single_bar_xml(doc, rhy_extra, 20, orig_master, 1)
        _copy_single_bar_xml(doc, rhy_extra, 21, orig_master, 1)
        # Shift Bar 21 pitch on rhy_extra by +2 st so it isn't dropped as a strict subset duplicate of T1
        doc._reindex()
        n21 = [n for n in doc.get_track_notes(rhy_extra) if n.bar_index == 21 and not n.muted][0]
        if n21.fret + 2 <= 22:
            doc.apply_note_pitch_updates(
                [NotePitchUpdate(n21.occurrence_key, n21.midi + 2, n21.string_idx, n21.fret + 2)],
                track_idx=rhy_extra,
            )

        crep = condense_guitar_layers(
            doc,
            lead_track_idx=0,
            rhythm_track_idx=1,
            extra_track_indices=[rhy_extra],
            original_master_doc=orig_master,
            lead_bar_rms_db={20: -10.0, 21: -55.0},
        )
        # Bar 20 went to Rhythm (T1), leaving Lead (T0) empty; Bar 21 was blocked from silent Lead!
        assert 20 in crep.folded_rhythm_bar_indices
        assert [n for n in doc.get_track_notes(0) if n.bar_index == 20] == []
        assert len([n for n in doc.get_track_notes(1) if n.bar_index == 20]) >= 2
        assert crep.dropped_silent_lead_bars == 1
        assert [n for n in doc.get_track_notes(0) if n.bar_index == 21] == []

        # Also verify prep_moises_stems names YouTube MP4s with song slug and zero '+' characters
        song_dir = tmp_path / "aqueous-skyway"
        song_dir.mkdir()
        sr = 22050
        y = np.zeros((sr, 2), dtype=np.float32)
        sf.write(str(song_dir / "Lead Guitars.wav"), y, sr)
        sf.write(str(song_dir / "Drums.wav"), y, sr)
        man = prep_moises_stems(song_dir)
        mp4_name = Path(man.assets[0].youtube_mp4).name
        assert "+" not in mp4_name
        assert mp4_name == "aqueous-skyway-LEAD-drums.mp4"

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_unscramble_master_guitars_with_stems_and_credit_triage(self, tmp_path: Path) -> None:
        from ai_tab_refiner.ears import AuditReport, BarAudit
        from ai_tab_refiner.merge import (
            _copy_single_bar_xml,
            _replace_bar_with_empty_rest,
            evaluate_stem_credit_triage,
            unscramble_master_guitars_with_stems,
        )

        doc = GPDocument.load(WORKSPACE_GP)
        src = GPDocument.load(WORKSPACE_GP)
        # Bar 0 on Track 0 has HOPOs in Triangle; find two distinct pitched bars
        b_donor_a = 0
        b_donor_b = next(
            b
            for b in range(16, doc.num_bars)
            if [n.midi for n in src.get_track_notes(1) if n.bar_index == b and not n.muted]
            != [n.midi for n in src.get_track_notes(0) if n.bar_index == 0 and not n.muted]
            and len([n for n in src.get_track_notes(1) if n.bar_index == b and not n.muted]) >= 3
        )
        midis_a = [n.midi for n in src.get_track_notes(0) if n.bar_index == b_donor_a and not n.muted]
        midis_b = [n.midi for n in src.get_track_notes(1) if n.bar_index == b_donor_b and not n.muted]
        assert midis_a and midis_b and midis_a != midis_b

        # Use bar 0 itself for T0->T1 (preserving HOPOs!), bar b_donor_b for T1->T0, and 3 dual bars:
        _replace_bar_with_empty_rest(doc, 1, 0, 4.0)  # Bar 0: T0 has HOPOs, T1 empty -> must move T0->T1 & keep HOPOs!
        _replace_bar_with_empty_rest(doc, 0, b_donor_b, 4.0)  # Bar b_donor_b: T1 active, T0 empty -> must move T1->T0!

        dual_bars = [
            b
            for b in range(20, doc.num_bars)
            if b != b_donor_b
            and len([n for n in doc.get_track_notes(0) if n.bar_index == b and not n.muted]) >= 2
            and len([n for n in doc.get_track_notes(1) if n.bar_index == b and not n.muted]) >= 2
            and [n.midi for n in doc.get_track_notes(0) if n.bar_index == b and not n.muted]
            != [n.midi for n in doc.get_track_notes(1) if n.bar_index == b and not n.muted]
        ]
        assert len(dual_bars) >= 3
        b_swap, b_bleed_clear, b_bleed_rescue = dual_bars[:3]
        doc._reindex()

        swap_t0_before = [n.midi for n in doc.get_track_notes(0) if n.bar_index == b_swap and not n.muted]
        swap_t1_before = [n.midi for n in doc.get_track_notes(1) if n.bar_index == b_swap and not n.muted]
        rescue_t0_before = [n.midi for n in doc.get_track_notes(0) if n.bar_index == b_bleed_rescue and not n.muted]

        def mk_ba(bi: int, cqt: float, db: float, flags: list[str] | None = None) -> BarAudit:
            return BarAudit(
                bar_index=bi,
                start_sec=float(bi),
                end_sec=float(bi + 1),
                tab_note_count=4,
                audio_note_count=4,
                tab_pitch_classes=["E"],
                audio_pitch_classes=["E"],
                jaccard=cqt,
                flags=list(flags or []),
                chroma_sim=cqt,
                guitar_db=db,
            )

        ll_bars, lr_bars, rr_bars, rl_bars = [], [], [], []
        for bi in range(doc.num_bars):
            if bi == 0:
                ll_bars.append(mk_ba(bi, 0.20, -52.0, ["silent_audio_active_tab"]))
                lr_bars.append(mk_ba(bi, 0.88, -4.0))
                rr_bars.append(mk_ba(bi, 0.00, -4.0, ["empty_tab_active_audio"]))
                rl_bars.append(mk_ba(bi, 0.00, -52.0))
            elif bi == b_donor_b:
                ll_bars.append(mk_ba(bi, 0.00, -5.0, ["empty_tab_active_audio"]))
                lr_bars.append(mk_ba(bi, 0.00, -48.0))
                rr_bars.append(mk_ba(bi, 0.25, -48.0, ["silent_audio_active_tab"]))
                rl_bars.append(mk_ba(bi, 0.91, -5.0))
            elif bi == b_swap:
                ll_bars.append(mk_ba(bi, 0.45, -6.0))
                lr_bars.append(mk_ba(bi, 0.89, -5.0))
                rr_bars.append(mk_ba(bi, 0.42, -5.0))
                rl_bars.append(mk_ba(bi, 0.87, -6.0))
            elif bi == b_bleed_clear:
                ll_bars.append(mk_ba(bi, 0.30, -55.0, ["silent_audio_active_tab"]))
                lr_bars.append(mk_ba(bi, 0.70, -4.0))
                rr_bars.append(mk_ba(bi, 0.88, -4.0))
                rl_bars.append(mk_ba(bi, 0.20, -55.0))
            elif bi == b_bleed_rescue:
                ll_bars.append(mk_ba(bi, 0.20, -55.0, ["silent_audio_active_tab"]))
                lr_bars.append(mk_ba(bi, 0.92, -4.0))
                rr_bars.append(mk_ba(bi, 0.50, -4.0))
                rl_bars.append(mk_ba(bi, 0.20, -55.0))
            else:
                ll_bars.append(mk_ba(bi, 0.90, -6.0))
                lr_bars.append(mk_ba(bi, 0.50, -6.0))
                rr_bars.append(mk_ba(bi, 0.90, -6.0))
                rl_bars.append(mk_ba(bi, 0.50, -6.0))

        def wrap_rep(tidx: int, bs: list[BarAudit]) -> AuditReport:
            fl = [b for b in bs if b.is_flagged]
            fc: dict[str, int] = {}
            for b in fl:
                for f in b.flags:
                    fc[f] = fc.get(f, 0) + 1
            return AuditReport(
                gp_file="m.gp",
                audio_file="s.wav",
                track_idx=tidx,
                track_indices=[tidx],
                track_name=f"T{tidx}",
                track_names=[f"T{tidx}"],
                youtube_video_id=None,
                sync_source="sync",
                num_bars=len(bs),
                mean_jaccard=sum(b.jaccard for b in bs) / len(bs),
                flagged_count=len(fl),
                flag_counts=fc,
                bars=bs,
            )

        urep = unscramble_master_guitars_with_stems(
            doc,
            0,
            1,
            rep_lead_on_lead=wrap_rep(0, ll_bars),
            rep_lead_on_rhythm=wrap_rep(0, lr_bars),
            rep_rhythm_on_rhythm=wrap_rep(1, rr_bars),
            rep_rhythm_on_lead=wrap_rep(1, rl_bars),
        )
        assert 0 in urep.moved_lead_to_rhythm_bars
        assert b_bleed_rescue in urep.moved_lead_to_rhythm_bars
        assert b_donor_b in urep.moved_rhythm_to_lead_bars
        assert b_swap in urep.swapped_dual_bars
        assert b_bleed_clear in urep.cleared_silent_lead_bars

        # Verify exact note moves, HOPO articulation survival on Bar 0 -> Rhythm, swap, and bleed clearing!
        assert [n for n in doc.get_track_notes(0) if n.bar_index == 0] == []
        r0_notes = [n for n in doc.get_track_notes(1) if n.bar_index == 0 and not n.muted]
        assert [n.midi for n in r0_notes] == midis_a
        assert any(n.hopo_origin for n in r0_notes)

        assert [n.midi for n in doc.get_track_notes(0) if n.bar_index == b_donor_b and not n.muted] == midis_b
        assert [n for n in doc.get_track_notes(1) if n.bar_index == b_donor_b] == []

        assert [n.midi for n in doc.get_track_notes(0) if n.bar_index == b_swap and not n.muted] == swap_t1_before
        assert [n.midi for n in doc.get_track_notes(1) if n.bar_index == b_swap and not n.muted] == swap_t0_before

        assert [n for n in doc.get_track_notes(0) if n.bar_index == b_bleed_clear] == []
        assert [n for n in doc.get_track_notes(0) if n.bar_index == b_bleed_rescue] == []
        assert [n.midi for n in doc.get_track_notes(1) if n.bar_index == b_bleed_rescue and not n.muted] == rescue_t0_before

        out_gp = tmp_path / "unscrambled.gp"
        doc.save(out_gp)
        reloaded = GPDocument.load(out_gp)
        for ti in (0, 1):
            assert reloaded.verify_tuning_midi_invariance(ti) == []
            assert reloaded.verify_tie_consistency(ti) == []
            mbs = reloaded.root.findall("MasterBars/MasterBar")
            bids = [int((mb.findtext("Bars") or "").split()[ti]) for mb in mbs]
            assert len(bids) == len(set(bids))

        # Test credit triage verdicts: strong Lead (0.85) + strong Bass (0.82) + masked Rhythm (0.66) => +1 turn (Rhythm only!)
        strong_rep = wrap_rep(0, [mk_ba(i, 0.88, -6.0) for i in range(100)])
        bass_rep = wrap_rep(2, [mk_ba(i, 0.84, -5.0) for i in range(100)])
        masked_rhy_bars = [
            mk_ba(i, 0.45, -5.0, ["pitch_mismatch"]) if i < 30 else mk_ba(i, 0.82, -5.0)
            for i in range(100)
        ]
        weak_rhy_rep = wrap_rep(1, masked_rhy_bars)
        triage = evaluate_stem_credit_triage(
            raw_reports={"lead": (0, strong_rep), "rhythm": (1, weak_rhy_rep), "bass": (2, bass_rep)},
            local_reports={"lead": (0, strong_rep), "rhythm": (1, weak_rhy_rep), "bass": (2, bass_rep)},
        )
        by_part = {v.part: v for v in triage.verdicts}
        assert by_part["lead"].recommend_upload is False
        assert by_part["bass"].recommend_upload is False
        assert by_part["rhythm"].recommend_upload is True
        assert triage.recommended_extra_turns == 1
        assert triage.total_song_turns == 2

    def test_open_bass_pedal_upper_triad_beats_two_string_skip_high_wound_stretch(self) -> None:
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BeatRecord

        tuning = [40, 45, 50, 55, 59, 64]

        def mk_chord(idx: int, sfs_midis: list[tuple[int, int, int]]) -> BeatRecord:
            notes = [
                NoteRecord(
                    occurrence_key=(0, 0, idx, ni),
                    note_id=idx * 10 + ni,
                    beat_id=idx,
                    bar_id=0,
                    voice_id=0,
                    bar_index=0,
                    voice_slot=0,
                    beat_index_in_voice=idx,
                    note_index_in_beat=ni,
                    string_idx=s,
                    fret=f,
                    midi=m,
                )
                for ni, (s, f, m) in enumerate(sfs_midis)
            ]
            return BeatRecord(
                beat_id=idx,
                bar_id=0,
                voice_id=0,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=idx,
                duration_quarters=1.0,
                rhythm_ref=0,
                dynamic="F",
                notes=notes,
            )

        # 1. King Gizzard Float Along Bar 81 D-drone chord (D3=50, F#4=66, A4=69, D5=74):
        #    MUST keep 4-adjacent-string open-D pedal triad x-x-0-11-10-10 [(2,0),(3,11),(4,10),(5,10)]
        #    instead of 2-string-skip Low-E fret-10 stretch 10-x-x-11-10-10 [(0,10),(3,11),(4,10),(5,10)]!
        # 2. Normal mid-neck D major chord (D3=50, A3=57, D4=62, F#4=66) right next to fret 7:
        #    MUST still prefer contiguous fretted A-shape barre x-5-7-7-7-x!
        beats = [
            mk_chord(0, [(0, 10, 50), (3, 11, 66), (4, 10, 69), (5, 10, 74)]),
            mk_chord(1, [(1, 7, 52), (2, 9, 59), (3, 9, 64)]),  # E5 anchor around fret 7-9
            mk_chord(2, [(1, 5, 50), (2, 7, 57), (3, 7, 62), (4, 7, 66)]),
        ]
        assign, _, _ = _optimize_voice_beats(
            beats, tuning=tuning, capo=0, max_fret=22, max_span=4, weights=FretboardWeights()
        )
        assert sorted(assign[0][2]) == [(2, 0), (3, 11), (4, 10), (5, 10)]
        assert sorted(assign[2][2]) == [(1, 5), (2, 7), (3, 7), (4, 7)]

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_bass_missing_bar_fill_rejects_guitar_register_drone_bleed(self) -> None:
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest

        doc = GPDocument.load(WORKSPACE_GP)
        # Clear Bass (Track 2) on Bar 0 and Bar 1
        _replace_bar_with_empty_rest(doc, 2, 0, 4.0)
        _replace_bar_with_empty_rest(doc, 2, 1, 4.0)
        doc._reindex()

        windows = load_bar_windows(None, num_bars=doc.num_bars, default_bpm=120.0)
        # Bar 0 (0..2s): high-register D3/A3 (MIDI 50/57) guitar/sitar drone bleed -> MUST BE REJECTED!
        # Bar 1 (2..4s): genuine bass-register F#1/A1 (MIDI 30/33) notes -> MUST BE FILLED!
        audio_notes = [
            TranscribedNote(0.2, 0.8, 50, 0.85, False),
            TranscribedNote(1.0, 1.8, 57, 0.85, False),
            TranscribedNote(2.2, 2.9, 30, 0.85, False),
            TranscribedNote(3.1, 3.8, 33, 0.85, False),
        ]
        res = propose_refinements(
            doc,
            target_track=2,
            audio_notes=audio_notes,
            bar_windows=windows,
            context_tracks=[2],
            config=RefineConfig(
                enable_pitch_correction=False,
                enable_ghost_deletion=False,
                enable_bend_insertion=False,
                enable_bar_fills=True,
            ),
        )
        filled_bars = [f.bar_index for f in res.bar_fills]
        assert 0 not in filled_bars
        assert 1 in filled_bars

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_hybrid_bar_mapped_transplant_unmapped_id_safety_and_cross_fold_tracking(self) -> None:
        from ai_tab_refiner.merge import (
            _append_new_track_slot,
            _exact_transplant_track,
            _regrid_transplant_track,
            condense_guitar_layers,
        )

        master_doc = GPDocument.load(WORKSPACE_GP)
        src_doc = GPDocument.load(WORKSPACE_GP)

        active_t1_bars = sorted({n.bar_index for n in src_doc.get_track_notes(1) if not n.muted})
        assert len(active_t1_bars) >= 6
        unmapped_active = active_t1_bars[0]
        mapped_check = active_t1_bars[1]
        expected_mapped_notes = len([n for n in src_doc.get_track_notes(1) if n.bar_index == mapped_check])

        # 1. Verify _exact_transplant_track with -1 unmapped sentinel never collides Beat/Bar/Voice IDs
        bar_map = {i: (-1 if i == unmapped_active else i) for i in range(master_doc.num_bars)}
        _exact_transplant_track(master_doc, 1, src_doc, 1, bar_index_map=bar_map)

        assert len([n for n in master_doc.get_track_notes(1) if n.bar_index == unmapped_active]) == 0
        assert len([n for n in master_doc.get_track_notes(1) if n.bar_index == mapped_check]) == expected_mapped_notes
        assert not master_doc.verify_tuning_midi_invariance(1)
        assert not master_doc.verify_tie_consistency(1)

        # 2. Verify hybrid only_bar_indices regrid projects notes back into the unmapped straddle bar
        # without altering any 1-to-1 mapped bars or creating duplicate <Bar id> slots
        wins = load_bar_windows(None, num_bars=master_doc.num_bars, default_bpm=120.0)
        _regrid_transplant_track(
            master_doc,
            1,
            src_doc,
            1,
            master_windows=wins,
            src_windows=wins,
            only_bar_indices={unmapped_active},
        )
        assert len([n for n in master_doc.get_track_notes(1) if n.bar_index == unmapped_active]) > 0
        assert len([n for n in master_doc.get_track_notes(1) if n.bar_index == mapped_check]) == expected_mapped_notes
        seen_bar_ids: set[int] = set()
        for mb in master_doc.root.findall("MasterBars/MasterBar"):
            for tok in (mb.findtext("Bars") or "").split():
                bid = int(tok)
                assert bid not in seen_bar_ids
                seen_bar_ids.add(bid)

        # 3. Verify condense_guitar_layers separates same-stem vs cross-stem folded bar indices
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest

        same_stem_bar = active_t1_bars[2]
        cross_stem_bar = active_t1_bars[3]
        extra_idx = _append_new_track_slot(master_doc, src_doc, 1, track_name="Rhythm Guitar (Layer 2)")
        _exact_transplant_track(master_doc, extra_idx, src_doc, 1)

        # Clear Rhythm (T1) on same_stem_bar (and put identical pitches on Lead T0 to test filling_own_empty_rhythm!),
        # and clear Lead (T0) while keeping Rhythm (T1) occupied on cross_stem_bar
        from ai_tab_refiner.merge import _copy_single_bar_xml

        _copy_single_bar_xml(master_doc, 0, same_stem_bar, src_doc, 1)
        _replace_bar_with_empty_rest(master_doc, 1, same_stem_bar, 4.0)
        _replace_bar_with_empty_rest(master_doc, 0, cross_stem_bar, 4.0)
        # Shift one pitch on extra_idx at cross_stem_bar so it is distinct from Rhythm (T1), not a duplicate!
        ex_first = next(n for n in master_doc.get_track_notes(extra_idx) if n.bar_index == cross_stem_bar and not n.muted)
        df = 2 if ex_first.fret <= 18 else -2
        master_doc.apply_note_pitch_updates(
            [NotePitchUpdate(ex_first.occurrence_key, ex_first.midi + df, ex_first.string_idx, ex_first.fret + df)],
            track_idx=extra_idx,
        )
        # Keep all other extra_idx bars empty so only our two test bars fold
        for bi in range(master_doc.num_bars):
            if bi not in (same_stem_bar, cross_stem_bar):
                _replace_bar_with_empty_rest(master_doc, extra_idx, bi, 4.0)
        master_doc._reindex()

        crep = condense_guitar_layers(master_doc, 0, 1, [extra_idx])
        assert same_stem_bar in crep.folded_rhythm_bar_indices
        assert same_stem_bar not in crep.cross_folded_rhythm_bar_indices
        assert cross_stem_bar in crep.folded_lead_bar_indices
        assert cross_stem_bar in crep.cross_folded_lead_bar_indices

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_analyze_track_ergonomics_reflects_latest_hardening_and_arpeggio_open_pedal(self) -> None:
        from typer.testing import CliRunner
        from ai_tab_refiner.cli import app
        from ai_tab_refiner.fretboard import (
            _enumerate_arpeggio_cell_grips,
            analyze_track_ergonomics,
            is_open_bass_pedal_voicing,
            is_upper_f_shape_inversion,
            optimize_track,
        )

        # 1. Shared voicing exemptions (open-D pedal upper triad x-x-0-11-10-10 & upper F-shape x-x-7-6-5-5)
        assert is_open_bass_pedal_voicing([(2, 0), (3, 11), (4, 10), (5, 10)])
        assert is_open_bass_pedal_voicing([(2, 0), (3, 11), (4, 10), (5, 10), (4, 10), (3, 11)])
        assert not is_open_bass_pedal_voicing([(1, 0), (2, 7)])  # 1 fretted string -> clash, not upper triad!
        assert not is_open_bass_pedal_voicing([(0, 0), (4, 10), (5, 10)])  # 3-string pedal gap -> clash!
        assert is_upper_f_shape_inversion(s_lo=2, f_lo=7, f_hi=5, span=2)
        assert not is_upper_f_shape_inversion(s_lo=0, f_lo=13, f_hi=10, span=3)

        from ai_tab_refiner.fretboard import is_index_rooted_barre

        assert is_index_rooted_barre([(0, 1), (1, 3), (2, 3), (3, 2), (4, 1), (5, 1)], min_f=1, span=2)
        assert is_index_rooted_barre([(1, 10), (2, 12), (3, 10), (4, 11), (5, 10)], min_f=10, span=2)
        assert not is_index_rooted_barre([(0, 13), (1, 12), (2, 10), (3, 10)], min_f=10, span=3)

        # 2. Arpeggiated open-D drone triad (D3=50, F#4=66, A4=69, D5=74) is allowed in standalone cell grips
        tuning = (40, 45, 50, 55, 59, 64)
        arp_grips = _enumerate_arpeggio_cell_grips(
            [50, 66, 69, 74],
            tuning=tuning,
            capo=0,
            max_fret=22,
            max_span=4,
            open_position_max_fret=4.5,
        )
        assert {50: (2, 0), 66: (3, 11), 69: (4, 10), 74: (5, 10)} in arp_grips

        # 3. Analyzer detects raw defects before optimization and confirms reduction after optimization
        doc = GPDocument.load(WORKSPACE_GP)
        before_rep = analyze_track_ergonomics(doc, 0)
        opt_res = optimize_track(doc, 0)
        doc.apply_fingering_updates(opt_res.updates, track_idx=0)
        after_rep = analyze_track_ergonomics(doc, 0)
        assert after_rep.hard_defect_count <= before_rep.hard_defect_count
        assert after_rep.total_fret_travel < before_rep.total_fret_travel
        assert len(after_rep.open_string_bends) == 0
        assert len(after_rep.broken_ties) == 0
        assert len(after_rep.tuning_midi_violations) == 0

        # 4. CLI `inspect --ergonomics` renders the analyzer table cleanly
        runner = CliRunner()
        res = runner.invoke(app, ["inspect", str(WORKSPACE_GP), "--ergonomics"])
        assert res.exit_code == 0
        assert "Fretboard Ergonomics" in res.output

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_refine_stem_routing_dropout_and_sparse_bleed_fill_guard(self) -> None:
        import numpy as np
        from ai_tab_refiner.ears import BarAudioFeatures, BarWindow, TranscribedNote
        from ai_tab_refiner.refine import RefineConfig, propose_refinements

        doc = GPDocument.load(WORKSPACE_GP)
        sr = 22050
        n_bars = min(16, doc.num_bars)
        windows = [BarWindow(bar_index=i, start_sec=float(i), end_sec=float(i + 1)) for i in range(n_bars)]

        # 1. Stem-routing dropout guard: Bass track (2) has active notes across bars 0..15,
        #    but Moises bass.wav is dead silent (-80 dB BFS) on 12/16 bars and loud (0.25 RMS) on 4/16 bars.
        #    ghost_note_deletion MUST skip deleting real Master Bass notes on the 12 unrouted bars.
        y_dropout = np.full(n_bars * sr, 1e-4, dtype=np.float32)  # -80 dB BFS
        t_vec = np.arange(4 * sr, dtype=np.float32) / sr
        y_dropout[12 * sr : 16 * sr] = 0.25 * np.sin(2.0 * np.pi * 82.4 * t_vec)

        res_dropout = propose_refinements(
            doc,
            target_track=2,
            audio_notes=[],
            bar_windows=windows,
            context_tracks=[2],
            audio_mono=y_dropout,
            sample_rate=sr,
            config=RefineConfig(
                enable_pitch_correction=False,
                enable_bend_insertion=False,
                enable_bar_fills=False,
                enable_ghost_deletion=True,
            ),
            sync_source="test",
            audio_file="bass.wav",
        )
        assert len(res_dropout.note_deletions) == 0

        # 2. Sparse-stem cross-guitar bleed fill guard: an empty Lead bar has faint -38 dB BFS bleed
        #    while p95 bar_features falsely reports rms_db = -10.0 dB (due to sparse solo stem).
        #    missing_bar_fill MUST reject the faint -38 dB BFS bleed bar.
        empty_lead_bars = [
            i for i in range(n_bars) if not any(n.bar_index == i for n in doc.get_track_notes(0))
        ]
        if empty_lead_bars:
            eb = empty_lead_bars[0]
            y_sparse = np.full(n_bars * sr, 1e-4, dtype=np.float32)
            t2 = np.arange(2 * sr, dtype=np.float32) / sr
            y_sparse[(n_bars - 2) * sr : n_bars * sr] = 0.25 * np.sin(2.0 * np.pi * 440.0 * t2)
            te = np.arange(sr, dtype=np.float32) / sr
            y_sparse[eb * sr : (eb + 1) * sr] = 0.012 * np.sin(2.0 * np.pi * 261.63 * te)

            fake_feats = {
                i: BarAudioFeatures(bar_index=i, chroma_unit=(1.0,) + (0.0,) * 11, rms_db=-10.0)
                for i in range(n_bars)
            }
            bleed_notes = [
                TranscribedNote(start_sec=eb + 0.1, end_sec=eb + 0.4, midi=60, confidence=0.80),
                TranscribedNote(start_sec=eb + 0.5, end_sec=eb + 0.8, midi=60, confidence=0.80),
            ]
            res_bleed = propose_refinements(
                doc,
                target_track=0,
                audio_notes=bleed_notes,
                bar_windows=windows,
                context_tracks=[0],
                audio_mono=y_sparse,
                sample_rate=sr,
                bar_features=fake_feats,
                config=RefineConfig(
                    enable_pitch_correction=False,
                    enable_bend_insertion=False,
                    enable_ghost_deletion=False,
                    enable_bar_fills=True,
                    min_fill_rms_db=-15.0,
                ),
                sync_source="test",
                audio_file="lead.wav",
            )
            assert all(bf.bar_index != eb for bf in res_bleed.bar_fills)

        # 3. Monophonic lead-solo bleed guard in `condense_guitar_layers`:
        #    If rhythm.gp's secondary track carries monophonic >=3-PC solo bleed matching Lead T0
        #    while Rhythm T1 is empty, it MUST be dropped as a duplicate rather than folded into T1.
        from ai_tab_refiner.merge import _copy_single_bar_xml, _replace_bar_with_empty_rest, condense_guitar_layers, merge_stem_tracks, TrackMergeSpec

        solo_bars = [
            bi
            for bi in range(doc.num_bars)
            if len([n for n in doc.get_track_notes(0) if n.bar_index == bi and not n.muted]) >= 4
            and len({n.midi % 12 for n in doc.get_track_notes(0) if n.bar_index == bi and not n.muted}) >= 3
            and max(
                (len([n for n in bt.notes if not n.muted]) for bt in doc.get_track_beats(0) if bt.bar_index == bi and bt.notes),
                default=0,
            ) == 1
        ]
        if solo_bars:
            sb = solo_bars[0]
            tmp_doc, _ = merge_stem_tracks(
                WORKSPACE_GP,
                [TrackMergeSpec(source_gp=WORKSPACE_GP, source_track_idx=0, target_track_idx=None, track_name="Rhythm Guitar (Layer 2)")],
            )
            extra_t = len(tmp_doc.list_tracks()) - 1
            for bi in range(tmp_doc.num_bars):
                if bi != sb:
                    _replace_bar_with_empty_rest(tmp_doc, extra_t, bi, 4.0)
            _replace_bar_with_empty_rest(tmp_doc, 1, sb, 4.0)
            crep_solo = condense_guitar_layers(tmp_doc, 0, 1, [extra_t])
            assert sb not in crep_solo.folded_rhythm_bar_indices
            assert crep_solo.dropped_duplicate_bars >= 1

    def test_hardened_fretboard_hopo_span_shell_pinch_dyad_slides_and_open_pivots(self) -> None:
        from ai_tab_refiner.fretboard import (
            FretboardWeights,
            _emission_cost,
            _match_articulated_legato_pairs,
            _optimize_voice_beats,
            is_compact_shell_voicing,
            is_reachable_hopo_span,
            is_upper_f_shape_inversion,
        )
        from ai_tab_refiner.gp_io import BeatRecord, NoteRecord

        def mk_n(
            midi: int,
            s: int,
            f: int,
            *,
            hopo_o: bool = False,
            hopo_d: bool = False,
            slide: int | None = None,
            muted: bool = False,
            b_idx: int = 0,
            idx: int = 0,
        ) -> NoteRecord:
            return NoteRecord(
                occurrence_key=(1, 0, b_idx, idx),
                note_id=b_idx * 10 + idx + 1,
                beat_id=b_idx + 1,
                bar_id=1,
                voice_id=1,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=b_idx,
                note_index_in_beat=idx,
                string_idx=s,
                fret=f,
                midi=midi,
                muted=muted,
                hopo_origin=hopo_o,
                hopo_destination=hopo_d,
                slide_flags=slide,
            )

        def mk_bt(b_idx: int, dur: float, ns: list[NoteRecord]) -> BeatRecord:
            return BeatRecord(
                beat_id=b_idx + 1,
                bar_id=1,
                voice_id=1,
                bar_index=0,
                voice_slot=0,
                beat_index_in_voice=b_idx,
                rhythm_ref=0,
                duration_quarters=dur,
                dynamic="F",
                notes=ns,
            )

        w = FretboardWeights()
        guitar_tuning = (40, 45, 50, 55, 59, 64)

        # 1. Reachable HOPO span: 4 frets max below fret 10 (blocks s0:f1h6), 5 frets at min_fret >= 10 (allows 19p14)
        assert is_reachable_hopo_span(1, 5)
        assert not is_reachable_hopo_span(1, 6)
        assert not is_reachable_hopo_span(6, 11)
        assert is_reachable_hopo_span(19, 14)
        assert not is_reachable_hopo_span(11, 17)
        assert is_reachable_hopo_span(0, 7)

        # 2. Compact jazz shell pinch (`1-x-x-x-1-x` F2+C4 & `x-1-x-x-1-x` Bb2+C4) beats nut-position 4-fret stretch (`1..5`)
        shell_notes = [mk_n(41, 0, 1, idx=0), mk_n(60, 4, 1, idx=1)]
        v_shell = ((0, 1), (4, 1))
        v_nut_stretch = ((0, 1), (3, 5))
        assert is_compact_shell_voicing(v_shell, shell_notes)
        # Standard octave (12 st, Bb2=46 + Bb3=58) is NOT a compound >=14 st shell so it keeps 1-string-skip octave
        oct_notes = [mk_n(46, 0, 6, idx=0), mk_n(58, 3, 3, idx=1)]
        assert not is_compact_shell_voicing(((0, 6), (3, 3)), oct_notes)
        assert _emission_cost(v_shell, v_nut_stretch, shell_notes, False, w) < _emission_cost(
            v_nut_stretch, v_nut_stretch, shell_notes, False, w
        )

        # 3. Movable A-string C7-shape (`x-7-6-7-5-x`) and D-string F-shape (`x-x-7-6-5-5`) exemptions
        assert is_upper_f_shape_inversion(s_lo=1, f_lo=7, f_hi=5, span=2)
        assert is_upper_f_shape_inversion(s_lo=2, f_lo=7, f_hi=5, span=2)
        assert not is_upper_f_shape_inversion(s_lo=0, f_lo=7, f_hi=5, span=2)

        # 4. Multi-note dyad slide string-locking (including mixed muted inner strings like `2-x-2-2 -> 4-x-4-4`)
        b_prev = [mk_n(53, 2, 3, slide=1, idx=0), mk_n(45, 1, 0, muted=True, idx=1), mk_n(65, 4, 6, slide=1, idx=2)]
        b_cur = [mk_n(48, 1, 3, idx=0), mk_n(60, 3, 5, idx=1)]
        pairs = _match_articulated_legato_pairs(b_prev, b_cur)
        assert len(pairs) == 2

        # Octave slide F3/F4 -> C3/C4 locks both notes onto the same string pair (`s1,s3`)
        bt1 = mk_bt(0, 1.0, [mk_n(53, 2, 3, slide=1, b_idx=0, idx=0), mk_n(65, 4, 6, slide=1, b_idx=0, idx=1)])
        bt2 = mk_bt(1, 1.0, [mk_n(48, 1, 3, b_idx=1, idx=0), mk_n(60, 3, 5, b_idx=1, idx=1)])
        assigns, _, _ = _optimize_voice_beats([bt1, bt2], guitar_tuning, 0, 22, 4, w)
        v1_opt = assigns[0][2]
        v2_opt = assigns[1][2]
        assert {s for s, _ in v1_opt} == {s for s, _ in v2_opt}

        # 5. Open-string pivot hand-anchor continuity: C5 (min fret 8) -> open D (0.5q) -> C4 stays at fret >= 5 instead of teleporting to s4:f1
        bt_hi = mk_bt(0, 0.5, [mk_n(72, 5, 8, b_idx=0, idx=0)])
        bt_op = mk_bt(1, 0.5, [mk_n(50, 2, 0, b_idx=1, idx=0)])
        bt_af = mk_bt(2, 0.5, [mk_n(60, 4, 1, b_idx=2, idx=0)])
        assigns_piv, _, _ = _optimize_voice_beats([bt_hi, bt_op, bt_af], guitar_tuning, 0, 22, 4, w)
        assert assigns_piv[2][2][0][1] >= 5

    def test_sparse_stem_credit_triage_detects_silence_inflated_dual_guitar_masking(self) -> None:
        from ai_tab_refiner.ears import AuditReport, BarAudit
        from ai_tab_refiner.merge import evaluate_stem_credit_triage

        # 63-bar song where Lead is silent (-50 dB -> CQT 1.0, Jaccard 1.0) on 41 bars
        # and active (-6 dB) on 22 dual-guitar bars, 7 of which are masked (CQT 0.45, Jaccard 0.15).
        # Whole-song Lead score is inflated above 0.80 by the 41 silent bars, yet active-bar
        # fidelity (7/22 = 31.8% masked, active CQT < 0.80, active Jaccard < 0.58) MUST trigger UPLOAD.
        lead_bars: list[BarAudit] = []
        rhy_bars: list[BarAudit] = []
        for bi in range(63):
            rhy_bars.append(
                BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=12, audio_note_count=10,
                    tab_pitch_classes=["G#", "B", "D#"], audio_pitch_classes=["G#", "B", "D#"],
                    jaccard=0.85, flags=[], chroma_sim=0.88, guitar_db=-6.0,
                    tab_attack_count=4, audio_attack_count=6,
                )
            )
            if bi < 41:
                lead_bars.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=0, audio_note_count=0,
                        tab_pitch_classes=[], audio_pitch_classes=[],
                        jaccard=1.0, flags=[], chroma_sim=1.0, guitar_db=-52.0,
                        tab_attack_count=0, audio_attack_count=0,
                    )
                )
            elif bi < 56:
                lead_bars.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=8, audio_note_count=8,
                        tab_pitch_classes=["D#"], audio_pitch_classes=["D#", "G#"],
                        jaccard=0.65, flags=[], chroma_sim=0.86, guitar_db=-5.0,
                        tab_attack_count=8, audio_attack_count=8,
                    )
                )
            else:
                lead_bars.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=6, audio_note_count=12,
                        tab_pitch_classes=["F#", "G#"], audio_pitch_classes=["C#", "F"],
                        jaccard=0.10, flags=["pitch_mismatch"], chroma_sim=0.45, guitar_db=-4.0,
                        tab_attack_count=6, audio_attack_count=12,
                    )
                )

        l_rep = AuditReport(
            gp_file="m.gp", audio_file="l.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=63, mean_jaccard=sum(b.jaccard for b in lead_bars) / 63,
            flagged_count=7, flag_counts={"pitch_mismatch": 7}, bars=lead_bars,
        )
        r_rep = AuditReport(
            gp_file="m.gp", audio_file="r.wav", track_idx=1, track_indices=[1],
            track_name="Rhythm", track_names=["Rhythm"], youtube_video_id=None, sync_source="sync",
            num_bars=63, mean_jaccard=0.85, flagged_count=0, flag_counts={}, bars=rhy_bars,
        )
        reports = {"lead": (0, l_rep), "rhythm": (1, r_rep)}
        triage = evaluate_stem_credit_triage(reports, reports)
        by_part = {v.part: v for v in triage.verdicts}
        assert by_part["lead"].local_score > 0.78
        assert by_part["lead"].recommend_upload is True
        assert by_part["rhythm"].recommend_upload is False

        # Also cover long jam-song case (e.g. Her and I: 235 bars, 155 silent Lead bars inflating
        # whole-song CQT > 0.85 and active Jaccard = 0.580, while 22/80 = 27.5% dual-guitar bars
        # are masked, 8 active Lead dropout bars remain empty, and active CQT is 0.656 < 0.70).
        long_lead: list[BarAudit] = []
        long_rhy: list[BarAudit] = []
        for bi in range(235):
            long_rhy.append(
                BarAudit(
                    bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                    tab_note_count=20, audio_note_count=16,
                    tab_pitch_classes=["B", "D#", "G#"], audio_pitch_classes=["B", "D#", "G#"],
                    jaccard=0.82, flags=[], chroma_sim=0.86, guitar_db=-6.0,
                    tab_attack_count=6, audio_attack_count=8,
                )
            )
            if bi < 155:
                long_lead.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=0, audio_note_count=0,
                        tab_pitch_classes=[], audio_pitch_classes=[],
                        jaccard=1.0, flags=[], chroma_sim=1.0, guitar_db=-52.0,
                    )
                )
            elif bi < 213:
                long_lead.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=6, audio_note_count=6,
                        tab_pitch_classes=["D#", "F"], audio_pitch_classes=["D#", "F"],
                        jaccard=0.80, flags=[], chroma_sim=0.86, guitar_db=-5.0,
                        tab_attack_count=6, audio_attack_count=6,
                    )
                )
            elif bi < 227:
                long_lead.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=2, audio_note_count=7,
                        tab_pitch_classes=["D"], audio_pitch_classes=["C#", "F"],
                        jaccard=0.0, flags=[], chroma_sim=0.25, guitar_db=-5.0,
                        tab_attack_count=2, audio_attack_count=7,
                    )
                )
            else:
                long_lead.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=0, audio_note_count=5,
                        tab_pitch_classes=[], audio_pitch_classes=["C#", "F"],
                        jaccard=0.0, flags=["empty_tab_active_audio"], chroma_sim=0.0, guitar_db=-3.0,
                        tab_attack_count=0, audio_attack_count=5,
                    )
                )
        ll_rep = AuditReport(
            gp_file="m.gp", audio_file="l.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=235, mean_jaccard=sum(b.jaccard for b in long_lead) / 235,
            flagged_count=8, flag_counts={"empty_tab_active_audio": 8}, bars=long_lead,
        )
        lr_rep = AuditReport(
            gp_file="m.gp", audio_file="r.wav", track_idx=1, track_indices=[1],
            track_name="Rhythm", track_names=["Rhythm"], youtube_video_id=None, sync_source="sync",
            num_bars=235, mean_jaccard=0.82, flagged_count=0, flag_counts={}, bars=long_rhy,
        )
        triage_long = evaluate_stem_credit_triage(
            {"lead": (0, ll_rep), "rhythm": (1, lr_rep)},
            {"lead": (0, ll_rep), "rhythm": (1, lr_rep)},
        )
        by_long = {v.part: v for v in triage_long.verdicts}
        assert by_long["lead"].local_cqt > 0.85
        assert by_long["lead"].recommend_upload is True

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_strip_silent_stem_drum_bleed_and_bar_fill_semitone_clash_guard(self) -> None:
        from ai_tab_refiner.ears import AuditReport, BarAudit, BarWindow, TranscribedNote
        from ai_tab_refiner.merge import strip_silent_stem_drum_bleed
        from ai_tab_refiner.refine import _quantize_bar_fill

        # 1. `_quantize_bar_fill` must never stack a 1-2 semitone cluster (e.g. D4 + C#4) on one beat
        win = BarWindow(bar_index=0, start_sec=0.0, end_sec=2.0)
        q_res = _quantize_bar_fill(
            bar_index=0,
            win=win,
            bar_quarters=4.0,
            bar_audio=[
                TranscribedNote(start_sec=0.02, end_sec=0.45, midi=62, confidence=0.72, has_pitch_bend=False),
                TranscribedNote(start_sec=0.04, end_sec=0.45, midi=61, confidence=0.65, has_pitch_bend=False),
                TranscribedNote(start_sec=0.03, end_sec=0.45, midi=66, confidence=0.60, has_pitch_bend=False),
            ],
            tuning=(40, 45, 50, 55, 59, 64),
            capo=0,
            ref_fret=5,
            max_fret=22,
        )
        assert q_res is not None
        fill, _ = q_res
        b0_midis = [n.midi for n in fill.beats[0].notes]
        assert b0_midis == [62, 66]

        # 2. `strip_silent_stem_drum_bleed` clears silent < -30 dB monotone bars and active 0-Jaccard drone continuations
        doc = GPDocument.load(WORKSPACE_GP)
        active = [
            bi
            for bi in range(doc.num_bars)
            if any(not n.muted for n in doc.get_track_notes(0) if n.bar_index == bi)
        ][:5]
        assert len(active) == 5
        # Force all pitched notes in those 5 bars to monotone E4 (MIDI 64 = s4:f5)
        updates: list[NotePitchUpdate] = []
        for n in doc.get_track_notes(0):
            if n.bar_index in active and not n.muted:
                updates.append(NotePitchUpdate(n.occurrence_key, 64, 4, 5))
        doc.apply_note_pitch_updates(updates, track_idx=0)

        bars_audit: list[BarAudit] = []
        for bi in range(doc.num_bars):
            if bi in active[:3]:
                bars_audit.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=8, audio_note_count=0, tab_pitch_classes=["E"],
                        audio_pitch_classes=[], jaccard=0.0, flags=["silent_audio_active_tab"],
                        chroma_sim=0.22, guitar_db=-52.0,
                    )
                )
            elif bi == active[3]:
                # Loud active bar where stuck E4 loop continues with 0.0 Jaccard & 0.18 CQT -> MUST clear
                bars_audit.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=8, audio_note_count=8, tab_pitch_classes=["E"],
                        audio_pitch_classes=["D#"], jaccard=0.0, flags=["pitch_mismatch"],
                        chroma_sim=0.18, guitar_db=-3.0,
                    )
                )
            elif bi == active[4]:
                # Genuine active E4 bar with 1.0 Jaccard & 0.92 CQT -> MUST keep
                bars_audit.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=8, audio_note_count=8, tab_pitch_classes=["E"],
                        audio_pitch_classes=["E"], jaccard=1.0, flags=[],
                        chroma_sim=0.92, guitar_db=-4.0,
                    )
                )
            else:
                bars_audit.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=1, audio_note_count=1, tab_pitch_classes=["F#"],
                        audio_pitch_classes=["F#"], jaccard=1.0, flags=[],
                        chroma_sim=0.90, guitar_db=-6.0,
                    )
                )
        rep = AuditReport(
            gp_file="s.gp", audio_file="l.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=doc.num_bars, mean_jaccard=0.8, flagged_count=4, flag_counts={}, bars=bars_audit,
        )
        cleared = strip_silent_stem_drum_bleed(doc, 0, rep)
        assert cleared == sorted(active[:4])
        assert any(n.bar_index == active[4] for n in doc.get_track_notes(0))

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_any_string_legato_long_rest_reset_tenth_shell_and_unison_box_drift(self) -> None:
        from ai_tab_refiner.fretboard import (
            FretboardWeights,
            _optimize_voice_beats,
            analyze_track_ergonomics,
            can_play_hopo_on_any_string,
            can_play_slide_on_any_string,
            is_compact_shell_voicing,
            optimize_track,
        )
        from ai_tab_refiner.gp_io import BeatRecord, FingeringUpdate, NoteRecord

        def mk_n(
            midi: int,
            s: int,
            f: int,
            *,
            bar: int = 0,
            b_idx: int = 0,
            idx: int = 0,
            hopo_o: bool = False,
            hopo_d: bool = False,
            slide: int | None = None,
        ) -> NoteRecord:
            return NoteRecord(
                occurrence_key=(bar, 0, b_idx, idx),
                note_id=bar * 100 + b_idx * 10 + idx + 1,
                beat_id=bar * 100 + b_idx + 1,
                bar_id=bar + 1,
                voice_id=bar + 1,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=b_idx,
                note_index_in_beat=idx,
                string_idx=s,
                fret=f,
                midi=midi,
                hopo_origin=hopo_o,
                hopo_destination=hopo_d,
                slide_flags=slide,
            )

        def mk_bt(bar: int, b_idx: int, dur: float, ns: list[NoteRecord]) -> BeatRecord:
            return BeatRecord(
                beat_id=bar * 100 + b_idx + 1,
                bar_id=bar + 1,
                voice_id=bar + 1,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=b_idx,
                rhythm_ref=0,
                duration_quarters=dur,
                dynamic="F",
                notes=ns,
            )

        guitar_tuning = (40, 45, 50, 55, 59, 64)
        bass_tuning = (28, 33, 38, 43)
        w = FretboardWeights()

        # 1. D + high-e 10th fingerstyle shell pinch (`x-x-2-x-x-4`, E3+G#4 = 16 st)
        tenth_notes = [mk_n(52, 2, 2, idx=0), mk_n(68, 5, 4, idx=1)]
        assert is_compact_shell_voicing(((2, 2), (5, 4)), tenth_notes)

        # 2. Any-shared-string HOPO (`G#3 -> F#3` written as `s3:f1p -> s2:f4` where F#3 < G3 open)
        #    MUST be recognized as playable on `s2` (`s2:f6p4`) and locked onto `s2` by Viterbi!
        pn_h = mk_n(56, 3, 1, b_idx=1, hopo_o=True)
        cn_h = mk_n(54, 2, 4, b_idx=2, hopo_d=True)
        assert can_play_hopo_on_any_string(pn_h, cn_h, guitar_tuning)
        hopo_beats = [
            mk_bt(0, 0, 0.5, [mk_n(56, 3, 1, b_idx=0)]),
            mk_bt(0, 1, 0.5, [pn_h]),
            mk_bt(0, 2, 0.5, [cn_h]),
        ]
        assigns_h, _, _ = _optimize_voice_beats(hopo_beats, guitar_tuning, 0, 22, 4, w)
        assert assigns_h[1][2][0][0] == assigns_h[2][2][0][0] == 2

        # 3. Any-shared-string connected slide (`D#2 -> G1` written `s1:f6\ -> s0:f3` -> `s0:f11\3`)
        pn_s = mk_n(39, 1, 6, b_idx=0, slide=1)
        cn_s = mk_n(31, 0, 3, b_idx=1)
        assert can_play_slide_on_any_string(pn_s, cn_s, bass_tuning)
        assigns_s, _, _ = _optimize_voice_beats(
            [mk_bt(0, 0, 0.5, [pn_s]), mk_bt(0, 1, 0.5, [cn_s])], bass_tuning, 0, 22, 4, w
        )
        assert assigns_s[0][2] == ((0, 11),) and assigns_s[1][2] == ((0, 3),)

        # 4. Multi-bar rest (>= 8.0 quarters) resets stale high anchor so `B2->C#3->D#3->G3` starts at `s1:f2` instead of `s0:f7`
        rest_beats = [
            mk_bt(0, 0, 1.0, [mk_n(68, 4, 9, bar=0, b_idx=0)]),
            mk_bt(1, 0, 12.0, []),
            mk_bt(4, 0, 0.5, [mk_n(47, 0, 7, bar=4, b_idx=0)]),
            mk_bt(4, 1, 0.5, [mk_n(49, 1, 4, bar=4, b_idx=1)]),
            mk_bt(4, 2, 0.5, [mk_n(51, 2, 1, bar=4, b_idx=2)]),
            mk_bt(4, 3, 0.5, [mk_n(55, 3, 0, bar=4, b_idx=3)]),
        ]
        assigns_r, _, _ = _optimize_voice_beats(rest_beats, guitar_tuning, 0, 22, 4, w)
        assert assigns_r[1][2] == ((1, 2),)

        # 5. Intra-bar unison position drift: `analyze_track_ergonomics` flags same-pitch >=4-fret mid-bar drift
        #    and `optimize_track` consolidates it to 0 defects.
        doc = GPDocument.load(WORKSPACE_GP)
        # Find a bar on Lead T0 with >= 4 single-note beats and force a duplicate pitch onto two strings >=4 frets apart
        t0_beats = [b for b in doc.get_track_beats(0, voice_slot=0, include_rests=False)]
        by_b: dict[int, list[BeatRecord]] = {}
        for bt in t0_beats:
            by_b.setdefault(bt.bar_index, []).append(bt)
        cand_bar = next(
            (
                bi
                for bi, bl in sorted(by_b.items())
                if len(bl) >= 4
                and all(
                    len(x.notes) == 1
                    and not x.notes[0].muted
                    and not x.notes[0].tie_origin
                    and not x.notes[0].tie_destination
                    and not x.notes[0].slide_flags
                    for x in bl
                )
            ),
            None,
        )
        if cand_bar is not None:
            # Put G#3 (56) at s1:f11 on beat 0 and s2:f6 on beat 2, and F#3 (54) at s1:f9 / s2:f4 on remaining beats
            bl = by_b[cand_bar]
            p_ups = []
            for k, bt in enumerate(bl):
                n0 = bt.notes[0]
                if k == 0:
                    p_ups.append(NotePitchUpdate(n0.occurrence_key, 56, 1, 11))
                elif k == 1:
                    p_ups.append(NotePitchUpdate(n0.occurrence_key, 54, 1, 9))
                elif k % 2 == 0:
                    p_ups.append(NotePitchUpdate(n0.occurrence_key, 56, 2, 6))
                else:
                    p_ups.append(NotePitchUpdate(n0.occurrence_key, 54, 2, 4))
            doc.apply_note_pitch_updates(p_ups, track_idx=0)
            eb = analyze_track_ergonomics(doc, 0)
            assert any(iss.bar_index == cand_bar for iss in eb.unison_position_drifts)
            assert eb.hard_defect_count >= 1
            res = optimize_track(doc, 0)
            doc.apply_fingering_updates(res.updates, track_idx=0)
            ea = analyze_track_ergonomics(doc, 0)
            assert not any(iss.bar_index == cand_bar for iss in ea.unison_position_drifts)

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_two_pc_drum_bleed_loop_tied_chain_cqt_fix_and_distinct_solo_fill(self) -> None:
        from ai_tab_refiner.ears import AuditReport, BarAudioFeatures, BarAudit, BarWindow, TranscribedNote
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest, strip_silent_stem_drum_bleed
        from ai_tab_refiner.refine import RefineConfig, apply_refinements, propose_refinements

        doc = GPDocument.load(WORKSPACE_GP)

        # 1. 2-PC power-chord drum-bleed loop (`{D, A}` = MIDI 50, 57):
        #    10 silent (< -30 dB) bars establish the `{D, A}` stuck decoder loop, clearing an active
        #    `<= 0.20`-Jaccard / `< 0.38`-CQT continuation bar while keeping a genuine `0.90`-CQT `{D, A}` bar.
        for bi in range(12):
            _replace_bar_with_empty_rest(doc, 0, bi, 4.0)
        doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=bi,
                    beats=[
                        BarFillBeat(duration_quarters=2.0, notes=[BarFillNote(midi=50, string_idx=2, fret=0)]),
                        BarFillBeat(duration_quarters=2.0, notes=[BarFillNote(midi=57, string_idx=3, fret=2)]),
                    ],
                )
                for bi in range(12)
            ],
            track_idx=0,
        )
        audits: list[BarAudit] = []
        for bi in range(doc.num_bars):
            if bi < 10:
                audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=2, audio_note_count=0, tab_pitch_classes=["D", "A"],
                        audio_pitch_classes=[], jaccard=0.0, flags=["silent_audio_active_tab"],
                        chroma_sim=0.20, guitar_db=-48.0,
                    )
                )
            elif bi == 10:
                audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=2, audio_note_count=6, tab_pitch_classes=["D", "A"],
                        audio_pitch_classes=["C", "D#", "F#", "A"], jaccard=0.20, flags=["pitch_mismatch"],
                        chroma_sim=0.34, guitar_db=-8.5,
                    )
                )
            elif bi == 11:
                audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=2, audio_note_count=6, tab_pitch_classes=["D", "A"],
                        audio_pitch_classes=["D", "A"], jaccard=1.0, flags=[],
                        chroma_sim=0.92, guitar_db=-6.0,
                    )
                )
            else:
                audits.append(
                    BarAudit(
                        bar_index=bi, start_sec=float(bi), end_sec=float(bi + 1),
                        tab_note_count=4, audio_note_count=4, tab_pitch_classes=["E"],
                        audio_pitch_classes=["E"], jaccard=1.0, flags=[],
                        chroma_sim=0.90, guitar_db=-6.0,
                    )
                )
        rep = AuditReport(
            gp_file="s.gp", audio_file="l.wav", track_idx=0, track_indices=[0],
            track_name="Lead", track_names=["Lead"], youtube_video_id=None, sync_source="sync",
            num_bars=doc.num_bars, mean_jaccard=0.8, flagged_count=11, flag_counts={}, bars=audits,
        )
        cleared = strip_silent_stem_drum_bleed(doc, 0, rep)
        assert list(range(11)) == [c for c in cleared if c <= 11]
        assert any(n.bar_index == 11 for n in doc.get_track_notes(0))

        # 2. Multi-bar tied-chain CQT replacement + high-register distinct solo fill over active sibling Rhythm:
        #    Find an existing >= 2-bar single-note tie chain on Lead T0 (or build one across bars 0->1),
        #    and verify Pass A0 updates all tied members together with 0 tie errors, while Pass D fills
        #    an empty Lead bar (bar 2) when solo audio has >= 3 loud high-register solo hits >= +7 st above Rhythm.
        _replace_bar_with_empty_rest(doc, 0, 0, 4.0)
        _replace_bar_with_empty_rest(doc, 0, 1, 4.0)
        _replace_bar_with_empty_rest(doc, 0, 2, 4.0)
        doc.apply_bar_fills(
            [
                BarFill(bar_index=0, beats=[BarFillBeat(duration_quarters=4.0, notes=[BarFillNote(midi=61, string_idx=3, fret=6)])]),
                BarFill(bar_index=1, beats=[BarFillBeat(duration_quarters=4.0, notes=[BarFillNote(midi=61, string_idx=3, fret=6)])]),
            ],
            track_idx=0,
        )
        # Connect bar 0 -> bar 1 with a valid GP8 tie
        from lxml import etree

        b0_n = doc.get_track_notes(0)[0]
        b1_n = next(n for n in doc.get_track_notes(0) if n.bar_index == 1)
        etree.SubElement(doc._notes_by_id[b0_n.note_id], "Tie", origin="true", destination="false")
        etree.SubElement(doc._notes_by_id[b1_n.note_id], "Tie", origin="false", destination="true")
        doc._reindex()
        assert doc.verify_tie_consistency(0) == []

        # Put low-register rhythm chords (max MIDI <= 65) on Track 1 bar 2
        _replace_bar_with_empty_rest(doc, 1, 2, 4.0)
        doc.apply_bar_fills(
            [BarFill(bar_index=2, beats=[BarFillBeat(duration_quarters=4.0, notes=[BarFillNote(midi=63, string_idx=4, fret=4)])])],
            track_idx=1,
        )

        wins = [BarWindow(bar_index=i, start_sec=float(i * 2), end_sec=float((i + 1) * 2)) for i in range(doc.num_bars)]
        f_chroma = tuple(0.82 if pc == 5 else (0.22 if pc == 1 else 0.05) for pc in range(12))  # F (pc=5) dominates C# (pc=1)
        gs_chroma = tuple(0.85 if pc == 8 else 0.05 for pc in range(12))  # G#5 (MIDI 80, pc=8) solo on bar 2
        feats = {
            i: BarAudioFeatures(
                bar_index=i,
                chroma_unit=(f_chroma if i in (0, 1) else (gs_chroma if i == 2 else (1.0,) + (0.0,) * 11)),
                rms_db=(-2.0 if i in (0, 1, 2) else -50.0),
            )
            for i in range(doc.num_bars)
        }
        bp_notes = [
            TranscribedNote(0.2, 1.0, 65, 0.56, False),
            TranscribedNote(1.1, 1.9, 65, 0.54, False),
            TranscribedNote(2.1, 3.8, 65, 0.52, False),
            # Bar 2 (4.0..6.0s): 4 loud high-register G#5 (MIDI 80 >= 63 + 7) solo notes!
            TranscribedNote(4.1, 4.5, 80, 0.72, False),
            TranscribedNote(4.6, 5.0, 80, 0.74, False),
            TranscribedNote(5.1, 5.5, 80, 0.73, False),
            TranscribedNote(5.6, 5.9, 80, 0.70, False),
        ]
        res_ref = propose_refinements(
            doc,
            target_track=0,
            audio_notes=bp_notes,
            bar_windows=wins,
            context_tracks=[0],
            fill_context_tracks=[0, 1],
            bar_features=feats,
            config=RefineConfig(enable_bend_insertion=False, enable_ghost_deletion=False),
        )
        apply_refinements(doc, res_ref)
        assert doc.verify_tie_consistency(0) == []
        assert doc.verify_tuning_midi_invariance(0) == []
        assert [n.midi for n in doc.get_track_notes(0) if n.bar_index in (0, 1)] == [65, 65]
        assert any(n.bar_index == 2 and n.midi == 80 for n in doc.get_track_notes(0))

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_split_block_chord_cross_bar_tie_unison_drift_and_single_string_crawl(self) -> None:
        from lxml import etree
        from ai_tab_refiner.fretboard import (
            FretboardWeights,
            _optimize_voice_beats,
            analyze_track_ergonomics,
            is_split_block_chord_gap,
            optimize_track,
        )
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BeatRecord, NoteRecord
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest

        def mk_n(midi: int, s: int, f: int, *, bar: int = 0, b_idx: int = 0, idx: int = 0) -> NoteRecord:
            return NoteRecord(
                occurrence_key=(bar, 0, b_idx, idx),
                note_id=bar * 100 + b_idx * 10 + idx + 1,
                beat_id=bar * 100 + b_idx + 1,
                bar_id=bar + 1,
                voice_id=bar + 1,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=b_idx,
                note_index_in_beat=idx,
                string_idx=s,
                fret=f,
                midi=midi,
            )

        def mk_bt(bar: int, b_idx: int, dur: float, ns: list[NoteRecord]) -> BeatRecord:
            return BeatRecord(
                beat_id=bar * 100 + b_idx + 1,
                bar_id=bar + 1,
                voice_id=bar + 1,
                bar_index=bar,
                voice_slot=0,
                beat_index_in_voice=b_idx,
                rhythm_ref=0,
                duration_quarters=dur,
                dynamic="F",
                notes=ns,
            )

        guitar_tuning = (40, 45, 50, 55, 59, 64)
        bass_tuning = (28, 33, 38, 43)
        w = FretboardWeights()

        # 1. Split-block inner-string-hole chords (`x-6-6-x-4-4` Her & I Bar 19, `1-3-3-x-1-x` Random Co Bar 139)
        #    MUST be flagged & relocated to contiguous 4-string voicings, whereas standard single-bass-root
        #    jazz 7th skip chords (`6-x-6-6-6-x` Bbm7, `4-x-6-5-4-x` Ab) MUST return False.
        split_notes = [mk_n(51, 1, 6, idx=0), mk_n(56, 2, 6, idx=1), mk_n(63, 4, 4, idx=2), mk_n(68, 5, 4, idx=3)]
        assert is_split_block_chord_gap(((1, 6), (2, 6), (4, 4), (5, 4)), split_notes)
        bbm7_notes = [mk_n(46, 0, 6, idx=0), mk_n(56, 2, 6, idx=1), mk_n(61, 3, 6, idx=2), mk_n(65, 4, 6, idx=3)]
        assert not is_split_block_chord_gap(((0, 6), (2, 6), (3, 6), (4, 6)), bbm7_notes)

        assigns_split, _, _ = _optimize_voice_beats([mk_bt(0, 0, 1.0, split_notes)], guitar_tuning, 0, 22, 4, w)
        opt_split = assigns_split[0][2]
        assert not is_split_block_chord_gap(opt_split, split_notes)
        opt_strs = sorted(s for s, _ in opt_split)
        assert [opt_strs[k + 1] - opt_strs[k] for k in range(len(opt_strs) - 1)] == [1, 1, 1]

        # 2. Non-monotonic >=6-fret single-string crawl (Her & I Bass Bar 97 `G:8,8,8,6,8,6,3,1`)
        #    consolidates into a compact 2-fret 2-string box (`G:8,6 + D:8,6`), while monotone scale descents stay untouched.
        crawl_seq = [(3, 8, 51), (3, 8, 51), (3, 8, 51), (3, 6, 49), (3, 8, 51), (3, 6, 49), (3, 3, 46), (3, 1, 44)]
        crawl_beats = [mk_bt(0, k, 0.5, [mk_n(m, s, f, bar=0, b_idx=k)]) for k, (s, f, m) in enumerate(crawl_seq)]
        assigns_crawl, _, _ = _optimize_voice_beats(crawl_beats, bass_tuning, 0, 22, 4, w)
        crawl_opt_frets = [v[0][1] for _, _, v, _ in assigns_crawl]
        assert (max(crawl_opt_frets) - min(crawl_opt_frets)) <= 2
        assert len({v[0][0] for _, _, v, _ in assigns_crawl}) == 2

        # 3. Cross-bar single-note tie unison position drift (Her & I Bass Bar 210 -> Bar 211):
        #    Bar 0 plays G#2(44)/D#3(51)/G#3(56) at frets 11-13 then drifts to G:8(51)->D:6(44) tied into Bar 1 beat 0 D:6(44).
        #    `analyze_track_ergonomics` MUST detect `unison_position_drift` on Bar 0, and `optimize_track`
        #    MUST consolidate Bar 0 + Bar 1's tied downbeat into `frets 11-13` with 0 tie errors and 0 defects.
        doc = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(doc, 2, 0, 4.0)
        _replace_bar_with_empty_rest(doc, 2, 1, 4.0)
        doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=[
                        BarFillBeat(duration_quarters=1.0, notes=[BarFillNote(midi=44, string_idx=1, fret=11)]),
                        BarFillBeat(duration_quarters=0.5, notes=[BarFillNote(midi=51, string_idx=2, fret=13)]),
                        BarFillBeat(duration_quarters=0.5, notes=[BarFillNote(midi=56, string_idx=3, fret=13)]),
                        BarFillBeat(duration_quarters=1.0, notes=[BarFillNote(midi=44, string_idx=1, fret=11)]),
                        BarFillBeat(duration_quarters=0.5, notes=[BarFillNote(midi=51, string_idx=3, fret=8)]),
                        BarFillBeat(duration_quarters=0.5, notes=[BarFillNote(midi=44, string_idx=2, fret=6)]),
                    ],
                ),
                BarFill(
                    bar_index=1,
                    beats=[
                        BarFillBeat(duration_quarters=1.0, notes=[BarFillNote(midi=44, string_idx=2, fret=6)]),
                        BarFillBeat(duration_quarters=1.0, notes=[BarFillNote(midi=51, string_idx=3, fret=8)]),
                        BarFillBeat(duration_quarters=1.0, notes=[BarFillNote(midi=46, string_idx=2, fret=8)]),
                        BarFillBeat(duration_quarters=1.0, notes=[BarFillNote(midi=45, string_idx=2, fret=7)]),
                    ],
                ),
            ],
            track_idx=2,
        )
        b0_notes = [n for n in doc.get_track_notes(2) if n.bar_index == 0]
        b1_notes = [n for n in doc.get_track_notes(2) if n.bar_index == 1]
        etree.SubElement(doc._notes_by_id[b0_notes[-1].note_id], "Tie", origin="true", destination="false")
        etree.SubElement(doc._notes_by_id[b1_notes[0].note_id], "Tie", origin="false", destination="true")
        doc._reindex()

        eb_tie = analyze_track_ergonomics(doc, 2)
        assert any(iss.bar_index == 0 for iss in eb_tie.unison_position_drifts)
        opt_tie = optimize_track(doc, 2)
        doc.apply_fingering_updates(opt_tie.updates, track_idx=2)
        ea_tie = analyze_track_ergonomics(doc, 2)
        assert not any(iss.bar_index == 0 for iss in ea_tie.unison_position_drifts)
        assert doc.verify_tie_consistency(2) == []
        assert doc.verify_tuning_midi_invariance(2) == []
        b0_after = [(n.string_idx, n.fret) for n in doc.get_track_notes(2) if n.bar_index == 0]
        b1_after_first = [(n.string_idx, n.fret) for n in doc.get_track_notes(2) if n.bar_index == 1][0]
        assert b0_after == [(1, 11), (2, 13), (3, 13), (1, 11), (2, 13), (1, 11)]
        assert b1_after_first == (1, 11)

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_dedicated_34_inch_bass_fretboard_preset_and_written_slide_shift_exemption(self) -> None:
        from lxml import etree
        from ai_tab_refiner.fretboard import (
            BASS_FRETBOARD_WEIGHTS,
            FretboardWeights,
            _optimize_voice_beats,
            analyze_track_ergonomics,
            default_weights_for_track,
            is_bass_tuning_or_instrument,
            is_reachable_hopo_span,
            optimize_track,
        )
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BeatRecord, NoteRecord
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest

        guitar_tuning = (40, 45, 50, 55, 59, 64)
        bass_4_tuning = (28, 33, 38, 43)
        bass_drop_d = (26, 33, 38, 43)
        bass_5_tuning = (23, 28, 33, 38, 43)

        # 1. Automatic Bass vs. Guitar profile detection
        assert is_bass_tuning_or_instrument(bass_4_tuning)
        assert is_bass_tuning_or_instrument(bass_drop_d)
        assert is_bass_tuning_or_instrument(bass_5_tuning)
        assert is_bass_tuning_or_instrument(guitar_tuning, instrument_type="electricBass")
        assert not is_bass_tuning_or_instrument(guitar_tuning, instrument_type="electricGuitar")
        assert default_weights_for_track(bass_4_tuning) == BASS_FRETBOARD_WEIGHTS
        assert default_weights_for_track(bass_4_tuning).is_bass_profile is True
        assert default_weights_for_track(guitar_tuning) == FretboardWeights()
        assert default_weights_for_track(guitar_tuning).is_bass_profile is False

        # 2. 34"-scale Simandl HOPO reach limits: <=3 frets below fret 5, <=4 at 5..11, <=5 at >=12
        assert is_reachable_hopo_span(1, 4, is_bass=True) is True
        assert is_reachable_hopo_span(1, 5, is_bass=True) is False
        assert is_reachable_hopo_span(1, 5, is_bass=False) is True
        assert is_reachable_hopo_span(0, 5, is_bass=True) is True  # open hammer-on exempt
        assert is_reachable_hopo_span(5, 9, is_bass=True) is True
        assert is_reachable_hopo_span(5, 10, is_bass=True) is False
        assert is_reachable_hopo_span(12, 17, is_bass=True) is True
        assert is_reachable_hopo_span(12, 18, is_bass=True) is False

        # 3. Single-note thick E1/A1 high-fret mud avoidance (`low_string_mud_weight` + `high_neck_start_fret=5.0`):
        #    Sustained C3(48) -> B2(47) originally tabbed on muddy A:15 -> A:14 relocates onto cleaner D/G strings.
        n_c3 = NoteRecord((0, 0, 0, 0), 1, 1, 1, 1, 0, 0, 0, 0, 1, 15, 48)
        n_b2 = NoteRecord((0, 0, 1, 0), 2, 2, 1, 1, 0, 0, 1, 0, 1, 14, 47)
        mud_beats = [
            BeatRecord(0, 0, 0, 1, 1, 1, 0, 2.0, "F", [n_c3]),
            BeatRecord(0, 0, 1, 1, 1, 2, 0, 2.0, "F", [n_b2]),
        ]
        assigns_mud, _, _ = _optimize_voice_beats(mud_beats, bass_4_tuning, 0, 22, 4, BASS_FRETBOARD_WEIGHTS)
        opt_mud = [v[0] for _, _, v, _ in assigns_mud]
        assert all(s >= 2 and f <= 10 for s, f in opt_mud)

        # 4. End-to-end GPDocument Bass Track 2 verification:
        #    a) Over-stretched low-neck Bass HOPO (`E:1 h E:5`, F1->A1) is flagged as `overstretched_hopo`
        #       and repaired by `optimize_track` (`E:1 -> A:0` or `D:3 h D:7 -> A:8 h A:12`) with 0 defects.
        #    b) Written connected same-string slide (`D:1 / D:8`, Slide Flags=1) does NOT trigger a false
        #       `large_shift`, whereas an un-slid `D:1 -> D:8` leap in the next bar DOES report a `large_shift`.
        doc = GPDocument.load(WORKSPACE_GP)
        for b_clear in (0, 1, 2):
            _replace_bar_with_empty_rest(doc, 2, b_clear, 4.0)
        doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=29, string_idx=0, fret=1),)),
                        BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=33, string_idx=0, fret=5),)),
                        BarFillBeat(duration_quarters=2.0, notes=()),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=39, string_idx=2, fret=1),)),
                        BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=46, string_idx=2, fret=8),)),
                        BarFillBeat(duration_quarters=2.0, notes=()),
                    ),
                ),
                BarFill(
                    bar_index=2,
                    beats=(
                        BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=39, string_idx=2, fret=1),)),
                        BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=46, string_idx=2, fret=8),)),
                        BarFillBeat(duration_quarters=2.0, notes=()),
                    ),
                ),
            ],
            track_idx=2,
        )
        b0_notes = [n for n in doc.get_track_notes(2) if n.bar_index == 0]
        b1_notes = [n for n in doc.get_track_notes(2) if n.bar_index == 1]

        p0_orig = doc._notes_by_id[b0_notes[0].note_id].find("Properties")
        p0_dest = doc._notes_by_id[b0_notes[1].note_id].find("Properties")
        assert p0_orig is not None and p0_dest is not None
        ho_prop = etree.SubElement(p0_orig, "Property", name="HopoOrigin")
        etree.SubElement(ho_prop, "Enable")
        hd_prop = etree.SubElement(p0_dest, "Property", name="HopoDestination")
        etree.SubElement(hd_prop, "Enable")

        p1_slide = doc._notes_by_id[b1_notes[0].note_id].find("Properties")
        assert p1_slide is not None
        sl_prop = etree.SubElement(p1_slide, "Property", name="Slide")
        sl_flags = etree.SubElement(sl_prop, "Flags")
        sl_flags.text = "1"
        doc._reindex()

        eb_bass = analyze_track_ergonomics(doc, 2)
        assert any(
            iss.bar_index == 0 and iss.category == "overstretched_hopo"
            for iss in eb_bass.broken_legato_transitions
        )
        assert not any(iss.bar_index == 1 and iss.beat_index == 1 for iss in eb_bass.large_shifts)
        assert any(iss.bar_index == 2 and iss.beat_index == 1 for iss in eb_bass.large_shifts)

        opt_bass = optimize_track(doc, 2)
        doc.apply_fingering_updates(opt_bass.updates, track_idx=2)
        ea_bass = analyze_track_ergonomics(doc, 2)
        assert ea_bass.hard_defect_count == 0
        assert not any(iss.bar_index == 0 for iss in ea_bass.broken_legato_transitions)
        assert doc.verify_tuning_midi_invariance(2) == []

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_independent_lead_rhythm_select_best_override_and_duplication_guard(self) -> None:
        from copy import deepcopy
        from ai_tab_refiner.ears import AuditReport, BarAudit
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote
        from ai_tab_refiner.merge import (
            _replace_bar_with_empty_rest,
            measure_cross_track_duplication,
            select_best_guitar_sources,
        )

        def make_8bar_fixture() -> GPDocument:
            d = GPDocument.load(WORKSPACE_GP)
            mbs_el = d.root.find("MasterBars")
            assert mbs_el is not None
            for mb in list(mbs_el.findall("MasterBar"))[8:]:
                mbs_el.remove(mb)
            d._reindex()
            for ti in (0, 1):
                for bi in range(8):
                    _replace_bar_with_empty_rest(d, ti, bi, 4.0)
            d._reindex()
            return d

        def make_report(chroma: float, jaccard: float, flagged: int = 0) -> AuditReport:
            bars = [
                BarAudit(
                    bar_index=i,
                    start_sec=float(i),
                    end_sec=float(i + 1),
                    tab_note_count=4,
                    audio_note_count=4,
                    tab_pitch_classes=["E"],
                    audio_pitch_classes=["E"],
                    jaccard=jaccard,
                    audio_has_bends=False,
                    flags=(["pitch_mismatch"] if i < flagged else []),
                    chroma_sim=chroma,
                )
                for i in range(8)
            ]
            return AuditReport(
                gp_file="a.gp",
                audio_file="b.wav",
                track_idx=0,
                track_indices=[0],
                track_name="Guitar",
                track_names=["Guitar"],
                youtube_video_id=None,
                sync_source="sync",
                num_bars=8,
                mean_jaccard=jaccard,
                flagged_count=flagged,
                flag_counts=({"pitch_mismatch": flagged} if flagged else {}),
                bars=bars,
            )

        lead_solo_beat = (
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=76, string_idx=5, fret=12),)),
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=78, string_idx=5, fret=14),)),
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=79, string_idx=5, fret=15),)),
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=76, string_idx=5, fret=12),)),
        )
        lead_octave_low = (
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=64, string_idx=4, fret=5),)),
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=66, string_idx=4, fret=7),)),
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=67, string_idx=4, fret=8),)),
            BarFillBeat(duration_quarters=1.0, notes=(BarFillNote(midi=64, string_idx=4, fret=5),)),
        )
        rhy_chord_beat = (
            BarFillBeat(
                duration_quarters=1.0,
                notes=(
                    BarFillNote(midi=40, string_idx=0, fret=0),
                    BarFillNote(midi=47, string_idx=1, fret=2),
                    BarFillNote(midi=52, string_idx=2, fret=2),
                ),
            ),
        ) * 4
        rhy_chord_full_barre = (
            BarFillBeat(
                duration_quarters=1.0,
                notes=(
                    BarFillNote(midi=40, string_idx=0, fret=0),
                    BarFillNote(midi=47, string_idx=1, fret=2),
                    BarFillNote(midi=52, string_idx=2, fret=2),
                    BarFillNote(midi=56, string_idx=3, fret=1),
                ),
            ),
        ) * 4
        botched_beat = (
            BarFillBeat(duration_quarters=4.0, notes=(BarFillNote(midi=61, string_idx=3, fret=6),)),
        )

        # 1. Duplication detector distinguishes unison/same-register chord doubling from octave harmonies & high-lead+low-rhythm
        base_doc = make_8bar_fixture()
        base_doc.apply_bar_fills([BarFill(bar_index=b, beats=lead_solo_beat) for b in range(4)], track_idx=0)
        base_doc.apply_bar_fills([BarFill(bar_index=b, beats=rhy_chord_beat) for b in range(4)], track_idx=1)
        assert measure_cross_track_duplication(base_doc, 0, base_doc, 1).duplicate_bars == 0

        oct_doc = make_8bar_fixture()
        oct_doc.apply_bar_fills([BarFill(bar_index=b, beats=lead_solo_beat) for b in range(4)], track_idx=0)
        oct_doc.apply_bar_fills([BarFill(bar_index=b, beats=lead_octave_low) for b in range(4)], track_idx=1)
        assert measure_cross_track_duplication(oct_doc, 0, oct_doc, 1).duplicate_bars == 0

        dup_doc = make_8bar_fixture()
        dup_doc.apply_bar_fills([BarFill(bar_index=b, beats=rhy_chord_beat) for b in range(4)], track_idx=0)
        dup_doc.apply_bar_fills([BarFill(bar_index=b, beats=rhy_chord_full_barre) for b in range(4)], track_idx=1)
        dup_stats = measure_cross_track_duplication(dup_doc, 0, dup_doc, 1)
        assert dup_stats.duplicate_bars == 4
        assert dup_stats.duplicate_ratio == 1.0

        rep_strong = make_report(chroma=0.90, jaccard=0.86, flagged=0)  # ~0.903
        rep_mid_hi = make_report(chroma=0.80, jaccard=0.75, flagged=0)  # ~0.815
        rep_mid_lo = make_report(chroma=0.78, jaccard=0.73, flagged=0)  # ~0.798
        rep_botched = make_report(chroma=0.58, jaccard=0.50, flagged=3)  # ~0.413

        # 2. Small sub-threshold deltas (< 0.03) stay on default paired selection
        sub_stem = deepcopy(base_doc)
        sub_master = deepcopy(base_doc)
        dec_sub = select_best_guitar_sources(
            sub_stem,
            sub_master,
            0,
            1,
            rep_master_lead=rep_mid_lo,
            rep_stem_lead=rep_mid_hi,
            rep_master_rhythm_pair=rep_mid_hi,
            rep_stem_rhythm_pair=rep_mid_lo,
            rep_master_rhythm_solo=rep_mid_hi,
            rep_stem_rhythm_solo=rep_mid_lo,
        )
        assert dec_sub is not None
        assert dec_sub.mode == "paired_stem"
        assert not dec_sub.kept_master_lead and not dec_sub.kept_master_rhythm

        # 3. Override A: Stem Lead nails Lead (+0.10), Stem Rhythm botches Rhythm (-0.40);
        #    keeps Stem Lead, restores Master Rhythm, and clears stale cross-folded bar 5 on Lead!
        master_a = make_8bar_fixture()
        master_a.apply_bar_fills([BarFill(bar_index=b, beats=botched_beat) for b in range(4)], track_idx=0)
        master_a.apply_bar_fills([BarFill(bar_index=b, beats=rhy_chord_beat) for b in range(6)], track_idx=1)

        stem_a = make_8bar_fixture()
        stem_a.apply_bar_fills([BarFill(bar_index=b, beats=lead_solo_beat) for b in range(4)], track_idx=0)
        # Bar 5 on Lead was cross-folded from the botched rhythm.gp secondary layer
        stem_a.apply_bar_fills([BarFill(bar_index=5, beats=rhy_chord_beat)], track_idx=0)
        stem_a.apply_bar_fills([BarFill(bar_index=b, beats=botched_beat) for b in range(6)], track_idx=1)

        dec_a = select_best_guitar_sources(
            stem_a,
            master_a,
            0,
            1,
            rep_master_lead=rep_mid_lo,
            rep_stem_lead=rep_strong,
            rep_master_rhythm_pair=rep_mid_hi,
            rep_stem_rhythm_pair=rep_botched,
            rep_master_rhythm_solo=rep_mid_hi,
            rep_stem_rhythm_solo=rep_botched,
            cross_folded_lead_bars={5},
        )
        assert dec_a is not None
        assert dec_a.mode == "hybrid_stem_lead_master_rhythm"
        assert dec_a.kept_master_lead is False
        assert dec_a.kept_master_rhythm is True
        assert not dec_a.override_blocked_by_duplication
        assert {n.midi for n in stem_a.get_track_notes(0) if n.bar_index == 0} == {76, 78, 79}
        assert [n for n in stem_a.get_track_notes(0) if n.bar_index == 5] == []
        assert {n.midi for n in stem_a.get_track_notes(1) if n.bar_index == 0} == {40, 47, 52}
        assert stem_a.verify_tuning_midi_invariance(0) == []
        assert stem_a.verify_tuning_midi_invariance(1) == []
        assert stem_a.verify_tie_consistency(0) == []
        assert stem_a.verify_tie_consistency(1) == []

        # 4. Override B: Stem Rhythm nails Rhythm, Stem Lead botches Lead -> restores Master Lead, keeps Stem Rhythm
        master_b = make_8bar_fixture()
        master_b.apply_bar_fills([BarFill(bar_index=b, beats=lead_solo_beat) for b in range(4)], track_idx=0)
        master_b.apply_bar_fills([BarFill(bar_index=b, beats=botched_beat) for b in range(4)], track_idx=1)

        stem_b = make_8bar_fixture()
        stem_b.apply_bar_fills([BarFill(bar_index=b, beats=botched_beat) for b in range(4)], track_idx=0)
        stem_b.apply_bar_fills([BarFill(bar_index=b, beats=rhy_chord_beat) for b in range(4)], track_idx=1)

        dec_b = select_best_guitar_sources(
            stem_b,
            master_b,
            0,
            1,
            rep_master_lead=rep_mid_hi,
            rep_stem_lead=rep_botched,
            rep_master_rhythm_pair=rep_mid_lo,
            rep_stem_rhythm_pair=rep_strong,
            rep_master_rhythm_solo=rep_mid_lo,
            rep_stem_rhythm_solo=rep_strong,
        )
        assert dec_b is not None
        assert dec_b.mode == "hybrid_master_lead_stem_rhythm"
        assert dec_b.kept_master_lead is True
        assert dec_b.kept_master_rhythm is False
        assert {n.midi for n in stem_b.get_track_notes(0) if n.bar_index == 0} == {76, 78, 79}
        assert {n.midi for n in stem_b.get_track_notes(1) if n.bar_index == 0} == {40, 47, 52}

        # 5. Duplication guard blocks hybrid override when Master Rhythm duplicates Stem Lead across bars 0..3
        master_collide = make_8bar_fixture()
        master_collide.apply_bar_fills([BarFill(bar_index=b, beats=rhy_chord_beat) for b in range(4)], track_idx=0)
        master_collide.apply_bar_fills([BarFill(bar_index=b, beats=lead_solo_beat) for b in range(4)], track_idx=1)

        stem_collide = make_8bar_fixture()
        stem_collide.apply_bar_fills([BarFill(bar_index=b, beats=lead_solo_beat) for b in range(4)], track_idx=0)
        stem_collide.apply_bar_fills([BarFill(bar_index=b, beats=botched_beat) for b in range(4)], track_idx=1)

        dec_collide = select_best_guitar_sources(
            stem_collide,
            master_collide,
            0,
            1,
            rep_master_lead=rep_mid_lo,
            rep_stem_lead=rep_strong,
            rep_master_rhythm_pair=rep_mid_hi,
            rep_stem_rhythm_pair=rep_botched,
            rep_master_rhythm_solo=rep_mid_hi,
            rep_stem_rhythm_solo=rep_botched,
        )
        assert dec_collide is not None
        assert dec_collide.override_blocked_by_duplication is True
        assert dec_collide.mode == "paired_master"
        assert "per-track override skipped" in dec_collide.summary

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_drop_d_tuning_preservation_open_riff_bounce_and_low_rhythm_bleed_guard(
        self, tmp_path: Path
    ) -> None:
        from copy import deepcopy
        import numpy as np
        from ai_tab_refiner.ears import BarAudioFeatures, BarWindow, TranscribedNote
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BeatRecord, NoteRecord
        from ai_tab_refiner.merge import (
            TrackMergeSpec,
            _replace_bar_with_empty_rest,
            condense_guitar_layers,
            merge_stem_tracks,
        )
        from ai_tab_refiner.refine import RefineConfig, propose_refinements

        drop_d = (38, 45, 50, 55, 59, 64)

        # 1. Drop-D open-riff bounce (`0-0 -> 3-3 -> 4-4 -> x-0-0 -> 0-0`) stays on open `x-0-0`
        #    instead of jumping up the neck to `7-5-x`.
        def mk_dyad_bt(idx: int, pair: tuple[tuple[int, int, int], tuple[int, int, int]]) -> BeatRecord:
            notes = [
                NoteRecord(
                    (0, 0, idx, k),
                    idx * 10 + k + 1,
                    idx + 1,
                    1,
                    1,
                    0,
                    0,
                    idx,
                    k,
                    s,
                    f,
                    m,
                )
                for k, (s, f, m) in enumerate(pair)
            ]
            return BeatRecord(0, 0, idx, 1, 1, idx + 1, 0, 0.5, "F", notes)

        riff_beats = [
            mk_dyad_bt(0, ((0, 0, 38), (1, 0, 45))),
            mk_dyad_bt(1, ((0, 3, 41), (1, 3, 48))),
            mk_dyad_bt(2, ((0, 4, 42), (1, 4, 49))),
            mk_dyad_bt(3, ((1, 0, 45), (2, 0, 50))),
            mk_dyad_bt(4, ((0, 0, 38), (1, 0, 45))),
        ]
        assigns, _, _ = _optimize_voice_beats(riff_beats, drop_d, 0, 22, 4, FretboardWeights())
        assert tuple(sorted(assigns[3][2])) == ((1, 0), (2, 0))

        # 2. Drop-D Master tuning preservation when merging a Standard-E stem GP (including s0 notes!)
        def set_doc_tuning(d: GPDocument, tidx: int, tun: tuple[int, ...]) -> None:
            tid = d._track_order[tidx]
            p_el = d._tracks_by_id[tid].find(".//Staves/Staff/Properties/Property[@name='Tuning']/Pitches")
            assert p_el is not None
            p_el.text = " ".join(str(x) for x in tun)
            d._reindex()

        def trim_4bars(d: GPDocument) -> GPDocument:
            mbs_el = d.root.find("MasterBars")
            assert mbs_el is not None
            for mb in list(mbs_el.findall("MasterBar"))[4:]:
                mbs_el.remove(mb)
            d._reindex()
            for ti in (0, 1):
                for bi in range(4):
                    _replace_bar_with_empty_rest(d, ti, bi, 4.0)
            d._reindex()
            return d

        master_dd = trim_4bars(GPDocument.load(WORKSPACE_GP))
        set_doc_tuning(master_dd, 0, drop_d)
        set_doc_tuning(master_dd, 1, drop_d)
        # Master Rhythm plays Drop-D F5 -> F#5 -> D5 on Bar 1
        master_dd.apply_bar_fills(
            [
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(41, 0, 3), BarFillNote(48, 1, 3))),
                        BarFillBeat(1.0, (BarFillNote(42, 0, 4), BarFillNote(49, 1, 4))),
                        BarFillBeat(2.0, (BarFillNote(38, 0, 0), BarFillNote(45, 1, 0))),
                    ),
                )
            ],
            track_idx=1,
        )

        stem_std = trim_4bars(GPDocument.load(WORKSPACE_GP))
        # Stem T0 (Standard E 40..64) has an s0:f1 (F2=41) note + high solo on Bar 0
        stem_std.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(41, 0, 1),)),
                        BarFillBeat(3.0, (BarFillNote(76, 5, 12),)),
                    ),
                )
            ],
            track_idx=0,
        )
        # Stem T1 (secondary layer in Standard E) has:
        # - Bar 1: low-register Rhythm power-chord bleed (F2=41, C3=48, E2=40) duplicating Master Rhythm
        # - Bar 2: genuine high-register Lead fill (E5=76, D5=74) where Rhythm is empty
        stem_std.apply_bar_fills(
            [
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(41, 0, 1), BarFillNote(48, 1, 3))),
                        BarFillBeat(2.0, (BarFillNote(40, 0, 0), BarFillNote(48, 1, 3))),
                    ),
                ),
                BarFill(
                    bar_index=2,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(76, 5, 12),)),
                        BarFillBeat(2.0, (BarFillNote(74, 4, 15),)),
                    ),
                ),
            ],
            track_idx=1,
        )
        master_p = tmp_path / "master_dd.gp"
        stem_p = tmp_path / "stem_std.gp"
        master_dd.save(master_p)
        stem_std.save(stem_p)

        merged_dd, _ = merge_stem_tracks(
            master_p,
            [
                TrackMergeSpec(source_gp=stem_p, source_track_idx=0, target_track_idx=0),
                TrackMergeSpec(
                    source_gp=stem_p,
                    source_track_idx=1,
                    target_track_idx=None,
                    track_name="Lead Guitar (Layer 2)",
                ),
            ],
        )
        # Track 0 preserved Drop-D tuning and retuned s0:f1 -> s0:f3 (38 + 3 = 41)
        assert tuple(merged_dd.get_track(0).tuning) == drop_d
        assert merged_dd.verify_tuning_midi_invariance(0) == []
        b0_n0 = [n for n in merged_dd.get_track_notes(0) if n.bar_index == 0 and n.midi == 41][0]
        assert (b0_n0.string_idx, b0_n0.fret) == (0, 3)

        # 3. `condense_guitar_layers` drops Bar 1's low-register Rhythm bleed (-11 dB vs Rhythm -3 dB)
        #    while folding Bar 2's genuine high-register Lead phrase cleanly into Drop-D Lead!
        extra_idx = len(merged_dd.list_tracks()) - 1
        crep = condense_guitar_layers(
            merged_dd,
            lead_track_idx=0,
            rhythm_track_idx=1,
            extra_track_indices=[extra_idx],
            original_master_doc=deepcopy(master_dd),
            lead_bar_rms_db={0: -2.0, 1: -11.0, 2: -3.0, 3: -40.0},
            rhythm_bar_rms_db={0: -6.0, 1: -3.0, 2: -35.0, 3: -40.0},
        )
        assert crep.dropped_duplicate_bars == 1
        assert crep.folded_to_lead_bars == 1
        assert crep.cross_folded_lead_bar_indices == set()  # same-stem Lead Layer 2 -> Lead!
        assert [n for n in merged_dd.get_track_notes(0) if n.bar_index == 1] == []
        assert {n.midi for n in merged_dd.get_track_notes(0) if n.bar_index == 2} == {74, 76}
        assert merged_dd.verify_tuning_midi_invariance(0) == []

        # 4. `Pass D` (`missing_bar_fill`) rejects quiet (-11 dB) low-register sibling Rhythm bleed on Bar 1,
        #    while still filling a genuine high-register Lead phrase (D#5 = 75) on Bar 3!
        merged_dd.apply_bar_fills(
            [BarFill(bar_index=3, beats=(BarFillBeat(4.0, (BarFillNote(38, 0, 0), BarFillNote(45, 1, 0))),))],
            track_idx=1,
        )
        wins = [BarWindow(bar_index=i, start_sec=float(i * 2), end_sec=float((i + 1) * 2)) for i in range(4)]
        bp_notes = [
            # Bar 1 (2.0..4.0s): low-register F2(41)/C3(48) Rhythm bleed matching Track 1
            TranscribedNote(start_sec=2.1, end_sec=2.8, midi=41, confidence=0.72, has_pitch_bend=False),
            TranscribedNote(start_sec=2.9, end_sec=3.5, midi=48, confidence=0.70, has_pitch_bend=False),
            TranscribedNote(start_sec=3.5, end_sec=3.9, midi=41, confidence=0.68, has_pitch_bend=False),
            # Bar 3 (6.0..8.0s): high-register D#5(75) Lead phrase over Track 1 D5
            TranscribedNote(start_sec=6.1, end_sec=6.7, midi=75, confidence=0.75, has_pitch_bend=False),
            TranscribedNote(start_sec=6.8, end_sec=7.3, midi=75, confidence=0.74, has_pitch_bend=False),
            TranscribedNote(start_sec=7.4, end_sec=7.9, midi=75, confidence=0.76, has_pitch_bend=False),
        ]
        unit_c = tuple([1.0] + [0.0] * 11)
        feats = {
            i: BarAudioFeatures(bar_index=i, rms_db=-11.0, chroma_unit=unit_c, bleed_pcs=frozenset())
            for i in range(4)
        }
        sr = 22050
        t_arr = np.linspace(0.0, 8.0, 8 * sr, endpoint=False)
        synth_wav = (0.25 * np.sin(2.0 * np.pi * 440.0 * t_arr)).astype(np.float32)
        ref_prop = propose_refinements(
            merged_dd,
            target_track=0,
            bar_windows=wins,
            audio_notes=bp_notes,
            audio_file="lead.wav",
            sync_source="sync",
            context_tracks=[0],
            fill_context_tracks=[0],
            audio_mono=synth_wav,
            sample_rate=sr,
            bar_features=feats,
            config=RefineConfig(enable_pitch_correction=False, enable_bend_insertion=False, enable_ghost_deletion=False),
        )
        filled_bars = [bf.bar_index for bf in ref_prop.bar_fills]
        assert 1 not in filled_bars
        assert 3 in filled_bars

        # 5. `open_string_slide` (`s5:f0 / s5:f2`, Jemima Surrender Bar 85) & 34"-scale Bass low-neck >=5-fret
        #    non-monotonic single-string crawl (`G:2,2,3,4,7,4,2`, Jemima Surrender Bass Bars 13/38/77):
        from lxml import etree
        from ai_tab_refiner.fretboard import BASS_FRETBOARD_WEIGHTS, analyze_track_ergonomics, optimize_track

        _replace_bar_with_empty_rest(master_dd, 0, 0, 4.0)
        master_dd.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(62, 4, 3),)),
                        BarFillBeat(1.0, (BarFillNote(64, 5, 0),)),
                        BarFillBeat(1.0, (BarFillNote(66, 5, 2),)),
                    ),
                )
            ],
            track_idx=0,
        )
        n_open_sl = [n for n in master_dd.get_track_notes(0) if n.bar_index == 0][1]
        p_sl = master_dd._notes_by_id[n_open_sl.note_id].find("Properties")
        assert p_sl is not None
        sl_p = etree.SubElement(p_sl, "Property", name="Slide")
        fl_el = etree.SubElement(sl_p, "Flags")
        fl_el.text = "1"
        master_dd._reindex()

        eb_sl = analyze_track_ergonomics(master_dd, 0)
        assert any(iss.category == "open_string_slide" for iss in eb_sl.broken_legato_transitions)
        opt_sl = optimize_track(master_dd, 0)
        master_dd.apply_fingering_updates(opt_sl.updates, track_idx=0)
        ea_sl = analyze_track_ergonomics(master_dd, 0)
        assert ea_sl.hard_defect_count == 0
        b0_sl_after = [(n.string_idx, n.fret) for n in master_dd.get_track_notes(0) if n.bar_index == 0]
        assert b0_sl_after[1][0] == b0_sl_after[2][0] and b0_sl_after[1][1] >= 1 and b0_sl_after[2][1] >= 1

        drop_d_bass = (26, 33, 38, 43)
        bass_crawl_seq = [(3, 2, 45), (3, 2, 45), (3, 3, 46), (3, 4, 47), (3, 7, 50), (3, 4, 47), (3, 2, 45)]
        bass_crawl_beats = [
            BeatRecord(
                0,
                0,
                k,
                1,
                1,
                k + 1,
                0,
                0.5,
                "F",
                [NoteRecord((0, 0, k, 0), k + 1, k + 1, 1, 1, 0, 0, k, 0, s, f, m)],
            )
            for k, (s, f, m) in enumerate(bass_crawl_seq)
        ]
        assigns_bc, _, _ = _optimize_voice_beats(
            bass_crawl_beats, drop_d_bass, 0, 22, 4, BASS_FRETBOARD_WEIGHTS
        )
        bc_frets = [v[0][1] for _, _, v, _ in assigns_bc]
        assert (max(bc_frets) - min(bc_frets)) <= 2
        assert len({v[0][0] for _, _, v, _ in assigns_bc}) == 2

    def test_automatic_workspace_and_stems_lifecycle_cleanup(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner
        from ai_tab_refiner.cli import app
        from ai_tab_refiner.stems import (
            cleanup_moises_stems_dir,
            cleanup_workspace,
            discover_moises_stems,
            relocate_workspace_master_gp,
        )

        # 1. `discover_moises_stems` ignores Piano (`keys`) alongside Vocals & Other
        seven_dir = tmp_path / "seven-stems"
        seven_dir.mkdir()
        sr = 44100
        dummy = np.zeros((4410, 2), dtype=np.float32)
        for pt in ("Bass", "Drums", "Lead Guitars", "Other", "Piano", "Rhythm Guitars", "Vocals"):
            sf.write(str(seven_dir / f"Song - HhObJK26vhQ - 48kHz-{pt}-C major-85bpm.wav"), dummy, sr)
        p_map, d_wav, _ = discover_moises_stems(seven_dir)
        assert d_wav is not None and "Drums" in d_wav.name
        assert set(p_map.keys()) == {"bass", "lead", "rhythm"}

        # 1b. 5-stem Moises export with plural combined `48kHz-Guitars` maps cleanly to `"guitar"`
        five_dir = tmp_path / "five-stems"
        five_dir.mkdir()
        for pt in ("Bass", "Drums", "Guitars", "Other", "Vocals"):
            sf.write(str(five_dir / f"The Chain - xwTPvcPYaOo - 48kHz-{pt}-E major-76bpm-445hz.wav"), dummy, sr)
        p5_map, d5_wav, _ = discover_moises_stems(five_dir)
        assert d5_wav is not None and "Drums" in d5_wav.name
        assert set(p5_map.keys()) == {"bass", "guitar"}

        # 2. Safety gate: raw WAVs are NEVER deleted if `prepared/solo_wavs/` are missing
        rep_safe = cleanup_moises_stems_dir(seven_dir, stage="post_triage")
        assert rep_safe.removed_files == 0
        assert len(list(seven_dir.glob("*.wav"))) == 7

        # 3. `post_triage` vs `post_assemble` + `cleanup_workspace` + CLI `cleanup`
        ws = tmp_path / "workspace"
        moises = ws / "moises"
        done_dir = moises / "band-done-song"
        wip_dir = moises / "band-wip-song"
        done_dir.mkdir(parents=True)
        wip_dir.mkdir(parents=True)

        # Loose raw Master GPs at `workspace/` root + assembled GP for done song only
        (ws / "Band-Done_Song-12-20-2026.gp").write_bytes(b"raw-done")
        (ws / "Band-Done_Song-12-20-2026-moises-assembled.gp").write_bytes(b"final-done")
        loose_wip_master = ws / "Band-Wip_Song-12-20-2026.gp"
        loose_wip_master.write_bytes(b"raw-wip")

        reloc_p, moved = relocate_workspace_master_gp(loose_wip_master)
        assert moved is True and reloc_p == ws / "masters" / "Band-Wip_Song-12-20-2026.gp"
        assert reloc_p.exists() and not loose_wip_master.exists()
        # Final assembled GP at workspace/ root is never moved to masters/
        _, moved_final = relocate_workspace_master_gp(ws / "Band-Done_Song-12-20-2026-moises-assembled.gp")
        assert moved_final is False

        def _populate_moises_dir(d: Path, base_stem: str, with_lead_gp: bool) -> None:
            for pt in ("Bass", "Drums", "Lead Guitars", "Piano", "Rhythm Guitars", "Vocals"):
                (d / f"Track - 48kHz-{pt}.wav").write_bytes(b"R" * 4096)
            solos = d / "prepared" / "solo_wavs"
            mixes = d / "prepared" / "mixes"
            yt = d / "prepared" / "youtube"
            solos.mkdir(parents=True)
            mixes.mkdir(parents=True)
            yt.mkdir(parents=True)
            for k in ("lead", "rhythm", "bass", "keys"):
                (solos / f"{k}.wav").write_bytes(b"S" * 4096)
                (mixes / f"{k}+drums.wav").write_bytes(b"M" * 4096)
            (yt / f"{d.name}-LEAD-drums.mp4").write_bytes(b"V" * 4096)
            (d / f"{base_stem}-moises-local.gp").write_bytes(b"local-preview")
            if with_lead_gp:
                (d / "lead.gp").write_bytes(b"stem-lead")
            manifest = {
                "input_dir": str(d),
                "output_dir": str(d / "prepared"),
                "drums_wav": str(d / "Track - 48kHz-Drums.wav"),
                "drums_gain_db": -6.0,
                "assets": [
                    {
                        "part": k,
                        "solo_wav": str(solos / f"{k}.wav"),
                        "anchored_wav": str(mixes / f"{k}+drums.wav"),
                        "youtube_mp4": str(yt / f"{d.name}-LEAD-drums.mp4") if k == "lead" else "",
                        "drum_anchored": True,
                        "duration_sec": 10.0,
                    }
                    for k in ("bass", "keys", "lead", "rhythm")
                ],
            }
            (d / "prepared" / "stems_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        _populate_moises_dir(done_dir, "Band-Done_Song-12-20-2026", with_lead_gp=True)
        _populate_moises_dir(wip_dir, "Band-Wip_Song-12-20-2026", with_lead_gp=False)

        runner = CliRunner()
        res = runner.invoke(app, ["cleanup", str(ws)])
        assert res.exit_code == 0, res.stdout

        # Workspace root holds ONLY final assembled GP; raw Done master moved to workspace/masters/
        assert [p.name for p in ws.glob("*.gp")] == ["Band-Done_Song-12-20-2026-moises-assembled.gp"]
        assert (ws / "masters" / "Band-Done_Song-12-20-2026.gp").exists()

        # Done song (`post_assemble`): raw WAVs, keys, unused mixes, MP4s, and -moises-local.gp pruned;
        # solo_wavs/{lead,rhythm,bass}.wav + mixes/lead+drums.wav + lead.gp preserved!
        assert list(done_dir.glob("*.wav")) == []
        assert not (done_dir / "Band-Done_Song-12-20-2026-moises-local.gp").exists()
        assert not (done_dir / "prepared" / "youtube").exists()
        assert sorted(p.name for p in (done_dir / "prepared" / "solo_wavs").glob("*.wav")) == [
            "bass.wav",
            "lead.wav",
            "rhythm.wav",
        ]
        assert [p.name for p in (done_dir / "prepared" / "mixes").glob("*.wav")] == ["lead+drums.wav"]
        m_done = json.loads((done_dir / "prepared" / "stems_manifest.json").read_text(encoding="utf-8"))
        assert m_done["drums_wav"] is None
        assert [a["part"] for a in m_done["assets"]] == ["bass", "lead", "rhythm"]
        for a in m_done["assets"]:
            assert a["solo_wav"] is not None and Path(a["solo_wav"]).exists()
            assert a["youtube_mp4"] is None
            if a["part"] == "lead":
                assert a["anchored_wav"] is not None and Path(a["anchored_wav"]).exists()
            else:
                assert a["anchored_wav"] is None

        # WIP song (`post_triage`): raw WAVs, keys, and skipped bass+drums.wav pruned,
        # while LEAD-drums.mp4, -moises-local.gp, solo_wavs, and {lead,rhythm}+drums.wav remain intact!
        assert list(wip_dir.glob("*.wav")) == []
        assert (wip_dir / "Band-Wip_Song-12-20-2026-moises-local.gp").exists()
        assert (wip_dir / "prepared" / "youtube" / "band-wip-song-LEAD-drums.mp4").exists()
        assert sorted(p.name for p in (wip_dir / "prepared" / "mixes").glob("*.wav")) == [
            "lead+drums.wav",
            "rhythm+drums.wav",
        ]

    def test_blues_shuffle_sixth_gapped_power_chords_and_upper_f_shape_grips(self) -> None:
        from ai_tab_refiner.gp_io import BeatRecord, NoteRecord
        from ai_tab_refiner.fretboard import (
            BASS_FRETBOARD_WEIGHTS,
            FretboardWeights,
            _emission_cost,
            _optimize_voice_beats,
            is_blues_shuffle_sixth_voicing,
            is_contiguous_upper_f_shape_chord,
            is_split_block_chord_gap,
        )

        std_gtr = (40, 45, 50, 55, 59, 64)

        def _mk_beat(k: int, items: list[tuple[int, int, int]]) -> BeatRecord:
            return BeatRecord(
                0,
                0,
                k,
                1,
                1,
                k + 1,
                0,
                0.5,
                "F",
                [
                    NoteRecord((0, 0, k, idx), k * 4 + idx + 1, k * 4 + idx + 1, 1, 1, 0, 0, k, idx, s, f, m)
                    for idx, (s, f, m) in enumerate(items)
                ],
            )

        # 1. `F5 <-> F6` (`1-3 <-> 1-5`) and `C5 <-> C6` (`x-3-5 <-> x-3-7`) stay on contiguous strings
        shuffle_beats = [
            _mk_beat(0, [(0, 1, 41), (1, 3, 48)]),
            _mk_beat(1, [(0, 1, 41), (1, 5, 50)]),
            _mk_beat(2, [(0, 1, 41), (1, 3, 48)]),
            _mk_beat(3, [(0, 1, 41), (1, 5, 50)]),
            _mk_beat(4, [(1, 3, 48), (2, 5, 55)]),
            _mk_beat(5, [(1, 3, 48), (2, 7, 57)]),
            _mk_beat(6, [(1, 3, 48), (2, 5, 55)]),
            _mk_beat(7, [(1, 3, 48), (2, 7, 57)]),
        ]
        assigns, _, _ = _optimize_voice_beats(shuffle_beats, std_gtr, 0, 22, 4, FretboardWeights())
        chosen = [tuple(sorted(v)) for _, _, v, _ in assigns]
        assert chosen[1] == ((0, 1), (1, 5)) and chosen[3] == ((0, 1), (1, 5))
        assert chosen[5] == ((1, 3), (2, 7)) and chosen[7] == ((1, 3), (2, 7))

        # 34"-scale bass still rejects `1-5` as a blues-shuffle exemption
        f6_notes = shuffle_beats[1].notes
        assert is_blues_shuffle_sixth_voicing(((0, 1), (1, 5)), f6_notes, is_bass=False) is True
        assert is_blues_shuffle_sixth_voicing(((0, 1), (1, 5)), f6_notes, is_bass=True) is False
        assert _emission_cost(((0, 1), (1, 5)), ((0, 1), (1, 5)), f6_notes, False, BASS_FRETBOARD_WEIGHTS) >= 10.0

        # Isolated major-6th dyad (`C3 + A3`) without a power-chord shuffle still prefers `x-3-x-2` over `x-3-7`
        c6_notes = shuffle_beats[5].notes
        em_skip = _emission_cost(((1, 3), (3, 2)), ((1, 3), (3, 2)), c6_notes, False, FretboardWeights())
        em_shuf = _emission_cost(((1, 3), (2, 7)), ((1, 3), (2, 7)), c6_notes, False, FretboardWeights())
        assert em_skip < em_shuf

        # 2. Gapped 3-note `1-5-8` power chords (`x-x-3-x-1-1`, `x-x-12-x-10-10`) are caught as split blocks,
        #    while `A/C#` (`x-4-x-2-2-x`, intervals `+8, +12`) remains allowed
        f5_gapped = _mk_beat(0, [(2, 3, 53), (4, 1, 60), (5, 1, 65)])
        assert is_split_block_chord_gap(((2, 3), (4, 1), (5, 1)), f5_gapped.notes) is True
        a_over_cs = _mk_beat(0, [(1, 4, 49), (3, 2, 57), (4, 2, 61)])
        assert is_split_block_chord_gap(((1, 4), (3, 2), (4, 2)), a_over_cs.notes) is False

        # 3. Inner-4-string E-shape grip `x-10-10-9-8-x` (`C major`) is recognized cleanly, unlike `13-12-10-10-x-x`
        assert is_contiguous_upper_f_shape_chord([(1, 10), (2, 10), (3, 9), (4, 8)], 8, 2) is True
        assert is_contiguous_upper_f_shape_chord([(0, 13), (1, 12), (2, 10), (3, 10)], 10, 3) is False

    def test_halftime_stomp_roll_detection_and_upper_solo_and_open_pedal_fingerpicking(self) -> None:
        from copy import deepcopy
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BeatRecord, GPDocument, NoteRecord
        from ai_tab_refiner.fretboard import FretboardWeights, _optimize_voice_beats
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest

        std_gtr = (40, 45, 50, 55, 59, 64)

        def _mk_bt(bar_idx: int, k: int, dur: float, items: list[tuple[int, int, int, bool]]) -> BeatRecord:
            return BeatRecord(
                bar_idx,
                0,
                k,
                bar_idx + 1,
                bar_idx + 1,
                bar_idx * 16 + k + 1,
                0,
                dur,
                "F",
                [
                    NoteRecord(
                        (bar_idx, 0, k, idx),
                        bar_idx * 64 + k * 4 + idx + 1,
                        bar_idx * 16 + k + 1,
                        bar_idx + 1,
                        bar_idx + 1,
                        bar_idx,
                        0,
                        k,
                        idx,
                        s,
                        f,
                        m,
                        has_bend=hb,
                        bend_semitones=(2.0 if hb else 0.0),
                    )
                    for idx, (s, f, m, hb) in enumerate(items)
                ],
            )

        # 1. Open-bass-pedal Travis fingerpicking (`E:0 -> E3 -> D4 -> F#4 / E4` into open-position `B3`)
        #    stays in open position (`frets 0..5`) instead of jumping to `A:7 -> G:7 -> B:7 -> G:9`
        intro_beats: list[BeatRecord] = [
            _mk_bt(0, 0, 1.0, [(0, 0, 40, False)]),
            _mk_bt(0, 1, 0.5, [(1, 7, 52, False)]),
            _mk_bt(0, 2, 0.5, [(3, 7, 62, False)]),
            _mk_bt(0, 3, 1.0, [(3, 7, 62, False)]),
            _mk_bt(0, 4, 1.0, [(4, 7, 66, False)]),
            _mk_bt(1, 0, 4.0, [(4, 7, 66, False)]),
            _mk_bt(2, 0, 1.0, [(0, 0, 40, False)]),
            _mk_bt(2, 1, 0.5, [(1, 7, 52, False)]),
            _mk_bt(2, 2, 0.5, [(3, 7, 62, False)]),
            _mk_bt(2, 3, 1.0, [(3, 7, 62, False)]),
            _mk_bt(2, 4, 0.5, [(3, 7, 62, False)]),
            _mk_bt(2, 5, 0.5, [(3, 9, 64, False)]),
            _mk_bt(3, 0, 4.0, [(3, 9, 64, False)]),
            _mk_bt(4, 0, 0.5, [(0, 0, 40, False)]),
            _mk_bt(4, 1, 0.5, [(4, 0, 59, False)]),
            _mk_bt(4, 2, 0.5, [(2, 2, 52, False)]),
            _mk_bt(4, 3, 0.5, [(4, 3, 62, False)]),
            _mk_bt(4, 4, 1.0, [(4, 0, 59, False)]),
            _mk_bt(4, 5, 1.0, [(4, 3, 62, False)]),
        ]
        assigns_intro, _, _ = _optimize_voice_beats(intro_beats, std_gtr, 0, 22, 4, FretboardWeights())
        intro_frets = [v[0][1] for _, _, v, _ in assigns_intro]
        assert max(intro_frets) <= 5

        # 2. Upper-neck `12th–15th` fret `Em` solo climax + 32-beat `E4` tremolo drone stays in `frets 12..15`
        #    (`B:15B -> G:14B/G:12/D:14 -> D:14`) rather than stair-stepping down to `e:5B -> s5:f0`
        solo_beats: list[BeatRecord] = []
        for k in range(8):
            solo_beats.append(_mk_bt(0, k, 0.5, [(5, 15, 79, False), (4, 15, 74, True)]))
        for k in range(6):
            solo_beats.append(_mk_bt(1, k, 0.5, [(4, 15, 74, True)]))
        solo_beats.append(_mk_bt(1, 6, 0.5, [(3, 14, 69, True)]))
        solo_beats.append(_mk_bt(1, 7, 0.5, [(3, 14, 69, False)]))
        for b_i in (2, 3):
            for k, (m, hb) in enumerate(
                [(69, True), (69, False), (67, False), (64, False), (69, True), (69, False), (67, False), (64, False)]
            ):
                s_o, f_o = (2, 14) if m == 64 else ((3, 12) if m == 67 else (3, 14))
                solo_beats.append(_mk_bt(b_i, k, 0.5, [(s_o, f_o, m, hb)]))
        for b_i in range(4, 8):
            for k in range(8):
                solo_beats.append(_mk_bt(b_i, k, 0.5, [(3, 9, 64, False)]))

        assigns_solo, _, _ = _optimize_voice_beats(solo_beats, std_gtr, 0, 22, 4, FretboardWeights())
        solo_voicings = [v for _, _, v, _ in assigns_solo]
        assert all(min(f for _, f in v) >= 12 for v in solo_voicings)
        assert all((5, 0) not in v for v in solo_voicings)

        # 3. `detect_halftime_tempo_octave_error`: 76 BPM 4/4 score with 4-beat chorus snare stomps
        #    (`[0, 1, 2, 3]`), 16th-note snare build rolls, and 15+ offbeat-snare (`[0.5, 1.5, 2.5, 3.5]`)
        #    rock bars is detected as half-time (`True`), whereas pure 2-and-4 (`[1.0, 3.0]`) backbeats stay `False`.
        from lxml import etree

        base_doc = GPDocument.load(WORKSPACE_GP)
        ht_doc = deepcopy(base_doc)
        mbs_el = ht_doc.root.find("MasterBars")
        assert mbs_el is not None
        for mb_el in list(mbs_el.findall("MasterBar"))[36:]:
            mbs_el.remove(mb_el)
        for mb_el in mbs_el.findall("MasterBar"):
            t_el = mb_el.find("Time")
            if t_el is not None:
                t_el.text = "4/4"
        for auto in ht_doc.root.findall(".//Automation"):
            if (auto.findtext("Type") or "").strip() == "Tempo":
                val_el = auto.find("Value")
                if val_el is not None:
                    val_el.text = "76 2"
        ht_doc._reindex()

        drum_idx = next(
            t.track_index
            for t in ht_doc.list_tracks()
            if not t.is_fretted and "drum" in t.instrument_type.lower()
        )

        def _set_drum_bars(target_doc: GPDocument, bar_patterns: dict[int, list[tuple[str, int]]]) -> None:
            for b_i in range(target_doc.num_bars):
                _replace_bar_with_empty_rest(target_doc, drum_idx, b_i, 4.0)
            rhythms_c = target_doc.root.find("Rhythms")
            beats_c = target_doc.root.find("Beats")
            notes_c = target_doc.root.find("Notes")
            assert rhythms_c is not None and beats_c is not None and notes_c is not None
            rid_by_nv: dict[str, int] = {}
            next_rid = max(target_doc._rhythms_by_id.keys(), default=0) + 1
            for nv in ("Quarter", "Eighth", "16th"):
                r_el = etree.SubElement(rhythms_c, "Rhythm", id=str(next_rid))
                nv_el = etree.SubElement(r_el, "NoteValue")
                nv_el.text = nv
                rid_by_nv[nv] = next_rid
                next_rid += 1
            next_bid = max(target_doc._beats_by_id.keys(), default=0) + 1
            next_nid = max(target_doc._notes_by_id.keys(), default=0) + 1
            mbs = target_doc.root.findall("MasterBars/MasterBar")
            for b_i, steps in bar_patterns.items():
                bar_id = int((mbs[b_i].findtext("Bars") or "").split()[drum_idx])
                v_id = int((target_doc._bars_by_id[bar_id].findtext("Voices") or "-1").split()[0])
                v_el = target_doc._voices_by_id[v_id]
                bids: list[str] = []
                for nv, drum_midi in steps:
                    n_el = etree.SubElement(notes_c, "Note", id=str(next_nid))
                    props = etree.SubElement(n_el, "Properties")
                    fp = etree.SubElement(props, "Property", name="Fret")
                    fv = etree.SubElement(fp, "Fret")
                    fv.text = str(drum_midi)
                    sp = etree.SubElement(props, "Property", name="String")
                    sv = etree.SubElement(sp, "String")
                    sv.text = "0"
                    mp = etree.SubElement(props, "Property", name="Midi")
                    mn = etree.SubElement(mp, "Number")
                    mn.text = str(drum_midi)
                    b_el = etree.SubElement(beats_c, "Beat", id=str(next_bid))
                    etree.SubElement(b_el, "Rhythm", ref=str(rid_by_nv[nv]))
                    ns_el = etree.SubElement(b_el, "Notes")
                    ns_el.text = str(next_nid)
                    bids.append(str(next_bid))
                    next_nid += 1
                    next_bid += 1
                v_beats = v_el.find("Beats")
                assert v_beats is not None
                v_beats.text = " ".join(bids)
            target_doc._reindex()

        ht_patterns: dict[int, list[tuple[str, int]]] = {}
        for b_i in range(0, 12):
            ht_patterns[b_i] = [("Quarter", 38)] * 4
        for b_i in range(12, 15):
            ht_patterns[b_i] = [("16th", 38)] * 16
        for b_i in range(15, 31):
            ht_patterns[b_i] = [("Eighth", 36 if step % 2 == 0 else 38) for step in range(8)]
        _set_drum_bars(ht_doc, ht_patterns)
        assert ht_doc.detect_halftime_tempo_octave_error() is True

        # Replace the 16 offbeat bars with genuine 76 BPM 2-and-4 (`1.0, 3.0`) backbeats -> must return False
        normal_doc = deepcopy(ht_doc)
        normal_patterns = dict(ht_patterns)
        for b_i in range(15, 31):
            normal_patterns[b_i] = [("Quarter", 36), ("Quarter", 38), ("Quarter", 36), ("Quarter", 38)]
        _set_drum_bars(normal_doc, normal_patterns)
        assert normal_doc.detect_halftime_tempo_octave_error() is False

        chain_raw = _resolve_workspace_master("Fleetwood_Mac-The_Chain-12-20-2026.gp")
        if chain_raw.exists():
            chain_doc = GPDocument.load(chain_raw)
            assert chain_doc.detect_halftime_tempo_octave_error() is True
            unh = chain_doc.auto_unhalve_halftime_grid()
            assert unh == (82, 164, [(76.0, 152.0)])

    def test_unison_open_drone_open_e5_damped_g_one_to_chord_slide_and_combined_stem_reconcile(self) -> None:
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BeatRecord, GPDocument, NoteRecord
        from ai_tab_refiner.fretboard import (
            FretboardWeights,
            _emission_cost,
            _match_articulated_legato_pairs,
            _optimize_voice_beats,
            is_open_bass_pedal_voicing,
            is_open_string_unison_dyad,
            is_split_block_chord_gap,
        )
        from ai_tab_refiner.ears import BarAudioFeatures, BarWindow, TranscribedNote
        from ai_tab_refiner.refine import RefineConfig, propose_refinements

        std_gtr = (40, 45, 50, 55, 59, 64)

        def _mk_b(k: int, items: list[tuple[int, int, int, int | None]]) -> BeatRecord:
            return BeatRecord(
                0,
                0,
                k,
                1,
                1,
                k + 1,
                0,
                0.5,
                "F",
                [
                    NoteRecord(
                        (0, 0, k, idx),
                        k * 8 + idx + 1,
                        k + 1,
                        1,
                        1,
                        0,
                        0,
                        k,
                        idx,
                        s,
                        f,
                        m,
                        slide_flags=sl,
                    )
                    for idx, (s, f, m, sl) in enumerate(items)
                ],
            )

        # 1. Adjacent-string unison drone `x-x-x-x-5-0` (`E4+E4`) beats `x-x-x-9-5-x` 4-fret stretch
        unison_bt = _mk_b(0, [(3, 9, 64, None), (4, 5, 64, None)])
        assert is_open_string_unison_dyad(((4, 5), (5, 0)), unison_bt.notes) is True
        assert is_open_string_unison_dyad(((3, 9), (4, 5)), unison_bt.notes) is False
        w = FretboardWeights()
        em_50 = _emission_cost(((4, 5), (5, 0)), ((3, 9), (4, 5)), unison_bt.notes, False, w)
        em_95 = _emission_cost(((3, 9), (4, 5)), ((3, 9), (4, 5)), unison_bt.notes, False, w)
        assert em_50 < em_95

        # 2. Open `E5` damped-G `0-2-2-x-0-0` is allowed while cramped `0-2-2-4-5-x` is not an open-pedal triad
        e5_bt = _mk_b(0, [(0, 0, 40, None), (1, 2, 47, None), (2, 2, 52, None), (4, 0, 59, None), (5, 0, 64, None)])
        assert is_split_block_chord_gap(((0, 0), (1, 2), (2, 2), (4, 0), (5, 0)), e5_bt.notes) is False
        assert is_open_bass_pedal_voicing(((0, 0), (1, 2), (2, 2), (3, 4), (4, 5))) is False
        assert is_open_bass_pedal_voicing(((2, 0), (3, 11), (4, 10), (5, 10))) is True
        assigns_e5, _, _ = _optimize_voice_beats([e5_bt], std_gtr, 0, 22, 4, w)
        assert tuple(sorted(assigns_e5[0][2])) == ((0, 0), (1, 2), (2, 2), (4, 0), (5, 0))

        # 3. `1 -> 2` connected slide `[F2/]` (`s0:f1`) into `[A2, E3]` (`A5`) locks onto `5-7` instead of `x-0-2`
        sl_beats = [
            _mk_b(0, [(0, 1, 41, 1)]),
            _mk_b(1, [(1, 0, 45, None), (2, 2, 52, None)]),
        ]
        pairs_12 = _match_articulated_legato_pairs(sl_beats[0].notes, sl_beats[1].notes)
        assert pairs_12 == [(0, 0, False, True)]
        assigns_sl, _, _ = _optimize_voice_beats(sl_beats, std_gtr, 0, 22, 4, w)
        assert tuple(sorted(assigns_sl[1][2])) == ((0, 5), (1, 7))

        # 4. Shared-stem (`context_tracks=[0, 1]`) `Pass D` never fills blazing-loud sibling-occupied Rhythm bars onto Lead
        doc_sh = GPDocument.load(WORKSPACE_GP)
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest

        _replace_bar_with_empty_rest(doc_sh, 0, 0, 4.0)
        _replace_bar_with_empty_rest(doc_sh, 1, 0, 4.0)
        doc_sh.apply_bar_fills(
            [BarFill(bar_index=0, beats=(BarFillBeat(4.0, (BarFillNote(45, 1, 0), BarFillNote(52, 2, 2))),))],
            track_idx=1,
        )
        wins_sh = [BarWindow(bar_index=i, start_sec=float(i * 2), end_sec=float((i + 1) * 2)) for i in range(doc_sh.num_bars)]
        bp_sh = [
            TranscribedNote(start_sec=0.1 + 0.3 * k, end_sec=0.35 + 0.3 * k, midi=64, confidence=0.80, has_pitch_bend=False)
            for k in range(5)
        ]
        feats_sh = {
            0: BarAudioFeatures(bar_index=0, rms_db=-3.0, chroma_unit=tuple([1.0] + [0.0] * 11), bleed_pcs=frozenset())
        }
        sr = 22050
        t_arr = np.linspace(0.0, 4.0, 4 * sr, endpoint=False)
        wav_sh = (0.5 * np.sin(2.0 * np.pi * 329.63 * t_arr)).astype(np.float32)
        prop_shared = propose_refinements(
            doc_sh,
            target_track=0,
            bar_windows=wins_sh,
            audio_notes=bp_sh,
            audio_file="guitar.wav",
            sync_source="sync",
            context_tracks=[0, 1],
            fill_context_tracks=[0, 1],
            audio_mono=wav_sh,
            sample_rate=sr,
            bar_features=feats_sh,
            config=RefineConfig(enable_pitch_correction=False, enable_bend_insertion=False, enable_ghost_deletion=False),
        )
        assert [bf.bar_index for bf in prop_shared.bar_fills] == []

        # 5. Upper-neck guitar solo avoids thick wound `A:19` (`s1:f19`) and cramped `B:20/G:21` in favor of `D:14` + `e:15/B:17`
        solo_build_and_box: list[BeatRecord] = []
        for k_b in range(8):
            solo_build_and_box.append(_mk_b(k_b, [(1, 19, 64, None)]))
        for k_b in range(8, 16):
            m_val = 79 if (k_b % 2 == 0) else 76
            solo_build_and_box.append(_mk_b(k_b, [(4, 20, 79, None)] if m_val == 79 else [(3, 21, 76, None)]))
        solo_build_and_box.append(
            BeatRecord(
                1, 0, 16, 2, 2, 17, 0, 0.5, "F",
                [NoteRecord((1, 0, 16, 0), 300, 17, 2, 2, 1, 0, 16, 0, 5, 17, 81, has_bend=True, bend_semitones=2.0)],
            )
        )
        assigns_solo, _, _ = _optimize_voice_beats(solo_build_and_box, std_gtr, 0, 22, 4, w)
        assert all(v[0] != (1, 19) for _, _, v, _ in assigns_solo[:8])
        assert all(v[0] in {(5, 15), (4, 17)} for _, _, v, _ in assigns_solo[8:16])

        # 6. `analyze_track_ergonomics` flags muddy upper-wound single notes (`s1:f19`), consecutive
        #    fretted unison string-hops (`s2:f14 -> s3:f9`), and cramped `G:21` cutaway boxes (`s4:f20/s3:f21`),
        #    and `optimize_tracks` clears all three to `0` defects
        from ai_tab_refiner.fretboard import analyze_track_ergonomics

        doc_an = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(doc_an, 0, 0, 4.0)
        _replace_bar_with_empty_rest(doc_an, 0, 1, 4.0)
        doc_an.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(64, 1, 19),)),
                        BarFillBeat(1.0, (BarFillNote(64, 2, 14),)),
                        BarFillBeat(1.0, (BarFillNote(64, 3, 9),)),
                        BarFillBeat(1.0, (BarFillNote(64, 2, 14),)),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(79, 4, 20),)),
                        BarFillBeat(1.0, (BarFillNote(76, 3, 21),)),
                        BarFillBeat(1.0, (BarFillNote(79, 4, 20),)),
                        BarFillBeat(1.0, (BarFillNote(76, 3, 21),)),
                    ),
                ),
            ],
            track_idx=0,
        )
        rep_bad = analyze_track_ergonomics(doc_an, 0)
        assert any(iss.category == "high_wound_single_note" for iss in rep_bad.high_wound_chords)
        assert any(iss.category == "unison_string_hop" for iss in rep_bad.unison_position_drifts)
        assert any(iss.category == "cutaway_crowded_box" for iss in rep_bad.unison_position_drifts)
        assert rep_bad.hard_defect_count >= 3
        optimize_tracks(doc_an, [0], apply=True)
        rep_fixed = analyze_track_ergonomics(doc_an, 0)
        assert rep_fixed.hard_defect_count == 0

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_verify_corpus_cli_and_gp_audio_caches(self, tmp_path: Path) -> None:
        import shutil
        from typer.testing import CliRunner
        from ai_tab_refiner.cli import app
        from ai_tab_refiner.ears import BarWindow, compute_bar_audio_features, load_mono_audio_cached
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest
        from ai_tab_refiner.sync_bridge import _cache_key

        # 1. GPDocument beat/note cache hits and invalidates cleanly on mutations
        doc = GPDocument.load(WORKSPACE_GP)
        n_before = doc.get_track_notes(0)
        n_cached = doc.get_track_notes(0)
        assert n_before == n_cached
        assert any(n.bar_index == 0 for n in n_before)
        _replace_bar_with_empty_rest(doc, 0, 0, 4.0)
        n_after = doc.get_track_notes(0)
        assert not any(n.bar_index == 0 for n in n_after)

        # 2. Content-addressed sync_map cache key ignores `.gp` path / mtime differences
        gp_copy = tmp_path / "copy_master.gp"
        gp_copy.write_bytes(WORKSPACE_GP.read_bytes())
        wav_p = tmp_path / "test_stem.wav"
        sr = 22050
        t_v = np.linspace(0.0, 4.0, 4 * sr, endpoint=False)
        sf.write(str(wav_p), (0.3 * np.sin(2.0 * np.pi * 220.0 * t_v)).astype(np.float32), sr)
        assert _cache_key(WORKSPACE_GP, wav_p) == _cache_key(gp_copy, wav_p)

        # 3. `load_mono_audio_cached` & `compute_bar_audio_features` disk + array caches
        y1, sr1 = load_mono_audio_cached(wav_p, sr=sr)
        y2, sr2 = load_mono_audio_cached(wav_p, sr=sr)
        assert sr1 == sr2 == sr
        assert y1 is y2
        wins_1x = [BarWindow(0, 0.0, 2.0), BarWindow(1, 2.0, 4.0)]
        f_cold = compute_bar_audio_features(wav_p, wins_1x, include_sibling_bleed=False, cache_dir=tmp_path / "cache")
        assert any((tmp_path / "cache" / "stems").rglob("bar_features_*.json"))
        f_warm = compute_bar_audio_features(wav_p, wins_1x, include_sibling_bleed=False, cache_dir=tmp_path / "cache")
        assert f_cold == f_warm

        # 4. `verify-corpus` CLI command refreshes & validates staged workspace tabs
        ws_dir = tmp_path / "ws"
        masters_dir = ws_dir / "masters"
        masters_dir.mkdir(parents=True)
        shutil.copy2(WORKSPACE_GP, ws_dir / "Demo-Song-moises-assembled.gp")
        shutil.copy2(WORKSPACE_GP, masters_dir / "Demo-Song.gp")
        runner = CliRunner()
        res = runner.invoke(app, ["verify-corpus", str(ws_dir), "--no-alphatab", "--workers", "1"])
        assert res.exit_code == 0, res.stdout
        assert "ALL PASSED" in res.stdout

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_eb_tuning_live_offset_mixed_muted_octaves_and_single_guitar_trio(self, tmp_path: Path) -> None:
        from ai_tab_refiner.cli import _coalesce_split_guitars_for_single_guitar_master
        from ai_tab_refiner.fretboard import (
            FretboardWeights,
            _optimize_voice_beats,
            analyze_track_ergonomics,
            enumerate_beat_voicings,
            is_compact_shell_voicing,
            is_unmutable_open_skip_chord,
            optimize_tracks,
        )
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BeatRecord, NoteRecord
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest, condense_guitar_layers
        from ai_tab_refiner.refine import RefineConfig, _measure_waveform_bend_semitones

        eb_gtr = (39, 44, 49, 54, 58, 63)
        w = FretboardWeights()

        # 1. Mixed pitched + muted `x` octave beat (`s1:f7 + s2:x + s3:f9` in Eb = MIDI 51 + 63, `s2:x` midi=49)
        #    keeps `s2:x` inside `s1..s3` without false `open_with_high_fret` penalties
        oct_notes = [
            NoteRecord((0, 0, 0, 0), 1, 1, 1, 1, 0, 0, 0, 0, 3, 9, 63),
            NoteRecord((0, 0, 0, 1), 2, 1, 1, 1, 0, 0, 0, 1, 2, 0, 49, muted=True),
            NoteRecord((0, 0, 0, 2), 3, 1, 1, 1, 0, 0, 0, 2, 1, 7, 51),
        ]
        cands_oct, used_fb_oct = enumerate_beat_voicings(oct_notes, eb_gtr, capo=0, max_fret=22, max_span=4)
        assert not used_fb_oct
        assert ((3, 9), (2, 0), (1, 7)) in cands_oct
        oct_bt = BeatRecord(0, 0, 0, 1, 1, 1, 0, 0.5, "F", oct_notes)
        assigns_oct, _, _ = _optimize_voice_beats([oct_bt], eb_gtr, 0, 22, 4, w)
        assert assigns_oct[0][2] == ((3, 9), (2, 0), (1, 7))

        # 2. Un-mutable open-skip-open straddles (`x-0-x-0` `s1:f0+s3:f0`) & cramped same-fret oblique bends
        #    (`s4:f3b+s5:f3`, `s2:f12b+s3:f12`) are caught by `analyze_track_ergonomics` and fixed by `optimize_tracks`
        assert is_unmutable_open_skip_chord(((1, 0), (3, 0))) is True
        assert is_unmutable_open_skip_chord(((0, 5), (2, 5))) is False
        assert is_compact_shell_voicing(
            ((1, 10), (4, 10)),
            [
                NoteRecord((0, 0, 0, 0), 10, 2, 1, 1, 0, 0, 0, 0, 1, 10, 54),
                NoteRecord((0, 0, 0, 1), 11, 2, 1, 1, 0, 0, 0, 1, 4, 10, 68),
            ],
            tuning=eb_gtr,
            capo=0,
        ) is True
        assert is_compact_shell_voicing(
            ((0, 10), (3, 10)),
            [
                NoteRecord((0, 0, 0, 0), 12, 2, 1, 1, 0, 0, 0, 0, 0, 10, 49),
                NoteRecord((0, 0, 0, 1), 13, 2, 1, 1, 0, 0, 0, 1, 3, 10, 64),
            ],
            tuning=eb_gtr,
            capo=0,
        ) is False  # MIDI 49 is open Db3 string in Eb tuning

        doc_eb = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(doc_eb, 0, 0, 4.0)
        _replace_bar_with_empty_rest(doc_eb, 0, 1, 4.0)
        doc_eb.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(45, 1, 0), BarFillNote(55, 3, 0))),
                        BarFillBeat(1.0, (BarFillNote(66, 5, 2),)),
                        BarFillBeat(2.0, (BarFillNote(62, 4, 3), BarFillNote(67, 5, 3))),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(60, 4, 1),)),
                        BarFillBeat(1.0, (BarFillNote(67, 5, 3),)),
                        BarFillBeat(1.0, (BarFillNote(62, 4, 3),)),
                        BarFillBeat(1.0, (BarFillNote(67, 5, 3),)),
                    ),
                ),
            ],
            track_idx=0,
        )
        b0_notes = [n for n in doc_eb.get_track_notes(0) if n.bar_index == 0]
        b1_notes = [n for n in doc_eb.get_track_notes(0) if n.bar_index == 1]
        doc_eb.apply_bend_insertions(
            [
                BendInsertion(occurrence_key=b0_notes[2].occurrence_key, bend_semitones=2.0),
                BendInsertion(occurrence_key=b0_notes[3].occurrence_key, bend_semitones=2.0),
                BendInsertion(occurrence_key=b1_notes[0].occurrence_key, bend_semitones=1.0),
                BendInsertion(occurrence_key=b1_notes[2].occurrence_key, bend_semitones=2.0),
            ],
            track_idx=0,
        )
        rep_eb_before = analyze_track_ergonomics(doc_eb, 0)
        assert len(rep_eb_before.split_block_chords) >= 1
        assert len(rep_eb_before.nut_bends) >= 4
        assert any(iss.category == "sequential_oblique_bend" for iss in rep_eb_before.nut_bends)
        assert rep_eb_before.hard_defect_count >= 5
        optimize_tracks(doc_eb, [0], apply=True)
        rep_eb_after = analyze_track_ergonomics(doc_eb, 0)
        assert rep_eb_after.hard_defect_count == 0
        opt_b0 = [b for b in doc_eb.get_track_beats(0) if b.bar_index == 0 and b.notes]
        opt_b1 = [b for b in doc_eb.get_track_beats(0) if b.bar_index == 1 and b.notes]
        assert tuple(sorted((n.string_idx, n.fret) for n in opt_b0[0].notes)) == ((0, 5), (2, 5))
        assert opt_b0[1].notes[0].string_idx == 4 and opt_b0[1].notes[0].fret == 7
        assert tuple(sorted((n.string_idx, n.fret) for n in opt_b0[2].notes)) == ((3, 7), (4, 8))
        assert opt_b1[0].notes[0].fret >= 5
        assert (opt_b1[1].notes[0].string_idx, opt_b1[1].notes[0].fret) == (4, 8)
        assert (opt_b1[2].notes[0].string_idx, opt_b1[2].notes[0].fret) == (3, 7)

        # 3. Live non-440Hz (`434 Hz`, `-0.24 st`) tuning_offset_st rescues valid bends
        sr = 22050
        dur = 0.60
        t_v = np.linspace(0.0, dur, int(dur * sr), endpoint=False)
        # Synthesize a B3 (MIDI 59) half-step bend to C4 (MIDI 60) recorded 24 cents (-0.24 st) flat -> 58.38 to 59.38
        midi_curve = np.where(t_v < 0.20, 58.38, 58.38 + np.clip((t_v - 0.20) / 0.15, 0.0, 1.0) * 1.00)
        freq_curve = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
        phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
        y_live = (0.4 * np.sin(phase)).astype(np.float32)
        cfg_b = RefineConfig()
        assert _measure_waveform_bend_semitones(y_live, sr, 0.0, dur, 59, cfg_b, tuning_offset_st=0.0) is None
        res_live = _measure_waveform_bend_semitones(y_live, sr, 0.0, dur, 59, cfg_b, tuning_offset_st=-0.24)
        assert res_live is not None and res_live[0] == 1.0

        # 4. 1-guitar power-trio split-stem coalescing & single-track `condense_guitar_layers(doc, 0, 0, [extra])`
        stems_d = tmp_path / "trio_stems"
        stems_d.mkdir()
        y_a = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_v)).astype(np.float32)
        y_b = (0.25 * np.sin(2.0 * np.pi * 330.0 * t_v)).astype(np.float32)
        sf.write(str(stems_d / "lead.wav"), y_a, sr)
        sf.write(str(stems_d / "rhythm.wav"), y_b, sr)
        solo_map = {"lead": stems_d / "lead.wav", "rhythm": stems_d / "rhythm.wav"}
        anc_map: dict[str, Path] = {}
        _coalesce_split_guitars_for_single_guitar_master(stems_d, solo_map, anc_map)
        assert "guitar" in solo_map and "lead" not in solo_map and "rhythm" not in solo_map
        assert solo_map["guitar"].exists()

        doc_trio = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(doc_trio, 0, 0, 4.0)
        _replace_bar_with_empty_rest(doc_trio, 1, 0, 4.0)
        doc_trio.apply_bar_fills(
            [BarFill(bar_index=0, beats=(BarFillBeat(4.0, (BarFillNote(57, 3, 2),)),))],
            track_idx=1,
        )
        crep_trio = condense_guitar_layers(doc_trio, 0, 0, [1], preserve_master_articulations=False)
        assert crep_trio.folded_to_lead_bars >= 1
        assert any(n.bar_index == 0 and n.midi == 57 for n in doc_trio.get_track_notes(0))

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_authentic_double_drop_d_capo2_retune_and_new_ergonomics_rules(self, tmp_path: Path) -> None:
        from ai_tab_refiner.fretboard import (
            analyze_track_ergonomics,
            apply_track_tuning_overrides,
            optimize_track,
        )
        from ai_tab_refiner.gp_io import (
            BarFill,
            BarFillBeat,
            BarFillNote,
            NotePitchUpdate,
            parse_tuning_spec,
            resolve_track_tuning_overrides,
        )
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest
        from ai_tab_refiner.stems import sync_manifest_track_tunings

        # 1. Tuning & capo parser + manifest persistence
        p_ddd, c_ddd, l_ddd = parse_tuning_spec("double-drop-d+capo2")
        assert p_ddd == [38, 45, 50, 55, 59, 62] and c_ddd == 2 and l_ddd == "Double Drop D"
        p_notes, c_notes, l_notes = parse_tuning_spec("D2 A2 D3 G3 B3 D4:2")
        assert p_notes == [38, 45, 50, 55, 59, 62] and c_notes == 2 and l_notes == "Double Drop D"
        p_eb, c_eb, l_eb = parse_tuning_spec("eb", num_strings=4)
        assert p_eb == [27, 32, 37, 42] and c_eb is None and l_eb == "Eb Standard"

        stems_tmp = tmp_path / "chain_stems"
        assert sync_manifest_track_tunings(stems_tmp, ["rhythm:double-drop-d+capo2"]) == [
            "rhythm:double-drop-d+capo2"
        ]
        assert sync_manifest_track_tunings(stems_tmp) == ["rhythm:double-drop-d+capo2"]
        assert sync_manifest_track_tunings(stems_tmp, clear=True) == []

        # 2. Symmetric analyzer + optimizer check for `repeated_hopo_string_hop` (`B:3h5 -> G:7h9`)
        doc_hopo = GPDocument.load(WORKSPACE_GP)
        for bi in (0, 1):
            _replace_bar_with_empty_rest(doc_hopo, 0, bi, 4.0)
        doc_hopo.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(40, 0, 0),)),
                        BarFillBeat(1.0, (BarFillNote(52, 2, 2),)),
                        BarFillBeat(1.0, (BarFillNote(62, 4, 3),)),
                        BarFillBeat(1.0, (BarFillNote(64, 4, 5),)),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(62, 3, 7),)),
                        BarFillBeat(1.0, (BarFillNote(64, 3, 9),)),
                        BarFillBeat(2.0, (BarFillNote(40, 0, 0),)),
                    ),
                ),
            ],
            track_idx=0,
        )
        # Mark beats (bar 0 beats 2->3) and (bar 1 beats 0->1) as HopoOrigin -> HopoDestination
        from lxml import etree

        for bt_h in doc_hopo.get_track_beats(0):
            if (bt_h.bar_index == 0 and bt_h.beat_index_in_voice in (2, 3)) or (
                bt_h.bar_index == 1 and bt_h.beat_index_in_voice in (0, 1)
            ):
                nid = bt_h.notes[0].note_id
                p_el = doc_hopo._notes_by_id[nid].find("Properties")
                assert p_el is not None
                tag_name = "HopoOrigin" if bt_h.beat_index_in_voice in (2, 0) else "HopoDestination"
                hp = etree.SubElement(p_el, "Property", name=tag_name)
                etree.SubElement(hp, "Enable")
        doc_hopo.invalidate_cache()

        rep_h_before = analyze_track_ergonomics(doc_hopo, 0)
        assert any(iss.category == "repeated_hopo_string_hop" for iss in rep_h_before.unison_position_drifts)
        opt_h = optimize_track(doc_hopo, 0)
        doc_hopo.apply_fingering_updates(opt_h.updates, track_idx=0)
        rep_h_after = analyze_track_ergonomics(doc_hopo, 0)
        assert not any(iss.category == "repeated_hopo_string_hop" for iss in rep_h_after.unison_position_drifts)
        b1_opt = [b for b in doc_hopo.get_track_beats(0) if b.bar_index == 1]
        assert (b1_opt[0].notes[0].string_idx, b1_opt[0].notes[0].fret) == (4, 3)
        assert (b1_opt[1].notes[0].string_idx, b1_opt[1].notes[0].fret) == (4, 5)

        # 3. `Double Drop D + Capo 2` retune + behind-the-capo chord adaptation + `open_pedal_midneck_arpeggio`
        doc_ddd = GPDocument.load(WORKSPACE_GP)
        resolved = resolve_track_tuning_overrides(doc_ddd, ["1:double-drop-d+capo2"])
        assert resolved[1] == ([38, 45, 50, 55, 59, 62], 2, "Double Drop D")
        for bi in (0, 1, 2):
            _replace_bar_with_empty_rest(doc_ddd, 1, bi, 4.0)
        doc_ddd.apply_bar_fills(
            [
                # Bar 0: Buckingham intro E5 arpeggio (E2=40, E3=52, D4=62, F#4=66)
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(40, 0, 0),)),
                        BarFillBeat(1.0, (BarFillNote(52, 2, 2),)),
                        BarFillBeat(1.0, (BarFillNote(62, 4, 3),)),
                        BarFillBeat(1.0, (BarFillNote(66, 5, 2),)),
                    ),
                ),
                # Bar 1: Standard-E 6-string open Em (0-2-2-0-0-0: 40,47,52,55,59,64)
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(
                            4.0,
                            (
                                BarFillNote(40, 0, 0),
                                BarFillNote(47, 1, 2),
                                BarFillNote(52, 2, 2),
                                BarFillNote(55, 3, 0),
                                BarFillNote(59, 4, 0),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                    ),
                ),
                # Bar 2: Standard-E open Am (x-0-2-2-1-0: 45,52,57,60,64)
                BarFill(
                    bar_index=2,
                    beats=(
                        BarFillBeat(
                            4.0,
                            (
                                BarFillNote(45, 1, 0),
                                BarFillNote(52, 2, 2),
                                BarFillNote(57, 3, 2),
                                BarFillNote(60, 4, 1),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                    ),
                ),
            ],
            track_idx=1,
        )
        rt_reps = apply_track_tuning_overrides(doc_ddd, ["1:double-drop-d+capo2"])
        assert len(rt_reps) == 1
        t1_info = doc_ddd.get_track(1)
        assert t1_info.tuning == [38, 45, 50, 55, 59, 62]
        assert t1_info.capo == 2
        assert doc_ddd.verify_tuning_midi_invariance(1) == []
        assert doc_ddd.verify_tie_consistency(1) == []

        # Bar 0 must preserve exact MIDI [40, 52, 62, 66] at open-position `s0:0, s2:0, s4:1, s5:2`
        b0_ddd = [b for b in doc_ddd.get_track_beats(1) if b.bar_index == 0]
        assert [(n.string_idx, n.fret, n.midi) for b in b0_ddd for n in b.notes] == [
            (0, 0, 40),
            (2, 0, 52),
            (4, 1, 62),
            (5, 2, 66),
        ]
        # Force mid-neck `s3:5, s4:5` on Bar 0 and verify `open_pedal_midneck_arpeggio` flags it and `optimize_track` fixes it
        doc_ddd.apply_note_pitch_updates(
            [
                NotePitchUpdate(b0_ddd[2].notes[0].occurrence_key, 62, 3, 5),
                NotePitchUpdate(b0_ddd[3].notes[0].occurrence_key, 66, 4, 5),
            ],
            track_idx=1,
        )
        rep_op_before = analyze_track_ergonomics(doc_ddd, 1)
        assert any(iss.category == "open_pedal_midneck_arpeggio" for iss in rep_op_before.open_high_clashes)
        opt_op = optimize_track(doc_ddd, 1)
        doc_ddd.apply_fingering_updates(opt_op.updates, track_idx=1)
        rep_op_after = analyze_track_ergonomics(doc_ddd, 1)
        assert not any(iss.category == "open_pedal_midneck_arpeggio" for iss in rep_op_after.open_high_clashes)

        # 4. Capo physical-fret geometry (`phys_fret = fret + capo` & `eff_max_fret = max_fret - capo`):
        #    With Capo 5 on Standard E (open = 45, 50, 55, 60, 64, 69), capo-relative `s0:f11` (MIDI 56)
        #    is physical fret 16 (muddy Low-E wound single note) and `s2:f18` (MIDI 73) is physical fret 23 (> 22)!
        doc_c5 = GPDocument.load(WORKSPACE_GP)
        apply_track_tuning_overrides(doc_c5, ["0:capo5"])
        _replace_bar_with_empty_rest(doc_c5, 0, 0, 4.0)
        doc_c5.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(56, 0, 11),)),
                        BarFillBeat(1.0, (BarFillNote(73, 2, 18),)),
                        BarFillBeat(2.0, (BarFillNote(64, 4, 0),)),
                    ),
                ),
            ],
            track_idx=0,
        )
        rep_c5_before = analyze_track_ergonomics(doc_c5, 0)
        assert len(rep_c5_before.out_of_range_frets) >= 1
        assert any(iss.category == "high_wound_single_note" for iss in rep_c5_before.high_wound_chords)
        opt_c5 = optimize_track(doc_c5, 0)
        doc_c5.apply_fingering_updates(opt_c5.updates, track_idx=0)
        rep_c5_after = analyze_track_ergonomics(doc_c5, 0)
        assert rep_c5_after.hard_defect_count == 0
        c5_notes = [n for n in doc_c5.get_track_notes(0) if n.bar_index == 0]
        assert all((n.fret + 5) <= 22 for n in c5_notes)

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_whipping_post_low_fret_full_bends_box_steps_bass_tie_chain_and_two_pc_recovery(self) -> None:
        from lxml import etree
        from ai_tab_refiner.ears import AuditReport, BarAudioFeatures, BarAudit, BarWindow, TranscribedNote
        from ai_tab_refiner.fretboard import (
            analyze_track_ergonomics,
            assert_analyzer_backs_optimizer,
            is_stiff_low_fret_single_bend,
            optimize_tracks,
        )
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BendInsertion
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest, recover_empty_bars_from_master
        from ai_tab_refiner.refine import apply_refinements, propose_refinements

        # 1. Shared `is_stiff_low_fret_single_bend` predicate preserves half-step curls while flagging
        #    full-step (`>= 1.5 st`) bends on `A..e:2` and `G..e:3` (and bass `A..G:1..2`)
        assert is_stiff_low_fret_single_bend(4, 3, 2.0) is True   # B:3b full-step -> G:7b
        assert is_stiff_low_fret_single_bend(3, 3, 2.0) is True   # G:3b full-step -> D:8b
        assert is_stiff_low_fret_single_bend(2, 2, 2.0) is True   # D:2b full-step -> A:7b
        assert is_stiff_low_fret_single_bend(3, 3, 1.0) is False  # G:3b half-step curl allowed
        assert is_stiff_low_fret_single_bend(0, 3, 1.0) is False  # Low E:3b curl allowed
        assert is_stiff_low_fret_single_bend(3, 2, 1.5, is_bass=True) is True

        # 2. Analyzer catches `B:3b` (`+2 st`) and `D:2b` (`+2 st`) as `nut_bend`, optimizer moves them
        #    to `G:7b` / `A:7b` without false `open_pedal_midneck_arpeggio`, and keeps `e:13b -> B:15 -> C5`
        #    inside `12th-15th` fret instead of stair-stepping to `G:17 -> G:19+B:18`.
        doc_wp = GPDocument.load(WORKSPACE_GP)
        for bi in (0, 1, 2):
            _replace_bar_with_empty_rest(doc_wp, 0, bi, 4.0)
        doc_wp.apply_bar_fills(
            [
                # Bar 0: A minor pentatonic lick with stiff B:3b (+2 st) bend
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(57, 3, 2),)),
                        BarFillBeat(1.0, (BarFillNote(60, 4, 1),)),
                        BarFillBeat(1.0, (BarFillNote(62, 4, 3),)),
                        BarFillBeat(1.0, (BarFillNote(64, 5, 0),)),
                    ),
                ),
                # Bar 1: Open-A pedal arpeggio containing a full-step E3 (+2 st) bend on D:2b
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(45, 1, 0),)),
                        BarFillBeat(1.0, (BarFillNote(52, 2, 2),)),
                        BarFillBeat(1.0, (BarFillNote(59, 4, 0),)),
                        BarFillBeat(1.0, (BarFillNote(45, 1, 0),)),
                    ),
                ),
                # Bar 2: Upper-neck 13-15 box phrase `e:13b -> B:15 -> C5(72) -> D5+F5(74,77)`
                BarFill(
                    bar_index=2,
                    beats=(
                        BarFillBeat(1.0, (BarFillNote(77, 5, 13),)),
                        BarFillBeat(1.0, (BarFillNote(74, 4, 15),)),
                        BarFillBeat(1.0, (BarFillNote(72, 3, 17),)),
                        BarFillBeat(1.0, (BarFillNote(74, 3, 19), BarFillNote(77, 4, 18))),
                    ),
                ),
            ],
            track_idx=0,
        )
        n_b0 = [n for n in doc_wp.get_track_notes(0) if n.bar_index == 0]
        n_b1 = [n for n in doc_wp.get_track_notes(0) if n.bar_index == 1]
        n_b2 = [n for n in doc_wp.get_track_notes(0) if n.bar_index == 2]
        doc_wp.apply_bend_insertions(
            [
                BendInsertion(occurrence_key=n_b0[2].occurrence_key, bend_semitones=2.0),
                BendInsertion(occurrence_key=n_b1[1].occurrence_key, bend_semitones=2.0),
                BendInsertion(occurrence_key=n_b2[0].occurrence_key, bend_semitones=2.0),
            ],
            track_idx=0,
        )
        rep_wp_before, rep_wp_after = assert_analyzer_backs_optimizer(doc_wp, 0, [0, 1, 2])
        assert len(rep_wp_before.nut_bends) == 2
        assert any(iss.category == "cutaway_crowded_box" for iss in rep_wp_before.unison_position_drifts)
        assert rep_wp_after.hard_defect_count == 0
        # Calling assert_analyzer_backs_optimizer on an already-clean bar MUST raise ValueError
        with pytest.raises(ValueError, match="Optimizer-only rule violation"):
            assert_analyzer_backs_optimizer(doc_wp, 0, [2])
        opt_b0_n = [n for n in doc_wp.get_track_notes(0) if n.bar_index == 0]
        opt_b1_n = [n for n in doc_wp.get_track_notes(0) if n.bar_index == 1]
        opt_b2_n = [n for n in doc_wp.get_track_notes(0) if n.bar_index == 2]
        assert (opt_b0_n[2].string_idx, opt_b0_n[2].fret) == (3, 7)  # B:3b -> G:7b
        assert (opt_b1_n[1].string_idx, opt_b1_n[1].fret) == (1, 7)  # D:2b -> A:7b
        assert all(n.fret <= 15 for n in opt_b2_n)  # Kept in 13-15 box without climbing to G:19

        # 3. `Pass A0` rescues 2-bar tied upper-harmonic `G3 (MIDI 55)` on Bass to `A1 (MIDI 33)`
        doc_bass = GPDocument.load(WORKSPACE_GP)
        for bi in (0, 1):
            _replace_bar_with_empty_rest(doc_bass, 2, bi, 4.0)
        doc_bass.apply_bar_fills(
            [
                BarFill(bar_index=0, beats=(BarFillBeat(4.0, (BarFillNote(55, 3, 12),)),)),
                BarFill(bar_index=1, beats=(BarFillBeat(4.0, (BarFillNote(55, 3, 12),)),)),
            ],
            track_idx=2,
        )
        b_beats = [b for b in doc_bass.get_track_beats(2) if b.bar_index in (0, 1) and b.notes]
        assert b_beats[0].notes[0].note_id != b_beats[1].notes[0].note_id
        etree.SubElement(doc_bass._notes_by_id[b_beats[0].notes[0].note_id], "Tie", origin="true", destination="false")
        etree.SubElement(doc_bass._notes_by_id[b_beats[1].notes[0].note_id], "Tie", origin="false", destination="true")
        doc_bass.invalidate_cache()

        wins = [
            BarWindow(bar_index=bi, start_sec=float(bi * 2), end_sec=float((bi + 1) * 2))
            for bi in range(len(doc_bass.get_master_bars()))
        ]
        a_chroma = tuple(0.85 if pc == 9 else (0.50 if pc == 4 else 0.0) for pc in range(12))
        b_feats = {
            0: BarAudioFeatures(bar_index=0, chroma_unit=a_chroma, rms_db=-4.0),
            1: BarAudioFeatures(bar_index=1, chroma_unit=a_chroma, rms_db=-4.5),
        }
        bp_notes = [
            TranscribedNote(start_sec=0.1, end_sec=1.9, midi=33, confidence=0.78, has_pitch_bend=False),
            TranscribedNote(start_sec=2.0, end_sec=3.9, midi=33, confidence=0.77, has_pitch_bend=False),
        ]
        ref_res = propose_refinements(doc_bass, 2, bp_notes, wins, bar_features=b_feats)
        assert len(ref_res.pitch_updates) == 2
        assert all(u.new_midi == 33 for u in ref_res.pitch_updates)
        apply_refinements(doc_bass, ref_res)
        assert doc_bass.verify_tie_consistency(2) == []

        # 4. `recover_empty_bars_from_master` rescues 2-PC stem decoder-loop collapse (`['D', 'F#']`, CQT 0.53)
        doc_stem_r = GPDocument.load(WORKSPACE_GP)
        doc_mast_r = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(doc_stem_r, 1, 0, 4.0)
        _replace_bar_with_empty_rest(doc_mast_r, 1, 0, 4.0)
        doc_stem_r.apply_bar_fills(
            [BarFill(bar_index=0, beats=(BarFillBeat(4.0, (BarFillNote(50, 2, 0), BarFillNote(54, 2, 4))),))],
            track_idx=1,
        )
        doc_mast_r.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(45, 1, 0), BarFillNote(52, 2, 2), BarFillNote(57, 3, 2), BarFillNote(60, 4, 1))),
                        BarFillBeat(2.0, (BarFillNote(50, 2, 0), BarFillNote(59, 4, 0))),
                    ),
                )
            ],
            track_idx=1,
        )
        s_rep = AuditReport(
            gp_file="s.gp",
            audio_file="r.wav",
            track_idx=1,
            track_name="Rhythm",
            sync_source="sync",
            num_bars=1,
            mean_jaccard=0.50,
            flagged_count=0,
            bars=[
                BarAudit(
                    bar_index=0,
                    start_sec=0.0,
                    end_sec=2.0,
                    tab_note_count=2,
                    audio_note_count=4,
                    tab_pitch_classes=["D", "F#"],
                    audio_pitch_classes=["C", "D", "E", "A"],
                    jaccard=0.50,
                    flags=[],
                    chroma_sim=0.53,
                    guitar_db=-2.0,
                )
            ],
        )
        m_rep = AuditReport(
            gp_file="m.gp",
            audio_file="r.wav",
            track_idx=1,
            track_name="Rhythm",
            sync_source="sync",
            num_bars=1,
            mean_jaccard=0.86,
            flagged_count=0,
            bars=[
                BarAudit(
                    bar_index=0,
                    start_sec=0.0,
                    end_sec=2.0,
                    tab_note_count=6,
                    audio_note_count=6,
                    tab_pitch_classes=["C", "D", "E", "A", "B"],
                    audio_pitch_classes=["C", "D", "E", "A", "B"],
                    jaccard=0.86,
                    flags=[],
                    chroma_sim=0.96,
                    guitar_db=-2.0,
                )
            ],
        )
        rec_bars = recover_empty_bars_from_master(doc_stem_r, 1, doc_mast_r, 1, s_rep, m_rep)
        assert rec_bars == [0]

        # 5. Bass `high_wound_single_note` symmetry (`A1:15` -> `D2:10` / `G2:5`) enforced via `assert_analyzer_backs_optimizer`
        doc_bmud = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(doc_bmud, 2, 0, 4.0)
        doc_bmud.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(48, 1, 15),)),
                        BarFillBeat(2.0, (BarFillNote(43, 3, 0),)),
                    ),
                )
            ],
            track_idx=2,
        )
        rep_bm_before, _ = assert_analyzer_backs_optimizer(doc_bmud, 2, [0])
        assert any(iss.category == "high_wound_single_note" for iss in rep_bm_before.high_wound_chords)
        bm_opt = [n for n in doc_bmud.get_track_notes(2) if n.bar_index == 0]
        assert bm_opt[0].string_idx >= 2 and bm_opt[0].fret <= 10

    def test_native_gp8_capo_xml_cross_capo_merge_and_acoustic_ergonomics(self, tmp_path: Path) -> None:
        """Verify native GP8 un-capoed `<Midi>` XML read/write, cross-capo `Master Capo 2 <- Stem Capo 0`
        merging & condensation, human `'Solo'`/`'Capo'` track-role resolution, and symmetric acoustic
        14th-fret body-joint & open-chord ergonomics (`Sweet Virginia` regressions).
        """
        from types import SimpleNamespace
        from ai_tab_refiner.cli import _resolve_part_track_indices
        from ai_tab_refiner.fretboard import (
            assert_analyzer_backs_optimizer,
            is_compact_shell_voicing,
            is_open_chord_damped_fifth_dyad,
            is_split_block_chord_gap,
            is_unmutable_open_skip_chord,
        )
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, NoteRecord
        from ai_tab_refiner.merge import (
            TrackMergeSpec,
            _replace_bar_with_empty_rest,
            condense_guitar_layers,
            merge_stem_tracks,
        )

        # 1. Human track-role & track-order resolution (`Keith Richards - Guitar (Capo 2)` before `Mick Taylor - Guitar Solo`)
        mock_tracks = [
            SimpleNamespace(track_index=0, name="Mick Jagger - Voice", instrument_type="voice", tuning=[40, 45, 50, 55, 59, 64], capo=0, is_fretted=False),
            SimpleNamespace(track_index=2, name="Keith Richards - Guitar (Capo 2)", instrument_type="steelGuitar", tuning=[40, 45, 50, 55, 59, 64], capo=2, is_fretted=True),
            SimpleNamespace(track_index=3, name="Mick Taylor - Guitar Solo", instrument_type="steelGuitar", tuning=[40, 45, 50, 55, 59, 64], capo=0, is_fretted=True),
            SimpleNamespace(track_index=5, name="Bill Wyman - Bass", instrument_type="electricBass", tuning=[28, 33, 38, 43], capo=0, is_fretted=True),
        ]
        resolved_roles = _resolve_part_track_indices(mock_tracks)
        assert resolved_roles == {"lead": 3, "rhythm": 2, "bass": 5}

        # 2. Native GP8 `<CapoFret>2` XML pitch encoding (`xml_midi == tuning[s] + fret`, `NoteRecord.midi == tuning[s] + fret + capo`)
        master_capo_doc = GPDocument.load(WORKSPACE_GP)
        for b_i in range(master_capo_doc.num_bars):
            _replace_bar_with_empty_rest(master_capo_doc, 1, b_i, 4.0)
        master_capo_doc.set_track_tuning_and_capo(1, [40, 45, 50, 55, 59, 64], capo=2)
        master_capo_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        # Sounding A major on Capo 2 = open G shape (`s0:f3=45`, `s2:f0=52`, `s3:f0=57`, `s5:f3=69`)
                        BarFillBeat(
                            2.0,
                            (
                                BarFillNote(45, 0, 3),
                                BarFillNote(52, 2, 0),
                                BarFillNote(57, 3, 0),
                                BarFillNote(69, 5, 3),
                            ),
                        ),
                        BarFillBeat(2.0, (BarFillNote(50, 1, 3), BarFillNote(57, 3, 0))),
                    ),
                )
            ],
            track_idx=1,
        )
        assert master_capo_doc.verify_tuning_midi_invariance(1) == []
        b0_capo_notes = [n for n in master_capo_doc.get_track_notes(1) if n.bar_index == 0]
        assert sorted(n.midi for n in b0_capo_notes[:4]) == [45, 52, 57, 69]
        # Verify underlying GPIF XML stores un-capoed `tuning[s] + fret` (`43` for `s0:f3`, `50` for `s2:f0`)
        for n_capo in b0_capo_notes[:4]:
            raw_xml_m = int(
                master_capo_doc._notes_by_id[n_capo.note_id].findtext("Properties/Property[@name='Midi']/Number")
            )
            assert raw_xml_m == n_capo.midi - 2
        master_capo_gp = tmp_path / "master_capo2.gp"
        master_capo_doc.save(master_capo_gp)
        reloaded_capo = GPDocument.load(master_capo_gp)
        assert reloaded_capo.get_track(1).capo == 2
        assert reloaded_capo.verify_tuning_midi_invariance(1) == []
        assert sorted(n.midi for n in reloaded_capo.get_track_notes(1)[:4]) == [45, 52, 57, 69]

        # 3. Cross-capo stem merge (`Master T1 Capo 2` <- `Stem Capo 0` with open-A `s1:f0=45` + secondary `Capo 0` layer)
        stem_c0_doc = GPDocument.load(WORKSPACE_GP)
        for b_i in range(stem_c0_doc.num_bars):
            _replace_bar_with_empty_rest(stem_c0_doc, 0, b_i, 4.0)
            _replace_bar_with_empty_rest(stem_c0_doc, 1, b_i, 4.0)
        stem_c0_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        # Sounding A5 power chord written in Capo 0 (`s1:f0=45`, `s2:f2=52`, `s3:f2=57`)
                        BarFillBeat(4.0, (BarFillNote(45, 1, 0), BarFillNote(52, 2, 2), BarFillNote(57, 3, 2))),
                    ),
                )
            ],
            track_idx=0,
        )
        stem_c0_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=1,
                    beats=(
                        # Secondary layer on Bar 1 (`D major`: `s2:f0=50`, `s3:f2=57`, `s4:f3=62`, `s5:f2=66`)
                        BarFillBeat(
                            4.0,
                            (BarFillNote(50, 2, 0), BarFillNote(57, 3, 2), BarFillNote(62, 4, 3), BarFillNote(66, 5, 2)),
                        ),
                    ),
                )
            ],
            track_idx=1,
        )
        stem_c0_gp = tmp_path / "stem_capo0.gp"
        stem_c0_doc.save(stem_c0_gp)

        merged_capo_doc, _ = merge_stem_tracks(
            master_capo_gp,
            [
                TrackMergeSpec(source_gp=stem_c0_gp, source_track_idx=0, target_track_idx=1),
                TrackMergeSpec(
                    source_gp=stem_c0_gp,
                    source_track_idx=1,
                    target_track_idx=None,
                    track_name="Rhythm Guitar (Layer 2)",
                ),
            ],
        )
        assert merged_capo_doc.get_track(1).capo == 2
        assert merged_capo_doc.verify_tuning_midi_invariance(1) == []
        m_b0 = [n for n in merged_capo_doc.get_track_notes(1) if n.bar_index == 0]
        assert sorted(n.midi for n in m_b0) == [45, 52, 57]
        a2_note = next(n for n in m_b0 if n.midi == 45)
        assert (a2_note.string_idx, a2_note.fret) == (0, 3)  # Relocated from Capo-0 `s1:f0` -> Capo-2 `s0:f3`

        extra_idx_c = len(merged_capo_doc.list_tracks()) - 1
        crep_c = condense_guitar_layers(merged_capo_doc, 0, 1, [extra_idx_c])
        assert crep_c.folded_to_rhythm_bars == 1
        assert merged_capo_doc.verify_tuning_midi_invariance(1) == []
        m_b1 = [n for n in merged_capo_doc.get_track_notes(1) if n.bar_index == 1]
        assert sorted(n.midi for n in m_b1) == [50, 57, 62, 66]

        # 4. Open-chord & fingerstyle predicates (`3-x-0-0`, `3-x-0` / `x-3-x-0`, `x-x-0-x-x-2`, `x-x-0-x-x-0`)
        g5_open_notes = [
            NoteRecord((0, 0, 0, 0), 1, 1, 1, 1, 0, 0, 0, 0, 0, 3, 45),
            NoteRecord((0, 0, 0, 1), 2, 1, 1, 1, 0, 0, 0, 1, 2, 0, 52),
            NoteRecord((0, 0, 0, 2), 3, 1, 1, 1, 0, 0, 0, 2, 3, 0, 57),
        ]
        assert is_split_block_chord_gap(((0, 3), (2, 0), (3, 0)), g5_open_notes) is False
        assert is_open_chord_damped_fifth_dyad(((0, 3), (2, 0)), g5_open_notes[:2], is_acoustic=True) is True
        assert is_open_chord_damped_fifth_dyad(((0, 3), (2, 0)), g5_open_notes[:2], is_acoustic=False) is False
        assert is_open_chord_damped_fifth_dyad(
            ((0, 0), (2, 3)),
            [
                NoteRecord((0, 0, 0, 0), 4, 1, 1, 1, 0, 0, 0, 0, 0, 0, 40),
                NoteRecord((0, 0, 0, 1), 5, 1, 1, 1, 0, 0, 0, 1, 2, 3, 53),
            ],
            is_acoustic=True,
        ) is False
        d_tenth_notes = [
            NoteRecord((0, 0, 0, 0), 6, 1, 1, 1, 0, 0, 0, 0, 2, 0, 50),
            NoteRecord((0, 0, 0, 1), 7, 1, 1, 1, 0, 0, 0, 1, 5, 2, 66),
        ]
        d_ninth_notes = [
            NoteRecord((0, 0, 0, 0), 8, 1, 1, 1, 0, 0, 0, 0, 2, 0, 50),
            NoteRecord((0, 0, 0, 1), 9, 1, 1, 1, 0, 0, 0, 1, 5, 0, 64),
        ]
        assert is_compact_shell_voicing(((2, 0), (5, 2)), d_tenth_notes) is True
        assert is_unmutable_open_skip_chord(((2, 0), (5, 0))) is False
        assert is_unmutable_open_skip_chord(((1, 0), (3, 0))) is True
        # Sustained tied open-D pedal (`tie_destination=True`) + single plucked open B (`s2:f0T + s4:f0`) is not a 2-string pick straddle
        tied_d_open_b = [
            NoteRecord((0, 0, 0, 0), 10, 1, 1, 1, 0, 0, 0, 0, 2, 0, 50, tie_destination=True),
            NoteRecord((0, 0, 0, 1), 11, 1, 1, 1, 0, 0, 0, 1, 4, 0, 59, tie_destination=False),
        ]
        struck_d_open_b = [
            NoteRecord((0, 0, 0, 0), 12, 1, 1, 1, 0, 0, 0, 0, 2, 0, 50, tie_destination=False),
            NoteRecord((0, 0, 0, 1), 13, 1, 1, 1, 0, 0, 0, 1, 4, 0, 59, tie_destination=False),
        ]
        assert is_unmutable_open_skip_chord(((2, 0), (4, 0)), tied_d_open_b) is False
        assert is_unmutable_open_skip_chord(((2, 0), (4, 0)), struck_d_open_b) is True
        assert is_compact_shell_voicing(((2, 0), (5, 0)), d_ninth_notes) is True

        # 5. Symmetric Acoustic Guitar (`steelGuitar`) 14th-fret body-joint over-body dyad (`G:16+B:19` -> `B:12+e:14`)
        #    and acoustic `high_wound_single_note` (`A:14` -> `D:9`/`G:4`), both backed per-bar by `assert_analyzer_backs_optimizer`
        ac_doc = GPDocument.load(WORKSPACE_GP)
        tr0_el = ac_doc._tracks_by_id[ac_doc._track_order[0]]
        it_el = tr0_el.find("InstrumentSet/Type")
        in_el = tr0_el.find("InstrumentSet/Name")
        assert it_el is not None and in_el is not None
        it_el.text = "steelGuitar"
        in_el.text = "Acoustic Guitar (steel)"
        ac_doc.invalidate_cache()
        _replace_bar_with_empty_rest(ac_doc, 0, 0, 4.0)
        _replace_bar_with_empty_rest(ac_doc, 0, 1, 4.0)
        ac_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        # Over-body acoustic `G:16 + B:19` (`71 + 78`) when `B:12 + e:14` fits at 14th-fret neck joint
                        BarFillBeat(2.0, (BarFillNote(71, 3, 16), BarFillNote(78, 4, 19))),
                        BarFillBeat(2.0, (BarFillNote(71, 3, 16), BarFillNote(76, 4, 17))),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        # Muddy over-heel acoustic wound `A:14` (`MIDI 59`) when `D:9` / `G:4` / `B:0` exist
                        BarFillBeat(2.0, (BarFillNote(59, 1, 14),)),
                        BarFillBeat(2.0, (BarFillNote(55, 3, 0),)),
                    ),
                ),
            ],
            track_idx=0,
        )
        rep_ac_before, _ = assert_analyzer_backs_optimizer(ac_doc, 0, [0, 1])
        assert len(rep_ac_before.high_wound_chords) >= 2
        ac_b0 = [n for n in ac_doc.get_track_notes(0) if n.bar_index == 0]
        ac_b1 = [n for n in ac_doc.get_track_notes(0) if n.bar_index == 1]
        assert max(n.fret for n in ac_b0) <= 14
        assert ac_b1[0].string_idx >= 2 and ac_b1[0].fret <= 9

    def test_funk_rock_percussive_dampers_caged_chords_and_repeat_windows(self, tmp_path: Path) -> None:
        """Verify symmetric funk-rock ergonomics (`Can't Stop` regressions):
        - Outer funk-rake `x` dampers (`x-7-x-7-x-x`, `8-x-x-7-x-x`) are clean while uncovered inner-gap
          dampers (`s1:f7 + s3:f9 + s4:x`) still flag `misplaced_muted_damper`;
        - `funk_strum_open_string` flags open treble strings (`s5:f0`) inside `>= 2`-mute funk rakes and
          relocates to fretted boxes (`G:9` / `B:5`) via `assert_analyzer_backs_optimizer`;
        - `is_open_high_e_bend_drone` preserves upper-neck `B:15b + e:0` scream bends while `nut_bend`
          rejects unplayable skipped-string upper-string oblique bends (`G:9 + e:10b`);
        - `is_compact_shell_voicing` (`8-x-x-7`), `is_contiguous_upper_f_shape_chord` (`x-14-14-12-12-x`),
          and `is_movable_caged_inner_chord` (`x-15-14-12-13-x`, `x-9-9-7-10-x`, `8-x-10-9-8-7` `Cmaj7`);
        - `discover_moises_stems` ignores bare `- 48kHz.wav` full-mix files, and `load_bar_windows`
          deduplicates `<Repeat>` occurrences 1-to-1 onto written `MasterBar` indices.
        """
        from lxml import etree
        from ai_tab_refiner.ears import load_bar_windows
        from ai_tab_refiner.fretboard import (
            analyze_track_ergonomics,
            assert_analyzer_backs_optimizer,
            enumerate_beat_voicings,
            is_compact_shell_voicing,
            is_contiguous_upper_f_shape_chord,
            is_movable_caged_inner_chord,
            is_open_high_e_bend_drone,
        )
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BendInsertion, NoteRecord
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest
        from ai_tab_refiner.stems import discover_moises_stems

        # 1. `discover_moises_stems` excludes bare `- 48kHz.wav` full-mix & metronome files
        stems_d = tmp_path / "moises_funk"
        stems_d.mkdir()
        sr = 8000
        dummy_pcm = np.zeros((200, 2), dtype="float32")
        for fn in (
            "Can't Stop - 8DyziWtkfBw - 48kHz.wav",
            "Can_t Stop - 8DyziWtkfBw - 48kHz-Guitars-E minor-92bpm-440hz.wav",
            "Can_t Stop - 8DyziWtkfBw - 48kHz-Bass-E minor-92bpm-440hz.wav",
            "Can_t Stop - 8DyziWtkfBw - 48kHz-Drums-E minor-92bpm-440hz.wav",
            "Can_t Stop - 8DyziWtkfBw - 48kHz-Vocals-E minor-92bpm-440hz.wav",
            "Can_t Stop - 8DyziWtkfBw - 48kHz-Other-E minor-92bpm-440hz.wav",
            "Can_t Stop - Click Track.wav",
        ):
            sf.write(str(stems_d / fn), dummy_pcm, sr)
        part_files, drums_f, already_mixed = discover_moises_stems(stems_d)
        assert set(part_files.keys()) == {"guitar", "bass"}
        assert drums_f is not None and "Drums" in drums_f.name
        assert already_mixed is False

        # 2. `load_bar_windows` collapses 1-bar `<Repeat>` self-loops to final pass & deduplicates section repeats
        sync_p = tmp_path / "repeat_sync.json"
        sync_p.write_text(
            json.dumps(
                {
                    "bars": [
                        {"bar_index": 0, "occurrence": 0, "start_sec": 1.0, "end_sec": 3.0},
                        {"bar_index": 0, "occurrence": 1, "start_sec": 3.0, "end_sec": 5.0},
                        {"bar_index": 0, "occurrence": 2, "start_sec": 5.0, "end_sec": 7.0},
                        {"bar_index": 1, "occurrence": 0, "start_sec": 7.0, "end_sec": 9.0},
                        {"bar_index": 2, "occurrence": 0, "start_sec": 9.0, "end_sec": 11.0},
                        {"bar_index": 1, "occurrence": 1, "start_sec": 11.0, "end_sec": 13.0},
                        {"bar_index": 2, "occurrence": 1, "start_sec": 13.0, "end_sec": 15.0},
                    ]
                }
            ),
            encoding="utf-8",
        )
        wins = load_bar_windows(sync_p, num_bars=3)
        assert [(w.bar_index, w.start_sec, w.end_sec) for w in wins] == [
            (0, 5.0, 7.0),
            (1, 7.0, 9.0),
            (2, 9.0, 11.0),
        ]

        # 3. C-AGED / thumb-over / `8-x-x-7` shell / `B:15b + e:0` predicates & compact muted candidate collapse
        c9_shell_notes = [
            NoteRecord((0, 0, 0, 0), 1, 1, 1, 1, 0, 0, 0, 0, 0, 8, 48),
            NoteRecord((0, 0, 0, 1), 2, 1, 1, 1, 0, 0, 0, 1, 3, 7, 62),
        ]
        assert is_compact_shell_voicing(((0, 8), (3, 7)), c9_shell_notes) is True
        assert is_contiguous_upper_f_shape_chord([(1, 14), (2, 14), (3, 12), (4, 12)], 12, 2) is True
        assert is_contiguous_upper_f_shape_chord([(0, 13), (1, 12), (2, 10), (3, 10)], 10, 3) is False
        assert is_movable_caged_inner_chord([(1, 15), (2, 14), (3, 12), (4, 13)], 12, 3) is True
        assert is_movable_caged_inner_chord([(1, 9), (2, 9), (3, 7), (4, 10)], 7, 3) is True
        assert is_movable_caged_inner_chord([(0, 8), (2, 10), (3, 9), (4, 8), (5, 7)], 7, 3) is True
        assert is_movable_caged_inner_chord([(0, 13), (1, 12), (2, 10), (3, 10)], 10, 3) is False
        b15_e0_notes = [
            NoteRecord((0, 0, 0, 0), 3, 1, 1, 1, 0, 0, 0, 0, 4, 15, 74, has_bend=True, bend_semitones=2.0),
            NoteRecord((0, 0, 0, 1), 4, 1, 1, 1, 0, 0, 0, 1, 5, 0, 64, has_bend=False),
        ]
        assert is_open_high_e_bend_drone(((4, 15), (5, 0)), b15_e0_notes) is True
        funk_6_notes = [
            NoteRecord((0, 0, 0, 0), 10, 1, 1, 1, 0, 0, 0, 0, 0, 0, 40, muted=True),
            NoteRecord((0, 0, 0, 1), 11, 1, 1, 1, 0, 0, 0, 1, 1, 7, 52, muted=False),
            NoteRecord((0, 0, 0, 2), 12, 1, 1, 1, 0, 0, 0, 2, 2, 0, 50, muted=True),
            NoteRecord((0, 0, 0, 3), 13, 1, 1, 1, 0, 0, 0, 3, 3, 0, 55, muted=True),
            NoteRecord((0, 0, 0, 4), 14, 1, 1, 1, 0, 0, 0, 4, 4, 0, 59, muted=True),
            NoteRecord((0, 0, 0, 5), 15, 1, 1, 1, 0, 0, 0, 5, 5, 0, 64, muted=True),
        ]
        funk_voicings, used_fb = enumerate_beat_voicings(funk_6_notes, [40, 45, 50, 55, 59, 64])
        assert used_fb is False
        assert len(funk_voicings) <= 5  # Collapsed from 120+ redundant muted permutations

        # 4. Symmetric `funk_strum_open_string` (Bar 0), valid outer funk dampers (Bar 1 clean),
        #    and awkward upper-string skipped oblique bend `G:9 + e:10b -> B:15b + e:0` (Bar 2)
        fk_doc = GPDocument.load(WORKSPACE_GP)
        for bi_fk in (0, 1, 2, 3, 4):
            _replace_bar_with_empty_rest(fk_doc, 0, bi_fk, 4.0)
        fk_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        # Open high-e (`s5:f0=64`) inside a 5-mute funk rake -> `funk_strum_open_string`
                        BarFillBeat(
                            2.0,
                            (
                                BarFillNote(40, 0, 0),
                                BarFillNote(45, 1, 0),
                                BarFillNote(50, 2, 0),
                                BarFillNote(55, 3, 0),
                                BarFillNote(64, 4, 5),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                        BarFillBeat(2.0, (BarFillNote(52, 1, 7), BarFillNote(62, 3, 7))),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        # Clean Frusciante `x-7-x-7-x-x` dyad with 4 outer+inner `x` dampers (`0` issues before/after)
                        BarFillBeat(
                            4.0,
                            (
                                BarFillNote(40, 0, 0),
                                BarFillNote(52, 1, 7),
                                BarFillNote(50, 2, 0),
                                BarFillNote(62, 3, 7),
                                BarFillNote(59, 4, 0),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                    ),
                ),
                BarFill(
                    bar_index=2,
                    beats=(
                        # Unplayable skipped-string upper bend `G:9 (64) + e:10b (74+2)` -> `B:15b + e:0`
                        BarFillBeat(2.0, (BarFillNote(64, 3, 9), BarFillNote(74, 5, 10))),
                        BarFillBeat(2.0, (BarFillNote(74, 4, 15),)),
                    ),
                ),
            ],
            track_idx=0,
        )

        def _enable_muted_xml(doc_m: GPDocument, note_id: int) -> None:
            nel = doc_m._notes_by_id[note_id]
            props = nel.find("Properties")
            p = etree.SubElement(props, "Property", name="Muted")
            etree.SubElement(p, "Enable")

        for n_rec in fk_doc.get_track_notes(0):
            if n_rec.bar_index == 0 and n_rec.beat_index_in_voice == 0 and n_rec.string_idx != 5:
                _enable_muted_xml(fk_doc, n_rec.note_id)
            elif n_rec.bar_index == 1 and n_rec.string_idx not in (1, 3):
                _enable_muted_xml(fk_doc, n_rec.note_id)
        fk_doc.invalidate_cache()
        b2_bend_note = next(
            n for n in fk_doc.get_track_notes(0) if n.bar_index == 2 and n.beat_index_in_voice == 0 and n.midi == 74
        )
        fk_doc.apply_bend_insertions(
            [BendInsertion(occurrence_key=b2_bend_note.occurrence_key, bend_semitones=2.0)],
            track_idx=0,
        )

        pre_chk = analyze_track_ergonomics(fk_doc, 0)
        assert pre_chk.issues_for_bar(1) == []  # Clean `x-7-x-7-x-x` outer funk dampers
        rep_fk_before, _ = assert_analyzer_backs_optimizer(fk_doc, 0, [0, 2])
        assert any(iss.category == "funk_strum_open_string" for iss in rep_fk_before.open_high_clashes)
        assert any("upper-string oblique bend" in iss.detail for iss in rep_fk_before.nut_bends)

        b0_pitched = [
            n
            for n in fk_doc.get_track_notes(0)
            if n.bar_index == 0 and n.beat_index_in_voice == 0 and not n.muted
        ]
        assert len(b0_pitched) == 1 and b0_pitched[0].fret > 0
        b2_opt = sorted(
            (n.string_idx, n.fret)
            for n in fk_doc.get_track_notes(0)
            if n.bar_index == 2 and n.beat_index_in_voice == 0
        )
        assert b2_opt == [(4, 15), (5, 0)]

        # 5. Symmetric `unison_position_drift` on mixed `1-pitched + 5-muted` funk-rake bars
        #    (including a 2-note dyad accent `x-7-x-7-x-x`), backed per-bar by `assert_analyzer_backs_optimizer`:
        #    E4 (`MIDI 64`) split across `B:5` (`s4:f5`) and `G:9` (`s3:f9`) consolidates into single `5..7` box `B:5`
        #    while respecting strict `n.midi` invariance on all muted `x` notes.
        fk_drift_doc = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(fk_drift_doc, 0, 0, 4.0)
        _replace_bar_with_empty_rest(fk_drift_doc, 0, 1, 4.0)
        fk_drift_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        # Beat 0: `B:5` (`64`) + 5 `x` dampers (drifted 5th-fret E4)
                        BarFillBeat(
                            1.0,
                            (
                                BarFillNote(40, 0, 0),
                                BarFillNote(45, 1, 0),
                                BarFillNote(50, 2, 0),
                                BarFillNote(55, 3, 0),
                                BarFillNote(64, 4, 5),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                        # Beat 1: `A:7 + G:7` (`52 + 62`) + 4 `x` dampers (dyad accent in 7th-fret box)
                        BarFillBeat(
                            1.0,
                            (
                                BarFillNote(40, 0, 0),
                                BarFillNote(52, 1, 7),
                                BarFillNote(50, 2, 0),
                                BarFillNote(62, 3, 7),
                                BarFillNote(59, 4, 0),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                        # Beat 2: `G:9` (`64`) + 5 `x` dampers
                        BarFillBeat(
                            1.0,
                            (
                                BarFillNote(40, 0, 0),
                                BarFillNote(45, 1, 0),
                                BarFillNote(50, 2, 0),
                                BarFillNote(64, 3, 9),
                                BarFillNote(59, 4, 0),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                        # Beat 3: `A:7` (`52`) + 5 `x` dampers
                        BarFillBeat(
                            1.0,
                            (
                                BarFillNote(40, 0, 0),
                                BarFillNote(52, 1, 7),
                                BarFillNote(50, 2, 0),
                                BarFillNote(55, 3, 0),
                                BarFillNote(59, 4, 0),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        # Neighboring 7th-fret `C9` funk shell `8-x-x-7` anchors phrase at fret 7..8
                        BarFillBeat(4.0, (BarFillNote(48, 0, 8), BarFillNote(62, 3, 7))),
                    ),
                ),
            ],
            track_idx=0,
        )
        for n_rec in fk_drift_doc.get_track_notes(0):
            if n_rec.bar_index != 0:
                continue
            bt_i = n_rec.beat_index_in_voice
            keep_pitched = (
                (bt_i == 0 and n_rec.string_idx == 4)
                or (bt_i == 1 and n_rec.string_idx in (1, 3))
                or (bt_i == 2 and n_rec.string_idx == 3)
                or (bt_i == 3 and n_rec.string_idx == 1)
            )
            if not keep_pitched:
                _enable_muted_xml(fk_drift_doc, n_rec.note_id)
        fk_drift_doc.invalidate_cache()

        rep_drift_before, _ = assert_analyzer_backs_optimizer(fk_drift_doc, 0, [0])
        assert any("MIDI 64 relocated across" in iss.detail for iss in rep_drift_before.unison_position_drifts)
        b0_e4_positions = {
            (n.string_idx, n.fret)
            for n in fk_drift_doc.get_track_notes(0)
            if n.bar_index == 0 and not n.muted and n.midi == 64
        }
        assert b0_e4_positions == {(4, 5)}

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_nwobhm_gallop_open_slides_trill_bounce_and_twin_lead_guards(self) -> None:
        import math
        import numpy as np
        from lxml import etree
        from ai_tab_refiner.cli import _resolve_part_track_indices
        from ai_tab_refiner.ears import BarWindow
        from ai_tab_refiner.fretboard import (
            analyze_track_ergonomics,
            assert_analyzer_backs_optimizer,
            optimize_tracks,
        )
        from ai_tab_refiner.gp_io import BarFill, BarFillBeat, BarFillNote, BendInsertion, TrackInfo
        from ai_tab_refiner.merge import _replace_bar_with_empty_rest
        from ai_tab_refiner.refine import RefineConfig, propose_refinements

        def _set_note_xml_attrs(
            d: GPDocument,
            note_id: int,
            *,
            slide_flags: int | None = None,
            hopo_origin: bool = False,
            hopo_dest: bool = False,
            palm_muted: bool = False,
        ) -> None:
            nel = d._notes_by_id[note_id]
            props = nel.find("Properties")
            assert props is not None
            if slide_flags is not None:
                p_sl = etree.SubElement(props, "Property", name="Slide")
                fl_el = etree.SubElement(p_sl, "Flags")
                fl_el.text = str(slide_flags)
            if hopo_origin:
                p_ho = etree.SubElement(props, "Property", name="HopoOrigin")
                etree.SubElement(p_ho, "Enable")
            if hopo_dest:
                p_hd = etree.SubElement(props, "Property", name="HopoDestination")
                etree.SubElement(p_hd, "Enable")
            if palm_muted:
                p_pm = etree.SubElement(props, "Property", name="PalmMuted")
                etree.SubElement(p_pm, "Enable")

        # 1. Symmetric analyzer/optimizer checks across 5 NWOBHM / gallop / solo bars:
        #    Bar 0: Unconnected exit slide (`flags=8`) on open string `s1:f0` (`MIDI 45`) -> fretted `s0:f5`
        #    Bar 1: Gapped 3-note `1-5-8` `E5` power chord `x-x-2-x-0-0` (`s2:f2+s4:f0+s5:f0`, `flags=4`) -> contiguous fretted chord
        #    Bar 2: Open-trill position bounce `e:0h2p0h2p0 -> e:5h7p5` (`8` 0-rest legato notes) -> stationary 2-string fretted box
        #    Bar 3: Sandwiched open+fretted unison drift `D:5 -> D:4 -> G:0 -> D:4 -> D:5` (`MIDI 55`) -> single consistent `D:5`
        #    Bar 4: 4-dyad palm-muted power-chord gallop jumping mid-bar `A5(5-7) -> A5(x-0-2)` -> locked single grip
        nw_doc = GPDocument.load(WORKSPACE_GP)
        for bi in range(7):
            _replace_bar_with_empty_rest(nw_doc, 0, bi, 4.0)
        nw_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(45, 1, 0),)),
                        BarFillBeat(2.0, (BarFillNote(45, 0, 5),)),
                    ),
                ),
                BarFill(
                    bar_index=1,
                    beats=(
                        BarFillBeat(
                            4.0,
                            (
                                BarFillNote(52, 2, 2),
                                BarFillNote(59, 4, 0),
                                BarFillNote(64, 5, 0),
                            ),
                        ),
                    ),
                ),
                BarFill(
                    bar_index=2,
                    beats=(
                        BarFillBeat(0.5, (BarFillNote(64, 5, 0),)),
                        BarFillBeat(0.5, (BarFillNote(66, 5, 2),)),
                        BarFillBeat(0.5, (BarFillNote(64, 5, 0),)),
                        BarFillBeat(0.5, (BarFillNote(69, 5, 5),)),
                        BarFillBeat(0.5, (BarFillNote(71, 5, 7),)),
                        BarFillBeat(0.5, (BarFillNote(69, 5, 5),)),
                        BarFillBeat(0.5, (BarFillNote(64, 5, 0),)),
                        BarFillBeat(0.5, (BarFillNote(66, 5, 2),)),
                    ),
                ),
                BarFill(
                    bar_index=3,
                    beats=(
                        BarFillBeat(0.5, (BarFillNote(59, 3, 4),)),
                        BarFillBeat(0.5, (BarFillNote(55, 2, 5),)),
                        BarFillBeat(1.0, (BarFillNote(54, 2, 4),)),
                        BarFillBeat(1.0, (BarFillNote(55, 3, 0),)),
                        BarFillBeat(0.5, (BarFillNote(54, 2, 4),)),
                        BarFillBeat(0.5, (BarFillNote(55, 2, 5),)),
                    ),
                ),
                BarFill(
                    bar_index=4,
                    beats=(
                        BarFillBeat(0.5, (BarFillNote(45, 0, 5), BarFillNote(52, 1, 7))),
                        BarFillBeat(0.25, (BarFillNote(45, 0, 5),)),
                        BarFillBeat(0.25, (BarFillNote(45, 0, 5),)),
                        BarFillBeat(0.5, (BarFillNote(45, 0, 5), BarFillNote(52, 1, 7))),
                        BarFillBeat(0.25, (BarFillNote(45, 0, 5),)),
                        BarFillBeat(0.25, (BarFillNote(45, 0, 5),)),
                        BarFillBeat(0.5, (BarFillNote(45, 1, 0), BarFillNote(52, 2, 2))),
                        BarFillBeat(0.25, (BarFillNote(45, 1, 0),)),
                        BarFillBeat(0.25, (BarFillNote(45, 1, 0),)),
                        BarFillBeat(0.5, (BarFillNote(45, 1, 0), BarFillNote(52, 2, 2))),
                        BarFillBeat(0.5, (BarFillNote(45, 1, 0),)),
                    ),
                ),
                # Bar 5: Held bent unison hopping `e:10b(2) -> B:15b(2) + e:12`
                BarFill(
                    bar_index=5,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(74, 5, 10),)),
                        BarFillBeat(2.0, (BarFillNote(74, 4, 15), BarFillNote(76, 5, 12))),
                    ),
                ),
            ],
            track_idx=0,
        )
        for n_rec in nw_doc.get_track_notes(0):
            if n_rec.bar_index == 0 and n_rec.beat_index_in_voice == 0:
                _set_note_xml_attrs(nw_doc, n_rec.note_id, slide_flags=8)
            elif n_rec.bar_index == 1:
                _set_note_xml_attrs(nw_doc, n_rec.note_id, slide_flags=4)
            elif n_rec.bar_index == 2:
                bi_v = n_rec.beat_index_in_voice
                _set_note_xml_attrs(
                    nw_doc,
                    n_rec.note_id,
                    hopo_origin=bi_v in (0, 1, 3, 4, 6),
                    hopo_dest=bi_v in (1, 2, 4, 5, 7),
                )
            elif n_rec.bar_index == 4:
                _set_note_xml_attrs(nw_doc, n_rec.note_id, palm_muted=True)
        nw_doc.invalidate_cache()
        b5_bends = [
            BendInsertion(occurrence_key=n_rec.occurrence_key, bend_semitones=2.0)
            for n_rec in nw_doc.get_track_notes(0)
            if n_rec.bar_index == 5 and n_rec.midi == 74
        ]
        nw_doc.apply_bend_insertions(b5_bends, track_idx=0)

        rep_nw_before, _ = assert_analyzer_backs_optimizer(nw_doc, 0, [0, 1, 2, 3, 4, 5])
        assert any(iss.category == "open_string_slide" for iss in rep_nw_before.broken_legato_transitions)
        assert any(iss.category == "split_block_chord" for iss in rep_nw_before.split_block_chords)
        assert any(iss.category == "unison_string_hop" for iss in rep_nw_before.unison_position_drifts)

        b0_first = next(n for n in nw_doc.get_track_notes(0) if n.bar_index == 0 and n.beat_index_in_voice == 0)
        assert (b0_first.string_idx, b0_first.fret) == (0, 5)
        b1_frets = [n.fret for n in nw_doc.get_track_notes(0) if n.bar_index == 1]
        assert all(f > 0 for f in b1_frets)
        b2_notes = [n for n in nw_doc.get_track_notes(0) if n.bar_index == 2]
        assert all(n.fret > 0 for n in b2_notes) and len({n.string_idx for n in b2_notes}) == 2
        b3_g3 = {(n.string_idx, n.fret) for n in nw_doc.get_track_notes(0) if n.bar_index == 3 and n.midi == 55}
        assert len(b3_g3) == 1
        b4_a2 = {(n.string_idx, n.fret) for n in nw_doc.get_track_notes(0) if n.bar_index == 4 and n.midi == 45}
        b4_e3 = {(n.string_idx, n.fret) for n in nw_doc.get_track_notes(0) if n.bar_index == 4 and n.midi == 52}
        assert len(b4_a2) == 1 and len(b4_e3) == 1
        b5_d5 = {(n.string_idx, n.fret) for n in nw_doc.get_track_notes(0) if n.bar_index == 5 and n.midi == 74}
        assert b5_d5 == {(4, 15)}

        # 2. Chained 3-beat descending slide dive `B:15\ -> B:5\ -> B:0` (`74 -> 64 -> 59`)
        #    passes cleanly (`0` defects before & after) without inducing a cross-string `broken_legato`.
        dive_doc = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(dive_doc, 0, 0, 4.0)
        dive_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(1.5, (BarFillNote(74, 4, 15),)),
                        BarFillBeat(0.5, (BarFillNote(64, 4, 5),)),
                        BarFillBeat(1.0, (BarFillNote(59, 4, 0),)),
                        BarFillBeat(1.0, (BarFillNote(76, 5, 12),)),
                    ),
                )
            ],
            track_idx=0,
        )
        for n_rec in dive_doc.get_track_notes(0):
            if n_rec.bar_index == 0 and n_rec.beat_index_in_voice == 0:
                _set_note_xml_attrs(dive_doc, n_rec.note_id, slide_flags=2)
            elif n_rec.bar_index == 0 and n_rec.beat_index_in_voice == 1:
                _set_note_xml_attrs(dive_doc, n_rec.note_id, slide_flags=1)
        dive_doc.invalidate_cache()
        assert analyze_track_ergonomics(dive_doc, 0).issues_for_bar(0) == []
        optimize_tracks(dive_doc, [0], apply=True)
        assert analyze_track_ergonomics(dive_doc, 0).issues_for_bar(0) == []
        dive_strings = [
            n.string_idx
            for n in dive_doc.get_track_notes(0)
            if n.bar_index == 0 and n.beat_index_in_voice in (0, 1, 2)
        ]
        assert len(set(dive_strings)) == 1

        # 3. Bass same-string `0 -> >=7 -> 0` open ping-pong (`G:0 -> G:7 -> G:0`) consolidates to `D:5 -> G:7 -> D:5`
        bass_t = next(t.track_index for t in dive_doc.list_tracks() if t.is_fretted and len(t.tuning) == 4)
        _replace_bar_with_empty_rest(dive_doc, bass_t, 0, 4.0)
        dive_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(0.5, (BarFillNote(41, 2, 3),)),
                        BarFillBeat(0.5, (BarFillNote(48, 3, 5),)),
                        BarFillBeat(1.0, (BarFillNote(43, 3, 0),)),
                        BarFillBeat(1.0, (BarFillNote(50, 3, 7),)),
                        BarFillBeat(1.0, (BarFillNote(43, 3, 0),)),
                    ),
                )
            ],
            track_idx=bass_t,
        )
        assert_analyzer_backs_optimizer(dive_doc, bass_t, [0])
        bass_b0 = [(n.string_idx, n.fret) for n in dive_doc.get_track_notes(bass_t) if n.bar_index == 0]
        assert bass_b0[2:] == [(2, 5), (3, 7), (2, 5)]

        # 4. Twin-lead harmony guard in `refine.py` (`Pass C: bend_insertion`) + `_resolve_part_track_indices`
        sr = 22050
        n_on = int(0.28 * sr)
        m_lo = np.concatenate([np.full(n_on, 55.0), np.linspace(55.0, 57.0, int(0.12 * sr)), np.full(sr - n_on - int(0.12 * sr), 57.0)])
        m_hi = np.concatenate([np.full(n_on, 74.0), np.linspace(74.0, 76.0, int(0.12 * sr)), np.full(sr - n_on - int(0.12 * sr), 76.0)])
        phase_lo = np.cumsum(2.0 * math.pi * (440.0 * (2.0 ** ((m_lo - 69.0) / 12.0))) / sr)
        phase_hi = np.cumsum(2.0 * math.pi * (440.0 * (2.0 ** ((m_hi - 69.0) / 12.0))) / sr)
        y_synth = np.concatenate([0.5 * np.sin(phase_lo), 0.5 * np.sin(phase_hi)]).astype(np.float32)

        twin_doc = GPDocument.load(WORKSPACE_GP)
        _replace_bar_with_empty_rest(twin_doc, 0, 0, 4.0)
        _replace_bar_with_empty_rest(twin_doc, 1, 0, 4.0)
        # T0 plays G3 (55) on beats 0..2 (underneath T1's E4=64 twin-lead harmony), then D5 (74) solo on beats 2..4
        twin_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(55, 1, 10),)),
                        BarFillBeat(2.0, (BarFillNote(74, 4, 15),)),
                    ),
                )
            ],
            track_idx=0,
        )
        # T1 plays E4 (64) twin-lead harmony during beats 0..2, and low E2 (40) power root during beats 2..4
        twin_doc.apply_bar_fills(
            [
                BarFill(
                    bar_index=0,
                    beats=(
                        BarFillBeat(2.0, (BarFillNote(64, 3, 9),)),
                        BarFillBeat(2.0, (BarFillNote(40, 0, 0),)),
                    ),
                )
            ],
            track_idx=1,
        )
        res_twin = propose_refinements(
            twin_doc,
            target_track=0,
            context_tracks=[0, 1],
            bar_windows=[BarWindow(bar_index=0, start_sec=0.0, end_sec=2.0)],
            audio_notes=[],
            audio_mono=y_synth,
            sample_rate=sr,
            config=RefineConfig(
                enable_pitch_correction=False,
                enable_ghost_deletion=False,
                enable_bend_insertion=True,
                enable_bar_fills=False,
            ),
        )
        # Suppresses false bend on G3 underneath T1's E4 harmony, while keeping genuine upper-register D5->E5 solo bend!
        assert len(res_twin.bend_insertions) == 1
        assert res_twin.bend_insertions[0].occurrence_key == (0, 0, 1, 0)

        def _mk_tr(idx: int, name: str, itype: str, tuning: list[int], notes: int) -> TrackInfo:
            return TrackInfo(
                track_index=idx,
                track_id=idx + 1,
                name=name,
                short_name=name[:8],
                instrument_type=itype,
                instrument_name=itype,
                tuning=tuning,
                capo=0,
                fret_count=22,
                is_percussion=False,
                note_count=notes,
                unique_note_count=max(1, notes // 10),
            )

        mock_tracks = [
            _mk_tr(0, "Vocals", "saxophone", [40, 45, 50, 55, 59, 64], 300),
            _mk_tr(1, "Adrian Smith | Lead Guitar", "electricGuitar", [40, 45, 50, 55, 59, 64], 1547),
            _mk_tr(2, "Dave Murray | Lead Guitar", "electricGuitar", [40, 45, 50, 55, 59, 64], 1594),
            _mk_tr(3, "Adrian Smith | Harmony Guitar", "electricGuitar", [40, 45, 50, 55, 59, 64], 17),
            _mk_tr(4, "Adrian Smith | Rhythm Guitar", "electricGuitar", [40, 45, 50, 55, 59, 64], 456),
            _mk_tr(5, "Steve Harris | Bass", "electricBass", [28, 33, 38, 43], 1626),
        ]
        resolved_trooper = _resolve_part_track_indices(mock_tracks)
        assert resolved_trooper == {"lead": 1, "rhythm": 2, "bass": 5}

    @pytest.mark.skipif(not WORKSPACE_GP.exists(), reason="Real workspace .gp fixture not present")
    def test_fast_strum_keyboard_bleed_chord_decluttering(self) -> None:
        from lxml import etree
        from ai_tab_refiner.ears import BarWindow
        from ai_tab_refiner.fretboard import analyze_track_ergonomics, optimize_track
        from ai_tab_refiner.merge import (
            _append_new_track_slot,
            _exact_transplant_track,
            _replace_bar_with_empty_rest,
        )

        doc = GPDocument.load(WORKSPACE_GP)
        src_piano = GPDocument.load(WORKSPACE_GP)
        key_idx = _append_new_track_slot(doc, src_piano, 1, track_name="Aux Track")
        _exact_transplant_track(doc, key_idx, src_piano, 1)

        # Set global tempo to 176 BPM so 0.5-quarter 8th-note strums are rapid (0.170s)
        for auto_el in doc.root.findall(".//MasterTrack/Automations/Automation"):
            if (auto_el.findtext("Type") or "").strip() == "Tempo":
                val_el = auto_el.find("Value")
                if val_el is not None:
                    val_el.text = "176 2"
        doc.invalidate_cache()

        for b in range(6):
            _replace_bar_with_empty_rest(doc, 0, b, 4.0)
            _replace_bar_with_empty_rest(doc, 1, b, 4.0)
            _replace_bar_with_empty_rest(doc, key_idx, b, 4.0)

        # Populate Piano (key_idx) on bars 0..5 with C/E/G + F/G/A/B/D extensions, then mark as acousticPiano
        piano_fills = [
            BarFill(0, 0, (BarFillBeat(4.0, (BarFillNote(60, 3, 5), BarFillNote(64, 4, 5), BarFillNote(67, 5, 3))),)),
            BarFill(1, 0, (BarFillBeat(4.0, (BarFillNote(53, 2, 3), BarFillNote(65, 4, 6), BarFillNote(67, 5, 3), BarFillNote(69, 5, 5))),)),
            BarFill(2, 0, (BarFillBeat(4.0, (BarFillNote(51, 2, 1), BarFillNote(63, 4, 4), BarFillNote(65, 5, 1))),)),
            BarFill(3, 0, (BarFillBeat(4.0, (BarFillNote(60, 3, 5), BarFillNote(59, 4, 0), BarFillNote(64, 5, 0))),)),
            BarFill(4, 0, (BarFillBeat(4.0, (BarFillNote(57, 3, 2), BarFillNote(61, 4, 2), BarFillNote(64, 5, 0))),)),
            BarFill(5, 0, (BarFillBeat(4.0, (BarFillNote(53, 2, 3), BarFillNote(60, 3, 5), BarFillNote(64, 4, 5))),)),
        ]
        doc.apply_bar_fills(piano_fills, track_idx=key_idx)
        key_tr_el = doc._tracks_by_id[doc._track_order[key_idx]]
        name_el = key_tr_el.find("Name")
        if name_el is not None:
            name_el.text = "Piano (Upper Staff)"
        inst_el = key_tr_el.find(".//InstrumentSet/Type")
        assert inst_el is not None
        inst_el.text = "acousticPiano"
        doc.invalidate_cache()

        # Populate Rhythm Guitar (Track 1) across 6 test scenarios:
        # Bar 0: Phantom F5 (77) 11th extension over C/E [E4=64, G4=67, C5=72, F5=77] on 0.5q strums + trailing 1.0q strum
        c_add11 = (
            BarFillNote(64, 2, 14),
            BarFillNote(67, 3, 12),
            BarFillNote(72, 4, 13),
            BarFillNote(77, 5, 13),
        )
        # Bar 1: Close-voiced 2-st Fadd9 cluster [F3=53, A3=57, F4=65, G4=67] on a 0.5q stab
        f_add9 = (
            BarFillNote(53, 1, 8),
            BarFillNote(57, 2, 7),
            BarFillNote(65, 3, 10),
            BarFillNote(67, 4, 8),
        )
        # Bar 2: Tied 2.5-beat Eb(add9) turnaround hold [Eb3=51, G3=55, Eb4=63, F4=65] -> MUST stay untouched!
        eb_add9 = (
            BarFillNote(51, 1, 6),
            BarFillNote(55, 2, 5),
            BarFillNote(63, 3, 8),
            BarFillNote(65, 4, 6),
        )
        # Bar 3: Standard index-rooted Cmaj7 barre x-3-5-4-5-x [C3=48, G3=55, B3=59, E4=64] -> MUST stay untouched!
        cmaj7_barre = (
            BarFillNote(48, 1, 3),
            BarFillNote(55, 2, 5),
            BarFillNote(59, 3, 4),
            BarFillNote(64, 4, 5),
        )
        # Bar 4: [E3=52, G3=55, C#4=61, A4=69] -> dropping G3 leaves {52, 61, 69} with NO contiguous span<=3 grip -> MUST block!
        a7_wide = (
            BarFillNote(52, 2, 2),
            BarFillNote(55, 3, 0),
            BarFillNote(61, 4, 2),
            BarFillNote(69, 5, 5),
        )
        # Bar 5: [F3=53, C4=60, E4=64, B4=71] -> lowest bass note F3 protected even at low CQT; drops #11 B4 -> [F3, C4, E4]!
        fmaj7_s11 = (
            BarFillNote(53, 2, 3),
            BarFillNote(60, 3, 5),
            BarFillNote(64, 4, 5),
            BarFillNote(71, 5, 7),
        )

        doc.apply_bar_fills(
            [
                BarFill(
                    0,
                    0,
                    (
                        BarFillBeat(0.5, c_add11),
                        BarFillBeat(0.5, c_add11),
                        BarFillBeat(2.0, ()),
                        BarFillBeat(1.0, c_add11),
                    ),
                ),
                BarFill(
                    1,
                    0,
                    (
                        BarFillBeat(1.5, (BarFillNote(53, 1, 8),)),
                        BarFillBeat(0.5, f_add9),
                        BarFillBeat(2.0, ()),
                    ),
                ),
                BarFill(
                    2,
                    0,
                    (
                        BarFillBeat(1.5, (BarFillNote(51, 1, 6),)),
                        BarFillBeat(0.5, eb_add9),
                        BarFillBeat(2.0, eb_add9),
                    ),
                ),
                BarFill(
                    3,
                    0,
                    (
                        BarFillBeat(0.5, cmaj7_barre),
                        BarFillBeat(0.5, cmaj7_barre),
                        BarFillBeat(3.0, ()),
                    ),
                ),
                BarFill(
                    4,
                    0,
                    (
                        BarFillBeat(0.5, a7_wide),
                        BarFillBeat(3.5, ()),
                    ),
                ),
                BarFill(
                    5,
                    0,
                    (
                        BarFillBeat(0.5, fmaj7_s11),
                        BarFillBeat(3.5, ()),
                    ),
                ),
            ],
            track_idx=1,
        )

        # Tie Bar 2 beat 1 (0.5q) -> beat 2 (2.0q) across all 4 chord notes
        b2_beats = [b for b in doc.get_track_beats(1, include_rests=True) if b.bar_index == 2]
        for n_orig, n_dest in zip(b2_beats[1].notes, b2_beats[2].notes):
            etree.SubElement(doc._notes_by_id[n_orig.note_id], "Tie", origin="true", destination="false")
            etree.SubElement(doc._notes_by_id[n_dest.note_id], "Tie", origin="false", destination="true")
        doc._reindex()
        assert doc.verify_tie_consistency(1) == []

        bar_dur = 4.0 * (60.0 / 176.0)
        wins = [
            BarWindow(bar_index=i, start_sec=round(i * bar_dur, 4), end_sec=round((i + 1) * bar_dur, 4))
            for i in range(doc.num_bars)
        ]

        def _mk_cqt(weights: dict[int, float]) -> tuple[float, ...]:
            vec = np.array([weights.get(pc, 0.05) for pc in range(12)], dtype=np.float64)
            vec /= np.linalg.norm(vec)
            return tuple(float(x) for x in vec)

        chroma_by_bar = {
            0: _mk_cqt({0: 0.32, 4: 0.56, 7: 0.58, 5: 0.14}),  # C/E/G strong, F (5) weak 0.14
            1: _mk_cqt({5: 0.72, 9: 0.38, 7: 0.18}),  # F/A strong, G (7) weak 0.18
            2: _mk_cqt({3: 0.68, 7: 0.34, 5: 0.22}),  # Eb/G strong, F (5) weak 0.22 (but tied!)
            3: _mk_cqt({0: 0.55, 7: 0.48, 4: 0.35, 11: 0.18}),  # Cmaj7 barre (B=0.18 protected!)
            4: _mk_cqt({9: 0.74, 4: 0.44, 1: 0.22, 7: 0.12}),  # A7 wide (dropping G=7 leaves string skip!)
            5: _mk_cqt({0: 0.60, 4: 0.58, 5: 0.22, 11: 0.18}),  # Fmaj7#11 (bass F3 kept, B4=11 dropped!)
        }
        feats = {
            i: BarAudioFeatures(
                bar_index=i,
                chroma_unit=chroma_by_bar.get(i, (1.0,) + (0.0,) * 11),
                rms_db=(-5.0 if i < 6 else -55.0),
            )
            for i in range(doc.num_bars)
        }
        bp_notes = [
            TranscribedNote(0.05, 0.40, 64, 0.70, False),
            TranscribedNote(0.05, 0.40, 67, 0.72, False),
            TranscribedNote(0.05, 0.40, 72, 0.62, False),
            TranscribedNote(bar_dur + 0.05, bar_dur + 0.50, 53, 0.70, False),
            TranscribedNote(bar_dur + 0.50, bar_dur + 0.68, 57, 0.58, False),
            TranscribedNote(bar_dur + 0.50, bar_dur + 0.68, 67, 0.40, False),
            TranscribedNote(5 * bar_dur + 0.02, 5 * bar_dur + 0.20, 53, 0.52, False),
            TranscribedNote(5 * bar_dur + 0.02, 5 * bar_dur + 0.20, 60, 0.66, False),
            TranscribedNote(5 * bar_dur + 0.02, 5 * bar_dur + 0.20, 64, 0.65, False),
        ]

        # Disabled toggle check
        res_off = propose_refinements(
            doc,
            target_track=1,
            audio_notes=bp_notes,
            bar_windows=wins,
            context_tracks=[1],
            bar_features=feats,
            config=RefineConfig(
                enable_pitch_correction=False,
                enable_ghost_deletion=False,
                enable_chord_declutter=False,
                enable_bend_insertion=False,
                enable_bar_fills=False,
            ),
        )
        assert res_off.changes == []

        # Enabled pass check
        res = propose_refinements(
            doc,
            target_track=1,
            audio_notes=bp_notes,
            bar_windows=wins,
            context_tracks=[1],
            bar_features=feats,
            config=RefineConfig(
                enable_pitch_correction=False,
                enable_ghost_deletion=False,
                enable_chord_declutter=True,
                enable_bend_insertion=False,
                enable_bar_fills=False,
            ),
        )
        assert res.change_counts == {"chord_declutter": 5}
        applied = apply_refinements(doc, res)
        assert applied["chord_declutter"] == 5
        assert applied["ghost_note_deletion"] == 0

        # Bar 0: all 3 hits (0.5q, 0.5q, and trailing 1.0q) simplified [64,67,72,77] -> [64,67,72]
        b0_chords = [sorted(n.midi for n in bt.notes) for bt in doc.get_track_beats(1) if bt.bar_index == 0]
        assert b0_chords == [[64, 67, 72], [64, 67, 72], [64, 67, 72]]
        # Bar 1: fast 2-st cluster stab simplified [53,57,65,67] -> [53,57,65]
        b1_chords = [sorted(n.midi for n in bt.notes) for bt in doc.get_track_beats(1) if bt.bar_index == 1]
        assert b1_chords == [[53], [53, 57, 65]]
        # Bar 2: tied 2.5-beat Eb(add9) hold untouched
        b2_chords = [sorted(n.midi for n in bt.notes) for bt in doc.get_track_beats(1) if bt.bar_index == 2]
        assert b2_chords == [[51], [51, 55, 63, 65], [51, 55, 63, 65]]
        # Bar 3: standard index-rooted Cmaj7 barre untouched
        b3_chords = [sorted(n.midi for n in bt.notes) for bt in doc.get_track_beats(1) if bt.bar_index == 3]
        assert b3_chords == [[48, 55, 59, 64], [48, 55, 59, 64]]
        # Bar 4: string-skip guard kept [52,55,61,69] untouched
        b4_chords = [sorted(n.midi for n in bt.notes) for bt in doc.get_track_beats(1) if bt.bar_index == 4]
        assert b4_chords == [[52, 55, 61, 69]]
        # Bar 5: bass root F3 (53) protected; #11 B4 (71) dropped -> [53, 60, 64]
        b5_chords = [sorted(n.midi for n in bt.notes) for bt in doc.get_track_beats(1) if bt.bar_index == 5]
        assert b5_chords == [[53, 60, 64]]

        assert doc.verify_tie_consistency(1) == []
        assert doc.verify_tuning_midi_invariance(1) == []
        optimize_tracks(doc, [1], apply=True)
        ergo = analyze_track_ergonomics(doc, 1)
        assert ergo.hard_defect_count == 0

    def test_pluggable_stem_separator_music_ai_and_cli(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import io
        from typing import Mapping
        from typer.testing import CliRunner
        from ai_tab_refiner.cli import app
        from ai_tab_refiner.stems import (
            LocalDirStemSeparator,
            MusicAiStemSeparator,
            PrepStemsManifest,
            create_stem_separator,
            derive_song_slug,
            normalize_separated_part_name,
        )

        # 1. Slug & canonical port mapping
        assert derive_song_slug("Iron_Maiden-The_Trooper-12-12-2026.gp") == "iron-maiden-the-trooper"
        assert derive_song_slug("Aqueous-Random_Company-12-14-2026-moises-assembled.gp") == "aqueous-random-company"
        assert normalize_separated_part_name("solo_guitars") == "lead"
        assert normalize_separated_part_name("electric_lead") == "lead"
        assert normalize_separated_part_name("rhythm_guitars") == "rhythm"
        assert normalize_separated_part_name("acoustic_guitar") == "rhythm"
        assert normalize_separated_part_name("all_guitars") == "guitar"
        assert normalize_separated_part_name("bass_guitar") == "bass"
        assert normalize_separated_part_name("drum_kit") == "drums"
        assert normalize_separated_part_name("lead_vocals") == "vocals"
        assert normalize_separated_part_name("piano") == "keys"

        monkeypatch.delenv("MUSIC_AI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="MUSIC_AI_API_KEY"):
            MusicAiStemSeparator(api_key="")

        # 2. Synthesize WAV payloads for mocked Music.ai stem outputs
        sr = 44100
        t = np.linspace(0.0, 0.5, int(0.5 * sr), endpoint=False, dtype=np.float32)

        def _wav_bytes(freq_hz: float, amp: float = 0.4) -> bytes:
            sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
            stereo = np.column_stack([sig, sig])
            buf = io.BytesIO()
            sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
            return buf.getvalue()

        src_mix = tmp_path / "full_mix.wav"
        src_mix.write_bytes(_wav_bytes(440.0))

        stem_payloads = {
            "https://cdn.music.ai/out/solo_guitars.wav": _wav_bytes(440.0),
            "https://cdn.music.ai/out/rhythm_guitars.wav": _wav_bytes(220.0, amp=0.35),
            "https://cdn.music.ai/out/acoustic_guitar.wav": _wav_bytes(330.0, amp=0.35),
            "https://cdn.music.ai/out/all_guitars.wav": _wav_bytes(440.0),
            "https://cdn.music.ai/out/bass.wav": _wav_bytes(110.0),
            "https://cdn.music.ai/out/drums.wav": _wav_bytes(80.0, amp=0.30),
        }

        calls: list[tuple[str, str, dict[str, str], int]] = []
        poll_states = iter(["QUEUED", "PROCESSING", "SUCCEEDED"])

        def mock_http(
            method: str,
            url: str,
            headers: Mapping[str, str],
            body: bytes | None,
        ) -> tuple[int, bytes]:
            hdr = dict(headers)
            calls.append((method, url, hdr, len(body) if body else 0))
            if method == "GET" and url == "https://api.music.ai/v1/upload":
                assert hdr.get("Authorization") == "test-key-123"
                return 200, json.dumps(
                    {
                        "uploadUrl": "https://storage.googleapis.com/moises/up-slot-1",
                        "downloadUrl": "https://storage.googleapis.com/moises/dl-slot-1",
                    }
                ).encode("utf-8")
            if method == "PUT" and url == "https://storage.googleapis.com/moises/up-slot-1":
                # Signed GCS PUT must NOT leak Music.ai Authorization header
                assert "Authorization" not in hdr
                assert hdr.get("Content-Type") == "audio/wav"
                assert body == src_mix.read_bytes()
                return 200, b""
            if method == "POST" and url == "https://api.music.ai/v1/job":
                assert hdr.get("Authorization") == "test-key-123"
                assert body is not None
                payload = json.loads(body.decode("utf-8"))
                assert payload["workflow"] == "my-guitar-parts-wf"
                assert payload["params"]["inputUrl"] == "https://storage.googleapis.com/moises/dl-slot-1"
                return 201, json.dumps({"id": "job-42"}).encode("utf-8")
            if method == "GET" and url == "https://api.music.ai/v1/job/job-42":
                st = next(poll_states)
                if st != "SUCCEEDED":
                    return 200, json.dumps({"id": "job-42", "status": st}).encode("utf-8")
                return 200, json.dumps(
                    {
                        "id": "job-42",
                        "status": "SUCCEEDED",
                        "result": {
                            "guitar_parts": {
                                "solo_guitars": "https://cdn.music.ai/out/solo_guitars.wav",
                                "rhythm_guitars": "https://cdn.music.ai/out/rhythm_guitars.wav",
                                "acoustic_guitar": {"url": "https://cdn.music.ai/out/acoustic_guitar.wav"},
                            },
                            "stems": {
                                "guitars": "https://cdn.music.ai/out/all_guitars.wav",
                                "bass": "https://cdn.music.ai/out/bass.wav",
                                "drums": "https://cdn.music.ai/out/drums.wav",
                                "chords_json": "https://cdn.music.ai/out/chords.json",
                            },
                        },
                    }
                ).encode("utf-8")
            if method == "DELETE" and url == "https://api.music.ai/v1/job/job-42":
                assert hdr.get("Authorization") == "test-key-123"
                return 204, b""
            if method == "GET" and url in stem_payloads:
                return 200, stem_payloads[url]
            return 404, b"not found"

        out_stems = tmp_path / "moises" / "test-song"
        sep = MusicAiStemSeparator(
            api_key="test-key-123",
            workflow="my-guitar-parts-wf",
            poll_interval_sec=0.0,
            http_fn=mock_http,
            sleep_fn=lambda _: None,
        )
        res = sep.separate(src_mix, out_stems, prep=True, skip_mp4=True)
        assert res.cached is False
        assert res.job_id == "job-42"
        assert res.workflow == "my-guitar-parts-wf"
        # Redundant combined `guitar` stem dropped because split `lead` + `rhythm` both exist
        assert set(res.stem_paths.keys()) == {"lead", "rhythm", "bass", "drums"}
        assert any(m == "DELETE" and u.endswith("/job/job-42") for m, u, _, _ in calls)

        # Verify rhythm_guitars (220 Hz) + acoustic_guitar (330 Hz) coalesced into rhythm.wav!
        rhy_solo = out_stems / "prepared" / "solo_wavs" / "rhythm.wav"
        assert rhy_solo.is_file()
        y_rhy, sr_rhy = sf.read(str(rhy_solo), dtype="float32")
        spec = np.abs(np.fft.rfft(y_rhy[:, 0]))
        freqs = np.fft.rfftfreq(len(y_rhy), d=1.0 / sr_rhy)
        i_220 = int(np.argmin(np.abs(freqs - 220.0)))
        i_330 = int(np.argmin(np.abs(freqs - 330.0)))
        assert spec[i_220] > 100.0 and spec[i_330] > 100.0

        manifest_p = out_stems / "prepared" / "stems_manifest.json"
        loaded_m = PrepStemsManifest.load_json(manifest_p)
        assert loaded_m.separator == {
            "provider": "music-ai",
            "workflow": "my-guitar-parts-wf",
            "job_id": "job-42",
        }

        # 3. Second call on same folder hits idempotent cache with 0 HTTP requests
        calls_before = len(calls)
        res_cached = sep.separate(src_mix, out_stems, prep=True, skip_mp4=True)
        assert res_cached.cached is True
        assert len(calls) == calls_before

        # 4. Factory auto-detection & terminal FAILED job cleanup check
        auto_local = create_stem_separator("auto", stems_dir=out_stems)
        assert isinstance(auto_local, LocalDirStemSeparator)

        empty_dir = tmp_path / "moises" / "empty-song"
        with pytest.raises(ValueError, match="MUSIC_AI_API_KEY"):
            create_stem_separator("auto", stems_dir=empty_dir)
        monkeypatch.setenv("MUSIC_AI_API_KEY", "env-key-999")
        auto_mai = create_stem_separator("auto", stems_dir=empty_dir)
        assert isinstance(auto_mai, MusicAiStemSeparator)
        assert auto_mai.api_key == "env-key-999"

        deleted_failed: list[str] = []

        def mock_failed_http(
            method: str, url: str, headers: Mapping[str, str], body: bytes | None
        ) -> tuple[int, bytes]:
            if method == "GET" and url.endswith("/upload"):
                return 200, json.dumps({"uploadUrl": "https://up/1", "downloadUrl": "https://dl/1"}).encode()
            if method == "PUT":
                return 200, b""
            if method == "POST" and url.endswith("/job"):
                return 201, json.dumps({"id": "job-fail"}).encode()
            if method == "GET" and url.endswith("/job/job-fail"):
                return 200, json.dumps({"id": "job-fail", "status": "FAILED", "error": "bad audio"}).encode()
            if method == "DELETE" and url.endswith("/job/job-fail"):
                deleted_failed.append(url)
                return 204, b""
            return 404, b""

        fail_sep = MusicAiStemSeparator(
            api_key="k",
            workflow="wf",
            http_fn=mock_failed_http,
            sleep_fn=lambda _: None,
        )
        with pytest.raises(RuntimeError, match="job-fail.*FAILED"):
            fail_sep.separate(src_mix, empty_dir)
        assert len(deleted_failed) == 1

        # 5. CLI `separate-stems --separator local` end-to-end check
        runner = CliRunner()
        cli_res = runner.invoke(
            app,
            ["separate-stems", "--out-dir", str(out_stems), "--separator", "local"],
        )
        assert cli_res.exit_code == 0
        assert "Automated Stem Separation Complete" in cli_res.stdout

    def test_youtube_resumable_unlisted_upload_oauth_and_idempotency(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading
        import urllib.parse
        import urllib.request
        from typing import Any, Mapping
        from typer.testing import CliRunner
        from ai_tab_refiner import stems as stems_mod
        from ai_tab_refiner.cli import app
        from ai_tab_refiner.stems import (
            PrepStemsManifest,
            YouTubeStemUploader,
            authorize_youtube_loopback,
            cleanup_moises_stems_dir,
            prep_moises_stems,
            resolve_youtube_access_token,
            sanitize_youtube_title,
            upload_stem_mp4s_for_dir,
        )

        monkeypatch.delenv("YOUTUBE_ACCESS_TOKEN", raising=False)
        monkeypatch.delenv("YOUTUBE_REFRESH_TOKEN", raising=False)
        monkeypatch.delenv("YOUTUBE_CLIENT_ID", raising=False)
        monkeypatch.delenv("YOUTUBE_CLIENT_SECRET", raising=False)
        monkeypatch.delenv("YOUTUBE_CLIENT_SECRETS", raising=False)
        monkeypatch.delenv("YOUTUBE_TOKEN_CACHE", raising=False)

        # 1. Title sanitizer removes `+`, `<`, `>` and enforces <= 100 chars
        dirty_title = "  iron-maiden <The Trooper> + LEAD+drums   " + ("x" * 120)
        clean_t = sanitize_youtube_title(dirty_title)
        assert "+" not in clean_t
        assert "<" not in clean_t and ">" not in clean_t
        assert len(clean_t) <= 100
        assert clean_t.startswith("iron-maiden The Trooper LEAD drums")

        # 2. OAuth 2.0 loopback PKCE flow + expired token refresh persistence
        client_json = tmp_path / "client_secret.json"
        client_json.write_text(
            json.dumps({"installed": {"client_id": "cid-123", "client_secret": "csec-456"}}),
            encoding="utf-8",
        )
        tok_cache = tmp_path / "youtube_oauth_token.json"

        oauth_calls: list[tuple[str, str, dict[str, str]]] = []

        def mock_oauth_http(
            method: str, url: str, headers: Mapping[str, str], body: bytes | None
        ) -> tuple[int, dict[str, str], bytes]:
            form = dict(urllib.parse.parse_qsl((body or b"").decode("utf-8")))
            oauth_calls.append((method, url, form))
            if form.get("grant_type") == "authorization_code":
                assert form["client_id"] == "cid-123"
                assert form["client_secret"] == "csec-456"
                assert form["code"] == "auth-code-xyz"
                assert len(form.get("code_verifier", "")) >= 32
                payload = {
                    "access_token": "loopback-access-1",
                    "refresh_token": "refresh-tok-1",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                }
                return 200, {"content-type": "application/json"}, json.dumps(payload).encode("utf-8")
            if form.get("grant_type") == "refresh_token":
                assert form["refresh_token"] == "refresh-tok-1"
                payload = {
                    "access_token": "refreshed-access-2",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                }
                return 200, {"content-type": "application/json"}, json.dumps(payload).encode("utf-8")
            return 400, {}, b"unexpected grant"

        def simulate_browser_consent(consent_url: str) -> None:
            parsed = urllib.parse.urlparse(consent_url)
            qs = urllib.parse.parse_qs(parsed.query)
            redirect_uri = qs["redirect_uri"][0]
            state = qs["state"][0]
            assert qs["code_challenge_method"][0] == "S256"

            def _hit_callback() -> None:
                cb_url = f"{redirect_uri}?code=auth-code-xyz&state={urllib.parse.quote(state)}"
                with urllib.request.urlopen(cb_url, timeout=5) as resp:
                    assert resp.status == 200

            t = threading.Thread(target=_hit_callback, daemon=True)
            t.start()

        tok_res = authorize_youtube_loopback(
            client_id="cid-123",
            client_secret="csec-456",
            token_cache_path=tok_cache,
            open_browser_fn=simulate_browser_consent,
            http_fn=mock_oauth_http,
            timeout_sec=10.0,
        )
        assert tok_res["access_token"] == "loopback-access-1"
        assert tok_cache.is_file()

        # Force cached token expiration and verify automatic refresh_token exchange
        expired_data = json.loads(tok_cache.read_text(encoding="utf-8"))
        expired_data["expires_at"] = 1.0
        tok_cache.write_text(json.dumps(expired_data), encoding="utf-8")
        refreshed_tok = resolve_youtube_access_token(
            client_secrets_path=client_json,
            token_cache_path=tok_cache,
            http_fn=mock_oauth_http,
        )
        assert refreshed_tok == "refreshed-access-2"
        saved_after_refresh = json.loads(tok_cache.read_text(encoding="utf-8"))
        assert saved_after_refresh["access_token"] == "refreshed-access-2"
        assert saved_after_refresh["refresh_token"] == "refresh-tok-1"

        # 3. Resumable YouTube upload: blocks `public`, sends COPPA `selfDeclaredMadeForKids=False`,
        #    and recovers via `308 Resume Incomplete` byte-offset continuation on transient 503
        song_dir = tmp_path / "moises" / "iron-maiden-the-trooper"
        yt_dir = song_dir / "prepared" / "youtube"
        yt_dir.mkdir(parents=True)
        lead_mp4 = yt_dir / "iron-maiden-the-trooper-LEAD-drums.mp4"
        mp4_payload = b"FAKE_MP4_HEADER_" + (b"A" * 240)
        lead_mp4.write_bytes(mp4_payload)

        upload_events: list[tuple[str, str, dict[str, str], bytes | None]] = []
        put_attempts = {"count": 0}

        def mock_yt_http(
            method: str, url: str, headers: Mapping[str, str], body: bytes | None
        ) -> tuple[int, dict[str, str], bytes]:
            hdr_copy = {str(k): str(v) for k, v in headers.items()}
            upload_events.append((method, url, hdr_copy, body))
            if method == "POST" and "uploadType=resumable" in url:
                assert hdr_copy["Authorization"] == "Bearer refreshed-access-2"
                assert hdr_copy["X-Upload-Content-Length"] == str(len(mp4_payload))
                assert hdr_copy["X-Upload-Content-Type"] == "video/mp4"
                meta = json.loads((body or b"{}").decode("utf-8"))
                assert meta["status"]["privacyStatus"] == "unlisted"
                assert meta["status"]["selfDeclaredMadeForKids"] is False
                assert "+" not in meta["snippet"]["title"]
                return (
                    200,
                    {"location": "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=sess-001"},
                    b"",
                )
            if method == "PUT" and "upload_id=sess-001" in url:
                # Status probe (`Content-Range: bytes */N`)
                if hdr_copy.get("Content-Length") == "0" and "bytes */" in hdr_copy.get("Content-Range", ""):
                    return 308, {"range": "bytes=0-99"}, b""
                put_attempts["count"] += 1
                if put_attempts["count"] == 1:
                    assert body == mp4_payload
                    return 503, {}, b"transient backend error"
                # Resumed upload from byte 100
                assert hdr_copy.get("Content-Range") == f"bytes 100-{len(mp4_payload) - 1}/{len(mp4_payload)}"
                assert body == mp4_payload[100:]
                return 200, {"content-type": "application/json"}, json.dumps({"id": "ytVidLead01"}).encode("utf-8")
            return 404, {}, b"not found"

        uploader = YouTubeStemUploader(
            client_secrets_path=client_json,
            token_cache_path=tok_cache,
            http_fn=mock_yt_http,
            sleep_fn=lambda _: None,
        )

        # Safety guardrail: stem mixes can NEVER be uploaded publicly
        with pytest.raises(ValueError, match="privacy_status"):
            uploader.upload_mp4(lead_mp4, part="lead", privacy_status="public")

        # First directory upload performs 1 resumable upload and persists SHA-256 record
        res_first = upload_stem_mp4s_for_dir(
            song_dir,
            {"lead": lead_mp4},
            uploader=uploader,
        )
        assert res_first["lead"].video_id == "ytVidLead01"
        assert res_first["lead"].url == "https://youtu.be/ytVidLead01"
        assert res_first["lead"].cached is False
        assert put_attempts["count"] == 2

        # Second identical run hits SHA-256 manifest cache (0 network calls / 0 quota burned)
        events_before_cache = len(upload_events)
        res_cached = upload_stem_mp4s_for_dir(
            song_dir,
            {"lead": lead_mp4},
            uploader=uploader,
        )
        assert res_cached["lead"].cached is True
        assert res_cached["lead"].url == "https://youtu.be/ytVidLead01"
        assert len(upload_events) == events_before_cache

        # `prep_moises_stems` & `cleanup_moises_stems_dir` preserve `youtube_uploads` in stems_manifest.json
        sr = 22050
        t_vec = np.linspace(0.0, 0.25, int(0.25 * sr), endpoint=False)
        tone = np.column_stack([0.2 * np.sin(2.0 * np.pi * 220.0 * t_vec)] * 2).astype(np.float32)
        sf.write(str(song_dir / "lead.wav"), tone, sr)
        sf.write(str(song_dir / "drums.wav"), tone * 0.5, sr)
        prep_moises_stems(song_dir, skip_mp4=True)
        cleanup_moises_stems_dir(song_dir, stage="post_triage")
        reloaded_manifest = PrepStemsManifest.load_json(song_dir / "prepared" / "stems_manifest.json")
        assert reloaded_manifest.youtube_uploads["lead"]["video_id"] == "ytVidLead01"

        # 4. CLI `upload-youtube` command reuses cached upload cleanly & uploads new rhythm MP4
        rhy_mp4 = yt_dir / "iron-maiden-the-trooper-RHYTHM-drums.mp4"
        rhy_mp4.write_bytes(b"FAKE_RHYTHM_MP4_" + (b"B" * 120))

        def mock_cli_yt_http(
            method: str, url: str, headers: Mapping[str, str], body: bytes | None
        ) -> tuple[int, dict[str, str], bytes]:
            if method == "POST":
                return 200, {"location": "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=sess-rhy"}, b""
            if method == "PUT":
                return 200, {"content-type": "application/json"}, json.dumps({"id": "ytVidRhy02"}).encode("utf-8")
            return 404, {}, b""

        monkeypatch.setattr(stems_mod, "_default_header_http_transport", mock_cli_yt_http)
        monkeypatch.setenv("YOUTUBE_ACCESS_TOKEN", "cli-direct-token")
        runner = CliRunner()
        cli_up = runner.invoke(app, ["upload-youtube", "--stems-dir", str(song_dir)])
        assert cli_up.exit_code == 0, cli_up.stdout
        assert "ytVidLead01" in cli_up.stdout
        assert "ytVidRhy02" in cli_up.stdout












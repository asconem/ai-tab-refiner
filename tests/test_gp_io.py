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

WORKSPACE_GP = Path(__file__).resolve().parents[1] / "workspace" / "Aqueous-Triangle-12-13-2026.gp"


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
        rc_raw = Path("workspace/Aqueous-Random_Company-12-14-2026.gp")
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
        key_idx = _append_new_track_slot(doc, src_piano, 1, track_name="Piano (Upper Staff)")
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
        before_union_by_bar = {
            b: sorted(
                n.midi
                for ti in (0, 1)
                for n in doc.get_track_notes(ti)
                if n.bar_index == b and not n.muted
            )
            for b in range(doc.num_bars)
        }
        bar25_lead_before = [n.midi for n in doc.get_track_notes(0) if n.bar_index == 25]
        bar38_rhy_before = [n.midi for n in doc.get_track_notes(1) if n.bar_index == 38]
        assert len(bar25_lead_before) > 0 and len(bar38_rhy_before) > 0

        rep = consolidate_single_guitar_keys_phrases(doc, 0, 1)
        assert rep.key_track_indices == [key_idx]
        assert rep.consolidated_phrases == 2
        assert rep.moved_lead_to_rhythm_bars == [25, 26, 27]
        assert rep.moved_rhythm_to_lead_bars == [38, 39]

        # Phrase A (20..31) is now 100% on Rhythm (Track 1) and empty on Lead (Track 0)
        for b in range(20, 32):
            assert [n for n in doc.get_track_notes(0) if n.bar_index == b] == []
            assert len([n for n in doc.get_track_notes(1) if n.bar_index == b]) > 0
        assert [n.midi for n in doc.get_track_notes(1) if n.bar_index == 25] == bar25_lead_before

        # Bar 32 ('B') still has both Lead and Rhythm untouched
        assert len([n for n in doc.get_track_notes(0) if n.bar_index == 32]) > 0
        assert len([n for n in doc.get_track_notes(1) if n.bar_index == 32]) > 0

        # Phrase B (33..43) is now 100% on Lead (Track 0) and empty on Rhythm (Track 1)
        for b in range(33, 44):
            assert len([n for n in doc.get_track_notes(0) if n.bar_index == b]) > 0
            assert [n for n in doc.get_track_notes(1) if n.bar_index == b] == []
        assert [n.midi for n in doc.get_track_notes(0) if n.bar_index == 38] == bar38_rhy_before

        # Phrase C (60..69, Piano silent) was NOT altered
        assert len([n for n in doc.get_track_notes(0) if n.bar_index == 64]) > 0
        assert [n for n in doc.get_track_notes(1) if n.bar_index == 64] == []

        # Combined (Lead + Rhythm) MIDI pitch content per bar is 100% invariant across the entire song!
        after_union_by_bar = {
            b: sorted(
                n.midi
                for ti in (0, 1)
                for n in doc.get_track_notes(ti)
                if n.bar_index == b and not n.muted
            )
            for b in range(doc.num_bars)
        }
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

        rc_raw = Path("workspace/Aqueous-Random_Company-12-14-2026.gp")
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

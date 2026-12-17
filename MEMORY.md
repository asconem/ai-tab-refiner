# Project Memory — `ai-tab-refiner`

*Last updated: 2026-12-16*

## Core Thesis (Proven End-to-End)
Isolating instrument stems **before** AI transcription (anchored with `-6 dB` drums so every stem locks to the same tempo/bar grid), then merging, condensing to 2 playable guitars, applying audio-grounded refinement, auto-selecting the highest-accuracy source per track, and optimizing fretboard ergonomics produces full-band Guitar Pro 8 tabs dramatically more accurate than raw full-mix AI exports—even for complex progressive/jam-band tracks with zero existing tabs anywhere on the internet.

## Proven Song Benchmarks
### 1. Aqueous — *Triangle* (`ZHXq7d8Jlts`, `364` bars, `145/170/190/140 BPM`, 5 tracks)
- **Output:** `workspace/Aqueous-Triangle-12-13-2026-moises-assembled.gp` (`alphaTab OK`, `0` tuning/MIDI errors, `0` tie errors, `0` open-bends / multi-string-skip chords, `1,486/6,767` fretted notes relocated across Tracks `[0, 1, 2]`).
- **Automated Best-Source Selection & Recovery (Regenerated on 2026-12-16 Engine):**
  - **Guitars (`T0+T1`): Kept Moises Stems** (`0.761` vs. Master `0.708` under onset-collapse-aware scoring); condensed `30` bars into Lead and `45` bars into Rhythm (`16` master articulation bars preserved, including `4h5` / `4p2` / `5p4` intro while eliminating Bar 4's fake open Low-E glitch); recovered `10` Lead bars (`[134, 277, 279, 307–311, 313, 314]`) and `3` Rhythm bars (`[69, 237, 238]`) from Master, plus `2` surgical Lead audio fixes (`0` false bends).
  - **Bass (`T2`): Kept Moises Stem** (`0.851` vs. Master `0.826`; half-time `221 -> 364` bars regridded with cross-barline sustain ties + `1` audio fix).

### 2. Aqueous — *Mosquito Valley Part I* (`jaBEOwTN5fQ`, `82` bars, `93 BPM`, 4 tracks)
- **Output:** `workspace/Aqueous-Mosquito-Valley-Part-I-moises-assembled.gp` (`alphaTab OK`, `0` tuning/MIDI errors, `0` tie errors, `0` open-bends / multi-skip / inverted chords, genuinely `93 BPM` so `auto_unhalve_halftime_grid` leaves bar grid untouched; `819/2,236` fretted notes relocated across Tracks `[0, 1, 2]`).
- **Automated Best-Source Selection & Recovery (Regenerated on 2026-12-16 Engine):**
  - **Guitars (`T0+T1`): Kept Moises Stems** (`0.834` vs. Master `0.692`); folded `29` bars into Lead and `6` bars into Rhythm, plus recovered `1` Lead bar (`[71]`) and `10` Rhythm bars (`[38, 47–54, 56]`) from Master (`0` false audio fixes).
  - **Bass (`T2`): Kept Master** (`0.885` vs. Stem `0.863` — `80/82` strong, `0` flags), then fretboard-optimized.

### 3. Goose — *Madhuvan* (`ZU6Lg8cgXY0`, `416` bars, `160 BPM`, 8 tracks incl. Piano Upper/Lower & Synth)
- **Output:** `workspace/Goose-Madhuvan-12-14-2026-moises-assembled.gp` (`alphaTab OK`, 100% byte-identical companion ZIP files, `0` tuning/MIDI errors, `0` tie errors, `0` wide/open-bend/muddy-claw chords, `1,424/6,116` fretted notes relocated across Tracks `[0, 1, 2]`).
- **Automated Best-Source Selection & Recovery (Regenerated on 2026-12-16 Engine):**
  - **Guitars (`T0+T1`): Kept Moises Stems** (`0.798` vs. Master `0.712`); condensed `6` bars from `lead.gp`'s secondary layer into Lead while blocking `2` silent-Lead bars (`lead.wav < -30 dB`); recovered `2` Lead bars (`[292, 385]`) and `20` degraded/mismatch Rhythm bars from Master, plus `3` surgical Lead audio fixes (`0` Rhythm/Bass false fixes).
  - **Bass (`T2`): Kept Moises Stem** (`0.871` vs. Master `0.857`, `1` dropout bar `[410]` recovered from Master).
- **Guardrails Hardened During QA:**
  - Fixed `TrackInfo.is_fretted` (`gp_io.py`) to exclude GP8 camelCase keyboard/synth types (`acousticPiano`, `electricPiano`, `electricOrgan`, `leadSynthesizer`) so Piano/Organ/Synth tracks are never mistaken for guitars or fretboard-optimized.
  - Added legato exclusion + ascending-step next-note onset-bleed guard to `bend_insertion` (`refine.py`), eliminating 22 false bends on ascending lead runs (`E5 -> F#5`, `D4 -> E4`) and leaving 8 surgical Lead fixes (7 bends + 1 pitch fix).

### 4. Aqueous — *Random Company* (`LpFV7xm8MEc`, `354` bars @ `176 BPM` auto-unhalved from Songsterr's `177`-bar `88 BPM` lock, 8 tracks incl. Piano Upper/Lower & Synth)
- **Output:** `workspace/Aqueous-Random_Company-12-14-2026-moises-assembled.gp` (`alphaTab OK`, `songsterr-runner` aligned, all `11` companion ZIP files byte-identical, `0` tuning/MIDI errors, `0` tie errors, `0` open-bends / multi-skip / wide / muddy-claw chords, `354` bars at true **`176 BPM`**, `2,166/6,109` fretted notes relocated across Tracks `[0, 1, 2]`).
- **Automated Best-Source Selection & Recovery (Post-QA Overhaul):**
  - All 3 stem `.gp` files locked 1:1 to Master's `177`-bar 4/4 grid (`exact_transplant`; Songsterr AI locked onto `88 BPM` half-time during the 44s drumless intro chord pulse, placing 2-and-4 snare backbeats at `0.5, 1.5, 2.5, 3.5` quarters).
  - **Guitars (`T0+T1`): Kept Moises Stems** (`0.859` vs. Master `0.817` under onset-collapse-aware scoring); Solo Lead vs `lead.wav` score `0.828 -> 0.889` (Jaccard `0.777 -> 0.829`, CQT **`0.873 -> 0.920`**, strong **`159/177 -> 170/177`**, flagged **`10 -> 1`**); Solo Rhythm vs `rhythm.wav` score `0.769 -> 0.840` (Jaccard `0.683 -> 0.762`, CQT **`0.844 -> 0.885`**, strong **`164/177 -> 173/177`**, flagged **`12 -> 1`**, **`0` `pitch_mismatch` flags**); condensed `9` non-overlapping bars from `rhythm.gp`'s secondary layer into `T0` while blocking `2` silent-Lead bars (`60–61`, `lead.wav < -36 dB`) from polluting Lead.
  - **Bass (`T2`): Kept Master** (`0.857` vs. Stem `0.847` — `171/177` strong, `0` flags), refined (`0` ghost/pitch issues), and fretboard-optimized.
  - **Master Dropout, Onset-Collapse, Chord-Chattering, & Mismatch Recovery:** Recovered `12` Lead bars (`139–141` melodic lead-in, **`146–152` full 7-bar 8-note/bar sweeping climax arpeggio** where `lead.gp` had collapsed to 2 half notes/bar, and `176–177` outro) plus `15` Rhythm bars (`58, 59, 61` double-stops replacing `pitch_mismatch` single notes, **`68–69` & `109–117` — 11 machine-gun chord-chattering half-time bars (`22` bars at `176 BPM`: `135–138` and `217–234`)** where 16th-note Piano bleed had caused `rhythm.gp` to re-trigger 4–5 note chords `6–14` times/bar over a flat sustained guitar pad, and `176` outro), plus `1` silent-bar ghost-note deletion (`Bar 162`, `-47.1 dB`).
- **Guardrails Hardened During Real-Guitarist QA:**
  - Fixed `fretboard.py`'s `by_string` inverted-reach loop to check all string pairs `(i < j)` (exempting compact upper-string F-shape major triads `x-x-7-6-5-5`), added `chord_high_wound_weight = 2.6` against 3+ note chords on `Low E`/`A` at `fret >= 10` (eliminating `29/30` muddy claw chords like Bar 22's `E:13/A:12/D:10/G:10` -> `x-x-3-2-1-1`), and extended single-note string-skip continuity across `<= 0.25` qtr staccato rests.
  - Added `tab_attack_count` / `audio_attack_count` onset-cluster tracking + 3-cue percussive `waveform_attack_count` (`_estimate_bar_waveform_attacks` in `ears.py`: mel onset peaks, audible `>= -24 dB` broadband RMS `+2.0 dB` jumps, and `1.8–6.0 kHz` pick-transient flux peaks) + `tab_chord_attack_count` / `tab_repeat_chord_count` / `tab_muted_attack_count`, together with symmetric onset-collapse and chord-chattering penalties in `score_audit_report` (`merge.py`).
  - Upgraded `recover_empty_bars_from_master` to recover severe onset-collapsed, over-transcribed "machine-gun chord chattering" (`>= 6` chord attacks, `>= 4` consecutive identical chord repeats, `>= 3x` Master's rhythmic attacks, `waveform_attack_count <= 50%` of Stem attacks, Master CQT `>= 0.80`), and `pitch_mismatch` bars, added silent-Lead (`< -30 dB`) protection to `condense_guitar_layers`, reordered `assemble` so `refine` runs *after* `--select-best` on the winning tracks (`protected_ghost_bars`), and added cross-string previous-note arpeggio ring-out rejection + sustained median/YIN stability checks to `bend_insertion` (`0` false bends).
  - Added automatic half-time tempo-octave detection & lossless `2x BPM` bar-grid expansion (`detect_halftime_tempo_octave_error`, `auto_unhalve_halftime_grid` in `gp_io.py`, enabled by default in `assemble` and `optimize`): detects snare backbeats landing on 8th-note off-beats (`0.5, 1.5, 2.5, 3.5` vs `1.0, 3.0`), splits every 4/4 bar at `2.0` quarters into two `2x BPM` 4/4 bars (`177 -> 354` bars, `88 -> 176 BPM`, `16th -> 8th`), ties midpoint-crossing pitched notes while preventing duplicate drum hits, and leaves genuine mid-tempo songs (e.g. *Mosquito Valley* `93 BPM`) untouched.

## Key Engineering Decisions & Guardrails
- **Lossless GP8 Round-Trip:** Only `Content/score.gpif` is edited; all 11 companion ZIP files remain byte-identical. Every `<MasterBar>` slot must reference unique `<Bar id>` and `<Voice id>` (sharing `<Bar id>` crashes `alphaTab`).
- **Fretboard Ergonomics (`fretboard.py`):**
  - Never places a bended note (`has_bend=True`) on an open string (`fret == 0`, hard constraint), with a gentle `+1.0` preference for mid-neck bends (e.g. `B:6` over `e:1`) that still preserves genuine fret-1 bends inside open-position (`0–3`) riffs.
  - Purely muted dead-note chugs (`x`) pass through untouched and never pull hand anchors to fret `0`.
  - Steep penalties on 2+-string internal chord gaps (`gap >= 2`), close-interval dyad (`<= 7 st`: 3rds/4ths/tritones/power chords) string skips (`0/x/3 -> x/5/3`), inverted wide reaches (`s0:f4 + s3:f1`), and open+high-fret chord combos (`s1:f0 + s2:f7`).
  - Frets `1–7` are neutral rhythm territory (`span <= 2` near-free) with string-set continuity across consecutive chords so sliding octaves (`2/4 -> 4/6 -> 5/7 -> 7/9`) and barre progressions stay locked on the same strings.
  - **2-Pass Arpeggio Chord-Shape Continuity (`_extract_arpeggio_chord_grips` + `_extract_standalone_arpeggio_grips`):** When single-note arpeggio runs outline `>= 2` distinct pitches (`>= 3` beats, allowing low bass pedals `<= chord_min_midi - 5`) of an adjacent resolved 3+ note chord within `<= 8` bars (stopping immediately at foreign harmonic tones or chord changes), Pass 2 rewards tracing that chord's exact `(string, fret)` grip (`arpeggio_chord_grip_bonus = 2.8`) so arpeggios like Madhuvan Bars 53–59 (`B:3 -> G:4 -> D:3` into `G7 x-x-3-4-3-x`), Bars 116–117 (`B:3 -> G:4`), and Bars 250–253 (`B:5 -> G:6 -> D:7` off A barre) hold the chord shape instead of choking notes with open-string hops (`B:3 -> B:0`). For standalone cyclic single-note guitar arpeggios without a nearby 3-note chord block (e.g. *Random Company* Lead Bars `171–172` & `175–176` `C6`/`Cm6` and *Madhuvan* Rhythm Bars `315–316` `E5`), `_extract_standalone_arpeggio_grips` detects flawed Pass 1 cells (same-string leaps `>= 3 st`, open+high-fret clash, or `>= 5`-fret spread) and solves compact 1-note-per-string ringing grips via phrase-anchored mini-Viterbi while skipping bass tracks, preserving legato HOPO/slide pairs, and leaving already-clean Pass 1 lines untouched.
- **Audio-Grounded Refinement (`refine.py`):**
  - Never mutates HOPOs, slides, trills, or adjacent-beat ring-outs.
  - `bend_insertion` skips bass tracks, legato articulations (HOPOs/slides), low guitar notes (`fret < 2` or `midi < 52`), ascending-step next-note onset bleed, flat-body tail jumps (`p50 < 0.40 * min_bend_semitones`), and YIN tracker collapse/railing (`>20%` below `-0.75 st` or `>10%` at upper `+4 st` ceiling).
  - `missing_bar_fill` gates on stem RMS loudness (`>= -16 dB`) to avoid filling silent bass breaks, and `assemble` runs `recover_empty_bars_from_master` first to recover audio-verified stem dropout / truncated ending bars losslessly from Master GP.
- **2-Guitar Condensation (`condense_guitar_layers`):**
  - Automatically deduplicates multi-track stem exports, folds non-overlapping clean intros/arpeggios/twin-guitar harmonies back into Lead + Rhythm, preserves richer master articulations when ordered MIDI sequences match, and removes extra split tracks cleanly.
- **Best-Source Selection (`score_audit_report` + `restore_track_from_master`):**
  - Always evaluates Master vs. Stem candidates against solo Moises WAVs so `assemble` never regresses a stronger master track.
- **Test Coverage:** `38/38` unit and real-file integration tests passing in `tests/test_gp_io.py`.

## User Preferences
- **Always choose the highest-accuracy output automatically** (build accuracy selection directly into decisioning logic rather than asking the user to manually triage noisy flag lists).
- **Always keep `workspace/*-assembled.gp` tabs regenerated on the latest engine:** Whenever engine logic (`fretboard.py`, `merge.py`, `refine.py`, `gp_io.py`, `cli.py`) improves, proactively regenerate every assembled tab on disk right away and remove obsolete intermediate builds—never leave stale copies around, never ask the user to run `assemble`, and never put tab regeneration on a backlog.
- **Keep `backlog.md` strictly to remaining work:** Remove completed items from `backlog.md` once shipped (completed work is recorded in `MEMORY.md` and git history).
- **Minimal track clutter:** Prefer clean 2-guitar band layouts (`Lead`, `Rhythm`, `Bass`, `Drums`, `Vocals`) over fragmented Songsterr split tracks.
- **Be 100% candid:** Report real trade-offs and acoustic metrics directly—no hype.

## Product & Commercialization Roadmap (Next Steps)
1. **Automate Stem Separation:** Replace manual Moises exports with a pluggable `StemSeparator` interface backed by **Music.ai API** (`Guitar Parts` module: `solo_guitars` + `rhythm_guitars` at `$0.10/min`, plus Bass/Drums).
2. **Personal Zero-Click Upload (Short-Term):** Optional YouTube Data API v3 (`videos.insert`, OAuth 2.0, `privacyStatus="unlisted"`, `selfDeclaredMadeForKids=False`) for personal power-user workflows.
3. **Standalone Paid Product (Cut YouTube + Songsterr Dependency):** For a public SaaS, replace the YouTube → Songsterr AI hop with direct stem-specific polyphonic AMT (e.g., Klangio API or self-hosted **TART** / **EGDB** electric-guitar transformers + dedicated Bass/Drum AMT) feeding straight into `ai-tab-refiner` + `songsterr-runner`.

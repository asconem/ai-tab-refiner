# Project Memory — `ai-tab-refiner`

*Last updated: 2026-12-14*

## Core Thesis (Proven End-to-End)
Isolating instrument stems **before** AI transcription (anchored with `-6 dB` drums so every stem locks to the same tempo/bar grid), then merging, condensing to 2 playable guitars, applying audio-grounded refinement, auto-selecting the highest-accuracy source per track, and optimizing fretboard ergonomics produces full-band Guitar Pro 8 tabs dramatically more accurate than raw full-mix AI exports—even for complex progressive/jam-band tracks with zero existing tabs anywhere on the internet.

## Proven Song Benchmarks
### 1. Aqueous — *Triangle* (`ZHXq7d8Jlts`, `364` bars, `145/170/190/140 BPM`, 5 tracks)
- **Output:** `workspace/Aqueous-Triangle-12-13-2026-moises-assembled.gp` (`alphaTab OK`, `0` tuning/MIDI errors, `0` tie errors, `0` multi-string-skip chords).
- **Gains vs. Full-Mix Original:**
  - Combined Guitar (`T0+T1` vs. Demucs `guitar.wav`): flagged bars dropped **`6 -> 1`** (`337/364` strong).
  - Pure Moises Lead (`lead.wav`): Jaccard `0.639 -> 0.736`, CQT `0.758 -> 0.855`, empty bars **`44 -> 1`**.
  - Pure Moises Rhythm (`rhythm.wav`): Jaccard `0.512 -> 0.631`, CQT `0.711 -> 0.827`, flagged **`47 -> 2`**, recovered ~1,300 missing chord notes (including full 5-string B7 chords at Bars 77–78 / 85–86) + both twin-guitar harmony sections (Bars 159–190 & 269–281).
  - Pure Moises Bass (`bass.wav`): half-time (`221 -> 364` bars) regridded with cross-barline sustain ties; Jaccard `0.676 -> 0.742`, CQT `0.878 -> 0.880`, flagged **`6 -> 1`**.
  - Preserved original `4h5` / `4p2` / `5p4` intro articulations while eliminating Bar 4's fake open Low-E glitch.

### 2. Aqueous — *Mosquito Valley Part I* (`jaBEOwTN5fQ`, `82` bars, `93 BPM`, 4 tracks)
- **Output:** `workspace/Aqueous-Mosquito-Valley-Part-I-moises-assembled.gp` (`alphaTab OK`, `0` tuning/MIDI errors, `0` tie errors, `0` multi-skip/inverted chords).
- **Automated Best-Source Selection (`--select-best`):**
  - Guitars (`T0+T1`): **Kept Moises Stems** (`0.838` vs. Master `0.716`); Solo Lead Jaccard `0.628 -> 0.785`, CQT `0.685 -> 0.850`, empty bars **`19 -> 2`**; Combined Guitars vs `rhythm.wav` `73/82 -> 78/82` strong (`0` empty).
  - Bass (`T2`): **Kept Master** (`0.888` vs. Stem `0.858` — `80/82` strong, `0` flags), then fretboard-optimized.

### 3. Goose — *Madhuvan* (`ZU6Lg8cgXY0`, `416` bars, `160 BPM`, 8 tracks incl. Piano Upper/Lower & Synth)
- **Output:** `workspace/Goose-Madhuvan-12-14-2026-moises-assembled.gp` (`alphaTab OK`, 100% byte-identical companion ZIP files, `0` tuning/MIDI errors, `0` tie errors, `0` wide/open-bend chords, `1,464/5,859` fretted notes relocated across Tracks `[0, 1, 2]`).
- **Automated Best-Source Selection (`--select-best`):**
  - Guitars (`T0+T1`): **Kept Moises Stems** (`0.805` vs. Master `0.728`); Solo Lead vs `lead.wav` score `0.681 -> 0.809` (Jaccard `0.644 -> 0.802`, `silent_audio_active_tab` **`30 -> 1`**); Solo Rhythm vs `rhythm.wav` score `0.603 -> 0.803` (Jaccard `0.558 -> 0.722`, `empty_tab_active_audio` **`88 -> 0`**, total flagged **`97 -> 17`**); condensed `lead.gp`'s secondary guitar layer (8 bars folded into Lead, Piano/Synth stem bleed filtered out cleanly).
  - Bass (`T2`): **Kept Moises Stem** (`0.872` vs. Master `0.859`, Jaccard `0.822 -> 0.834`, flagged **`12 -> 6`**, `silent_audio_active_tab` **`3 -> 0`**).
- **Guardrails Hardened During QA:**
  - Fixed `TrackInfo.is_fretted` (`gp_io.py`) to exclude GP8 camelCase keyboard/synth types (`acousticPiano`, `electricPiano`, `electricOrgan`, `leadSynthesizer`) so Piano/Organ/Synth tracks are never mistaken for guitars or fretboard-optimized.
  - Added legato exclusion + ascending-step next-note onset-bleed guard to `bend_insertion` (`refine.py`), eliminating 22 false bends on ascending lead runs (`E5 -> F#5`, `D4 -> E4`) and leaving 8 surgical Lead fixes (7 bends + 1 pitch fix).

### 4. Aqueous — *Random Company* (`LpFV7xm8MEc`, `177` bars, `88 BPM`, 8 tracks incl. Piano Upper/Lower & Synth)
- **Output:** `workspace/Aqueous-Random_Company-12-14-2026-moises-assembled.gp` (`alphaTab OK`, all `11` companion ZIP files byte-identical, `0` tuning/MIDI errors, `0` tie errors, `0` open-bends / multi-skip / wide / inverted chords, `2,432/6,374` fretted notes relocated across Tracks `[0, 1, 2]`).
- **Automated Best-Source Selection & Recovery:**
  - All 3 stem `.gp` files locked 1:1 to Master's `177`-bar 4/4 grid (`exact_transplant` across Lead, Rhythm, Bass).
  - **Guitars (`T0+T1`): Kept Moises Stems** (`0.866` vs. Master `0.834`); Solo Lead vs `lead.wav` score `0.840 -> 0.892` (Jaccard `0.777 -> 0.814`, CQT **`0.873 -> 0.918`**, strong **`159/177 -> 169/177`**, flagged **`10 -> 1`**); Solo Rhythm vs `rhythm.wav` score `0.798 -> 0.853` (Jaccard `0.683 -> 0.762`, CQT `0.844 -> 0.880`, strong `164/177 -> 170/177`, flagged **`12 -> 4`**, `+506` recovered chord/rhythm notes); condensed `11` non-overlapping bars from `rhythm.gp`'s secondary Lead layer cleanly into `T0`.
  - **Bass (`T2`): Kept Master** (`0.859` vs. Stem `0.849` — `171/177` strong, `0` flags), then fretboard-optimized.
  - **Master Dropout Recovery:** Automatically recovered `5` Lead dropout/truncated-ending bars (`139–141`, `176–177`, Master CQT `0.93–0.98`) and `1` Rhythm truncated-ending bar (`176`, Master CQT `0.94`, `36` notes) cleanly from Master instead of falling back to crude Basic Pitch fills.
- **Guardrails Hardened During QA:**
  - Hardened `_measure_waveform_bend_semitones` (`refine.py`) with sustained tail median rise (`p50 >= 0.40 * min_bend_semitones`) + YIN stability checks (`low_collapse <= 20%`, `upper_rail <= 10%`), eliminating all `7` false YIN/next-note-bleed bends on *Random Company* while keeping genuine bends intact.
  - Added `recover_empty_bars_from_master` (`merge.py`, wired into `assemble` before per-stem `refine`) to losslessly recover audio-verified stem dropout / truncated ending bars from Master GP while respecting secondary stem layers.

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
- **Test Coverage:** `33/33` unit and real-file integration tests passing in `tests/test_gp_io.py`.

## User Preferences
- **Always choose the highest-accuracy output automatically** (build accuracy selection directly into decisioning logic rather than asking the user to manually triage noisy flag lists).
- **Minimal track clutter:** Prefer clean 2-guitar band layouts (`Lead`, `Rhythm`, `Bass`, `Drums`, `Vocals`) over fragmented Songsterr split tracks.
- **Be 100% candid:** Report real trade-offs and acoustic metrics directly—no hype.

## Product & Commercialization Roadmap (Next Steps)
1. **Automate Stem Separation:** Replace manual Moises exports with a pluggable `StemSeparator` interface backed by **Music.ai API** (`Guitar Parts` module: `solo_guitars` + `rhythm_guitars` at `$0.10/min`, plus Bass/Drums).
2. **Personal Zero-Click Upload (Short-Term):** Optional YouTube Data API v3 (`videos.insert`, OAuth 2.0, `privacyStatus="unlisted"`, `selfDeclaredMadeForKids=False`) for personal power-user workflows.
3. **Standalone Paid Product (Cut YouTube + Songsterr Dependency):** For a public SaaS, replace the YouTube → Songsterr AI hop with direct stem-specific polyphonic AMT (e.g., Klangio API or self-hosted **TART** / **EGDB** electric-guitar transformers + dedicated Bass/Drum AMT) feeding straight into `ai-tab-refiner` + `songsterr-runner`.

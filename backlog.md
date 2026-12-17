# `ai-tab-refiner` — Engineering Backlog

*Last updated: 2026-12-16*

Prioritized list of remaining gaps, edge cases, and roadmap items identified across our four benchmark assemblies (*Triangle*, *Mosquito Valley Part I*, *Madhuvan*, and *Random Company*).

---

## A. Fretboard Ergonomics Analyzer (`src/ai_tab_refiner/fretboard.py`)

- [ ] **1. Double-stop / chord slide & HOPO string-locking** *(Low–Medium impact / Low effort)*
  - **Current behavior:** `hopo_slide_string_change_penalty` (`8.0`) only fires on single-note beats (`len == 1`). Multi-note dyad/chord slides currently rely only on the softer `1.6` `chord_string_set_change_weight`.
  - **Proposed fix:** Match articulated note pairs (`hopo_origin -> hopo_destination` and connected `slide_flags`) across multi-note beats and apply `hopo_slide_string_change_penalty` whenever an articulated note changes strings.

- [ ] **2. Dedicated Bass ergonomics profile** *(Medium impact / Low effort)*
  - **Current behavior:** Bass (`T2`) shares 6-string guitar's `FretboardWeights` (`max_span = 4`, `high_neck_start_fret = 7.0`).
  - **Proposed fix:** Introduce a bass-specific `FretboardWeights` preset (tighter low-fret stretch penalty across frets `1–4` for 34"-scale spacing, plus slightly stronger lower/mid-neck anchor preference) auto-selected when `track.instrument_type` / tuning indicates bass.

- [ ] **3. High-neck open-string "pivot" timbre mismatch** *(Low impact / Low effort)*
  - **Current behavior:** On distorted mid/high-neck lead lines (`fret >= 7`), a single open string (`voicing_anchor is None`) pays only `0.25 * shift` minus `open_string_bonus`, occasionally dropping an open string into the middle of a closed-position phrase (e.g., mid-phrase open pivots like `e:7 -> e:0 -> B:12`).
  - **Proposed fix:** Add a small timbre-consistency penalty when a single open string is sandwiched between closed fretted notes at `fret >= 7` with zero intervening rest.

---

## B. Stem Assembly & Best-Source Pipeline (`src/ai_tab_refiner/cli.py`, `src/ai_tab_refiner/merge.py`)

- [ ] **4. Run `refine` *after* `--select-best` instead of before** *(Medium impact / Low effort)*
  - **Current behavior:** `assemble` runs per-stem `refine` on the merged stem tracks first, and `--select-best` may subsequently revert a track to raw Master (e.g., Master Bass on *Mosquito Valley* and *Random Company*).
  - **Proposed fix:** Reorder `assemble` so `condense_guitar_layers` + `recover_empty_bars_from_master` + `--select-best` choose the strongest base track first, then run solo-WAV `refine` on the winning tracks before `optimize_tracks`.

- [ ] **5. Active `pitch_mismatch` bar recovery from Master** *(Medium impact / Medium effort)*
  - **Current behavior:** `recover_empty_bars_from_master` only recovers *empty* (`0`-note) stem dropout bars. It does not replace active stem bars flagged `pitch_mismatch` where Master scored dramatically higher (e.g., *Random Company* Rhythm Bars `58, 59, 61`: `0.54–0.56 CQT` vs. Master `0.84–0.88 CQT`).
  - **Proposed fix:** Allow optional bar-level Master fallback on `pitch_mismatch` bars under a strict margin (`Master CQT >= Stem CQT + 0.25`, `Master CQT >= 0.80`, Master unflagged) after verifying `T0 + T1` aren't intentionally splitting the chord across Lead and Rhythm.

- [ ] **6. Audio-aware layer assignment in `condense_guitar_layers`** *(Low–Medium impact / Medium effort)*
  - **Current behavior:** When `rhythm.gp` splits a single chord into 2 tracks while `lead.wav` is silent (e.g., *Random Company* Bars `60–61`, `lead.wav = -67.8 dB`), `condense_guitar_layers` folds the extra layer into Lead (`T0`) so chord tones aren't dropped.
  - **Proposed fix:** Check `lead.wav` vs. `rhythm.wav` bar RMS loudness (or merge non-colliding same-beat chord tones directly into Rhythm) so Lead remains silent when `lead.wav` is truly silent.

- [ ] **7. Solo-WAV `context_tracks` separation during `assemble`** *(Low impact / Low effort)*
  - **Current behavior:** `assemble` passes `ctx_tracks = all_guitar_targets` (designed for Demucs's combined `guitar.wav`) even when refining against isolated Moises `lead.wav` / `rhythm.wav`.
  - **Proposed fix:** Keep sibling guitar context for `missing_bar_fill` bleed protection, while scoping `pitch_correction` and `ghost_note_deletion` to the isolated stem's own track(s) when `--stem-wav` is a solo guitar stem.

- [ ] **8. Independent Lead vs. Rhythm `--select-best` fallback** *(Low impact / Low effort)*
  - **Current behavior:** `Guitars [0, 1]` are evaluated and selected as a pair so Lead and Rhythm stay complementary.
  - **Proposed fix:** Keep paired evaluation as default, with an automatic per-track override when one guitar stem beats Master by a wide margin while the other stem significantly trails Master (checking for cross-track duplication before mixing).

---

## C. Audio-Grounded Refinement (`src/ai_tab_refiner/refine.py`)

- [ ] **9. Expressive bend subtypes (bend-and-release, pre-bend, shorter bends)** *(Low–Medium impact / High effort)*
  - **Current behavior:** `_measure_waveform_bend_semitones` only inserts clean upward hold bends (`+1` / `+2 st`, duration `>= 0.28s`).
  - **Proposed fix:** Model rise-then-fall F0 trajectories (GP8 bend-and-release points), pre-bend releases, and tighter hop windows for faster expressive bends without relaxing false-positive guards.

- [ ] **10. Sub-8th-note `missing_bar_fill` quantization** *(Low impact / Medium effort)*
  - **Current behavior:** `_quantize_bar_fill` quantizes Basic Pitch notes onto an 8th-note grid (`0.5` quarter notes) without 16th notes or triplets.
  - **Proposed fix:** Support adaptive 16th-note / triplet subdivision when onset density and confidence are high (low priority now that Moises stems + `recover_empty_bars_from_master` handle almost all missing bars).

---

## D. Existing Song Backlog (`workspace/`)

- [ ] **11. Re-run `assemble` across all earlier benchmark songs** *(High immediate value / Low effort)*
  - **Current behavior:** Assembled outputs for *Triangle*, *Mosquito Valley Part I*, and *Madhuvan* in `workspace/` predate today's sustained-median bend stability guard, `recover_empty_bars_from_master`, and standalone arpeggio grip tracing (`_extract_standalone_arpeggio_grips`).
  - **Proposed fix:** Re-run `assemble` on all three songs using cached audio/sync maps/Basic Pitch JSONs and refresh their benchmark metrics in `MEMORY.md`.

---

## E. Workflow Automation & Product Roadmap

- [ ] **12. Automated stem separation (`StemSeparator` + Music.ai API)** *(High product impact / Medium effort)*
  - **Goal:** Replace manual Moises WAV exports with a pluggable `StemSeparator` interface backed by Music.ai API (`Guitar Parts` module: `solo_guitars`, `rhythm_guitars`, `bass`, `drums` at ~`$0.10/min`).

- [ ] **13. Optional zero-click Unlisted YouTube upload (YouTube Data API v3)** *(Medium impact / Medium effort)*
  - **Goal:** Add optional OAuth 2.0 `videos.insert` (`privacyStatus="unlisted"`, `selfDeclaredMadeForKids=False`) to `prep-stems` for personal power-user runs without manual YouTube Studio uploads.

- [ ] **14. Standalone polyphonic AMT (remove YouTube + Songsterr AI hop)** *(High long-term SaaS impact / High effort)*
  - **Goal:** For a public standalone product, replace the YouTube → Songsterr AI step with direct stem-specific polyphonic AMT (Klangio API or self-hosted TART / EGDB electric-guitar transformers + dedicated Bass/Drum AMT) feeding directly into `ai-tab-refiner` + `songsterr-runner`.

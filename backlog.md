# `ai-tab-refiner` — Engineering Backlog

*Last updated: 2026-12-27*

Prioritized list of remaining musical-accuracy gaps and productization items across our 17 benchmark tabs (*Triangle*, *Mosquito Valley Part I*, *Madhuvan*, *Random Company*, *Skyway*, *Float Along – Fill Your Lungs*, *Stressin'*, *Slow Jam 1*, *Her and I (Slow Jam 2)*, *Jemima Surrender*, *Have You Ever Loved A Woman*, *The Chain*, *Power To Love (Live)*, *Whipping Post (Live at Fillmore East 1970)*, *Sweet Virginia*, *Can't Stop*, and *The Trooper* — completing all corpus style stress-test buckets!).

*(Shipped & recorded in `MEMORY.md`: `162 BPM` NWOBHM palm-muted gallop, power-chord, fast-legato trill, chained slide-dive, & harmonized twin-lead style hardening on *The Trooper* (`#17` / `S2b`: symmetric `open_string_slide` on unconnected `fret == 0` `4/8/16/32` slide flags, `is_chained_descending_slide_dive` `B:15\ -> B:5\ -> B:0` exemption & `broken_legato > open_string_slide` priority, `0.25x` stationary finger-step scaling on connected HOPO trills + symmetric open-HOPO trill bounce & `0 <-> >=7` same-string open ping-pong consolidation, `<PalmMuted>` inner-string open-bonus suppression, `<= 3`-pitch multi-dyad power-chord gallop & open-treble+fretted unison sandwich box consolidation, `1-note -> chord` held bent `unison_string_hop`, `1 -> 2` cross-bar pickup-slide boundary locking, polyphonic twin-lead harmony `bend_insertion` guard, & co-lead `3+`-guitar role/stem handling -> `17/17` tabs `0` defects, `69/69` `pytest`), percussive `16th`-note funk-rock ergonomics & `<Repeat>` window alignment on *Can't Stop* (`#16`: `enumerate_beat_voicings` `n.midi`-invariant muted collapse, outer funk-rake `x` damper allowance vs. inner-gap `misplaced_muted_damper`, symmetric `funk_strum_open_string`, mixed `1-pitched + k-muted` & `1..2`-dyad-accented `unison_position_drift` box consolidation, `is_compact_shell_voicing` `8-x-x-7` 9th shells, `is_contiguous_upper_f_shape_chord` & `is_movable_caged_inner_chord` C-AGED/thumb-over `Cmaj7` shapes, `is_open_high_e_bend_drone` `B:15b+e:0` vs. skipped upper-string oblique `nut_bend`, bare `- 48kHz.wav` full-mix exclusion, `3+` guitar track `triage` union, & 1-to-1 `<Repeat>` `load_bar_windows`), native GP8 `<CapoFret>` un-capoed XML pitch normalization & non-cutaway `ACOUSTIC_FRETBOARD_WEIGHTS` 14th-fret body-joint ergonomics on *Sweet Virginia* (`#15`: `resolve_sounding_midi`, cross-capo `Master Capo > 0 <- Stem Capo 0` merge/condense, `is_open_chord_damped_fifth_dyad`, tied open-pedal straddle exemption, & open-position PIMA skip attenuation), harmonized twin-lead 3rds/6ths + multi-meter (`12/8+15/8+6/8+4/4+2/4`, `362`/`318 -> 206` bars) live 2-guitar assembly (`157` simultaneous dual-guitar bars, `0/157` duplicate unison bars), unified symmetric stiff low-fret full-step `nut_bend` enforcement (`is_stiff_low_fret_single_bend` + Pass-2 box-consolidation guards -> `0` defects across all `17` songs), `Pass A0` bass octave-register wrong-note tie-chain substitution, 2-PC stem decoder-loop collapse & high-Jaccard `pitch_mismatch` Master recovery, across-the-neck `Eb` Standard (`39 44 49 54 58 63` / `Eb` Bass `27 32 37 42`) & 1-guitar live power-trio assembly, global non-`440 Hz` live/vintage `tuning_offset_st` bend calibration (`434 Hz` Fillmore East), `0-credit` Moises `Lead <-> Rhythm` un-scrambling across all `triage`/`assemble` modes, Songsterr AI credit triage (`triage` CLI across both 5-stem combined `Guitars` and 6/7-stem `Lead`/`Rhythm Guitars` exports cutting spend from `4.0` → `1.75` turns/song across `16` Moises songs), 5-stem combined `guitar.gp` reconciliation (`reconcile_combined_guitar_stem_tracks`), stomp/roll-filtered `detect_halftime_tempo_octave_error` + post-unhalve `2x-BPM` sub-bar Master recovery, Drop-D / lower-tuning Master preservation & `Double Drop D + Capo 2` `--track-tuning` overrides, 1-guitar + Piano/Keys track continuity, symbolic drum-anchor alignment rescue + hybrid straddle-bar regrid, dedicated 34"-scale Bass `BASS_FRETBOARD_WEIGHTS` preset, and parallel `ai-tab-refiner verify-corpus` (`17/17` tabs `0` defects, `69/69` `pytest`). Regenerating existing `workspace/*-assembled.gp` tabs happens automatically on every engine upgrade.)*

---

## A. Musical Accuracy & Playability (High Guitar-Player Impact)

- [ ] **1. Fast-strum keyboard-bleed chord de-cluttering** *(Medium impact / Medium effort)*
  - **Problem:** When piano/organ extensions bleed into `rhythm.wav`, Songsterr AI occasionally stacks 4–5 note close-voiced keyboard clusters into fast `160–176 BPM` 8th-note strums that technically fit a 4-fret span (`fretboard.py` finds a legal grip) yet are unnatural to switch at full rock/funk tempo compared to Master's 2–3 note triads/dyads.
  - **Proposed fix:** Flag rapid (`<= 0.5` qtr at `>= 150 BPM`) 4–5 note non-barre chord changes whose non-root extension tones duplicate simultaneous Piano/Synth notes (`T5–T7`) at low guitar CQT dominance, simplifying to the core 3-note guitar triad/power chord or Master's cleaner voicing.

---

## B. Minor Ergonomics & Articulation Polish (`fretboard.py` / `refine.py`)

- [ ] **2. Expressive bend subtypes (bend-and-release, pre-bend)** *(Low impact / High effort — defer until articulation model available)*
  - **Proposed fix:** Support rise-then-fall GP8 bend-and-release curves without relaxing our YIN stability and neighbor-ring-out false-positive guards.

---

## C. Workflow Automation & Product Roadmap

- [ ] **3. Automated stem separation (`StemSeparator` + Music.ai API)** *(High workflow impact / Medium effort)*
  - **Goal:** Replace manual Moises WAV exports with a pluggable `StemSeparator` interface backed by Music.ai API (`Guitar Parts` module: `solo_guitars`, `rhythm_guitars`, `bass`, `drums` at ~`$0.10/min`).

- [ ] **4. Optional zero-click Unlisted YouTube upload (YouTube Data API v3)** *(Medium impact / Medium effort)*
  - **Goal:** Add optional OAuth 2.0 `videos.insert` (`privacyStatus="unlisted"`, `selfDeclaredMadeForKids=False`) to `triage` / `prep-stems` so the `1–2` recommended `.mp4` stems upload automatically without opening YouTube Studio.

- [ ] **5. Standalone polyphonic AMT (remove YouTube + Songsterr AI hop)** *(High long-term SaaS impact / High effort)*
  - **Goal:** For a public standalone product, replace the YouTube → Songsterr AI step with direct stem-specific polyphonic AMT (Klangio API or self-hosted TART / EGDB electric-guitar transformers + dedicated Bass/Drum AMT) feeding directly into `ai-tab-refiner` + `songsterr-runner`.

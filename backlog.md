# `ai-tab-refiner` — Engineering Backlog

*Last updated: 2026-12-16*

Prioritized list of real musical-accuracy gaps and productization items across our benchmark tabs (*Triangle*, *Mosquito Valley Part I*, *Madhuvan*, and *Random Company*). Low-ROI or counterproductive ideas (penalizing mid-neck open-string pivots, stripping sibling bleed context on solo WAVs, 16th-note Basic Pitch fills) have been pruned; regenerating existing `workspace/*-assembled.gp` tabs happens automatically on every engine upgrade.

---

## A. Musical Accuracy & Playability (High Guitar-Player Impact)

- [ ] **1. Single-guitar track continuity during 1-guitar + keys sections (prevent Lead ↔ Rhythm ping-pong)** *(High impact / Medium effort)*
  - **Problem:** In bands where the second player switches between guitar and keys (e.g., Goose on *Madhuvan*, Aqueous on *Random Company*), sections with only **one** active guitar often get split arbitrarily by Moises across `Lead Guitars` and `Rhythm Guitars`, making a single continuous riff jump back and forth between `Track 0` and `Track 1` mid-phrase.
  - **Proposed fix:** Detect 1-guitar + keys sections (bars where `Lead` and `Rhythm` are mutually exclusive / non-overlapping across a multi-bar phrase while Piano/Keys is active) and consolidate contiguous single-guitar phrases onto one consistent guitar track instead of ping-ponging across tracks.

- [ ] **2. Fast-strum keyboard-bleed chord de-cluttering** *(Medium impact / Medium effort)*
  - **Problem:** When piano/organ extensions bleed into `rhythm.wav`, Songsterr AI occasionally stacks 4–5 note close-voiced keyboard clusters into fast `160–176 BPM` 8th-note strums that technically fit a 4-fret span (`fretboard.py` finds a legal grip) yet are unnatural to switch at full rock/funk tempo compared to Master's 2–3 note triads/dyads.
  - **Proposed fix:** Flag rapid (`<= 0.5` qtr at `>= 150 BPM`) 4–5 note non-barre chord changes whose non-root extension tones duplicate simultaneous Piano/Synth notes (`T5–T7`) at low guitar CQT dominance, simplifying to the core 3-note guitar triad/power chord or Master's cleaner voicing.

- [ ] **3. Independent Lead vs. Rhythm `--select-best` override** *(Low–Medium impact / Low effort)*
  - **Problem:** `Guitars [0, 1]` are evaluated as a pair so Lead and Rhythm stay complementary, which works when both stems beat Master, but lacks a per-track escape hatch if a future Moises separation botches one guitar stem while nailing the other.
  - **Proposed fix:** Keep paired selection as default, adding an automatic per-track override when one guitar stem beats Master by `>= +0.03` while the other trails Master by `>= -0.03` (guarded by a cross-track pitch/onset duplication check).

---

## B. Minor Ergonomics & Articulation Polish (`fretboard.py` / `refine.py`)

- [ ] **4. Multi-note dyad/chord slide & HOPO string-locking** *(Low impact / Low effort)*
  - **Proposed fix:** Extend `hopo_slide_string_change_penalty` (`8.0`) from single-note beats (`len == 1`) to articulated note pairs (`hopo_origin -> hopo_destination` and connected `slide_flags`) inside double-stops and chords.

- [ ] **5. Dedicated 34"-scale Bass `FretboardWeights` preset** *(Low impact / Low effort)*
  - **Proposed fix:** Auto-select a bass profile (`high_neck_start_fret = 5.0`, slightly tighter low-fret `1–4` stretch cost) when `track.instrument_type` / tuning indicates bass.

- [ ] **6. Expressive bend subtypes (bend-and-release, pre-bend)** *(Low impact / High effort — defer until articulation model available)*
  - **Proposed fix:** Support rise-then-fall GP8 bend-and-release curves without relaxing our YIN stability and neighbor-ring-out false-positive guards.

---

## C. Workflow Automation & Product Roadmap

- [ ] **7. Automated stem separation (`StemSeparator` + Music.ai API)** *(High workflow impact / Medium effort)*
  - **Goal:** Replace manual Moises WAV exports with a pluggable `StemSeparator` interface backed by Music.ai API (`Guitar Parts` module: `solo_guitars`, `rhythm_guitars`, `bass`, `drums` at ~`$0.10/min`).

- [ ] **8. Optional zero-click Unlisted YouTube upload (YouTube Data API v3)** *(Medium impact / Medium effort)*
  - **Goal:** Add optional OAuth 2.0 `videos.insert` (`privacyStatus="unlisted"`, `selfDeclaredMadeForKids=False`) to `prep-stems` for personal power-user runs without manual YouTube Studio uploads.

- [ ] **9. Standalone polyphonic AMT (remove YouTube + Songsterr AI hop)** *(High long-term SaaS impact / High effort)*
  - **Goal:** For a public standalone product, replace the YouTube → Songsterr AI step with direct stem-specific polyphonic AMT (Klangio API or self-hosted TART / EGDB electric-guitar transformers + dedicated Bass/Drum AMT) feeding directly into `ai-tab-refiner` + `songsterr-runner`.

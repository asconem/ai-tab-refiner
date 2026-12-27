"""Command-line interface for ai-tab-refiner (`inspect`, `optimize`, `audit`)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, List, Optional, Sequence
import zipfile

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from ai_tab_refiner.ears import (
    audit_tab_against_audio,
    extract_youtube_video_id,
    fetch_youtube_audio,
    parse_track_indices,
)
from ai_tab_refiner.fretboard import (
    TrackErgonomicsReport,
    TrackRetuneReport,
    Voicing,
    analyze_tracks_ergonomics,
    apply_track_tuning_overrides,
    optimize_tracks,
)
from ai_tab_refiner.gp_io import GPDocument, format_tuning, tuning_label_for_pitches
from ai_tab_refiner.merge import (
    TrackMergeSpec,
    condense_guitar_layers,
    consolidate_single_guitar_keys_phrases,
    evaluate_stem_credit_triage,
    merge_stem_tracks,
    parse_append_spec,
    parse_replace_spec,
    reconcile_combined_guitar_stem_tracks,
    recover_empty_bars_from_master,
    restore_track_from_master,
    score_audit_report,
    select_best_guitar_sources,
    strip_silent_stem_drum_bleed,
    unscramble_master_guitars_with_stems,
)
from ai_tab_refiner.refine import (
    RefineConfig,
    refine_track_against_audio,
    write_refine_diff_markdown,
)
from ai_tab_refiner.report import format_timestamp, write_html_report, write_markdown_report
from ai_tab_refiner.stems import (
    YouTubeStemUploader,
    YouTubeUploadResult,
    _classify_part_name,
    authorize_youtube_loopback,
    cleanup_moises_stems_dir,
    cleanup_workspace,
    create_stem_separator,
    derive_song_slug,
    has_existing_separated_stems,
    load_youtube_client_credentials,
    prep_moises_stems,
    relocate_workspace_master_gp,
    sync_manifest_track_tunings,
    upload_stem_mp4s_for_dir,
    wrap_audio_to_youtube_mp4,
)
from ai_tab_refiner.sync_bridge import generate_sync_map_with_songsterr_runner

def _load_local_dotenv() -> None:
    """Auto-load key=value pairs from a local .env file if present."""
    for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
        if not candidate.is_file():
            continue
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
        break


_load_local_dotenv()

app = typer.Typer(
    name="ai-tab-refiner",
    help="Audio-grounded post-processor ('closer') for Songsterr AI .gp exports.",
    no_args_is_help=True,
)
console = Console()


def _fmt_voicing(voicing: Voicing) -> str:
    return "(" + ", ".join(f"s{s}:f{f}" for s, f in voicing) + ")"


def _print_ergonomics_table(ergo_reports: List[TrackErgonomicsReport]) -> None:
    """Render the hardened per-track fretboard ergonomics & structural defect table."""
    if not ergo_reports:
        return
    etable = Table(title="Fretboard Ergonomics & Structural Analysis", show_lines=False)
    etable.add_column("Idx", justify="right", style="bold cyan")
    etable.add_column("Track", style="bold")
    etable.add_column("Defects", justify="right")
    etable.add_column("OpenBend", justify="right")
    etable.add_column("Wide", justify="right")
    etable.add_column("MultiSkip", justify="right")
    etable.add_column("DyadSkip", justify="right")
    etable.add_column("Inverted", justify="right")
    etable.add_column("OpenHigh", justify="right")
    etable.add_column("HiWound", justify="right")
    etable.add_column("Legato/Tie", justify="right")
    etable.add_column("PosDrift", justify="right")
    etable.add_column("Jumps>=7f", justify="right", style="dim")
    etable.add_column("Travel", justify="right", style="cyan")
    for er in ergo_reports:
        d_cnt = er.hard_defect_count
        d_lbl = f"[bold green]{d_cnt}[/bold green]" if d_cnt == 0 else f"[bold yellow]{d_cnt}[/bold yellow]"
        leg_tie = len(er.broken_legato_transitions) + len(er.broken_ties) + len(er.tuning_midi_violations)
        etable.add_row(
            str(er.track_idx),
            er.track_name,
            d_lbl,
            str(len(er.open_string_bends)),
            str(len(er.wide_span_chords)),
            str(len(er.multi_string_skip_chords) + len(er.split_block_chords)),
            str(len(er.close_dyad_skips)),
            str(len(er.inverted_reach_chords)),
            str(len(er.open_high_clashes)),
            str(len(er.high_wound_chords)),
            str(leg_tie),
            str(len(er.unison_position_drifts)),
            str(len(er.large_shifts)),
            f"{er.total_fret_travel:.1f}",
        )
    console.print(etable)


@app.command()
def inspect(
    gp_file: Path = typer.Argument(..., exists=True, readable=True, help="Path to input .gp file."),
    ergonomics: bool = typer.Option(
        False,
        "--ergonomics",
        "-e",
        help="Run hardened fretboard ergonomics & structural defect analysis across all fretted tracks.",
    ),
) -> None:
    """Inspect tracks, tunings, note counts, tempo metadata, and optional fretboard ergonomics in a .gp file."""
    doc = GPDocument.load(gp_file)
    tracks = doc.list_tracks()
    tempos = doc.get_tempo_automations()

    tempo_summary = (
        ", ".join(f"bar {t.bar_index + 1}: {t.bpm:g} BPM" for t in tempos)
        if tempos
        else "None"
    )
    console.print(
        Panel(
            f"[bold]{gp_file.name}[/bold]\n"
            f"Bars: [cyan]{doc.num_bars}[/cyan]  |  "
            f"Companion files: [cyan]{len(doc.companion_files)}[/cyan]  |  "
            f"Tempos: [cyan]{tempo_summary}[/cyan]",
            title="GP Document",
            expand=False,
        )
    )

    table = Table(title="Tracks", show_lines=False)
    table.add_column("Idx", justify="right", style="bold cyan")
    table.add_column("Name", style="bold")
    table.add_column("Instrument")
    table.add_column("Tuning (Low -> High)")
    table.add_column("Capo", justify="right")
    table.add_column("Notes", justify="right", style="green")
    table.add_column("Unique IDs", justify="right", style="dim")

    for tr in tracks:
        tuning_label = format_tuning(tr.tuning)
        if tr.is_fretted:
            preset_lbl = tuning_label_for_pitches(tr.tuning)
            preset_tag = f" [bold yellow][{preset_lbl}][/bold yellow]" if (preset_lbl and preset_lbl != "Standard") else ""
            tuning_label = f"{tuning_label}{preset_tag} ({' '.join(str(p) for p in tr.tuning)})"
        capo_label = f"[bold yellow]Capo {tr.capo}[/bold yellow]" if (tr.is_fretted and tr.capo > 0) else str(tr.capo)
        table.add_row(
            str(tr.track_index),
            tr.name,
            tr.instrument_name or tr.instrument_type,
            tuning_label,
            capo_label,
            str(tr.note_count),
            str(tr.unique_note_count),
        )

    console.print(table)

    if ergonomics:
        _print_ergonomics_table(analyze_tracks_ergonomics(doc))


@app.command()
def optimize(
    gp_file: Path = typer.Argument(..., exists=True, readable=True, help="Path to input .gp file."),
    tracks: Optional[str] = typer.Option(
        None,
        "--tracks",
        "--track",
        "-t",
        help="0-based track index or comma-separated list (e.g. '0' or '0,1,2').",
    ),
    all_fretted: bool = typer.Option(
        False,
        "--all-fretted",
        help="Optimize all fretted guitar/bass tracks automatically (skips drums and vocals).",
    ),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output .gp file path."),
    max_fret: int = typer.Option(22, "--max-fret", help="Maximum playable fret for candidate voicings."),
    max_span: int = typer.Option(4, "--max-span", help="Maximum non-open chord fret span."),
    auto_unhalve: bool = typer.Option(
        True,
        "--auto-unhalve/--no-auto-unhalve",
        help="Automatically detect half-time AI tempo-octave errors (e.g. 88->176 BPM) via drum snare backbeats and expand the bar grid.",
    ),
    track_tuning: Optional[List[str]] = typer.Option(
        None,
        "--track-tuning",
        help="Explicit per-track tuning/capo override (repeatable, e.g. 'rhythm:double-drop-d+capo2' or '1:38,45,50,55,59,62:2').",
    ),
    top: int = typer.Option(10, "--top", help="Number of biggest fret-jump reductions to display per track."),
) -> None:
    """Optimize fretboard fingerings with Viterbi DP while keeping MIDI pitches 100% unchanged."""
    if not all_fretted and tracks is None and not track_tuning:
        console.print("[bold red]Error:[/bold red] Specify --tracks <idx[,idx...]> or --all-fretted.")
        raise typer.Exit(code=1)

    doc = GPDocument.load(gp_file)
    unhalve_info = doc.auto_unhalve_halftime_grid() if auto_unhalve else None
    if all_fretted or (tracks is None and track_tuning):
        track_indices = [t.track_index for t in doc.list_tracks() if t.is_fretted]
        if not track_indices:
            console.print("[bold red]Error:[/bold red] No fretted guitar/bass tracks found in file.")
            raise typer.Exit(code=1)
    else:
        assert tracks is not None
        try:
            track_indices = parse_track_indices(tracks)
        except ValueError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)

    retune_reports: list[TrackRetuneReport] = []
    try:
        if track_tuning:
            retune_reports = apply_track_tuning_overrides(
                doc, track_tuning, max_fret=max_fret, max_span=max_span, optimize_after=False
            )
        ergo_before = analyze_tracks_ergonomics(doc, track_indices, max_fret=max_fret, max_span=max_span)
        results = optimize_tracks(
            doc,
            track_indices,
            max_fret=max_fret,
            max_span=max_span,
            apply=True,
        )
        ergo_after = analyze_tracks_ergonomics(doc, track_indices, max_fret=max_fret, max_span=max_span)
    except (IndexError, ValueError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    out_path = out if out is not None else gp_file.with_name(f"{gp_file.stem}-optimized{gp_file.suffix}")
    doc.save(out_path)

    total_notes = sum(r.total_notes for r in results)
    total_relocated = sum(r.relocated_notes for r in results)
    total_before = sum(r.total_fret_travel_before for r in results)
    total_after = sum(r.total_fret_travel_after for r in results)
    defects_before = sum(er.hard_defect_count for er in ergo_before)
    defects_after = sum(er.hard_defect_count for er in ergo_after)
    travel_delta = total_before - total_after
    travel_pct = (100.0 * travel_delta / total_before) if total_before > 0 else 0.0
    reloc_pct = (100.0 * total_relocated / total_notes) if total_notes else 0.0

    summary_lines = [
        f"Tracks optimized: [bold cyan]{', '.join(str(r.track_idx) for r in results)}[/bold cyan]",
        f"Total relocated notes: [bold green]{total_relocated}[/bold green] / {total_notes} ({reloc_pct:.1f}%)",
        f"Total fret travel: [yellow]{total_before:.1f}[/yellow] -> "
        f"[bold green]{total_after:.1f}[/bold green] (-{travel_delta:.1f} frets, -{travel_pct:.1f}%)",
        f"Ergonomic defects: [yellow]{defects_before}[/yellow] -> [bold green]{defects_after}[/bold green]",
    ]
    if unhalve_info is not None:
        ob, nb, tcs = unhalve_info
        bpm_lbl = ", ".join(f"{o:g}->{n:g} BPM" for o, n in tcs[:3])
        summary_lines.append(f"Half-time fix: [bold green]{ob} -> {nb} bars[/bold green] ({bpm_lbl})")
    if retune_reports:
        rt_lbl = " | ".join(
            f"T{rr.track_idx} ({rr.track_name}) -> {rr.label}"
            + (f" + Capo {rr.capo}" if rr.capo > 0 else "")
            + (f" ({rr.adapted_chord_beats} chord beat(s) adapted)" if rr.adapted_chord_beats else "")
            for rr in retune_reports
        )
        summary_lines.append(f"Track tunings: [bold yellow]{rt_lbl}[/bold yellow]")
    summary_lines.append(f"Saved: [cyan]{out_path}[/cyan]")
    console.print(Panel("\n".join(summary_lines), title="Fretboard Optimization Complete", expand=False))

    if len(results) > 1:
        overview = Table(title="Per-Track Summary")
        overview.add_column("Idx", justify="right", style="cyan")
        overview.add_column("Track", style="bold")
        overview.add_column("Relocated", justify="right", style="green")
        overview.add_column("Travel Before", justify="right", style="yellow")
        overview.add_column("Travel After", justify="right", style="green")
        overview.add_column("Saved", justify="right", style="bold green")

        for r in results:
            rp = (100.0 * r.relocated_notes / r.total_notes) if r.total_notes else 0.0
            td = r.total_fret_travel_before - r.total_fret_travel_after
            tp = (100.0 * td / r.total_fret_travel_before) if r.total_fret_travel_before > 0 else 0.0
            overview.add_row(
                str(r.track_idx),
                r.track_name,
                f"{r.relocated_notes}/{r.total_notes} ({rp:.1f}%)",
                f"{r.total_fret_travel_before:.1f}",
                f"{r.total_fret_travel_after:.1f}",
                f"-{td:.1f} (-{tp:.1f}%)",
            )
        console.print(overview)

    for result in results:
        if not result.biggest_jump_reductions:
            continue
        shown = min(top if len(results) == 1 else min(top, 5), len(result.biggest_jump_reductions))
        table = Table(
            title=f"Track {result.track_idx} ({result.track_name}) — Top {shown} Fret-Jump Reductions"
        )
        table.add_column("Bars (1-based)", style="cyan")
        table.add_column("Before (s:f)")
        table.add_column("After (s:f)", style="green")
        table.add_column("Jump Before", justify="right", style="yellow")
        table.add_column("Jump After", justify="right", style="green")
        table.add_column("Saved", justify="right", style="bold green")

        for jr in result.biggest_jump_reductions[:shown]:
            bars_lbl = (
                f"Bar {jr.bar_from + 1}"
                if jr.bar_from == jr.bar_to
                else f"Bar {jr.bar_from + 1} -> {jr.bar_to + 1}"
            )
            table.add_row(
                bars_lbl,
                f"{_fmt_voicing(jr.before_from)} -> {_fmt_voicing(jr.before_to)}",
                f"{_fmt_voicing(jr.after_from)} -> {_fmt_voicing(jr.after_to)}",
                f"{jr.jump_before:.1f}",
                f"{jr.jump_after:.1f}",
                f"-{jr.reduction:.1f}",
            )
        console.print(table)


@app.command()
def audit(
    gp_file: Path = typer.Argument(..., exists=True, readable=True, help="Path to input .gp file."),
    audio_file: Optional[Path] = typer.Argument(
        None, exists=True, readable=True, help="Path to local song audio file (optional if --youtube is given)."
    ),
    tracks: str = typer.Option(
        ...,
        "--tracks",
        "--track",
        "-t",
        help="0-based track index or comma-separated list (e.g. '0' or '0,1' for Lead+Rhythm union).",
    ),
    youtube: Optional[str] = typer.Option(
        None, "--youtube", "-y", help="YouTube URL or video ID to download audio from."
    ),
    stem_wav: Optional[Path] = typer.Option(
        None,
        "--stem-wav",
        exists=True,
        readable=True,
        help="Optional pre-isolated solo stem WAV (e.g. from Moises) to audit directly without Demucs.",
    ),
    sync_map: Optional[Path] = typer.Option(
        None, "--sync-map", help="Optional songsterr-runner sync_map.json path."
    ),
    songsterr_runner: Optional[Path] = typer.Option(
        None,
        "--songsterr-runner",
        help="Path to local songsterr-runner repo to auto-generate sync_map.json.",
    ),
    bpm: Optional[float] = typer.Option(
        None, "--bpm", help="Fallback constant BPM if --sync-map and --songsterr-runner are omitted."
    ),
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache/report directory."),
    report_html: Optional[Path] = typer.Option(
        None, "--report-html", help="Optional output path for interactive HTML review report."
    ),
    report_md: Optional[Path] = typer.Option(
        None, "--report-md", help="Optional output path for Markdown review report."
    ),
    no_reports: bool = typer.Option(
        False, "--no-reports", help="Skip generating HTML and Markdown review reports."
    ),
    top: int = typer.Option(15, "--top", help="Number of flagged bars to print."),
) -> None:
    """Audit one or more GP tracks bar-by-bar against isolated guitar stem audio."""
    try:
        track_indices = parse_track_indices(tracks)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if audio_file is None and youtube is None and stem_wav is None:
        console.print("[bold red]Error:[/bold red] Provide <audio_file>, --youtube <url>, or --stem-wav <wav>.")
        raise typer.Exit(code=1)

    yt_video_id: Optional[str] = None
    if youtube is not None:
        try:
            yt_video_id = extract_youtube_video_id(youtube)
        except ValueError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)

    resolved_audio = audio_file
    if resolved_audio is None and youtube is not None:
        console.print(f"[cyan]Fetching YouTube audio:[/cyan] {youtube}")
        try:
            resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
        except Exception as exc:
            console.print(f"[bold red]Error fetching YouTube audio:[/bold red] {exc}")
            raise typer.Exit(code=1)
        console.print(f"[green]Audio cached:[/green] {resolved_audio}")

    align_audio = resolved_audio or stem_wav
    resolved_sync_map = sync_map
    if resolved_sync_map is None and songsterr_runner is not None and align_audio is not None:
        console.print("[cyan]Running songsterr-runner alignment engine...[/cyan]")
        try:
            resolved_sync_map, meta = generate_sync_map_with_songsterr_runner(
                gp_file,
                align_audio,
                songsterr_runner,
                cache_dir=cache_dir,
            )
            console.print(
                f"[green]sync_map.json ready:[/green] {resolved_sync_map} "
                f"(tempoRatio={meta.get('tempo_ratio')}, shift={meta.get('semitone_shift')} st, "
                f"confidence={meta.get('confidence')}, margin={meta.get('similarity_margin')})"
            )
        except Exception as exc:
            console.print(f"[bold red]Error generating sync_map.json:[/bold red] {exc}")
            raise typer.Exit(code=1)

    doc = GPDocument.load(gp_file)
    try:
        report = audit_tab_against_audio(
            doc,
            resolved_audio,
            track_indices,
            cache_dir=cache_dir,
            sync_map_path=resolved_sync_map,
            default_bpm=bpm,
            youtube_video_id=yt_video_id,
            stem_wav=stem_wav,
        )
    except (FileNotFoundError, RuntimeError, ValueError, IndexError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    track_slug = (
        f"track{track_indices[0]}"
        if len(track_indices) == 1
        else "tracks" + "-".join(str(i) for i in track_indices)
    )
    report_path = cache_dir / f"{gp_file.stem}_{track_slug}_audit.json"
    report.save_json(report_path)

    saved_lines = [f"JSON report: [cyan]{report_path}[/cyan]"]
    if not no_reports:
        html_out = report_html or (cache_dir / f"{gp_file.stem}_{track_slug}_report.html")
        md_out = report_md or (cache_dir / f"{gp_file.stem}_{track_slug}_report.md")
        write_html_report(report, html_out)
        write_markdown_report(report, md_out)
        saved_lines.append(f"HTML report: [cyan]{html_out}[/cyan]")
        saved_lines.append(f"MD report:   [cyan]{md_out}[/cyan]")

    flags_str = ", ".join(f"{k}={v}" for k, v in sorted(report.flag_counts.items())) or "none"
    chroma_vals = [b.chroma_sim for b in report.bars if b.chroma_sim is not None]
    mean_chroma_str = (
        f"  |  Mean CQT chroma sim: [bold]{sum(chroma_vals) / len(chroma_vals):.3f}[/bold]"
        if chroma_vals
        else ""
    )
    strong_count = sum(
        1
        for b in report.bars
        if (b.chroma_sim if b.chroma_sim is not None else b.jaccard) >= 0.72 and not b.is_flagged
    )
    tracks_lbl = ", ".join(str(i) for i in report.track_indices)
    console.print(
        Panel(
            f"Tracks [bold cyan]{tracks_lbl}[/bold cyan]: [bold]{report.track_name}[/bold]\n"
            f"Sync source: [cyan]{report.sync_source}[/cyan]\n"
            f"Mean pitch-class Jaccard: [bold]{report.mean_jaccard:.3f}[/bold]{mean_chroma_str} "
            f"(strong: [green]{strong_count}/{report.num_bars}[/green])\n"
            f"Flagged bars: [yellow]{report.flagged_count}[/yellow] / {report.num_bars} ({flags_str})\n"
            + "\n".join(saved_lines),
            title="Audio Audit Summary",
            expand=False,
        )
    )

    flagged = [b for b in report.bars if b.is_flagged]
    flagged.sort(key=lambda b: (b.chroma_sim if b.chroma_sim is not None else b.jaccard, b.bar_index))
    if flagged:
        table = Table(title=f"Top {min(top, len(flagged))} Flagged Bars")
        table.add_column("Bar", justify="right", style="cyan")
        table.add_column("Time", justify="right")
        table.add_column("Chroma", justify="right", style="yellow")
        table.add_column("dB", justify="right", style="dim")
        table.add_column("Tab PCs")
        table.add_column("Audio PCs")
        table.add_column("Flags", style="bold red")

        for b in flagged[:top]:
            score_val = b.chroma_sim if b.chroma_sim is not None else b.jaccard
            db_lbl = f"{b.guitar_db:.1f}" if b.guitar_db is not None else "-"
            table.add_row(
                str(b.bar_index + 1),
                f"{format_timestamp(b.start_sec)}-{format_timestamp(b.end_sec)}",
                f"{score_val:.2f}",
                db_lbl,
                " ".join(b.tab_pitch_classes) or "-",
                " ".join(b.audio_pitch_classes) or "-",
                ", ".join(b.flags),
            )
        console.print(table)


@app.command()
def refine(
    gp_file: Path = typer.Argument(..., exists=True, readable=True, help="Path to input .gp file."),
    audio_file: Optional[Path] = typer.Argument(
        None, exists=True, readable=True, help="Path to local song audio file (optional if --youtube is given)."
    ),
    track: int = typer.Option(..., "--track", "-t", help="0-based target track index to refine."),
    context_tracks: Optional[str] = typer.Option(
        None,
        "--context-tracks",
        help="Comma-separated sibling guitar track indices (e.g. '0,1') to prevent cross-guitar confusion.",
    ),
    youtube: Optional[str] = typer.Option(
        None, "--youtube", "-y", help="YouTube URL or video ID to download audio from."
    ),
    stem_wav: Optional[Path] = typer.Option(
        None,
        "--stem-wav",
        exists=True,
        readable=True,
        help="Optional pre-isolated solo stem WAV (e.g. from Moises) to refine directly without Demucs.",
    ),
    sync_map: Optional[Path] = typer.Option(
        None, "--sync-map", help="Optional songsterr-runner sync_map.json path."
    ),
    songsterr_runner: Optional[Path] = typer.Option(
        None,
        "--songsterr-runner",
        help="Path to local songsterr-runner repo to auto-generate sync_map.json.",
    ),
    bpm: Optional[float] = typer.Option(
        None, "--bpm", help="Fallback constant BPM if --sync-map and --songsterr-runner are omitted."
    ),
    apply: bool = typer.Option(
        False, "--apply", help="Apply proposed fixes and save a new .gp file (default: dry-run proposal only)."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output .gp path when --apply is set (default: <stem>-refined.gp)."
    ),
    min_pitch_conf: float = typer.Option(0.62, "--min-pitch-conf", help="Min Basic Pitch confidence for pitch fixes."),
    min_fill_conf: float = typer.Option(0.50, "--min-fill-conf", help="Min Basic Pitch confidence for empty-bar fills."),
    no_pitch: bool = typer.Option(False, "--no-pitch", help="Disable pitch correction pass."),
    no_ghost: bool = typer.Option(False, "--no-ghost", help="Disable ghost-note deletion pass."),
    no_declutter: bool = typer.Option(
        False,
        "--no-declutter",
        help="Disable fast-strum keyboard-bleed chord de-cluttering pass.",
    ),
    no_bends: bool = typer.Option(False, "--no-bends", help="Disable waveform bend insertion pass."),
    no_fills: bool = typer.Option(False, "--no-fills", help="Disable empty-bar fill pass."),
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache/report directory."),
    top: int = typer.Option(25, "--top", help="Maximum number of changes to display in terminal table."),
) -> None:
    """Propose or apply audio-grounded musical fixes and log a bar-by-bar diff report."""
    if audio_file is None and youtube is None and stem_wav is None:
        console.print("[bold red]Error:[/bold red] Provide <audio_file>, --youtube <url>, or --stem-wav <wav>.")
        raise typer.Exit(code=1)

    ctx_list: Optional[list[int]] = None
    if context_tracks is not None:
        try:
            ctx_list = parse_track_indices(context_tracks)
        except ValueError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)

    yt_video_id: Optional[str] = None
    if youtube is not None:
        try:
            yt_video_id = extract_youtube_video_id(youtube)
        except ValueError as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(code=1)

    resolved_audio = audio_file
    if resolved_audio is None and youtube is not None:
        console.print(f"[cyan]Fetching YouTube audio:[/cyan] {youtube}")
        try:
            resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
        except Exception as exc:
            console.print(f"[bold red]Error fetching YouTube audio:[/bold red] {exc}")
            raise typer.Exit(code=1)

    align_audio = resolved_audio or stem_wav
    resolved_sync_map = sync_map
    if resolved_sync_map is None and songsterr_runner is not None and align_audio is not None:
        try:
            resolved_sync_map, _ = generate_sync_map_with_songsterr_runner(
                gp_file,
                align_audio,
                songsterr_runner,
                cache_dir=cache_dir,
            )
        except Exception as exc:
            console.print(f"[bold red]Error generating sync_map.json:[/bold red] {exc}")
            raise typer.Exit(code=1)

    cfg = RefineConfig(
        enable_pitch_correction=not no_pitch,
        enable_ghost_deletion=not no_ghost,
        enable_chord_declutter=not no_declutter,
        enable_bend_insertion=not no_bends,
        enable_bar_fills=not no_fills,
        min_pitch_confidence=min_pitch_conf,
        min_fill_confidence=min_fill_conf,
    )

    doc = GPDocument.load(gp_file)
    try:
        result = refine_track_against_audio(
            doc,
            resolved_audio,
            track,
            context_tracks=ctx_list,
            cache_dir=cache_dir,
            sync_map_path=resolved_sync_map,
            default_bpm=bpm,
            config=cfg,
            apply=apply,
            youtube_video_id=yt_video_id,
            stem_wav=stem_wav,
        )
    except (FileNotFoundError, RuntimeError, ValueError, IndexError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    saved_gp_line = ""
    if apply:
        out_path = out if out is not None else gp_file.with_name(f"{gp_file.stem}-refined{gp_file.suffix}")
        doc.save(out_path)
        saved_gp_line = f"\nSaved refined GP: [bold green]{out_path}[/bold green]"

    diff_json = cache_dir / f"{gp_file.stem}_track{track}_refine_diff.json"
    diff_md = cache_dir / f"{gp_file.stem}_track{track}_refine_diff.md"
    result.save_json(diff_json)
    write_refine_diff_markdown(result, diff_md)

    mode_lbl = "[bold green]APPLIED[/bold green]" if apply else "[bold yellow]DRY-RUN PROPOSAL[/bold yellow]"
    counts_str = ", ".join(f"{k}={v}" for k, v in sorted(result.change_counts.items())) or "none"
    console.print(
        Panel(
            f"Mode: {mode_lbl}\n"
            f"Target track [bold cyan]{result.target_track}[/bold cyan]: [bold]{result.target_track_name}[/bold] "
            f"(context tracks: {', '.join(str(i) for i in result.context_tracks)})\n"
            f"Total changes: [bold]{len(result.changes)}[/bold] ({counts_str})\n"
            f"Diff JSON: [cyan]{diff_json}[/cyan]\n"
            f"Diff MD:   [cyan]{diff_md}[/cyan]"
            f"{saved_gp_line}",
            title="Audio-Grounded Refinement",
            expand=False,
        )
    )

    if result.changes:
        table = Table(title=f"Top {min(top, len(result.changes))} Bar-by-Bar Diff Entries")
        table.add_column("Bar", justify="right", style="cyan")
        table.add_column("Time", justify="right")
        table.add_column("Kind", style="magenta")
        table.add_column("Before", style="yellow")
        table.add_column("After", style="green")
        table.add_column("Conf", justify="right")
        table.add_column("Evidence")

        for ch in result.changes[:top]:
            table.add_row(
                str(ch.bar_index + 1),
                format_timestamp(ch.timestamp_sec),
                ch.kind,
                ch.before,
                ch.after,
                f"{ch.confidence:.2f}",
                ch.evidence,
            )
        console.print(table)


@app.command("prep-stems")
def prep_stems(
    stems_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Directory containing Moises stems or pre-mixed drum-anchored audio."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output directory for mixes, YouTube MP4s, and stems_manifest.json."
    ),
    drums: Optional[Path] = typer.Option(
        None, "--drums", exists=True, readable=True, help="Explicit drums stem path (auto-detected if omitted)."
    ),
    drums_db: float = typer.Option(-6.0, "--drums-db", help="Drums gain in dB when mixing solo stems with drums."),
    skip_mp4: bool = typer.Option(False, "--skip-mp4", help="Generate WAV mixes only (skip YouTube MP4 rendering)."),
    upload_youtube: bool = typer.Option(
        False,
        "--upload-youtube/--no-upload-youtube",
        help="Automatically upload generated fretted stem .mp4s to YouTube as Unlisted (`selfDeclaredMadeForKids=False`).",
    ),
    youtube_client_secrets: Optional[Path] = typer.Option(
        None,
        "--youtube-client-secrets",
        envvar="YOUTUBE_CLIENT_SECRETS",
        help="Google Cloud Desktop OAuth 2.0 client_secret.json path.",
    ),
    youtube_token_cache: Optional[Path] = typer.Option(
        None,
        "--youtube-token-cache",
        envvar="YOUTUBE_TOKEN_CACHE",
        help="Cached YouTube OAuth token JSON path (default: .cache/youtube_oauth_token.json).",
    ),
    force_upload: bool = typer.Option(
        False,
        "--force-upload",
        help="Force YouTube upload even if an identical MP4 SHA-256 was already uploaded.",
    ),
) -> None:
    """Mix Moises stems with drums (or wrap pre-mixed files) into compact YouTube-ready MP4s."""
    try:
        manifest = prep_moises_stems(
            stems_dir,
            output_dir=out,
            drums_gain_db=drums_db,
            drums_path=drums,
            skip_mp4=skip_mp4,
        )
    except Exception as exc:
        console.print(f"[bold red]Error preparing stems:[/bold red] {exc}")
        raise typer.Exit(code=1)

    yt_results: dict[str, YouTubeUploadResult] = {}
    if upload_youtube and not skip_mp4:
        mp4_targets = {
            a.part.lower(): a.youtube_mp4
            for a in manifest.assets
            if a.youtube_mp4 and a.part.lower() in {"lead", "rhythm", "guitar", "bass"}
        }
        if mp4_targets:
            try:
                uploader = YouTubeStemUploader(
                    client_secrets_path=youtube_client_secrets,
                    token_cache_path=youtube_token_cache,
                )
                yt_results = upload_stem_mp4s_for_dir(
                    stems_dir,
                    mp4_targets,
                    uploader=uploader,
                    privacy_status="unlisted",
                    force=force_upload,
                )
            except Exception as exc:
                console.print(f"[bold red]Error uploading stem MP4s to YouTube:[/bold red] {exc}")
                raise typer.Exit(code=1)

    console.print(
        Panel(
            f"Prepared [bold green]{len(manifest.assets)}[/bold green] stem asset(s)\n"
            f"Drums anchor: [cyan]{manifest.drums_wav or '(pre-mixed / none)'}[/cyan] ({manifest.drums_gain_db:+.1f} dB)\n"
            f"Manifest: [cyan]{Path(manifest.output_dir) / 'stems_manifest.json'}[/cyan]",
            title="Moises Stem Prep Complete",
            expand=False,
        )
    )

    table = Table(title="Ready for Unlisted YouTube Upload -> Songsterr AI")
    table.add_column("Part", style="bold cyan")
    table.add_column("Dur (s)", justify="right")
    table.add_column("Anchored?")
    table.add_column("YouTube MP4 / URL", style="green")
    table.add_column("Solo WAV (for audit/refine)", style="dim")

    for a in manifest.assets:
        up = yt_results.get(a.part.lower())
        yt_cell = f"{up.url} ({'cached' if up.cached else 'uploaded'})" if up else (a.youtube_mp4 or "-")
        table.add_row(
            a.part,
            f"{a.duration_sec:.1f}",
            "yes" if a.drum_anchored else "no",
            yt_cell,
            a.solo_wav or "-",
        )
    console.print(table)


@app.command("separate-stems")
def separate_stems(
    audio_file: Optional[Path] = typer.Option(
        None, "--audio", "-a", exists=True, readable=True, help="Full-mix master audio file to separate."
    ),
    youtube: Optional[str] = typer.Option(
        None, "--youtube", "-y", help="YouTube URL or video ID to download and separate."
    ),
    out_dir: Optional[Path] = typer.Option(
        None,
        "--out-dir",
        "-d",
        file_okay=False,
        help="Target song stems directory (default: workspace/moises/<song-slug>).",
    ),
    separator: str = typer.Option(
        "auto",
        "--separator",
        "-s",
        help="Stem separator backend: 'auto' (Music.ai if MUSIC_AI_API_KEY set), 'music-ai', 'demucs', or 'local'.",
    ),
    music_ai_key: Optional[str] = typer.Option(
        None,
        "--music-ai-key",
        envvar="MUSIC_AI_API_KEY",
        help="Music.ai API key (or set MUSIC_AI_API_KEY env var).",
    ),
    music_ai_workflow: Optional[str] = typer.Option(
        None,
        "--music-ai-workflow",
        envvar="MUSIC_AI_WORKFLOW",
        help="Music.ai workflow slug (or set MUSIC_AI_WORKFLOW env var).",
    ),
    music_ai_base_url: Optional[str] = typer.Option(
        None,
        "--music-ai-base-url",
        envvar="MUSIC_AI_BASE_URL",
        help="Music.ai base API URL (defaults to https://api.music.ai/v1).",
    ),
    drums_db: float = typer.Option(-6.0, "--drums-db", help="Drums gain in dB when building anchored mixes."),
    build_mp4: bool = typer.Option(False, "--mp4/--skip-mp4", help="Also encode YouTube-ready .mp4 files immediately."),
    force: bool = typer.Option(False, "--force", help="Force re-separation even if stems already exist in out_dir."),
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache directory for YouTube downloads."),
) -> None:
    """Automatically separate full-mix audio into isolated stems via Music.ai or Demucs and prepare mixes."""
    resolved_audio = audio_file
    if resolved_audio is None and youtube is not None:
        try:
            resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
        except Exception as exc:
            console.print(f"[bold red]Error fetching YouTube audio:[/bold red] {exc}")
            raise typer.Exit(code=1)

    if out_dir is None:
        if audio_file is not None:
            slug = derive_song_slug(audio_file.name)
        elif youtube is not None:
            slug = derive_song_slug(extract_youtube_video_id(youtube))
        else:
            console.print("[bold red]Error:[/bold red] Provide --audio, --youtube, or --out-dir.")
            raise typer.Exit(code=1)
        out_dir = Path("workspace") / "moises" / slug

    if resolved_audio is None and separator.strip().lower() not in {"local", "moises", "dir"} and not has_existing_separated_stems(out_dir):
        console.print("[bold red]Error:[/bold red] Provide --audio <file> or --youtube <url> to separate stems.")
        raise typer.Exit(code=1)

    try:
        sep = create_stem_separator(
            separator,
            stems_dir=out_dir if not force else None,
            music_ai_api_key=music_ai_key,
            music_ai_workflow=music_ai_workflow,
            music_ai_base_url=music_ai_base_url,
        )
        res = sep.separate(
            resolved_audio,
            out_dir,
            prep=True,
            skip_mp4=not build_mp4,
            drums_gain_db=drums_db,
            force=force,
        )
    except Exception as exc:
        console.print(f"[bold red]Stem separation failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    status_tag = "reused cached stems" if res.cached else "separated fresh stems"
    wf_tag = f" | workflow=[cyan]{res.workflow}[/cyan]" if res.workflow else ""
    job_tag = f" | job=[cyan]{res.job_id}[/cyan]" if res.job_id else ""
    console.print(
        Panel(
            f"Provider: [bold green]{res.provider}[/bold green] ({status_tag}){wf_tag}{job_tag}\n"
            f"Output dir: [cyan]{res.output_dir}[/cyan]\n"
            f"Stems ready: [bold]{', '.join(sorted(res.stem_paths.keys()))}[/bold]",
            title="Automated Stem Separation Complete",
            expand=False,
        )
    )
    if res.manifest and res.manifest.assets:
        tbl = Table(title="Prepared Stem Assets")
        tbl.add_column("Part", style="bold cyan")
        tbl.add_column("Dur (s)", justify="right")
        tbl.add_column("Anchored?")
        tbl.add_column("Solo WAV")
        for a in res.manifest.assets:
            tbl.add_row(a.part, f"{a.duration_sec:.1f}", "yes" if a.drum_anchored else "no", a.solo_wav or "-")
        console.print(tbl)


@app.command("upload-youtube")
def upload_youtube_cmd(
    stems_dir: Optional[Path] = typer.Option(
        None,
        "--stems-dir",
        "-d",
        file_okay=False,
        help="Song Moises stems directory containing prepared/youtube/*.mp4 files.",
    ),
    mp4_file: Optional[Path] = typer.Option(
        None,
        "--mp4",
        exists=True,
        readable=True,
        dir_okay=False,
        help="Single .mp4 stem video file to upload directly.",
    ),
    parts: Optional[str] = typer.Option(
        None,
        "--parts",
        "-p",
        help="Comma-separated stem parts to upload from --stems-dir (e.g. 'lead,rhythm').",
    ),
    title: Optional[str] = typer.Option(
        None,
        "--title",
        help="Explicit YouTube video title when uploading a single --mp4 file.",
    ),
    privacy: str = typer.Option(
        "unlisted",
        "--privacy",
        help="YouTube privacy status ('unlisted' or 'private'; 'public' is blocked for stem mixes).",
    ),
    auth_only: bool = typer.Option(
        False,
        "--auth-only",
        help="Run one-time browser OAuth 2.0 consent flow and save refresh token without uploading.",
    ),
    client_secrets: Optional[Path] = typer.Option(
        None,
        "--client-secrets",
        "--youtube-client-secrets",
        envvar="YOUTUBE_CLIENT_SECRETS",
        help="Google Cloud Desktop OAuth 2.0 client_secret.json path.",
    ),
    token_cache: Path = typer.Option(
        Path(".cache") / "youtube_oauth_token.json",
        "--token-cache",
        "--youtube-token-cache",
        envvar="YOUTUBE_TOKEN_CACHE",
        help="Cached YouTube OAuth token JSON path.",
    ),
    interactive_auth: bool = typer.Option(
        False,
        "--interactive-auth/--no-interactive-auth",
        help="Launch browser OAuth consent automatically if no token cache exists yet.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Force upload even if an identical MP4 SHA-256 is already recorded in stems_manifest.json.",
    ),
) -> None:
    """Authorize YouTube Data API v3 or upload prepared stem .mp4s as Unlisted (`selfDeclaredMadeForKids=False`)."""
    if auth_only:
        try:
            cid, csec = load_youtube_client_credentials(client_secrets)
            tok = authorize_youtube_loopback(
                client_id=cid,
                client_secret=csec,
                token_cache_path=token_cache,
            )
        except Exception as exc:
            console.print(f"[bold red]YouTube OAuth setup failed:[/bold red] {exc}")
            raise typer.Exit(code=1)
        has_refresh = bool(str(tok.get("refresh_token") or "").strip())
        console.print(
            Panel(
                f"Saved YouTube OAuth token cache: [bold green]{token_cache}[/bold green]\n"
                f"Refresh token stored: [cyan]{'yes' if has_refresh else 'no'}[/cyan] | "
                f"Scope: [cyan]{tok.get('scope', '')}[/cyan]",
                title="YouTube OAuth 2.0 Ready",
                expand=False,
            )
        )
        return

    if mp4_file is None and stems_dir is None:
        console.print("[bold red]Error:[/bold red] Provide --stems-dir <dir>, --mp4 <file.mp4>, or --auth-only.")
        raise typer.Exit(code=1)

    uploader = YouTubeStemUploader(
        client_secrets_path=client_secrets,
        token_cache_path=token_cache,
        interactive_auth=interactive_auth,
    )

    try:
        if mp4_file is not None:
            part_guess = _classify_part_name(mp4_file.stem) or "stem"
            single_res = uploader.upload_mp4(
                mp4_file,
                part=part_guess,
                title=title,
                privacy_status=privacy,
            )
            results = {single_res.part: single_res}
        else:
            assert stems_dir is not None
            _, _, mp4_map = _discover_stem_wav_assets(stems_dir, auto_prep_if_missing=False)
            yt_dir = stems_dir / "prepared" / "youtube"
            if yt_dir.is_dir():
                for cand_mp4 in sorted(yt_dir.glob("*.mp4")):
                    ml = cand_mp4.stem.lower()
                    for pk in ("lead", "rhythm", "guitar", "bass"):
                        if pk in ml and pk not in mp4_map:
                            mp4_map[pk] = cand_mp4
                            break
            if parts:
                wanted = {p.strip().lower() for p in parts.split(",") if p.strip()}
                mp4_map = {k: v for k, v in mp4_map.items() if k in wanted}
            if not mp4_map:
                console.print(f"[bold red]Error:[/bold red] No prepared .mp4 stem videos found in {stems_dir}.")
                raise typer.Exit(code=1)
            results = upload_stem_mp4s_for_dir(
                stems_dir,
                mp4_map,
                uploader=uploader,
                privacy_status=privacy,
                force=force,
            )
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]YouTube upload failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    tbl = Table(title="YouTube Unlisted Stem Uploads")
    tbl.add_column("Part", style="bold cyan")
    tbl.add_column("Status")
    tbl.add_column("Privacy")
    tbl.add_column("Video ID", style="magenta")
    tbl.add_column("YouTube URL", style="bold green")
    tbl.add_column("Title")
    for pk, r in results.items():
        st_lbl = "[dim]cached (0 quota)[/dim]" if r.cached else "[bold green]uploaded[/bold green]"
        tbl.add_row(pk.upper(), st_lbl, r.privacy_status, r.video_id, r.url, r.title)
    console.print(tbl)


@app.command()
def merge(
    master_gp: Path = typer.Argument(
        ..., exists=True, readable=True, help="Master .gp file (provides tempo map, Drums, Vocals, companion files)."
    ),
    replace: List[str] = typer.Option(
        [],
        "--replace",
        "-r",
        help="Replace a master track: '<target_idx>=<stem.gp>[:<src_track_idx>]' (repeatable).",
    ),
    append: List[str] = typer.Option(
        [],
        "--append",
        "-a",
        help="Append a new track from a stem GP: '<stem.gp>[:<src_track_idx>]' (repeatable).",
    ),
    audio_file: Optional[Path] = typer.Option(
        None, "--audio", exists=True, readable=True, help="Master audio file (used if audio re-gridding is needed)."
    ),
    youtube: Optional[str] = typer.Option(
        None, "--youtube", "-y", help="YouTube URL/ID for master audio (used if audio re-gridding is needed)."
    ),
    songsterr_runner: Optional[Path] = typer.Option(
        None,
        "--songsterr-runner",
        help="Path to local songsterr-runner repo for audio-aligned re-gridding if stem bar grids differ.",
    ),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output merged .gp path."),
    optimize_after: bool = typer.Option(
        True, "--optimize/--no-optimize", help="Run --all-fretted Viterbi fretboard optimization after merging."
    ),
    force_regrid: bool = typer.Option(
        False, "--force-regrid", help="Force audio-aligned re-gridding even when bar counts match."
    ),
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache directory."),
) -> None:
    """Marry isolated Songsterr AI stem .gp exports into one cohesive master .gp file."""
    specs: list[TrackMergeSpec] = []
    try:
        for item in replace:
            specs.append(parse_replace_spec(item))
        for item in append:
            specs.append(parse_append_spec(item))
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if not specs:
        console.print("[bold red]Error:[/bold red] Specify at least one --replace or --append track source.")
        raise typer.Exit(code=1)

    resolved_audio = audio_file
    if resolved_audio is None and youtube is not None:
        try:
            resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
        except Exception as exc:
            console.print(f"[bold red]Error fetching YouTube audio:[/bold red] {exc}")
            raise typer.Exit(code=1)

    try:
        merged_doc, result = merge_stem_tracks(
            master_gp,
            specs,
            audio_path=resolved_audio,
            songsterr_runner_dir=songsterr_runner,
            cache_dir=cache_dir,
            force_regrid=force_regrid,
        )
    except Exception as exc:
        console.print(f"[bold red]Merge failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    opt_note = ""
    if optimize_after:
        fretted = [t.track_index for t in merged_doc.list_tracks() if t.is_fretted]
        if fretted:
            opt_res = optimize_tracks(merged_doc, fretted, apply=True)
            reloc = sum(r.relocated_notes for r in opt_res)
            tot = sum(r.total_notes for r in opt_res)
            opt_note = f"\nFretboard optimized tracks {fretted}: {reloc}/{tot} notes relocated"

    out_path = out if out is not None else master_gp.with_name(f"{master_gp.stem}-merged{master_gp.suffix}")
    merged_doc.save(out_path)

    console.print(
        Panel(
            f"Master: [cyan]{master_gp.name}[/cyan]\n"
            f"Merged tracks: [bold green]{len(result.tracks)}[/bold green]{opt_note}\n"
            f"Saved: [bold green]{out_path}[/bold green]",
            title="Stem GP Merge Complete",
            expand=False,
        )
    )

    table = Table(title="Merged Tracks")
    table.add_column("Target", style="bold cyan")
    table.add_column("Source GP")
    table.add_column("Mode", style="magenta")
    table.add_column("Bars (Src -> Master)", justify="right")
    table.add_column("Notes", justify="right", style="green")

    for tr in result.tracks:
        table.add_row(
            f"{tr.target_track_idx}: {tr.target_track_name}",
            f"{Path(tr.source_gp).name} (track {tr.source_track_idx})",
            tr.mode,
            f"{tr.source_bars} -> {tr.master_bars}",
            str(tr.notes_transplanted),
        )
    console.print(table)


def _discover_stem_wav_assets(
    stems_dir: Path,
    *,
    auto_prep_if_missing: bool = False,
) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path]]:
    """Return `(solo_wav_by_part, anchored_wav_by_part, youtube_mp4_by_part)` from `stems_dir`."""
    if not stems_dir.is_dir():
        return {}, {}, {}
    solo_wav_by_part: dict[str, Path] = {}
    anchored_wav_by_part: dict[str, Path] = {}
    youtube_mp4_by_part: dict[str, Path] = {}

    manifest_paths = (stems_dir / "prepared" / "stems_manifest.json", stems_dir / "stems_manifest.json")
    if auto_prep_if_missing and not any(p.exists() for p in manifest_paths):
        raw_wavs = [p for p in stems_dir.iterdir() if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a"}]
        if raw_wavs:
            prep_moises_stems(stems_dir, skip_mp4=True)

    for cand_manifest in manifest_paths:
        if cand_manifest.exists():
            mdata = json.loads(cand_manifest.read_text(encoding="utf-8"))
            for a in mdata.get("assets", []):
                pkey = a["part"].lower()
                if a.get("solo_wav") and Path(a["solo_wav"]).exists():
                    solo_wav_by_part[pkey] = Path(a["solo_wav"])
                if a.get("anchored_wav") and Path(a["anchored_wav"]).exists():
                    anchored_wav_by_part[pkey] = Path(a["anchored_wav"])
                if a.get("youtube_mp4") and Path(a["youtube_mp4"]).exists():
                    youtube_mp4_by_part[pkey] = Path(a["youtube_mp4"])
    for wav in stems_dir.glob("*.wav"):
        wl = wav.stem.lower()
        if "drum" in wl or "+" in wl:
            continue
        for key in ("lead", "rhythm", "bass", "guitar"):
            if key in wl and key not in solo_wav_by_part:
                solo_wav_by_part[key] = wav
    return solo_wav_by_part, anchored_wav_by_part, youtube_mp4_by_part


def _resolve_or_separate_stems_dir(
    master_gp: Path,
    stems_dir: Optional[Path],
    *,
    audio_file: Optional[Path],
    youtube: Optional[str],
    cache_dir: Path,
    separator: str = "auto",
    music_ai_key: Optional[str] = None,
    music_ai_workflow: Optional[str] = None,
    music_ai_base_url: Optional[str] = None,
    force_separate: bool = False,
    has_uploaded_gps: bool = False,
) -> tuple[Path, Optional[Path], str]:
    """Resolve `stems_dir` (auto-deriving `workspace/moises/<slug>` when omitted) and run `StemSeparator` when needed."""
    if stems_dir is None:
        ws_root = master_gp.parent.parent if master_gp.parent.name.lower() == "masters" else master_gp.parent
        stems_dir = ws_root / "moises" / derive_song_slug(master_gp.name)

    norm_sep = separator.strip().lower().replace("_", "-")
    resolved_audio = audio_file
    need_separation = force_separate or (
        not has_uploaded_gps
        and not has_existing_separated_stems(stems_dir)
        and (
            norm_sep in {"music-ai", "musicai", "music.ai", "demucs", "htdemucs", "htdemucs-6s"}
            or (
                norm_sep == "auto"
                and bool((music_ai_key or os.environ.get("MUSIC_AI_API_KEY") or "").strip())
                and (audio_file is not None or youtube is not None)
            )
        )
    )
    sep_summary = ""
    if need_separation:
        if resolved_audio is None and youtube is not None:
            resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
        sep = create_stem_separator(
            separator,
            stems_dir=stems_dir if not force_separate else None,
            music_ai_api_key=music_ai_key,
            music_ai_workflow=music_ai_workflow,
            music_ai_base_url=music_ai_base_url,
        )
        sep_res = sep.separate(
            resolved_audio,
            stems_dir,
            prep=True,
            skip_mp4=True,
            force=force_separate,
        )
        mode_tag = "cached" if sep_res.cached else "separated"
        wf_lbl = f", workflow={sep_res.workflow}" if sep_res.workflow else ""
        job_lbl = f", job={sep_res.job_id}" if sep_res.job_id else ""
        sep_summary = (
            f"Automated stem separation: [bold green]{sep_res.provider}[/bold green] "
            f"({mode_tag}{wf_lbl}{job_lbl}; parts: {', '.join(sorted(sep_res.stem_paths.keys()))})"
        )
    return stems_dir, resolved_audio, sep_summary


def _resolve_part_track_indices(tracks: Sequence[Any]) -> dict[str, Optional[int]]:
    """Map `'lead'`, `'rhythm'`, and `'bass'` to fretted track indices across AI and human tabs.

    Handles both standard Songsterr AI track order (`Lead`, `Rhythm`, `Bass`) and human-named
    scores where `Rhythm` / `Capo` precedes `Guitar Solo` / `Lead` (e.g. `Keith Richards - Guitar (Capo 2)`
    before `Mick Taylor - Guitar Solo`).
    """
    bass_idx: Optional[int] = None
    for t in tracks:
        if not t.is_fretted:
            continue
        nl, il = t.name.lower(), t.instrument_type.lower()
        if "bass" in nl or "bass" in il or (bool(t.tuning) and len(t.tuning) <= 5 and min(t.tuning) < 36):
            bass_idx = t.track_index
            break

    guitars = [
        t
        for t in tracks
        if t.is_fretted and t.track_index != bass_idx and "bass" not in t.instrument_type.lower()
    ]
    if not guitars:
        return {"lead": None, "rhythm": None, "bass": bass_idx}
    if len(guitars) == 1:
        return {"lead": guitars[0].track_index, "rhythm": None, "bass": bass_idx}

    def _is_lead_label(tr: Any) -> bool:
        nl = tr.name.lower()
        return ("lead" in nl or "solo" in nl) and "rhythm" not in nl

    all_acoustic = all(
        "acoustic" in tr.name.lower()
        or "steelguitar" in tr.instrument_type.lower()
        or "nylonguitar" in tr.instrument_type.lower()
        for tr in guitars
    )

    def _is_rhythm_label(tr: Any) -> bool:
        nl = tr.name.lower()
        if _is_lead_label(tr):
            return False
        return (
            "rhythm" in nl
            or "rhy" in nl
            or "capo" in nl
            or (tr.capo > 0 and any(g.capo == 0 for g in guitars))
            or ("acoustic" in nl and not all_acoustic)
        )

    lead_cands = [tr for tr in guitars if _is_lead_label(tr)]
    rhy_cands = [tr for tr in guitars if _is_rhythm_label(tr)]
    lead_tr = lead_cands[0] if lead_cands else None
    rhy_tr = next(
        (tr for tr in rhy_cands if lead_tr is None or tr.track_index != lead_tr.track_index),
        None,
    )
    # Twin-lead dual-guitar scores (e.g. Iron Maiden: Adrian Smith Lead + Dave Murray Lead + minor Rhythm solo overdub):
    # if two full-song Lead tracks each carry >= 2.5x the notes of a minor Rhythm overdub track, pair the two co-leads.
    if (
        lead_tr is not None
        and len(lead_cands) >= 2
        and rhy_tr is not None
        and min(lead_cands[0].note_count, lead_cands[1].note_count) >= max(250, int(2.5 * rhy_tr.note_count))
    ):
        rhy_tr = lead_cands[1]
    if lead_tr is None:
        lead_tr = next(tr for tr in guitars if rhy_tr is None or tr.track_index != rhy_tr.track_index)
    if rhy_tr is None:
        rhy_tr = next((tr for tr in guitars if tr.track_index != lead_tr.track_index), None)

    return {
        "lead": lead_tr.track_index if lead_tr is not None else None,
        "rhythm": rhy_tr.track_index if rhy_tr is not None else None,
        "bass": bass_idx,
    }


def _coalesce_split_guitars_for_single_guitar_master(
    stems_dir: Path,
    solo_wav_by_part: dict[str, Path],
    anchored_wav_by_part: dict[str, Path],
) -> None:
    """When `Master.gp` has only 1 guitar track (e.g. Jimi Hendrix / SRV power trio)
    and Moises exported split `lead.wav` + `rhythm.wav` (6-stem) instead of `guitar.wav`,
    sum `lead.wav + rhythm.wav` sample-accurately into a unified `guitar.wav` so auditing
    and `ghost_note_deletion` never treat rhythm-routed bars as silent dropouts.
    """
    if "guitar" in solo_wav_by_part or "lead" not in solo_wav_by_part or "rhythm" not in solo_wav_by_part:
        return
    import numpy as np
    import soundfile as sf

    out_solo_dir = stems_dir / "prepared" / "solo_wavs"
    out_solo_dir.mkdir(parents=True, exist_ok=True)
    unified_solo = out_solo_dir / "guitar.wav"
    if not unified_solo.exists():
        y_l, sr_l = sf.read(str(solo_wav_by_part["lead"]), always_2d=True, dtype="float32")
        y_r, sr_r = sf.read(str(solo_wav_by_part["rhythm"]), always_2d=True, dtype="float32")
        if sr_l == sr_r:
            n_len = min(len(y_l), len(y_r))
            ch = min(y_l.shape[1], y_r.shape[1])
            y_sum = y_l[:n_len, :ch] + y_r[:n_len, :ch]
            peak = float(np.max(np.abs(y_sum))) if y_sum.size else 0.0
            if peak > 0.99:
                y_sum *= 0.99 / peak
            sf.write(str(unified_solo), y_sum, sr_l)
    if unified_solo.exists():
        solo_wav_by_part["guitar"] = unified_solo
        solo_wav_by_part.pop("lead", None)
        solo_wav_by_part.pop("rhythm", None)
        if "guitar" not in anchored_wav_by_part and "lead" in anchored_wav_by_part and "rhythm" in solo_wav_by_part:
            pass
        elif "guitar" not in anchored_wav_by_part:
            # Synthesize drum-anchored guitar+drums.wav if lead+drums.wav and lead.wav had matching rate
            src_anc = anchored_wav_by_part.get("lead") or anchored_wav_by_part.get("rhythm")
            if src_anc is not None and src_anc.exists():
                anchored_wav_by_part["guitar"] = src_anc


@app.command()
def triage(
    master_gp: Path = typer.Argument(
        ..., exists=True, readable=True, help="1-turn full-mix Master .gp file from Songsterr AI."
    ),
    stems_dir: Optional[Path] = typer.Option(
        None,
        "--stems-dir",
        "-d",
        file_okay=False,
        help="Folder for separated stems (defaults to workspace/moises/<song-slug> when using --separator).",
    ),
    audio_file: Optional[Path] = typer.Option(
        None, "--audio", exists=True, readable=True, help="Optional full-mix master audio file."
    ),
    youtube: Optional[str] = typer.Option(
        None, "--youtube", "-y", help="Optional YouTube URL or video ID for full-mix master audio."
    ),
    songsterr_runner: Optional[Path] = typer.Option(
        None, "--songsterr-runner", help="Path to local songsterr-runner repo for bar alignment."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output 0-extra-credit local refined .gp path."
    ),
    separator: str = typer.Option(
        "auto",
        "--separator",
        "-s",
        help="Stem separator backend when stems_dir lacks stems: 'auto' (Music.ai if MUSIC_AI_API_KEY set), 'music-ai', 'demucs', or 'local'.",
    ),
    music_ai_key: Optional[str] = typer.Option(
        None,
        "--music-ai-key",
        envvar="MUSIC_AI_API_KEY",
        help="Music.ai API key (or set MUSIC_AI_API_KEY env var).",
    ),
    music_ai_workflow: Optional[str] = typer.Option(
        None,
        "--music-ai-workflow",
        envvar="MUSIC_AI_WORKFLOW",
        help="Music.ai workflow slug (or set MUSIC_AI_WORKFLOW env var).",
    ),
    music_ai_base_url: Optional[str] = typer.Option(
        None,
        "--music-ai-base-url",
        envvar="MUSIC_AI_BASE_URL",
        help="Music.ai base API URL (defaults to https://api.music.ai/v1).",
    ),
    force_separate: bool = typer.Option(
        False,
        "--force-separate",
        help="Force fresh stem separation even when stems already exist in stems_dir.",
    ),
    auto_unhalve: bool = typer.Option(
        True,
        "--auto-unhalve/--no-auto-unhalve",
        help="Automatically detect half-time AI tempo-octave errors (e.g. 88->176 BPM) and expand the bar grid.",
    ),
    build_recommended_mp4s: bool = typer.Option(
        True,
        "--mp4/--no-mp4",
        help="Encode YouTube-ready .mp4 files ONLY for stems that triage recommends spending a credit on.",
    ),
    upload_youtube: bool = typer.Option(
        False,
        "--upload-youtube/--no-upload-youtube",
        envvar="YOUTUBE_AUTO_UPLOAD",
        help="Automatically upload recommended stem .mp4s to YouTube as Unlisted (`selfDeclaredMadeForKids=False`).",
    ),
    youtube_client_secrets: Optional[Path] = typer.Option(
        None,
        "--youtube-client-secrets",
        envvar="YOUTUBE_CLIENT_SECRETS",
        help="Google Cloud Desktop OAuth 2.0 client_secret.json path.",
    ),
    youtube_token_cache: Optional[Path] = typer.Option(
        None,
        "--youtube-token-cache",
        envvar="YOUTUBE_TOKEN_CACHE",
        help="Cached YouTube OAuth token JSON path (default: .cache/youtube_oauth_token.json).",
    ),
    force_upload: bool = typer.Option(
        False,
        "--force-upload",
        help="Force YouTube upload even if an identical MP4 SHA-256 was already uploaded.",
    ),
    auto_cleanup: bool = typer.Option(
        True,
        "--cleanup/--no-cleanup",
        help="Automatically move Master .gp to workspace/masters/ and prune raw 48 kHz WAVs & unused mixes once prepared.",
    ),
    track_tuning: Optional[List[str]] = typer.Option(
        None,
        "--track-tuning",
        help="Explicit per-track tuning/capo override persisted to stems_manifest.json (e.g. 'rhythm:double-drop-d+capo2').",
    ),
    clear_track_tunings: bool = typer.Option(
        False,
        "--clear-track-tunings",
        help="Clear any persisted per-song track_tunings from stems_manifest.json.",
    ),
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache/report directory."),
) -> None:
    """0-extra-credit local stem un-scrambler + cleanup + Songsterr AI credit triage."""
    import re

    relocated_master = False
    if auto_cleanup:
        master_gp, relocated_master = relocate_workspace_master_gp(master_gp)

    try:
        stems_dir, pre_resolved_audio, sep_summary = _resolve_or_separate_stems_dir(
            master_gp,
            stems_dir,
            audio_file=audio_file,
            youtube=youtube,
            cache_dir=cache_dir,
            separator=separator,
            music_ai_key=music_ai_key,
            music_ai_workflow=music_ai_workflow,
            music_ai_base_url=music_ai_base_url,
            force_separate=force_separate,
        )
    except Exception as exc:
        console.print(f"[bold red]Error resolving/separating stems:[/bold red] {exc}")
        raise typer.Exit(code=1)

    solo_wav_by_part, anchored_wav_by_part, youtube_mp4_by_part = _discover_stem_wav_assets(
        stems_dir, auto_prep_if_missing=True
    )
    if not solo_wav_by_part:
        console.print(
            f"[bold red]Error:[/bold red] No stem WAVs found in {stems_dir}. "
            "Supply stem WAVs, set `MUSIC_AI_API_KEY` (with `--youtube` / `--audio`), or pass `--separator demucs`."
        )
        raise typer.Exit(code=1)

    raw_doc = GPDocument.load(master_gp)
    work_doc = GPDocument.load(master_gp)
    tracks = work_doc.list_tracks()

    resolved_parts = _resolve_part_track_indices(tracks)

    def find_target_track(part: str) -> Optional[int]:
        return resolved_parts.get(part.lower())

    yt_video_id: Optional[str] = extract_youtube_video_id(youtube) if youtube is not None else None
    resolved_audio = pre_resolved_audio
    if resolved_audio is None:
        local_mix_wav = (
            next(
                (
                    p
                    for p in sorted(stems_dir.iterdir())
                    if p.is_file()
                    and p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a"}
                    and _classify_part_name(p.stem) == "mix"
                ),
                None,
            )
            if stems_dir.is_dir()
            else None
        )
        if local_mix_wav is not None:
            resolved_audio = local_mix_wav
        elif youtube is not None:
            resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
    align_audio = (
        resolved_audio
        or anchored_wav_by_part.get("rhythm")
        or anchored_wav_by_part.get("lead")
        or anchored_wav_by_part.get("guitar")
        or next(iter(solo_wav_by_part.values()))
    )

    sync_map_path: Optional[Path] = None
    if align_audio is not None and songsterr_runner is not None:
        sync_map_path, _ = generate_sync_map_with_songsterr_runner(
            master_gp, align_audio, songsterr_runner, cache_dir=cache_dir
        )

    lead_idx = find_target_track("lead")
    rhy_idx = find_target_track("rhythm")
    bass_idx = find_target_track("bass")
    all_guitar_idxs = [
        t.track_index
        for t in tracks
        if t.is_fretted
        and t.note_count > 0
        and t.track_index != bass_idx
        and "bass" not in t.instrument_type.lower()
        and "bass" not in t.name.lower()
    ]
    if lead_idx is not None and (rhy_idx is None or len(all_guitar_idxs) >= 3):
        _coalesce_split_guitars_for_single_guitar_master(stems_dir, solo_wav_by_part, anchored_wav_by_part)
    idx_by_part = {p: i for p, i in (("lead", lead_idx), ("rhythm", rhy_idx), ("bass", bass_idx)) if i is not None}
    combined_guitar_only = (
        "guitar" in solo_wav_by_part
        and "lead" not in solo_wav_by_part
        and "rhythm" not in solo_wav_by_part
        and bool(all_guitar_idxs or idx_by_part)
    )
    triage_guitars = (
        all_guitar_idxs
        if (combined_guitar_only and all_guitar_idxs)
        else [idx_by_part[p] for p in ("lead", "rhythm") if p in idx_by_part]
    )

    raw_reports = {}
    for part, tidx in idx_by_part.items():
        if part in solo_wav_by_part:
            rep_raw = audit_tab_against_audio(
                raw_doc, None, [tidx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part[part]
            )
            raw_reports[part] = (tidx, rep_raw)
    if combined_guitar_only:
        rep_raw_g = audit_tab_against_audio(
            raw_doc,
            None,
            triage_guitars,
            cache_dir=cache_dir,
            sync_map_path=sync_map_path,
            stem_wav=solo_wav_by_part["guitar"],
        )
        raw_reports["guitar"] = (triage_guitars[0], rep_raw_g)

    # 1. Un-scramble Lead <-> Rhythm misrouted bars & strip cross-guitar silent bleed using Moises WAVs
    unscramble_summary = ""
    if (
        lead_idx is not None
        and rhy_idx is not None
        and "lead" in solo_wav_by_part
        and "rhythm" in solo_wav_by_part
    ):
        urep = unscramble_master_guitars_with_stems(
            work_doc,
            lead_idx,
            rhy_idx,
            lead_wav=solo_wav_by_part["lead"],
            rhythm_wav=solo_wav_by_part["rhythm"],
            sync_map_path=sync_map_path,
            cache_dir=cache_dir,
        )
        unscramble_summary = (
            f"0-credit guitar un-scramble: moved {len(urep.moved_lead_to_rhythm_bars)} Lead->Rhythm, "
            f"{len(urep.moved_rhythm_to_lead_bars)} Rhythm->Lead, swapped {len(urep.swapped_dual_bars)} dual | "
            f"cleared {len(urep.cleared_silent_lead_bars)} silent-Lead, {len(urep.cleared_silent_rhythm_bars)} silent-Rhythm bleed bars"
        )

    # 2. Per-stem solo-WAV audio refinement (using per-track context on isolated solo WAVs with -15 dB fill gate,
    #    passing all active guitar tracks as `fill_context_tracks` so quiet cross-guitar rhythm bleed isn't filled onto Lead)
    refine_summaries: list[str] = []
    refine_plan: list[tuple[str, int, Path, list[int], list[int]]] = []
    if bass_idx is not None and "bass" in solo_wav_by_part:
        refine_plan.append(("bass", bass_idx, solo_wav_by_part["bass"], [bass_idx], [bass_idx]))
    if combined_guitar_only and "guitar" in solo_wav_by_part:
        for g_idx in triage_guitars:
            g_role = "lead" if g_idx == lead_idx else ("rhythm" if g_idx == rhy_idx else "guitar")
            refine_plan.append((g_role, g_idx, solo_wav_by_part["guitar"], triage_guitars, triage_guitars))
    else:
        for part in ("lead", "rhythm"):
            tidx = idx_by_part.get(part)
            solo_wav = solo_wav_by_part.get(part)
            if tidx is not None and solo_wav is not None:
                fill_ctx = triage_guitars if triage_guitars else [tidx]
                refine_plan.append((part, tidx, solo_wav, [tidx], fill_ctx))

    for part, tidx, solo_wav, ctx_t, fill_ctx in refine_plan:
        ref_cfg = RefineConfig(min_fill_rms_db=-15.0)
        ref_res = refine_track_against_audio(
            work_doc,
            align_audio,
            tidx,
            context_tracks=ctx_t,
            fill_context_tracks=fill_ctx,
            cache_dir=cache_dir,
            sync_map_path=sync_map_path,
            config=ref_cfg,
            apply=True,
            youtube_video_id=yt_video_id,
            stem_wav=solo_wav,
        )
        diff_md = cache_dir / f"{master_gp.stem}_local_triage_track{tidx}_diff.md"
        write_refine_diff_markdown(ref_res, diff_md)
        refine_summaries.append(f"T{tidx} ({part}): {len(ref_res.changes)} fix(es)")

    local_reports = {}
    for part, tidx in idx_by_part.items():
        if part in solo_wav_by_part:
            rep_loc = audit_tab_against_audio(
                work_doc, None, [tidx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part[part]
            )
            local_reports[part] = (tidx, rep_loc)
    if combined_guitar_only:
        rep_loc_g = audit_tab_against_audio(
            work_doc,
            None,
            triage_guitars,
            cache_dir=cache_dir,
            sync_map_path=sync_map_path,
            stem_wav=solo_wav_by_part["guitar"],
        )
        local_reports["guitar"] = (triage_guitars[0], rep_loc_g)

    triage_rep = evaluate_stem_credit_triage(
        raw_reports,
        local_reports,
        mp4_by_part={k: str(v) for k, v in youtube_mp4_by_part.items()},
    )

    # Encode YouTube MP4s ONLY for recommended stems if not already encoded
    yt_dir = stems_dir / "prepared" / "youtube"
    raw_slug = re.sub(r"[^a-zA-Z0-9]+", "-", stems_dir.resolve().name).strip("-").lower()
    generic_dirs = {"moises", "stems", "in", "input", "audio", "wavs", "raw"}
    slug_prefix = f"{raw_slug}-" if raw_slug and raw_slug not in generic_dirs else ""
    built_mp4s: dict[str, str] = {}
    if build_recommended_mp4s:
        for v in triage_rep.verdicts:
            if not v.recommend_upload:
                continue
            existing = youtube_mp4_by_part.get(v.part)
            if existing and existing.exists():
                built_mp4s[v.part] = str(existing)
                continue
            src_mix = anchored_wav_by_part.get(v.part) or solo_wav_by_part.get(v.part)
            if src_mix is not None:
                part_up = v.part.upper()
                mp4_out = yt_dir / f"{slug_prefix}{part_up}-drums.mp4"
                mp4_title = f"{raw_slug} {part_up} drums".strip() if slug_prefix else f"{part_up} drums"
                wrap_audio_to_youtube_mp4(src_mix, mp4_out, title=mp4_title)
                built_mp4s[v.part] = str(mp4_out)

    # 3. Un-halve half-time grid (if needed), apply authentic track tunings, consolidate 1-guitar+keys phrases, and optimize fretboards
    unhalve_info = work_doc.auto_unhalve_halftime_grid() if auto_unhalve else None
    eff_triage_tunings = sync_manifest_track_tunings(
        stems_dir, track_tuning, clear=clear_track_tunings
    )
    triage_retune_reports: list[TrackRetuneReport] = []
    if eff_triage_tunings:
        try:
            triage_retune_reports = apply_track_tuning_overrides(
                work_doc, eff_triage_tunings, optimize_after=False
            )
        except ValueError as exc:
            console.print(f"[bold red]Error applying --track-tuning:[/bold red] {exc}")
            raise typer.Exit(code=1)
    continuity_summary = ""
    if lead_idx is not None and rhy_idx is not None and lead_idx != rhy_idx:
        cont_rep = consolidate_single_guitar_keys_phrases(work_doc, lead_idx, rhy_idx)
        if cont_rep.total_moved_bars > 0:
            continuity_summary = (
                f"1-guitar+keys continuity: consolidated {cont_rep.consolidated_phrases} phrase(s) "
                f"({cont_rep.total_moved_bars} bar(s))"
            )

    fretted = [t.track_index for t in work_doc.list_tracks() if t.is_fretted]
    triage_ergo_before = analyze_tracks_ergonomics(work_doc, fretted) if fretted else []
    triage_defects_before = sum(r.hard_defect_count for r in triage_ergo_before)
    opt_res = optimize_tracks(work_doc, fretted, apply=True) if fretted else []
    triage_ergo_after = analyze_tracks_ergonomics(work_doc, fretted) if fretted else []
    triage_defects_after = sum(r.hard_defect_count for r in triage_ergo_after)
    reloc = sum(r.relocated_notes for r in opt_res)
    tot = sum(r.total_notes for r in opt_res)

    is_zero_extra_turn_complete = triage_rep.recommended_extra_turns == 0
    if out is not None:
        out_path = out
    elif is_zero_extra_turn_complete and master_gp.parent.name.lower() == "masters":
        out_suffix = "-moises-assembled" if "moises" in str(stems_dir).lower() else "-assembled"
        out_path = master_gp.parent.parent / f"{master_gp.stem}{out_suffix}{master_gp.suffix}"
    else:
        default_local_dir = stems_dir if master_gp.parent.name.lower() == "masters" else master_gp.parent
        out_path = default_local_dir / f"{master_gp.stem}-moises-local{master_gp.suffix}"
    work_doc.save(out_path)

    cleanup_summary = ""
    if auto_cleanup:
        rec_parts = {v.part.lower() for v in triage_rep.verdicts if v.recommend_upload}
        if is_zero_extra_turn_complete:
            crep = cleanup_moises_stems_dir(
                stems_dir,
                stage="post_assemble",
                keep_mix_parts=set(),
                master_stem=master_gp.stem,
            )
        else:
            keep_mixes = (rec_parts | {"lead", "rhythm"}) if (rec_parts & {"lead", "rhythm"}) else rec_parts
            crep = cleanup_moises_stems_dir(
                stems_dir,
                stage="post_triage",
                keep_mix_parts=keep_mixes,
                master_stem=master_gp.stem,
            )
        notes_c: list[str] = []
        if relocated_master:
            notes_c.append(f"moved Master -> {master_gp}")
        if crep.removed_files > 0:
            notes_c.append(f"pruned {crep.removed_files} redundant file(s) ({crep.reclaimed_mb:.1f} MB reclaimed)")
        if notes_c:
            cleanup_summary = "Auto-cleanup: " + " | ".join(notes_c)

    yt_uploaded: dict[str, YouTubeUploadResult] = {}
    if upload_youtube and built_mp4s:
        try:
            uploader = YouTubeStemUploader(
                client_secrets_path=youtube_client_secrets,
                token_cache_path=youtube_token_cache,
            )
            yt_uploaded = upload_stem_mp4s_for_dir(
                stems_dir,
                built_mp4s,
                uploader=uploader,
                privacy_status="unlisted",
                force=force_upload,
            )
        except Exception as exc:
            console.print(f"[bold red]Error uploading recommended MP4s to YouTube:[/bold red] {exc}")
            raise typer.Exit(code=1)

    tbl = Table(title="0-Credit Local Moises Cleanup & Songsterr Credit Triage", show_lines=False)
    tbl.add_column("Part", style="bold cyan")
    tbl.add_column("Raw Master", justify="right")
    tbl.add_column("0-Credit Local", justify="right", style="bold green")
    tbl.add_column("CQT / Jac", justify="right")
    tbl.add_column("Strong", justify="right")
    tbl.add_column("Flags (Masked)", justify="right")
    tbl.add_column("Credit Verdict", style="bold")

    for v in triage_rep.verdicts:
        verdict_cell = (
            f"[yellow]UPLOAD (+1 turn)[/yellow] — {v.reason.split('—', 1)[-1].strip()}"
            if v.recommend_upload
            else f"[green]SKIP (0 turns)[/green] — {v.reason.split('—', 1)[-1].strip()}"
        )
        gtr_lbl = "+".join(f"T{i}" for i in triage_guitars)
        tbl.add_row(
            f"{v.part} ({gtr_lbl})" if (v.part == "guitar" and len(triage_guitars) >= 2) else f"{v.part} (T{v.track_idx})",
            f"{v.raw_score:.3f}",
            f"{v.local_score:.3f}",
            f"{v.local_cqt:.3f} / {v.local_jaccard:.3f}",
            f"{v.strong_bars}/{v.num_bars}",
            f"{v.flagged_bars} ({v.masked_dual_guitar_bars})",
            verdict_cell,
        )
    console.print(tbl)

    saved_turns = 3 - triage_rep.recommended_extra_turns
    triage_def_color = "bold green" if triage_defects_after == 0 else "bold yellow"
    panel_lines = [
        f"Saved 1-turn local GP: [bold green]{out_path}[/bold green] "
        f"(Bars: [cyan]{work_doc.num_bars}[/cyan], Fretboard relocated: [green]{reloc}/{tot}[/green], "
        f"Ergonomics audit: [{triage_def_color}]{triage_defects_before} -> {triage_defects_after} defects[/{triage_def_color}])",
        f"Recommended Songsterr budget: [bold cyan]{triage_rep.total_song_turns} turn(s) total[/bold cyan] "
        f"(1 Master + {triage_rep.recommended_extra_turns} stem(s); [bold green]saves {saved_turns}/3 extra stem turns[/bold green])",
    ]
    if unhalve_info is not None:
        ob, nb, tcs = unhalve_info
        bpm_lbl = ", ".join(f"{o:g}->{n:g} BPM" for o, n in tcs[:3])
        panel_lines.append(f"Half-time tempo fix: [bold green]{ob} -> {nb} bars[/bold green] ({bpm_lbl})")
    if sep_summary:
        panel_lines.append(sep_summary)
    if unscramble_summary:
        panel_lines.append(unscramble_summary)
    if triage_retune_reports:
        rt_lbl = " | ".join(
            f"T{rr.track_idx} ({rr.track_name}) -> {rr.label}"
            + (f" + Capo {rr.capo}" if rr.capo > 0 else "")
            + (f" ({rr.adapted_chord_beats} chord beat(s) adapted)" if rr.adapted_chord_beats else "")
            for rr in triage_retune_reports
        )
        panel_lines.append(f"Track tunings: [bold yellow]{rt_lbl}[/bold yellow]")
    if continuity_summary:
        panel_lines.append(continuity_summary)
    if refine_summaries:
        panel_lines.append("Local solo-WAV refine: " + " | ".join(refine_summaries))
    for part_k, mp4_p in built_mp4s.items():
        up_res = yt_uploaded.get(part_k)
        if up_res is not None:
            mode_tag = "cached" if up_res.cached else "uploaded"
            panel_lines.append(
                f"YouTube {up_res.privacy_status} ({part_k.upper()}, {mode_tag}): "
                f"[bold green]{up_res.url}[/bold green] ([dim]{mp4_p}[/dim])"
            )
        else:
            panel_lines.append(f"Ready to upload ({part_k.upper()}): [yellow]{mp4_p}[/yellow]")
    if cleanup_summary:
        panel_lines.append(f"[dim]{cleanup_summary}[/dim]")

    console.print(Panel("\n".join(panel_lines), title="Triage & 0-Credit Local Build Complete", expand=False))
    _print_ergonomics_table(triage_ergo_after)


@app.command()
def assemble(
    master_gp: Path = typer.Argument(
        ..., exists=True, readable=True, help="Master full-mix .gp file (Drums, Vocals, master tempo grid)."
    ),
    stems_dir: Optional[Path] = typer.Option(
        None,
        "--stems-dir",
        "-d",
        file_okay=False,
        help="Folder containing exported stem .gp files (lead.gp, rhythm.gp, bass.gp) and/or solo WAVs.",
    ),
    audio_file: Optional[Path] = typer.Option(
        None, "--audio", exists=True, readable=True, help="Full-mix master audio file."
    ),
    youtube: Optional[str] = typer.Option(
        None, "--youtube", "-y", help="YouTube URL or video ID for full-mix master audio."
    ),
    songsterr_runner: Optional[Path] = typer.Option(
        None, "--songsterr-runner", help="Path to local songsterr-runner repo for alignment & re-gridding."
    ),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output assembled .gp path."),
    separator: str = typer.Option(
        "auto",
        "--separator",
        "-s",
        help="Stem separator backend when stems_dir lacks stems: 'auto', 'music-ai', 'demucs', or 'local'.",
    ),
    music_ai_key: Optional[str] = typer.Option(
        None,
        "--music-ai-key",
        envvar="MUSIC_AI_API_KEY",
        help="Music.ai API key (or set MUSIC_AI_API_KEY env var).",
    ),
    music_ai_workflow: Optional[str] = typer.Option(
        None,
        "--music-ai-workflow",
        envvar="MUSIC_AI_WORKFLOW",
        help="Music.ai workflow slug (or set MUSIC_AI_WORKFLOW env var).",
    ),
    music_ai_base_url: Optional[str] = typer.Option(
        None,
        "--music-ai-base-url",
        envvar="MUSIC_AI_BASE_URL",
        help="Music.ai base API URL (defaults to https://api.music.ai/v1).",
    ),
    force_separate: bool = typer.Option(
        False,
        "--force-separate",
        help="Force fresh stem separation even when stems already exist in stems_dir.",
    ),
    refine_stems: bool = typer.Option(
        True, "--refine/--no-refine", help="Refine each merged track against its solo Moises WAV when present."
    ),
    condense_guitars: bool = typer.Option(
        True,
        "--condense-guitars/--no-condense-guitars",
        help="Fold secondary guitar stem layers cleanly back into Lead + Rhythm and preserve master articulations.",
    ),
    select_best: bool = typer.Option(
        True,
        "--select-best/--no-select-best",
        help="Compare merged stem tracks vs original master tracks against solo WAVs and automatically keep whichever scores higher.",
    ),
    auto_unhalve: bool = typer.Option(
        True,
        "--auto-unhalve/--no-auto-unhalve",
        help="Automatically detect half-time AI tempo-octave errors (e.g. 88->176 BPM) via drum snare backbeats and expand the bar grid.",
    ),
    auto_cleanup: bool = typer.Option(
        True,
        "--cleanup/--no-cleanup",
        help="Automatically move Master .gp to workspace/masters/ and prune raw WAVs, finished YouTube .mp4s, and intermediate -moises-local.gp previews after assembly.",
    ),
    track_tuning: Optional[List[str]] = typer.Option(
        None,
        "--track-tuning",
        help="Explicit per-track tuning/capo override persisted to stems_manifest.json (e.g. 'rhythm:double-drop-d+capo2').",
    ),
    clear_track_tunings: bool = typer.Option(
        False,
        "--clear-track-tunings",
        help="Clear any persisted per-song track_tunings from stems_manifest.json.",
    ),
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache/report directory."),
) -> None:
    """One-command stem finisher: auto-match stem .gp files -> merge -> per-stem refine -> optimize."""
    relocated_master = False
    if auto_cleanup:
        master_gp, relocated_master = relocate_workspace_master_gp(master_gp)

    if stems_dir is None:
        ws_root = master_gp.parent.parent if master_gp.parent.name.lower() == "masters" else master_gp.parent
        stems_dir = ws_root / "moises" / derive_song_slug(master_gp.name)

    master_doc_preview = GPDocument.load(master_gp)
    master_tracks = master_doc_preview.list_tracks()

    resolved_master_parts = _resolve_part_track_indices(master_tracks)

    def find_target_track(part: str) -> Optional[int]:
        return resolved_master_parts.get(part.lower())

    default_out_dir = master_gp.parent.parent if master_gp.parent.name.lower() == "masters" else master_gp.parent
    default_suffix = "-moises-assembled" if "moises" in str(stems_dir).lower() else "-assembled"
    default_out = default_out_dir / f"{master_gp.stem}{default_suffix}{master_gp.suffix}"
    resolved_out = (out if out is not None else default_out).resolve()
    gp_files = (
        sorted(
            p
            for p in stems_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".gp"
            and p.resolve() not in {master_gp.resolve(), resolved_out}
            and not p.stem.lower().endswith(("-assembled", "-moises-local", "-optimized", "-refined"))
        )
        if stems_dir.is_dir()
        else []
    )
    try:
        stems_dir, pre_resolved_audio, asm_sep_summary = _resolve_or_separate_stems_dir(
            master_gp,
            stems_dir,
            audio_file=audio_file,
            youtube=youtube,
            cache_dir=cache_dir,
            separator=separator,
            music_ai_key=music_ai_key,
            music_ai_workflow=music_ai_workflow,
            music_ai_base_url=music_ai_base_url,
            force_separate=force_separate,
            has_uploaded_gps=bool(gp_files),
        )
    except Exception as exc:
        console.print(f"[bold red]Error resolving/separating stems:[/bold red] {exc}")
        raise typer.Exit(code=1)
    if pre_resolved_audio is not None and audio_file is None:
        audio_file = pre_resolved_audio

    solo_wav_by_part, anchored_wav_by_part, _ = _discover_stem_wav_assets(
        stems_dir, auto_prep_if_missing=(not gp_files)
    )
    if not gp_files and not solo_wav_by_part:
        console.print(
            f"[bold red]Error:[/bold red] No stem .gp files or stem WAVs found in {stems_dir}. "
            "Supply stems, set `MUSIC_AI_API_KEY` (with `--youtube` / `--audio`), or pass `--separator demucs`."
        )
        raise typer.Exit(code=1)
    master_guitar_idxs = [
        t.track_index
        for t in master_tracks
        if t.is_fretted
        and t.note_count > 0
        and t.track_index != find_target_track("bass")
        and "bass" not in t.instrument_type.lower()
        and "bass" not in t.name.lower()
    ]
    if (
        find_target_track("lead") is not None
        and (find_target_track("rhythm") is None or len(master_guitar_idxs) >= 3)
        and not gp_files
    ):
        _coalesce_split_guitars_for_single_guitar_master(stems_dir, solo_wav_by_part, anchored_wav_by_part)

    def _classify_gp_part(gp_path: Path) -> str:
        sl = gp_path.stem.lower()
        if "lead" in sl or "solo" in sl:
            return "lead"
        if "rhythm" in sl or "rhy" in sl:
            return "rhythm"
        if "bass" in sl:
            return "bass"
        if "guitar" in sl or "gtr" in sl:
            return "guitar"
        return sl

    part_override: dict[Path, str] = {}
    swap_notices: list[str] = []

    def _guitar_track_indices(doc_c: GPDocument) -> list[int]:
        return [
            t.track_index
            for t in doc_c.list_tracks()
            if t.is_fretted
            and t.note_count > 0
            and "bass" not in t.instrument_type.lower()
            and "bass" not in t.name.lower()
            and (not t.tuning or min(t.tuning) >= 36)
        ]

    def _mean_cqt_for_gp(gp_c: Path, doc_c: GPDocument, idxs_c: list[int], wav_c: Path) -> float:
        sync_c: Optional[Path] = None
        if songsterr_runner is not None:
            align_ref = anchored_wav_by_part.get("lead") or anchored_wav_by_part.get("rhythm") or wav_c
            try:
                sync_c, _ = generate_sync_map_with_songsterr_runner(
                    gp_c, align_ref, songsterr_runner, cache_dir=cache_dir
                )
            except Exception:
                sync_c = None
        rep_c = audit_tab_against_audio(
            doc_c, None, idxs_c, cache_dir=cache_dir, sync_map_path=sync_c, stem_wav=wav_c
        )
        vals = [b.chroma_sim for b in rep_c.bars if b.chroma_sim is not None]
        return (sum(vals) / len(vals)) if vals else rep_c.mean_jaccard

    # 1. Auto-classify unlabeled Songsterr AI stem exports (e.g. "The Band-jemima surrender-12-20-2026(1).gp")
    unlabeled_guitar_gps: list[tuple[Path, GPDocument, list[int]]] = []
    explicit_parts = {
        _classify_gp_part(g)
        for g in gp_files
        if _classify_gp_part(g) in {"lead", "rhythm", "bass", "guitar"}
    }
    for gp in gp_files:
        raw_cls = _classify_gp_part(gp)
        if raw_cls in {"lead", "rhythm", "bass", "guitar"}:
            continue
        doc_u = GPDocument.load(gp)
        fretted_u = [t for t in doc_u.list_tracks() if t.is_fretted and t.note_count > 0]
        g_idxs_u = _guitar_track_indices(doc_u)
        if fretted_u and not g_idxs_u and "bass" not in explicit_parts:
            part_override[gp] = "bass"
            explicit_parts.add("bass")
            swap_notices.append(f"Auto-classified stem GP: {gp.name}->bass (bass tuning)")
        elif g_idxs_u:
            unlabeled_guitar_gps.append((gp, doc_u, g_idxs_u))

    if unlabeled_guitar_gps:
        if (
            len(unlabeled_guitar_gps) == 2
            and "lead" in solo_wav_by_part
            and "rhythm" in solo_wav_by_part
            and "lead" not in explicit_parts
            and "rhythm" not in explicit_parts
        ):
            (gp_a, doc_a, idx_a), (gp_b, doc_b, idx_b) = unlabeled_guitar_gps
            c_al = _mean_cqt_for_gp(gp_a, doc_a, idx_a, solo_wav_by_part["lead"])
            c_ar = _mean_cqt_for_gp(gp_a, doc_a, idx_a, solo_wav_by_part["rhythm"])
            c_bl = _mean_cqt_for_gp(gp_b, doc_b, idx_b, solo_wav_by_part["lead"])
            c_br = _mean_cqt_for_gp(gp_b, doc_b, idx_b, solo_wav_by_part["rhythm"])
            if (c_al + c_br) >= (c_ar + c_bl):
                part_override[gp_a], part_override[gp_b] = "lead", "rhythm"
                swap_notices.append(
                    f"Auto-classified stem GPs: {gp_a.name}->lead (CQT {c_al:.3f}), {gp_b.name}->rhythm (CQT {c_br:.3f})"
                )
            else:
                part_override[gp_a], part_override[gp_b] = "rhythm", "lead"
                swap_notices.append(
                    f"Auto-classified stem GPs: {gp_a.name}->rhythm (CQT {c_ar:.3f}), {gp_b.name}->lead (CQT {c_bl:.3f})"
                )
        else:
            for gp_u, doc_u, idx_u in unlabeled_guitar_gps:
                if "lead" in solo_wav_by_part and "rhythm" in solo_wav_by_part:
                    c_ul = _mean_cqt_for_gp(gp_u, doc_u, idx_u, solo_wav_by_part["lead"])
                    c_ur = _mean_cqt_for_gp(gp_u, doc_u, idx_u, solo_wav_by_part["rhythm"])
                    if "lead" in explicit_parts and "rhythm" not in explicit_parts:
                        chosen = "rhythm"
                    elif "rhythm" in explicit_parts and "lead" not in explicit_parts:
                        chosen = "lead"
                    else:
                        chosen = "lead" if c_ul >= c_ur else "rhythm"
                    part_override[gp_u] = chosen
                    explicit_parts.add(chosen)
                    swap_notices.append(
                        f"Auto-classified stem GP: {gp_u.name}->{chosen} (CQT lead={c_ul:.3f}, rhythm={c_ur:.3f})"
                    )
                elif (
                    "guitar" in solo_wav_by_part
                    and "lead" not in solo_wav_by_part
                    and "rhythm" not in solo_wav_by_part
                    and "guitar" not in explicit_parts
                ):
                    part_override[gp_u] = "guitar"
                    explicit_parts.add("guitar")
                    swap_notices.append(f"Auto-classified stem GP: {gp_u.name}->guitar (combined guitar stem)")
                elif "lead" not in explicit_parts:
                    part_override[gp_u] = "lead"
                    explicit_parts.add("lead")
                elif "rhythm" not in explicit_parts:
                    part_override[gp_u] = "rhythm"
                    explicit_parts.add("rhythm")

    # 2. Verify & auto-correct accidentally swapped `lead.gp` <-> `rhythm.gp` filenames
    lead_gp_cand = next((g for g in gp_files if (part_override.get(g) or _classify_gp_part(g)) == "lead"), None)
    rhy_gp_cand = next((g for g in gp_files if (part_override.get(g) or _classify_gp_part(g)) == "rhythm"), None)
    if (
        lead_gp_cand is not None
        and rhy_gp_cand is not None
        and lead_gp_cand not in part_override
        and rhy_gp_cand not in part_override
        and "lead" in solo_wav_by_part
        and "rhythm" in solo_wav_by_part
        and songsterr_runner is not None
    ):
        try:
            l_doc_chk = GPDocument.load(lead_gp_cand)
            r_doc_chk = GPDocument.load(rhy_gp_cand)
            l_idxs = _guitar_track_indices(l_doc_chk)
            r_idxs = _guitar_track_indices(r_doc_chk)
            if l_idxs and r_idxs:
                c_ll = _mean_cqt_for_gp(lead_gp_cand, l_doc_chk, l_idxs, solo_wav_by_part["lead"])
                c_lr = _mean_cqt_for_gp(lead_gp_cand, l_doc_chk, l_idxs, solo_wav_by_part["rhythm"])
                c_rl = _mean_cqt_for_gp(rhy_gp_cand, r_doc_chk, r_idxs, solo_wav_by_part["lead"])
                c_rr = _mean_cqt_for_gp(rhy_gp_cand, r_doc_chk, r_idxs, solo_wav_by_part["rhythm"])
                if (c_lr > c_ll + 0.05) and (c_rl > c_rr + 0.05) and ((c_lr + c_rl) - (c_ll + c_rr) >= 0.14):
                    part_override[lead_gp_cand] = "rhythm"
                    part_override[rhy_gp_cand] = "lead"
                    swap_notices.append(
                        f"Auto-corrected swapped guitar GPs: {lead_gp_cand.name}->rhythm (CQT {c_lr:.3f}>{c_ll:.3f}), "
                        f"{rhy_gp_cand.name}->lead (CQT {c_rl:.3f}>{c_rr:.3f})"
                    )
        except Exception:
            pass
    swap_notice = " | ".join(swap_notices)

    specs: list[TrackMergeSpec] = []
    part_by_spec_idx: list[str] = []
    used_targets: set[int] = set()
    for gp in gp_files:
        part = part_override.get(gp) or _classify_gp_part(gp)

        src_preview = GPDocument.load(gp)
        all_fretted = [t for t in src_preview.list_tracks() if t.is_fretted and t.note_count > 0]
        if part == "bass":
            part_fretted = [
                t
                for t in all_fretted
                if "bass" in t.instrument_type.lower()
                or "bass" in t.name.lower()
                or (bool(t.tuning) and min(t.tuning) < 36)
            ]
        elif part in ("lead", "rhythm", "guitar"):
            part_fretted = [
                t
                for t in all_fretted
                if "bass" not in t.instrument_type.lower()
                and "bass" not in t.name.lower()
                and (not t.tuning or min(t.tuning) >= 36)
            ]
        else:
            part_fretted = all_fretted

        def _track_role_priority(t_info: Any) -> tuple[int, int]:
            nl = t_info.name.lower()
            if part == "lead" and t_info.note_count >= 25:
                role_match = 1 if (("lead" in nl or "solo" in nl) and "rhythm" not in nl) else 0
                return (role_match, t_info.note_count)
            if part == "rhythm" and t_info.note_count >= 25:
                role_match = 1 if (("rhythm" in nl or "rhy" in nl or "acoustic" in nl) and "lead" not in nl) else 0
                return (role_match, t_info.note_count)
            return (0, t_info.note_count)

        active_fretted = sorted(part_fretted or all_fretted, key=_track_role_priority, reverse=True)
        align_wav = anchored_wav_by_part.get(part) or solo_wav_by_part.get(part)

        if part == "guitar" and len(active_fretted) >= 2 and find_target_track("rhythm") is not None:
            # Combined 2-guitar stem export (`GUITAR-drums.mp4`) onto a 2-guitar Master: map Lead & Rhythm slots directly
            lead_cands = [
                t for t in active_fretted if ("lead" in t.name.lower() or "solo" in t.name.lower()) and "rhythm" not in t.name.lower()
            ]
            rhy_cands = [
                t for t in active_fretted if ("rhythm" in t.name.lower() or "rhy" in t.name.lower() or "acoustic" in t.name.lower()) and "lead" not in t.name.lower()
            ]
            src_lead = lead_cands[0] if lead_cands else active_fretted[0]
            rem_after_lead = [t for t in active_fretted if t.track_index != src_lead.track_index]
            src_rhy = (
                next((t for t in rhy_cands if t.track_index != src_lead.track_index), None)
                or rem_after_lead[0]
            )
            extras_g = [
                t for t in active_fretted if t.track_index not in {src_lead.track_index, src_rhy.track_index}
            ]
            for sub_part, sub_tr in (("lead", src_lead), ("rhythm", src_rhy)):
                sub_tgt = find_target_track(sub_part)
                if sub_tgt is not None and sub_tgt in used_targets:
                    sub_tgt = None
                if sub_tgt is not None:
                    used_targets.add(sub_tgt)
                specs.append(
                    TrackMergeSpec(
                        source_gp=gp,
                        source_track_idx=sub_tr.track_index,
                        target_track_idx=sub_tgt,
                        align_audio=align_wav,
                    )
                )
                part_by_spec_idx.append(sub_part)
            for extra_i, extra_tr in enumerate(extras_g, start=3):
                if extra_tr.note_count < 16:
                    continue
                specs.append(
                    TrackMergeSpec(
                        source_gp=gp,
                        source_track_idx=extra_tr.track_index,
                        target_track_idx=None,
                        track_name=f"Guitar (Layer {extra_i})",
                        align_audio=align_wav,
                    )
                )
                part_by_spec_idx.append("rhythm")
            continue

        tgt = (
            (find_target_track("rhythm") if find_target_track("rhythm") is not None else find_target_track("lead"))
            if part == "guitar"
            else find_target_track(part)
        )
        if tgt is not None and tgt in used_targets:
            tgt = None
        if tgt is not None:
            used_targets.add(tgt)

        primary_src_idx = active_fretted[0].track_index if active_fretted else None
        specs.append(
            TrackMergeSpec(
                source_gp=gp,
                source_track_idx=primary_src_idx,
                target_track_idx=tgt,
                align_audio=align_wav,
            )
        )
        part_by_spec_idx.append(part)

        # Preserve secondary active fretted tracks from multi-guitar stem exports (e.g. Rhythm Clean/Arp + Chords or Outro layer)
        for extra_i, extra_tr in enumerate(active_fretted[1:], start=2):
            if extra_tr.note_count < 16:
                continue
            extra_label = f"{part.title()} Guitar (Layer {extra_i})" if part != "bass" else f"Bass (Layer {extra_i})"
            specs.append(
                TrackMergeSpec(
                    source_gp=gp,
                    source_track_idx=extra_tr.track_index,
                    target_track_idx=None,
                    track_name=extra_label,
                    align_audio=align_wav,
                )
            )
            part_by_spec_idx.append(part)

    yt_video_id: Optional[str] = None
    if youtube is not None:
        yt_video_id = extract_youtube_video_id(youtube)
    resolved_audio = audio_file
    if resolved_audio is None and youtube is not None:
        resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
    align_fallback = (
        resolved_audio
        or anchored_wav_by_part.get("rhythm")
        or anchored_wav_by_part.get("lead")
        or anchored_wav_by_part.get("guitar")
        or (next(iter(solo_wav_by_part.values())) if solo_wav_by_part else None)
    )

    sync_map_path: Optional[Path] = None
    if align_fallback is not None and songsterr_runner is not None:
        sync_map_path, _ = generate_sync_map_with_songsterr_runner(
            master_gp, align_fallback, songsterr_runner, cache_dir=cache_dir
        )

    # Always un-scramble Master Lead <-> Rhythm in `master_doc_preview` when both solo guitar stems exist
    # so `recover_empty_bars_from_master`, `preserve_master_articulations`, and `--select-best` always use
    # a clean un-scrambled Master reference; in partial/0-guitar-stem mode, also merge onto that un-scrambled base.
    uploaded_parts = set(part_by_spec_idx)
    partial_guitar_mode = ("guitar" not in uploaded_parts) and (
        "lead" not in uploaded_parts or "rhythm" not in uploaded_parts
    )
    unscramble_notice = ""
    merge_base_gp = master_gp
    tmp_unscrambled_gp: Optional[Path] = None
    if "guitar" in uploaded_parts:
        # Single-track combined `guitar.gp` replaces one Master guitar slot with the full guitar stem;
        # clear any un-targeted sibling Master guitar track in `merge_base_gp` so Master's old solo or
        # organ-bleed rhythm chatter isn't left behind alongside the full combined guitar track.
        m_lead_idx = find_target_track("lead")
        m_rhy_idx = find_target_track("rhythm")
        sibling_to_clear = [
            gi
            for gi in (m_lead_idx, m_rhy_idx)
            if gi is not None and gi not in used_targets
        ]
        if sibling_to_clear:
            from ai_tab_refiner.merge import _replace_bar_with_empty_rest

            base_clean = GPDocument.load(master_gp)
            bar_qs = {mb.bar_index: mb.quarter_length for mb in base_clean.get_master_bars()}
            for gi in sibling_to_clear:
                for b_i in range(base_clean.num_bars):
                    _replace_bar_with_empty_rest(base_clean, gi, b_i, bar_qs.get(b_i, 4.0))
            base_clean._reindex()
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_unscrambled_gp = cache_dir / f"_{master_gp.stem}_combined_gtr_base.gp"
            base_clean.save(tmp_unscrambled_gp)
            merge_base_gp = tmp_unscrambled_gp
    elif "lead" in solo_wav_by_part and "rhythm" in solo_wav_by_part:
        m_lead_idx = find_target_track("lead")
        m_rhy_idx = find_target_track("rhythm")
        if m_lead_idx is not None and m_rhy_idx is not None and m_lead_idx != m_rhy_idx:
            urep = unscramble_master_guitars_with_stems(
                master_doc_preview,
                m_lead_idx,
                m_rhy_idx,
                lead_wav=solo_wav_by_part["lead"],
                rhythm_wav=solo_wav_by_part["rhythm"],
                sync_map_path=sync_map_path,
                cache_dir=cache_dir,
            )
            if urep.total_changed_bars > 0 and partial_guitar_mode:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_unscrambled_gp = cache_dir / f"_{master_gp.stem}_pre_unscrambled.gp"
                master_doc_preview.save(tmp_unscrambled_gp)
                merge_base_gp = tmp_unscrambled_gp
                unscramble_notice = (
                    f"Pre-merge Moises un-scramble: moved {len(urep.moved_lead_to_rhythm_bars)} Lead->Rhythm, "
                    f"{len(urep.moved_rhythm_to_lead_bars)} Rhythm->Lead, swapped {len(urep.swapped_dual_bars)} dual | "
                    f"cleared {len(urep.cleared_silent_lead_bars) + len(urep.cleared_silent_rhythm_bars)} silent-bleed bars"
                )

    try:
        merged_doc, merge_res = merge_stem_tracks(
            merge_base_gp,
            specs,
            audio_path=align_fallback,
            songsterr_runner_dir=songsterr_runner,
            cache_dir=cache_dir,
            master_sync_map=sync_map_path,
        )
    finally:
        if tmp_unscrambled_gp is not None:
            tmp_unscrambled_gp.unlink(missing_ok=True)

    part_by_target_idx: dict[int, str] = {}
    targets_by_part: dict[str, list[int]] = {}
    extra_guitar_targets: list[int] = []
    for spec, tr_rep, part in zip(specs, merge_res.tracks, part_by_spec_idx):
        part_by_target_idx[tr_rep.target_track_idx] = part
        targets_by_part.setdefault(part, []).append(tr_rep.target_track_idx)
        if spec.target_track_idx is None and part in ("lead", "rhythm", "guitar"):
            extra_guitar_targets.append(tr_rep.target_track_idx)

    orig_track_count = len(master_doc_preview.list_tracks())

    # 1. Smart 2-guitar (or 1-guitar power-trio) condensation FIRST (audio-aware so split Rhythm layers
    # are never dumped onto silent Lead bars, and consuming extra temporary tracks cleanly).
    condense_summary = ""
    final_lead_idx: Optional[int] = None
    final_rhy_idx: Optional[int] = None
    folded_lead_bars: set[int] = set()
    folded_rhy_bars: set[int] = set()
    if condense_guitars:
        lead_targets = targets_by_part.get("lead", [])
        rhy_targets = targets_by_part.get("rhythm", [])
        gtr_targets = targets_by_part.get("guitar", [])
        lead_idx = lead_targets[0] if lead_targets else (
            gtr_targets[0] if (gtr_targets and find_target_track("rhythm") is None) else find_target_track("lead")
        )
        rhy_idx = rhy_targets[0] if rhy_targets else (
            gtr_targets[0] if (gtr_targets and find_target_track("rhythm") is not None) else find_target_track("rhythm")
        )
        single_guitar_condense = (
            lead_idx is not None and rhy_idx is None and bool(extra_guitar_targets)
        )
        if (lead_idx is not None and rhy_idx is not None and lead_idx != rhy_idx) or single_guitar_condense:
            eff_rhy_idx = rhy_idx if rhy_idx is not None else lead_idx
            assert lead_idx is not None and eff_rhy_idx is not None
            lead_rms_map: Optional[dict[int, float]] = None
            rhy_rms_map: Optional[dict[int, float]] = None
            l_rms_wav = solo_wav_by_part.get("lead") or (solo_wav_by_part.get("guitar") if single_guitar_condense else None)
            if l_rms_wav is not None and lead_idx < len(merged_doc.list_tracks()):
                rep_l_rms = audit_tab_against_audio(
                    merged_doc,
                    None,
                    [lead_idx],
                    cache_dir=cache_dir,
                    sync_map_path=sync_map_path,
                    stem_wav=l_rms_wav,
                )
                lead_rms_map = {b.bar_index: b.guitar_db for b in rep_l_rms.bars if b.guitar_db is not None}
            if not single_guitar_condense and "rhythm" in solo_wav_by_part and eff_rhy_idx < len(merged_doc.list_tracks()):
                rep_r_rms = audit_tab_against_audio(
                    merged_doc,
                    None,
                    [eff_rhy_idx],
                    cache_dir=cache_dir,
                    sync_map_path=sync_map_path,
                    stem_wav=solo_wav_by_part["rhythm"],
                )
                rhy_rms_map = {b.bar_index: b.guitar_db for b in rep_r_rms.bars if b.guitar_db is not None}
            crep = condense_guitar_layers(
                merged_doc,
                lead_idx,
                eff_rhy_idx,
                extra_guitar_targets,
                original_master_doc=master_doc_preview,
                preserve_master_articulations=True,
                lead_bar_rms_db=lead_rms_map,
                rhythm_bar_rms_db=rhy_rms_map,
            )
            final_lead_idx = crep.lead_track_idx
            final_rhy_idx = crep.rhythm_track_idx if not single_guitar_condense else None
            folded_lead_bars = set(crep.cross_folded_lead_bar_indices)
            folded_rhy_bars = set(crep.cross_folded_rhythm_bar_indices)
            silent_parts: list[str] = []
            if crep.dropped_silent_lead_bars:
                silent_parts.append(f"{crep.dropped_silent_lead_bars} silent-lead")
            if crep.dropped_silent_rhythm_bars:
                silent_parts.append(f"{crep.dropped_silent_rhythm_bars} silent-rhythm")
            silent_lbl = (", " + ", ".join(silent_parts)) if silent_parts else ""
            condense_summary = (
                f"2-guitar condense: folded {crep.folded_to_lead_bars} bars->Lead, "
                f"{crep.folded_to_rhythm_bars} bars->Rhythm | dropped {crep.dropped_duplicate_bars} dupes, "
                f"{crep.dropped_third_layer_bars} 3rd-layer{silent_lbl} | "
                f"preserved {crep.preserved_master_articulation_bars} master articulation bars"
            )

    # Resolve primary surviving track index per part after condensation (falling back to Master tracks
    # for skipped stems like Bass or a skipped Guitar stem so they still receive solo-WAV refinement!)
    active_target_by_part: dict[str, int] = {}
    combined_guitar_only_asm = (
        "guitar" in solo_wav_by_part
        and "lead" not in solo_wav_by_part
        and "rhythm" not in solo_wav_by_part
    )
    if final_lead_idx is not None:
        active_target_by_part["lead"] = final_lead_idx
    elif targets_by_part.get("lead"):
        active_target_by_part["lead"] = targets_by_part["lead"][0]
    elif targets_by_part.get("guitar") and find_target_track("rhythm") is None:
        active_target_by_part["lead"] = targets_by_part["guitar"][0]
    elif ("lead" in solo_wav_by_part or combined_guitar_only_asm) and find_target_track("lead") is not None:
        active_target_by_part["lead"] = find_target_track("lead")  # type: ignore[assignment]
    if final_rhy_idx is not None:
        active_target_by_part["rhythm"] = final_rhy_idx
    elif targets_by_part.get("rhythm"):
        active_target_by_part["rhythm"] = targets_by_part["rhythm"][0]
    elif targets_by_part.get("guitar") and find_target_track("rhythm") is not None:
        active_target_by_part["rhythm"] = targets_by_part["guitar"][0]
    elif ("rhythm" in solo_wav_by_part or combined_guitar_only_asm) and find_target_track("rhythm") is not None:
        active_target_by_part["rhythm"] = find_target_track("rhythm")  # type: ignore[assignment]
    if targets_by_part.get("bass"):
        active_target_by_part["bass"] = targets_by_part["bass"][0]
    elif "bass" in solo_wav_by_part and find_target_track("bass") is not None:
        active_target_by_part["bass"] = find_target_track("bass")  # type: ignore[assignment]

    # 2. Recover stem dropout, onset-collapsed, chord-chattering, or pitch-mismatch bars from Master GP
    # whenever the solo stem WAV confirms Master is decisively better.
    recovery_summaries: list[str] = []
    if (
        combined_guitar_only_asm
        and "guitar" in solo_wav_by_part
        and merged_doc.num_bars == master_doc_preview.num_bars
        and "lead" in active_target_by_part
        and "rhythm" in active_target_by_part
    ):
        comb_rep = reconcile_combined_guitar_stem_tracks(
            merged_doc,
            master_doc_preview,
            active_target_by_part["lead"],
            active_target_by_part["rhythm"],
            guitar_wav=solo_wav_by_part["guitar"],
            sync_map_path=sync_map_path,
            cache_dir=cache_dir,
        )
        comb_notes: list[str] = []
        if comb_rep.cleared_drum_bleed_bars:
            comb_notes.append(f"stripped {len(comb_rep.cleared_drum_bleed_bars)} silent drum-bleed bar(s)")
        if comb_rep.deduplicated_unison_bars:
            comb_notes.append(f"deduplicated {len(comb_rep.deduplicated_unison_bars)} unison solo bar(s)")
        if comb_rep.consolidated_to_rhythm_bars:
            comb_notes.append(f"consolidated {len(comb_rep.consolidated_to_rhythm_bars)} 1-gtr intro/verse bar(s)->Rhythm")
        if comb_rep.recovered_lead_bars:
            comb_notes.append(f"recovered {len(comb_rep.recovered_lead_bars)} Lead bar(s)")
        if comb_rep.recovered_rhythm_bars:
            comb_notes.append(f"recovered {len(comb_rep.recovered_rhythm_bars)} Rhythm backing bar(s)")
        if comb_notes:
            recovery_summaries.append("Combined guitar stem: " + ", ".join(comb_notes))

    if solo_wav_by_part and merged_doc.num_bars == master_doc_preview.num_bars:
        for part in ("bass", "lead", "rhythm"):
            t_idx = active_target_by_part.get(part)
            solo_wav = solo_wav_by_part.get(part)
            is_single_gtr_combined = (
                part == "lead"
                and solo_wav is None
                and combined_guitar_only_asm
                and "rhythm" not in active_target_by_part
            )
            if is_single_gtr_combined:
                solo_wav = solo_wav_by_part.get("guitar")
            if t_idx is None or solo_wav is None or t_idx >= orig_track_count or t_idx >= len(merged_doc.list_tracks()):
                continue
            skip_bars = folded_lead_bars if part == "lead" else (folded_rhy_bars if part == "rhythm" else set())
            rep_s = audit_tab_against_audio(
                merged_doc, None, [t_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav
            )
            if part in uploaded_parts or (is_single_gtr_combined and "guitar" in uploaded_parts):
                cleared_bleed = strip_silent_stem_drum_bleed(
                    merged_doc,
                    t_idx,
                    rep_s,
                    skip_bar_indices=skip_bars,
                )
                if cleared_bleed:
                    rep_s = audit_tab_against_audio(
                        merged_doc, None, [t_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav
                    )
                    recovery_summaries.append(
                        f"T{t_idx} ({part}): stripped {len(cleared_bleed)} silent drum-bleed bar(s)"
                    )
            rep_m = audit_tab_against_audio(
                master_doc_preview, None, [t_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav
            )
            rec_bars = recover_empty_bars_from_master(
                merged_doc,
                t_idx,
                master_doc_preview,
                t_idx,
                rep_s,
                rep_m,
                skip_bar_indices=skip_bars,
            )
            if rec_bars:
                bar_lbls = ", ".join(str(b + 1) for b in rec_bars)
                recovery_summaries.append(f"T{t_idx} ({part}): recovered {len(rec_bars)} bar(s) [{bar_lbls}]")

    # 3. Best-source selection (--select-best) BEFORE per-stem refine so we refine the actual winner!
    best_source_notes: list[str] = []
    reverted_guitar_parts: set[str] = set()
    if select_best and solo_wav_by_part:
        for part_key in ("bass",):
            solo_wav = solo_wav_by_part.get(part_key)
            t_idx = active_target_by_part.get(part_key)
            if solo_wav is None or t_idx is None or t_idx >= orig_track_count or t_idx >= len(merged_doc.list_tracks()):
                continue
            rep_m = audit_tab_against_audio(
                master_doc_preview, None, [t_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav
            )
            rep_s = audit_tab_against_audio(
                merged_doc, None, [t_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav
            )
            sc_m = score_audit_report(rep_m)
            sc_s = score_audit_report(rep_s)
            if sc_m > sc_s + 0.005:
                restore_track_from_master(merged_doc, t_idx, master_doc_preview, t_idx)
                best_source_notes.append(f"T{t_idx} ({part_key}): kept Master ({sc_m:.3f} > Stem {sc_s:.3f})")
            else:
                best_source_notes.append(f"T{t_idx} ({part_key}): kept Stem ({sc_s:.3f} >= Master {sc_m:.3f})")

        l_idx = active_target_by_part.get("lead") if "lead" in active_target_by_part else find_target_track("lead")
        r_idx = active_target_by_part.get("rhythm") if "rhythm" in active_target_by_part else find_target_track("rhythm")
        valid_l = l_idx if (l_idx is not None and l_idx < orig_track_count and l_idx < len(merged_doc.list_tracks())) else None
        valid_r = r_idx if (r_idx is not None and r_idx < orig_track_count and r_idx < len(merged_doc.list_tracks())) else None
        g_pair = [i for i in (valid_l, valid_r) if i is not None]
        if g_pair:
            rep_m_lead = rep_s_lead = None
            rep_m_rhy_pair = rep_s_rhy_pair = None
            rep_m_rhy_solo = rep_s_rhy_solo = None
            if valid_l is not None and "lead" in solo_wav_by_part:
                rep_m_lead = audit_tab_against_audio(
                    master_doc_preview, None, [valid_l], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["lead"]
                )
                rep_s_lead = audit_tab_against_audio(
                    merged_doc, None, [valid_l], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["lead"]
                )
            if "rhythm" in solo_wav_by_part:
                rep_m_rhy_pair = audit_tab_against_audio(
                    master_doc_preview, None, g_pair, cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["rhythm"]
                )
                rep_s_rhy_pair = audit_tab_against_audio(
                    merged_doc, None, g_pair, cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["rhythm"]
                )
                if valid_r is not None:
                    rep_m_rhy_solo = audit_tab_against_audio(
                        master_doc_preview, None, [valid_r], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["rhythm"]
                    )
                    rep_s_rhy_solo = audit_tab_against_audio(
                        merged_doc, None, [valid_r], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["rhythm"]
                    )
            g_decision = select_best_guitar_sources(
                merged_doc,
                master_doc_preview,
                valid_l,
                valid_r,
                rep_master_lead=rep_m_lead,
                rep_stem_lead=rep_s_lead,
                rep_master_rhythm_pair=rep_m_rhy_pair,
                rep_stem_rhythm_pair=rep_s_rhy_pair,
                rep_master_rhythm_solo=rep_m_rhy_solo,
                rep_stem_rhythm_solo=rep_s_rhy_solo,
                cross_folded_lead_bars=folded_lead_bars,
                cross_folded_rhythm_bars=folded_rhy_bars,
                apply=True,
            )
            if g_decision is not None:
                if g_decision.kept_master_lead:
                    reverted_guitar_parts.add("lead")
                if g_decision.kept_master_rhythm:
                    reverted_guitar_parts.add("rhythm")
                best_source_notes.append(g_decision.summary)
            elif combined_guitar_only_asm and "guitar" in solo_wav_by_part:
                rep_m_u = audit_tab_against_audio(
                    master_doc_preview, None, g_pair, cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["guitar"]
                )
                rep_s_u = audit_tab_against_audio(
                    merged_doc, None, g_pair, cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["guitar"]
                )
                sc_mu = score_audit_report(rep_m_u)
                sc_su = score_audit_report(rep_s_u)
                if sc_mu > sc_su + 0.005:
                    for gi in g_pair:
                        restore_track_from_master(merged_doc, gi, master_doc_preview, gi)
                    reverted_guitar_parts.update(("lead", "rhythm"))
                    best_source_notes.append(f"Guitars {g_pair}: kept Master ({sc_mu:.3f} > Stem {sc_su:.3f})")
                else:
                    best_source_notes.append(f"Guitars {g_pair}: kept Stem ({sc_su:.3f} >= Master {sc_mu:.3f})")

    # 4. Run per-stem audio refinement on the WINNING surviving tracks!
    refine_summaries: list[str] = []
    if refine_stems and solo_wav_by_part:
        surviving_guitars = [
            active_target_by_part[p]
            for p in ("lead", "rhythm")
            if p in active_target_by_part and active_target_by_part[p] < len(merged_doc.list_tracks())
        ]
        for part in ("bass", "lead", "rhythm"):
            t_idx = active_target_by_part.get(part)
            solo_wav = solo_wav_by_part.get(part)
            use_combined_gtr_wav = False
            if solo_wav is None and combined_guitar_only_asm and part in ("lead", "rhythm"):
                solo_wav = solo_wav_by_part.get("guitar")
                use_combined_gtr_wav = True
            if t_idx is None or solo_wav is None or t_idx >= len(merged_doc.list_tracks()):
                continue
            is_uploaded_stem = ((part in uploaded_parts) or ("guitar" in uploaded_parts and part in ("lead", "rhythm"))) and (
                part not in reverted_guitar_parts
            )
            ctx_tracks = surviving_guitars if (use_combined_gtr_wav and surviving_guitars) else [t_idx]
            fill_ctx_tracks = (
                surviving_guitars
                if ((use_combined_gtr_wav or not partial_guitar_mode or not is_uploaded_stem) and part in ("lead", "rhythm") and surviving_guitars)
                else [t_idx]
            )
            prot_bars: frozenset[int] = frozenset()
            prot_fill: frozenset[int] = frozenset()
            if not reverted_guitar_parts:
                if part == "lead":
                    prot_bars = frozenset(folded_lead_bars)
                    prot_fill = frozenset(folded_rhy_bars)
                elif part == "rhythm":
                    prot_bars = frozenset(folded_rhy_bars)
                    prot_fill = frozenset(folded_lead_bars)
            ref_cfg = (
                RefineConfig(protected_ghost_bars=prot_bars, protected_fill_bars=prot_fill)
                if is_uploaded_stem
                else RefineConfig(min_fill_rms_db=-15.0, protected_ghost_bars=prot_bars, protected_fill_bars=prot_fill)
            )
            ref_res = refine_track_against_audio(
                merged_doc,
                resolved_audio,
                t_idx,
                context_tracks=ctx_tracks,
                fill_context_tracks=fill_ctx_tracks,
                cache_dir=cache_dir,
                sync_map_path=sync_map_path,
                config=ref_cfg,
                apply=True,
                youtube_video_id=yt_video_id,
                stem_wav=solo_wav,
            )
            diff_md = cache_dir / f"{master_gp.stem}_assembled_track{t_idx}_diff.md"
            write_refine_diff_markdown(ref_res, diff_md)
            refine_summaries.append(
                f"Track {t_idx} ({part}): {len(ref_res.changes)} audio fix(es) vs {solo_wav.name}"
            )

    unhalve_info = merged_doc.auto_unhalve_halftime_grid() if auto_unhalve else None
    if (
        unhalve_info is not None
        and sync_map_path is not None
        and solo_wav_by_part
        and uploaded_parts
    ):
        # Half-time stem exports glue two real 4/4 measures into one 2x-long bar, which can
        # hide a 1-measure stem dropout or sub-bar chord mismatch (e.g. Bar 97 empty first half
        # or Bar 94 wrong-chord second half on *The Chain*). Recover sub-bar Master winners now
        # on the expanded 2x-BPM grid using exact midpoint-split sync windows.
        raw_sm = json.loads(Path(sync_map_path).read_text(encoding="utf-8"))
        raw_sm_bars = raw_sm.get("bars", [])
        if len(raw_sm_bars) == unhalve_info[0]:
            split_bars_json = []
            for idx_b, b_entry in enumerate(raw_sm_bars):
                s_sec = float(b_entry["start_sec"])
                e_sec = float(b_entry["end_sec"])
                m_sec = round(0.5 * (s_sec + e_sec), 6)
                split_bars_json.append({"bar_index": 2 * idx_b, "start_sec": s_sec, "end_sec": m_sec})
                split_bars_json.append({"bar_index": 2 * idx_b + 1, "start_sec": m_sec, "end_sec": e_sec})
            unhalved_sm_path = cache_dir / "sync_maps" / f"{Path(sync_map_path).stem}_2x_unhalved.json"
            unhalved_sm_path.parent.mkdir(parents=True, exist_ok=True)
            unhalved_sm_path.write_text(json.dumps({"bars": split_bars_json}, indent=2), encoding="utf-8")

            master_unhalved = deepcopy(master_doc_preview)
            master_unhalved.unhalve_halftime_grid()
            if master_unhalved.num_bars == merged_doc.num_bars:
                if (
                    combined_guitar_only_asm
                    and bool(uploaded_parts & {"guitar", "lead", "rhythm"})
                    and "guitar" in solo_wav_by_part
                    and "rhythm" not in reverted_guitar_parts
                ):
                    ul_idx = active_target_by_part.get("lead") if "lead" in active_target_by_part else find_target_track("lead")
                    ur_idx = active_target_by_part.get("rhythm") if "rhythm" in active_target_by_part else find_target_track("rhythm")
                    if ur_idx is not None and ur_idx < orig_track_count and ur_idx < len(merged_doc.list_tracks()):
                        u_pair = [i for i in (ul_idx, ur_idx) if i is not None and i < len(merged_doc.list_tracks())]
                        skip_2x = (
                            {n.bar_index for n in merged_doc.get_track_notes(ul_idx)}
                            if (ul_idx is not None and ul_idx != ur_idx and ul_idx < len(merged_doc.list_tracks()))
                            else set()
                        )
                        rep_s_2x = audit_tab_against_audio(
                            merged_doc, None, u_pair, cache_dir=cache_dir, sync_map_path=unhalved_sm_path, stem_wav=solo_wav_by_part["guitar"]
                        )
                        rep_m_2x = audit_tab_against_audio(
                            master_unhalved, None, u_pair, cache_dir=cache_dir, sync_map_path=unhalved_sm_path, stem_wav=solo_wav_by_part["guitar"]
                        )
                        rec_2x = recover_empty_bars_from_master(
                            merged_doc,
                            ur_idx,
                            master_unhalved,
                            ur_idx,
                            rep_s_2x,
                            rep_m_2x,
                            skip_bar_indices=skip_2x,
                        )
                        if rec_2x:
                            lbls_2x = ", ".join(str(b + 1) for b in rec_2x)
                            recovery_summaries.append(
                                f"T{ur_idx} (rhythm post-unhalve): recovered {len(rec_2x)} sub-bar(s) [{lbls_2x}]"
                            )
                else:
                    for part_2x in ("lead", "rhythm", "bass"):
                        if part_2x not in uploaded_parts or part_2x in reverted_guitar_parts:
                            continue
                        t_2x = active_target_by_part.get(part_2x)
                        wav_2x = solo_wav_by_part.get(part_2x)
                        if t_2x is None or wav_2x is None or t_2x >= orig_track_count or t_2x >= len(merged_doc.list_tracks()):
                            continue
                        orig_skip = (
                            folded_lead_bars if part_2x == "lead" else (folded_rhy_bars if part_2x == "rhythm" else set())
                        )
                        skip_2x = {2 * b for b in orig_skip} | {2 * b + 1 for b in orig_skip}
                        rep_s_2x = audit_tab_against_audio(
                            merged_doc, None, [t_2x], cache_dir=cache_dir, sync_map_path=unhalved_sm_path, stem_wav=wav_2x
                        )
                        rep_m_2x = audit_tab_against_audio(
                            master_unhalved, None, [t_2x], cache_dir=cache_dir, sync_map_path=unhalved_sm_path, stem_wav=wav_2x
                        )
                        rec_2x = recover_empty_bars_from_master(
                            merged_doc,
                            t_2x,
                            master_unhalved,
                            t_2x,
                            rep_s_2x,
                            rep_m_2x,
                            skip_bar_indices=skip_2x,
                        )
                        if rec_2x:
                            lbls_2x = ", ".join(str(b + 1) for b in rec_2x)
                            recovery_summaries.append(
                                f"T{t_2x} ({part_2x} post-unhalve): recovered {len(rec_2x)} sub-bar(s) [{lbls_2x}]"
                            )

    eff_asm_tunings = sync_manifest_track_tunings(
        stems_dir, track_tuning, clear=clear_track_tunings
    )
    asm_retune_reports: list[TrackRetuneReport] = []
    if eff_asm_tunings:
        try:
            asm_retune_reports = apply_track_tuning_overrides(
                merged_doc, eff_asm_tunings, optimize_after=False
            )
        except ValueError as exc:
            console.print(f"[bold red]Error applying --track-tuning:[/bold red] {exc}")
            raise typer.Exit(code=1)

    continuity_summary = ""
    if condense_guitars:
        cont_l_idx = active_target_by_part.get("lead") if "lead" in active_target_by_part else find_target_track("lead")
        cont_r_idx = active_target_by_part.get("rhythm") if "rhythm" in active_target_by_part else find_target_track("rhythm")
        if (
            cont_l_idx is not None
            and cont_r_idx is not None
            and cont_l_idx != cont_r_idx
            and cont_l_idx < len(merged_doc.list_tracks())
            and cont_r_idx < len(merged_doc.list_tracks())
        ):
            cont_rep = consolidate_single_guitar_keys_phrases(merged_doc, cont_l_idx, cont_r_idx)
            if cont_rep.total_moved_bars > 0:
                move_parts: list[str] = []
                if cont_rep.moved_lead_to_rhythm_bars:
                    lbls = ", ".join(str(b + 1) for b in cont_rep.moved_lead_to_rhythm_bars)
                    move_parts.append(
                        f"{len(cont_rep.moved_lead_to_rhythm_bars)} Lead->Rhythm bar(s) [{lbls}]"
                    )
                if cont_rep.moved_rhythm_to_lead_bars:
                    lbls = ", ".join(str(b + 1) for b in cont_rep.moved_rhythm_to_lead_bars)
                    move_parts.append(
                        f"{len(cont_rep.moved_rhythm_to_lead_bars)} Rhythm->Lead bar(s) [{lbls}]"
                    )
                continuity_summary = (
                    f"1-guitar+keys continuity: consolidated {cont_rep.consolidated_phrases} phrase(s) "
                    f"({' | '.join(move_parts)})"
                )

    fretted = [t.track_index for t in merged_doc.list_tracks() if t.is_fretted]
    asm_ergo_before = analyze_tracks_ergonomics(merged_doc, fretted) if fretted else []
    asm_defects_before = sum(r.hard_defect_count for r in asm_ergo_before)
    opt_res = optimize_tracks(merged_doc, fretted, apply=True) if fretted else []
    asm_ergo_after = analyze_tracks_ergonomics(merged_doc, fretted) if fretted else []
    asm_defects_after = sum(r.hard_defect_count for r in asm_ergo_after)
    reloc = sum(r.relocated_notes for r in opt_res)
    tot = sum(r.total_notes for r in opt_res)

    out_path = out if out is not None else default_out
    merged_doc.save(out_path)

    cleanup_summary = ""
    if auto_cleanup:
        crep = cleanup_moises_stems_dir(
            stems_dir,
            stage="post_assemble",
            master_stem=master_gp.stem,
        )
        notes_c: list[str] = []
        if relocated_master:
            notes_c.append(f"moved Master -> {master_gp}")
        if crep.removed_files > 0:
            notes_c.append(f"pruned {crep.removed_files} redundant file(s) ({crep.reclaimed_mb:.1f} MB reclaimed)")
        if notes_c:
            cleanup_summary = "Auto-cleanup: " + " | ".join(notes_c)

    yt_uploaded: dict[str, YouTubeUploadResult] = {}
    if upload_youtube and built_mp4s:
        try:
            uploader = YouTubeStemUploader(
                client_secrets_path=youtube_client_secrets,
                token_cache_path=youtube_token_cache,
            )
            yt_uploaded = upload_stem_mp4s_for_dir(
                stems_dir,
                built_mp4s,
                uploader=uploader,
                privacy_status="unlisted",
                force=force_upload,
            )
        except Exception as exc:
            console.print(f"[bold red]Error uploading recommended MP4s to YouTube:[/bold red] {exc}")
            raise typer.Exit(code=1)

    asm_def_color = "bold green" if asm_defects_after == 0 else "bold yellow"
    details = [
        f"Master: [cyan]{master_gp.name}[/cyan]",
        f"Merged stem GPs: [bold green]{len(merge_res.tracks)}[/bold green] "
        + "(" + ", ".join(f"T{t.target_track_idx}<-{Path(t.source_gp).name}[{t.mode}]" for t in merge_res.tracks) + ")",
        f"Final tracks: [bold cyan]{len(merged_doc.list_tracks())}[/bold cyan] | "
        f"Bars: [bold cyan]{merged_doc.num_bars}[/bold cyan] | "
        f"Fretboard optimized: [green]{reloc}/{tot}[/green] notes relocated across tracks {fretted} | "
        f"Ergonomics audit: [{asm_def_color}]{asm_defects_before} -> {asm_defects_after} defects[/{asm_def_color}]",
    ]
    if swap_notice:
        details.append(swap_notice)
    if asm_sep_summary:
        details.append(asm_sep_summary)
    if unscramble_notice:
        details.append(unscramble_notice)
    if unhalve_info is not None:
        ob, nb, tcs = unhalve_info
        bpm_lbl = ", ".join(f"{o:g}->{n:g} BPM" for o, n in tcs[:3])
        details.append(f"Half-time tempo fix: [bold green]{ob} -> {nb} bars[/bold green] ({bpm_lbl})")
    if asm_retune_reports:
        rt_lbl = " | ".join(
            f"T{rr.track_idx} ({rr.track_name}) -> {rr.label}"
            + (f" + Capo {rr.capo}" if rr.capo > 0 else "")
            + (f" ({rr.adapted_chord_beats} chord beat(s) adapted)" if rr.adapted_chord_beats else "")
            for rr in asm_retune_reports
        )
        details.append(f"Track tunings: [bold yellow]{rt_lbl}[/bold yellow]")
    if condense_summary:
        details.append(condense_summary)
    if continuity_summary:
        details.append(continuity_summary)
    if recovery_summaries:
        details.append("Master bar recovery: " + " | ".join(recovery_summaries))
    if best_source_notes:
        details.append("Best-source selection: " + " | ".join(best_source_notes))
    if refine_summaries:
        details.append("Per-stem audio refine: " + " | ".join(refine_summaries))
    if cleanup_summary:
        details.append(f"[dim]{cleanup_summary}[/dim]")
    details.append(f"Saved final GP: [bold green]{out_path}[/bold green]")

    console.print(Panel("\n".join(details), title="Stem Assembly Complete", expand=False))
    _print_ergonomics_table(asm_ergo_after)


@app.command()
def cleanup(
    workspace_dir: Path = typer.Argument(
        Path("workspace"),
        exists=True,
        file_okay=False,
        help="Workspace root directory to organize (`masters/` + per-song `moises/<slug>/` pruning).",
    ),
) -> None:
    """Organize `workspace/` and prune redundant raw WAVs, unused mixes, and finished YouTube MP4s."""
    rep = cleanup_workspace(workspace_dir)
    lines = [
        f"Workspace: [cyan]{workspace_dir.resolve()}[/cyan]",
        f"Relocated raw Master GPs -> masters/: [bold green]{len(rep.relocated_masters)}[/bold green]",
        f"Pruned redundant files: [bold green]{rep.removed_files}[/bold green] "
        f"([bold cyan]{rep.reclaimed_mb:.1f} MB[/bold cyan] reclaimed)",
    ]
    console.print(Panel("\n".join(lines), title="Workspace Cleanup Complete", expand=False))


def _verify_and_refresh_single_gp(task: tuple[str, str, bool]) -> dict[str, Any]:
    """Worker for `verify-corpus`: optionally re-optimize, validate GP8 invariants, and audit ergonomics."""
    gp_str, masters_dir_str, refresh = task
    gp_file = Path(gp_str)
    masters_dir = Path(masters_dir_str)
    doc = GPDocument.load(gp_file)
    tracks = doc.list_tracks()
    fretted_idxs = [t.track_index for t in tracks if t.is_fretted]

    changed_notes = 0
    errors: list[str] = []
    if refresh and fretted_idxs:
        before_notes = {
            ti: [(n.occurrence_key, n.midi, n.string_idx, n.fret) for n in doc.get_track_notes(ti)]
            for ti in fretted_idxs
        }
        optimize_tracks(doc, fretted_idxs, apply=True)
        for ti in fretted_idxs:
            after_notes = [
                (n.occurrence_key, n.midi, n.string_idx, n.fret) for n in doc.get_track_notes(ti)
            ]
            if [x[:2] for x in before_notes[ti]] != [x[:2] for x in after_notes]:
                errors.append(f"T{ti} MIDI sequence changed during refresh")
            changed_notes += sum(1 for a, b in zip(before_notes[ti], after_notes) if a != b)
        if changed_notes > 0 and not errors:
            doc.save(gp_file)

    # Check unique <Bar id> and <Voice id> across all MasterBar slots
    bar_ids: list[str] = []
    voice_ids: list[str] = []
    bars_by_id = {b.attrib.get("id"): b for b in doc.root.findall("./Bars/Bar")}
    for mb in doc.root.findall("./MasterBars/MasterBar"):
        b_list = (mb.findtext("Bars") or "").split()
        bar_ids.extend(b_list)
        for bid in b_list:
            b_el = bars_by_id.get(bid)
            if b_el is None:
                errors.append(f"Missing <Bar id={bid}>")
            else:
                v_list = [v for v in (b_el.findtext("Voices") or "").split() if v != "-1"]
                voice_ids.extend(v_list)
    if len(bar_ids) != len(set(bar_ids)):
        errors.append(f"Duplicate <Bar id> across MasterBars ({len(bar_ids)} vs {len(set(bar_ids))})")
    if len(voice_ids) != len(set(voice_ids)):
        errors.append(f"Duplicate <Voice id> across Bars ({len(voice_ids)} vs {len(set(voice_ids))})")

    ergo_reports = analyze_tracks_ergonomics(doc, fretted_idxs) if fretted_idxs else []
    defects = sum(er.hard_defect_count for er in ergo_reports)
    shifts = sum(len(er.large_shifts) for er in ergo_reports)
    travel = sum(er.total_fret_travel for er in ergo_reports)
    for er in ergo_reports:
        if er.tuning_midi_violations:
            errors.append(f"T{er.track_idx} tuning violations: {len(er.tuning_midi_violations)}")
        if er.broken_ties:
            errors.append(f"T{er.track_idx} broken ties: {len(er.broken_ties)}")

    zip_status = "n/a"
    base_stem = gp_file.stem
    for sfx in ("-moises-assembled", "-assembled"):
        if base_stem.endswith(sfx):
            base_stem = base_stem[: -len(sfx)]
            break
    master_cand = masters_dir / f"{base_stem}{gp_file.suffix}"
    if master_cand.exists():
        with zipfile.ZipFile(master_cand, "r") as zm, zipfile.ZipFile(gp_file, "r") as zc:
            m_names = set(zm.namelist())
            c_names = set(zc.namelist())
            if m_names != c_names:
                zip_status = "MISMATCH"
                errors.append("ZIP entry list mismatch vs Master")
            else:
                comp = [n for n in sorted(m_names) if n != "Content/score.gpif"]
                if all(zm.read(n) == zc.read(n) for n in comp):
                    zip_status = f"OK ({len(comp)})"
                else:
                    zip_status = "MISMATCH"
                    errors.append("Companion ZIP byte mismatch vs Master")

    return {
        "name": gp_file.name,
        "path": str(gp_file),
        "bars": doc.num_bars,
        "fretted": fretted_idxs,
        "changed_notes": changed_notes,
        "defects": defects,
        "shifts": shifts,
        "travel": round(travel, 1),
        "zip_status": zip_status,
        "errors": errors,
    }


@app.command("verify-corpus")
def verify_corpus(
    workspace_dir: Path = typer.Argument(
        Path("workspace"),
        exists=True,
        file_okay=False,
        help="Workspace directory containing assembled `*-assembled.gp` tabs.",
    ),
    refresh: bool = typer.Option(
        True,
        "--refresh/--no-refresh",
        help="Re-optimize all fretted tracks on the latest fretboard engine and save changed tabs in place.",
    ),
    alphatab: bool = typer.Option(
        True,
        "--alphatab/--no-alphatab",
        help="Batch-verify every `.gp` loads cleanly in alphaTab (`ScoreLoader.loadScoreFromBytes`).",
    ),
    songsterr_runner: Path = typer.Option(
        Path(r"c:\Users\ascon\projects\songsterr-runner"),
        "--songsterr-runner",
        help="Path to local `songsterr-runner` repo containing `alphaTab.min.js`.",
    ),
    workers: int = typer.Option(
        0,
        "--workers",
        "-w",
        help="Parallel worker processes (0 = auto CPU count, 1 = sequential).",
    ),
) -> None:
    """Refresh and verify all assembled corpus `.gp` tabs in parallel (ergonomics, invariants, ZIP, & alphaTab)."""
    t0 = time.perf_counter()
    gp_files = sorted(workspace_dir.glob("*-assembled.gp"))
    if not gp_files:
        console.print(f"[bold yellow]No `*-assembled.gp` files found in {workspace_dir}[/bold yellow]")
        raise typer.Exit(code=1)

    masters_dir = workspace_dir / "masters"
    tasks = [(str(p.resolve()), str(masters_dir.resolve()), refresh) for p in gp_files]
    eff_workers = min(len(tasks), max(1, os.cpu_count() or 4)) if workers <= 0 else max(1, workers)

    if eff_workers == 1 or len(tasks) == 1:
        rows = [_verify_and_refresh_single_gp(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            rows = list(pool.map(_verify_and_refresh_single_gp, tasks))

    alphatab_status: dict[str, str] = {}
    alphatab_js = (
        songsterr_runner / "prototype" / "notation" / "vendor" / "alphatab" / "alphaTab.min.js"
    )
    node_exe = shutil.which("node")
    if alphatab and alphatab_js.exists() and node_exe:
        js_code = (
            "const fs = require('fs');"
            "const alphaTab = require(process.argv[1]);"
            "const files = JSON.parse(process.argv[2]);"
            "const out = {};"
            "for (const f of files) {"
            "  try {"
            "    const d = new Uint8Array(fs.readFileSync(f));"
            "    const s = alphaTab.importer.ScoreLoader.loadScoreFromBytes(d);"
            "    out[f] = 'OK (' + s.masterBars.length + 'b/' + s.tracks.length + 't)';"
            "  } catch (e) {"
            "    out[f] = 'ERR: ' + (e && e.message ? e.message : String(e));"
            "  }"
            "}"
            "process.stdout.write(JSON.stringify(out));"
        )
        proc = subprocess.run(
            [
                node_exe,
                "-e",
                js_code,
                str(alphatab_js.resolve()),
                json.dumps([r["path"] for r in rows]),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            alphatab_status = json.loads(proc.stdout.strip())
        else:
            err_txt = (proc.stderr or proc.stdout or "node failed").strip()[:80]
            for r in rows:
                alphatab_status[r["path"]] = f"ERR: {err_txt}"
    else:
        for r in rows:
            alphatab_status[r["path"]] = "skipped"

    tbl = Table(title=f"Corpus Verification & Fretboard Audit ({len(rows)} Tabs)", show_lines=False)
    tbl.add_column("Tab", style="bold")
    tbl.add_column("Bars", justify="right", style="cyan")
    tbl.add_column("Updated", justify="right")
    tbl.add_column("Defects", justify="right")
    tbl.add_column("Jumps>=7f", justify="right", style="dim")
    tbl.add_column("Travel", justify="right", style="cyan")
    tbl.add_column("ZIP", justify="right")
    tbl.add_column("alphaTab", justify="right")

    total_defects = 0
    total_updated = 0
    any_error = False
    for r in rows:
        total_defects += int(r["defects"])
        total_updated += int(r["changed_notes"])
        at_lbl = alphatab_status.get(r["path"], "n/a")
        has_err = bool(r["errors"]) or int(r["defects"]) > 0 or at_lbl.startswith("ERR:")
        if has_err:
            any_error = True
        d_cell = (
            f"[bold green]{r['defects']}[/bold green]"
            if int(r["defects"]) == 0 and not r["errors"]
            else f"[bold red]{r['defects']}[/bold red]"
        )
        at_cell = f"[green]{at_lbl}[/green]" if at_lbl.startswith("OK") else (
            f"[dim]{at_lbl}[/dim]" if at_lbl == "skipped" else f"[bold red]{at_lbl}[/bold red]"
        )
        zip_cell = (
            f"[green]{r['zip_status']}[/green]"
            if str(r["zip_status"]).startswith("OK")
            else (f"[dim]{r['zip_status']}[/dim]" if r["zip_status"] == "n/a" else f"[bold red]{r['zip_status']}[/bold red]")
        )
        tbl.add_row(
            r["name"],
            str(r["bars"]),
            str(r["changed_notes"]),
            d_cell,
            str(r["shifts"]),
            f"{r['travel']:.1f}",
            zip_cell,
            at_cell,
        )
    console.print(tbl)

    elapsed = time.perf_counter() - t0
    status_lbl = "[bold green]ALL PASSED[/bold green]" if not any_error else "[bold red]FAILURES DETECTED[/bold red]"
    console.print(
        Panel(
            f"Status: {status_lbl}  |  Tabs: [cyan]{len(rows)}[/cyan]  |  "
            f"Updated notes: [green]{total_updated}[/green]  |  Total defects: [bold]{total_defects}[/bold]  |  "
            f"Workers: [cyan]{eff_workers}[/cyan]  |  Elapsed: [bold cyan]{elapsed:.2f}s[/bold cyan]",
            title="Corpus Verification Summary",
            expand=False,
        )
    )
    if any_error:
        for r in rows:
            if r["errors"]:
                console.print(f"[bold red]{r['name']}:[/bold red] {'; '.join(r['errors'])}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()

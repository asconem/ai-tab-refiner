"""Command-line interface for ai-tab-refiner (`inspect`, `optimize`, `audit`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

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
from ai_tab_refiner.fretboard import Voicing, analyze_tracks_ergonomics, optimize_tracks
from ai_tab_refiner.gp_io import GPDocument, format_tuning
from ai_tab_refiner.merge import (
    TrackMergeSpec,
    condense_guitar_layers,
    consolidate_single_guitar_keys_phrases,
    evaluate_stem_credit_triage,
    merge_stem_tracks,
    parse_append_spec,
    parse_replace_spec,
    recover_empty_bars_from_master,
    restore_track_from_master,
    score_audit_report,
    unscramble_master_guitars_with_stems,
)
from ai_tab_refiner.refine import (
    RefineConfig,
    refine_track_against_audio,
    write_refine_diff_markdown,
)
from ai_tab_refiner.report import format_timestamp, write_html_report, write_markdown_report
from ai_tab_refiner.stems import prep_moises_stems, wrap_audio_to_youtube_mp4
from ai_tab_refiner.sync_bridge import generate_sync_map_with_songsterr_runner

app = typer.Typer(
    name="ai-tab-refiner",
    help="Audio-grounded post-processor ('closer') for Songsterr AI .gp exports.",
    no_args_is_help=True,
)
console = Console()


def _fmt_voicing(voicing: Voicing) -> str:
    return "(" + ", ".join(f"s{s}:f{f}" for s, f in voicing) + ")"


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
            tuning_label = f"{tuning_label} ({' '.join(str(p) for p in tr.tuning)})"
        table.add_row(
            str(tr.track_index),
            tr.name,
            tr.instrument_name or tr.instrument_type,
            tuning_label,
            str(tr.capo),
            str(tr.note_count),
            str(tr.unique_note_count),
        )

    console.print(table)

    if ergonomics:
        ergo_reports = analyze_tracks_ergonomics(doc)
        if ergo_reports:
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
                    str(len(er.multi_string_skip_chords)),
                    str(len(er.close_dyad_skips)),
                    str(len(er.inverted_reach_chords)),
                    str(len(er.open_high_clashes)),
                    str(len(er.high_wound_chords)),
                    str(leg_tie),
                    str(len(er.large_shifts)),
                    f"{er.total_fret_travel:.1f}",
                )
            console.print(etable)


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
    top: int = typer.Option(10, "--top", help="Number of biggest fret-jump reductions to display per track."),
) -> None:
    """Optimize fretboard fingerings with Viterbi DP while keeping MIDI pitches 100% unchanged."""
    if not all_fretted and tracks is None:
        console.print("[bold red]Error:[/bold red] Specify --tracks <idx[,idx...]> or --all-fretted.")
        raise typer.Exit(code=1)

    doc = GPDocument.load(gp_file)
    unhalve_info = doc.auto_unhalve_halftime_grid() if auto_unhalve else None
    if all_fretted:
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

    try:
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
    table.add_column("YouTube MP4", style="green")
    table.add_column("Solo WAV (for audit/refine)", style="dim")

    for a in manifest.assets:
        table.add_row(
            a.part,
            f"{a.duration_sec:.1f}",
            "yes" if a.drum_anchored else "no",
            a.youtube_mp4 or "-",
            a.solo_wav or "-",
        )
    console.print(table)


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
        for key in ("lead", "rhythm", "bass"):
            if key in wl and key not in solo_wav_by_part:
                solo_wav_by_part[key] = wav
    return solo_wav_by_part, anchored_wav_by_part, youtube_mp4_by_part


@app.command()
def triage(
    master_gp: Path = typer.Argument(
        ..., exists=True, readable=True, help="1-turn full-mix Master .gp file from Songsterr AI."
    ),
    stems_dir: Path = typer.Option(
        ...,
        "--stems-dir",
        "-d",
        exists=True,
        file_okay=False,
        help="Folder containing Moises stems (Lead Guitars, Rhythm Guitars, Bass, Drums WAVs).",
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
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache/report directory."),
) -> None:
    """0-extra-credit local Moises un-scrambler + cleanup + Songsterr AI credit triage."""
    import re

    solo_wav_by_part, anchored_wav_by_part, youtube_mp4_by_part = _discover_stem_wav_assets(
        stems_dir, auto_prep_if_missing=True
    )
    if not solo_wav_by_part:
        console.print(f"[bold red]Error:[/bold red] No Moises stem WAVs found in {stems_dir}")
        raise typer.Exit(code=1)

    raw_doc = GPDocument.load(master_gp)
    work_doc = GPDocument.load(master_gp)
    tracks = work_doc.list_tracks()

    def find_target_track(part: str) -> Optional[int]:
        p = part.lower()
        for t in tracks:
            if not t.is_fretted:
                continue
            nl, il = t.name.lower(), t.instrument_type.lower()
            if p == "lead" and "lead" in nl:
                return t.track_index
            if p == "rhythm" and ("rhythm" in nl or "acoustic" in nl):
                return t.track_index
            if p == "bass" and ("bass" in nl or "bass" in il):
                return t.track_index
        guitars = [t.track_index for t in tracks if t.is_fretted and "bass" not in t.instrument_type.lower()]
        if p == "lead" and len(guitars) >= 1:
            return guitars[0]
        if p == "rhythm" and len(guitars) >= 2:
            return guitars[1]
        return None

    yt_video_id: Optional[str] = extract_youtube_video_id(youtube) if youtube is not None else None
    resolved_audio = audio_file
    if resolved_audio is None and youtube is not None:
        resolved_audio = fetch_youtube_audio(youtube, output_dir=cache_dir / "youtube")
    align_audio = (
        resolved_audio
        or anchored_wav_by_part.get("rhythm")
        or anchored_wav_by_part.get("lead")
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
    idx_by_part = {p: i for p, i in (("lead", lead_idx), ("rhythm", rhy_idx), ("bass", bass_idx)) if i is not None}

    raw_reports = {}
    for part, tidx in idx_by_part.items():
        if part in solo_wav_by_part:
            rep_raw = audit_tab_against_audio(
                raw_doc, None, [tidx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part[part]
            )
            raw_reports[part] = (tidx, rep_raw)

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

    # 2. Per-stem solo-WAV audio refinement (using per-track context on isolated solo WAVs with -15 dB fill gate)
    refine_summaries: list[str] = []
    for part in ("bass", "lead", "rhythm"):
        tidx = idx_by_part.get(part)
        solo_wav = solo_wav_by_part.get(part)
        if tidx is None or solo_wav is None:
            continue
        ref_cfg = RefineConfig(min_fill_rms_db=-15.0)
        ref_res = refine_track_against_audio(
            work_doc,
            align_audio,
            tidx,
            context_tracks=[tidx],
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

    # 3. Un-halve half-time grid (if needed), consolidate 1-guitar+keys phrases, and optimize fretboards
    unhalve_info = work_doc.auto_unhalve_halftime_grid() if auto_unhalve else None
    continuity_summary = ""
    if lead_idx is not None and rhy_idx is not None and lead_idx != rhy_idx:
        cont_rep = consolidate_single_guitar_keys_phrases(work_doc, lead_idx, rhy_idx)
        if cont_rep.total_moved_bars > 0:
            continuity_summary = (
                f"1-guitar+keys continuity: consolidated {cont_rep.consolidated_phrases} phrase(s) "
                f"({cont_rep.total_moved_bars} bar(s))"
            )

    fretted = [t.track_index for t in work_doc.list_tracks() if t.is_fretted]
    opt_res = optimize_tracks(work_doc, fretted, apply=True) if fretted else []
    reloc = sum(r.relocated_notes for r in opt_res)
    tot = sum(r.total_notes for r in opt_res)

    out_path = out if out is not None else master_gp.with_name(f"{master_gp.stem}-moises-local{master_gp.suffix}")
    work_doc.save(out_path)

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
        tbl.add_row(
            f"{v.part} (T{v.track_idx})",
            f"{v.raw_score:.3f}",
            f"{v.local_score:.3f}",
            f"{v.local_cqt:.3f} / {v.local_jaccard:.3f}",
            f"{v.strong_bars}/{v.num_bars}",
            f"{v.flagged_bars} ({v.masked_dual_guitar_bars})",
            verdict_cell,
        )
    console.print(tbl)

    saved_turns = 3 - triage_rep.recommended_extra_turns
    panel_lines = [
        f"Saved 1-turn local GP: [bold green]{out_path}[/bold green] "
        f"(Bars: [cyan]{work_doc.num_bars}[/cyan], Fretboard relocated: [green]{reloc}/{tot}[/green])",
        f"Recommended Songsterr budget: [bold cyan]{triage_rep.total_song_turns} turn(s) total[/bold cyan] "
        f"(1 Master + {triage_rep.recommended_extra_turns} stem(s); [bold green]saves {saved_turns}/3 extra stem turns[/bold green])",
    ]
    if unhalve_info is not None:
        ob, nb, tcs = unhalve_info
        bpm_lbl = ", ".join(f"{o:g}->{n:g} BPM" for o, n in tcs[:3])
        panel_lines.append(f"Half-time tempo fix: [bold green]{ob} -> {nb} bars[/bold green] ({bpm_lbl})")
    if unscramble_summary:
        panel_lines.append(unscramble_summary)
    if continuity_summary:
        panel_lines.append(continuity_summary)
    if refine_summaries:
        panel_lines.append("Local solo-WAV refine: " + " | ".join(refine_summaries))
    for part_k, mp4_p in built_mp4s.items():
        panel_lines.append(f"Ready to upload ({part_k.upper()}): [yellow]{mp4_p}[/yellow]")

    console.print(Panel("\n".join(panel_lines), title="Triage & 0-Credit Local Build Complete", expand=False))


@app.command()
def assemble(
    master_gp: Path = typer.Argument(
        ..., exists=True, readable=True, help="Master full-mix .gp file (Drums, Vocals, master tempo grid)."
    ),
    stems_dir: Path = typer.Option(
        ...,
        "--stems-dir",
        "-d",
        exists=True,
        file_okay=False,
        help="Folder containing exported stem .gp files (lead.gp, rhythm.gp, bass.gp) and optional solo WAVs.",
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
    cache_dir: Path = typer.Option(Path(".cache"), "--cache-dir", help="Cache/report directory."),
) -> None:
    """One-command stem finisher: auto-match stem .gp files -> merge -> per-stem refine -> optimize."""
    master_doc_preview = GPDocument.load(master_gp)
    master_tracks = master_doc_preview.list_tracks()

    def find_target_track(part: str) -> Optional[int]:
        p = part.lower()
        for t in master_tracks:
            if not t.is_fretted:
                continue
            name_l = t.name.lower()
            inst_l = t.instrument_type.lower()
            if p == "lead" and "lead" in name_l:
                return t.track_index
            if p == "rhythm" and ("rhythm" in name_l or "acoustic" in name_l):
                return t.track_index
            if p == "bass" and ("bass" in name_l or "bass" in inst_l):
                return t.track_index
        guitars = [t.track_index for t in master_tracks if t.is_fretted and "bass" not in t.instrument_type.lower()]
        if p == "lead" and len(guitars) >= 1:
            return guitars[0]
        if p == "rhythm" and len(guitars) >= 2:
            return guitars[1]
        return None

    default_out = master_gp.with_name(f"{master_gp.stem}-assembled{master_gp.suffix}")
    resolved_out = (out if out is not None else default_out).resolve()
    gp_files = sorted(
        p
        for p in stems_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".gp"
        and p.resolve() not in {master_gp.resolve(), resolved_out}
        and not p.stem.lower().endswith(("-assembled", "-moises-local", "-optimized", "-refined"))
    )
    solo_wav_by_part, anchored_wav_by_part, _ = _discover_stem_wav_assets(
        stems_dir, auto_prep_if_missing=(not gp_files)
    )
    if not gp_files and not solo_wav_by_part:
        console.print(f"[bold red]Error:[/bold red] No stem .gp files or Moises WAVs found in {stems_dir}")
        raise typer.Exit(code=1)

    def _classify_gp_part(gp_path: Path) -> str:
        sl = gp_path.stem.lower()
        if "lead" in sl or "solo" in sl:
            return "lead"
        if "rhythm" in sl or "rhy" in sl:
            return "rhythm"
        if "bass" in sl:
            return "bass"
        return sl

    part_override: dict[Path, str] = {}
    swap_notice = ""
    lead_gp_cand = next((g for g in gp_files if _classify_gp_part(g) == "lead"), None)
    rhy_gp_cand = next((g for g in gp_files if _classify_gp_part(g) == "rhythm"), None)
    if (
        lead_gp_cand is not None
        and rhy_gp_cand is not None
        and "lead" in solo_wav_by_part
        and "rhythm" in solo_wav_by_part
        and songsterr_runner is not None
    ):
        try:
            align_ref = anchored_wav_by_part.get("lead") or solo_wav_by_part["lead"]
            l_doc_chk = GPDocument.load(lead_gp_cand)
            r_doc_chk = GPDocument.load(rhy_gp_cand)
            l_idxs = [t.track_index for t in l_doc_chk.list_tracks() if t.is_fretted and "bass" not in t.instrument_type.lower()]
            r_idxs = [t.track_index for t in r_doc_chk.list_tracks() if t.is_fretted and "bass" not in t.instrument_type.lower()]
            if l_idxs and r_idxs:
                l_sync, _ = generate_sync_map_with_songsterr_runner(lead_gp_cand, align_ref, songsterr_runner, cache_dir=cache_dir)
                r_sync, _ = generate_sync_map_with_songsterr_runner(rhy_gp_cand, align_ref, songsterr_runner, cache_dir=cache_dir)

                def _mean_cqt(doc_c: GPDocument, idxs_c: list[int], sync_c: Path, wav_c: Path) -> float:
                    rep_c = audit_tab_against_audio(doc_c, None, idxs_c, cache_dir=cache_dir, sync_map_path=sync_c, stem_wav=wav_c)
                    vals = [b.chroma_sim for b in rep_c.bars if b.chroma_sim is not None]
                    return (sum(vals) / len(vals)) if vals else rep_c.mean_jaccard

                c_ll = _mean_cqt(l_doc_chk, l_idxs, l_sync, solo_wav_by_part["lead"])
                c_lr = _mean_cqt(l_doc_chk, l_idxs, l_sync, solo_wav_by_part["rhythm"])
                c_rl = _mean_cqt(r_doc_chk, r_idxs, r_sync, solo_wav_by_part["lead"])
                c_rr = _mean_cqt(r_doc_chk, r_idxs, r_sync, solo_wav_by_part["rhythm"])
                if (c_lr > c_ll + 0.05) and (c_rl > c_rr + 0.05) and ((c_lr + c_rl) - (c_ll + c_rr) >= 0.14):
                    part_override[lead_gp_cand] = "rhythm"
                    part_override[rhy_gp_cand] = "lead"
                    swap_notice = (
                        f"Auto-corrected swapped guitar GPs: {lead_gp_cand.name}->rhythm (CQT {c_lr:.3f}>{c_ll:.3f}), "
                        f"{rhy_gp_cand.name}->lead (CQT {c_rl:.3f}>{c_rr:.3f})"
                    )
        except Exception:
            pass

    specs: list[TrackMergeSpec] = []
    part_by_spec_idx: list[str] = []
    used_targets: set[int] = set()
    for gp in gp_files:
        part = part_override.get(gp) or _classify_gp_part(gp)

        src_preview = GPDocument.load(gp)
        active_fretted = sorted(
            [t for t in src_preview.list_tracks() if t.is_fretted and t.note_count > 0],
            key=lambda t: t.note_count,
            reverse=True,
        )
        align_wav = anchored_wav_by_part.get(part) or solo_wav_by_part.get(part)

        tgt = find_target_track(part)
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

        # Preserve secondary active fretted tracks from multi-guitar stem exports (e.g. Rhythm Clean/Arp + Chords)
        for extra_i, extra_tr in enumerate(active_fretted[1:], start=2):
            if extra_tr.note_count < 50:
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
    partial_guitar_mode = "lead" not in uploaded_parts or "rhythm" not in uploaded_parts
    unscramble_notice = ""
    merge_base_gp = master_gp
    tmp_unscrambled_gp: Optional[Path] = None
    if "lead" in solo_wav_by_part and "rhythm" in solo_wav_by_part:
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
        if spec.target_track_idx is None and part in ("lead", "rhythm"):
            extra_guitar_targets.append(tr_rep.target_track_idx)

    orig_track_count = len(master_doc_preview.list_tracks())

    # 1. Smart 2-guitar condensation FIRST (audio-aware so split Rhythm layers are never dumped
    # onto silent Lead bars, and consuming extra temporary tracks cleanly).
    condense_summary = ""
    final_lead_idx: Optional[int] = None
    final_rhy_idx: Optional[int] = None
    folded_lead_bars: set[int] = set()
    folded_rhy_bars: set[int] = set()
    if condense_guitars:
        lead_targets = targets_by_part.get("lead", [])
        rhy_targets = targets_by_part.get("rhythm", [])
        lead_idx = lead_targets[0] if lead_targets else find_target_track("lead")
        rhy_idx = rhy_targets[0] if rhy_targets else find_target_track("rhythm")
        if lead_idx is not None and rhy_idx is not None and lead_idx != rhy_idx:
            lead_rms_map: Optional[dict[int, float]] = None
            rhy_rms_map: Optional[dict[int, float]] = None
            if "lead" in solo_wav_by_part and lead_idx < len(merged_doc.list_tracks()):
                rep_l_rms = audit_tab_against_audio(
                    merged_doc,
                    None,
                    [lead_idx],
                    cache_dir=cache_dir,
                    sync_map_path=sync_map_path,
                    stem_wav=solo_wav_by_part["lead"],
                )
                lead_rms_map = {b.bar_index: b.guitar_db for b in rep_l_rms.bars if b.guitar_db is not None}
            if "rhythm" in solo_wav_by_part and rhy_idx < len(merged_doc.list_tracks()):
                rep_r_rms = audit_tab_against_audio(
                    merged_doc,
                    None,
                    [rhy_idx],
                    cache_dir=cache_dir,
                    sync_map_path=sync_map_path,
                    stem_wav=solo_wav_by_part["rhythm"],
                )
                rhy_rms_map = {b.bar_index: b.guitar_db for b in rep_r_rms.bars if b.guitar_db is not None}
            crep = condense_guitar_layers(
                merged_doc,
                lead_idx,
                rhy_idx,
                extra_guitar_targets,
                original_master_doc=master_doc_preview,
                preserve_master_articulations=True,
                lead_bar_rms_db=lead_rms_map,
                rhythm_bar_rms_db=rhy_rms_map,
            )
            final_lead_idx = crep.lead_track_idx
            final_rhy_idx = crep.rhythm_track_idx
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
    if final_lead_idx is not None:
        active_target_by_part["lead"] = final_lead_idx
    elif targets_by_part.get("lead"):
        active_target_by_part["lead"] = targets_by_part["lead"][0]
    elif "lead" in solo_wav_by_part and find_target_track("lead") is not None:
        active_target_by_part["lead"] = find_target_track("lead")  # type: ignore[assignment]
    if final_rhy_idx is not None:
        active_target_by_part["rhythm"] = final_rhy_idx
    elif targets_by_part.get("rhythm"):
        active_target_by_part["rhythm"] = targets_by_part["rhythm"][0]
    elif "rhythm" in solo_wav_by_part and find_target_track("rhythm") is not None:
        active_target_by_part["rhythm"] = find_target_track("rhythm")  # type: ignore[assignment]
    if targets_by_part.get("bass"):
        active_target_by_part["bass"] = targets_by_part["bass"][0]
    elif "bass" in solo_wav_by_part and find_target_track("bass") is not None:
        active_target_by_part["bass"] = find_target_track("bass")  # type: ignore[assignment]

    # 2. Recover stem dropout, onset-collapsed, chord-chattering, or pitch-mismatch bars from Master GP
    # whenever the solo stem WAV confirms Master is decisively better.
    recovery_summaries: list[str] = []
    if solo_wav_by_part and merged_doc.num_bars == master_doc_preview.num_bars:
        for part in ("bass", "lead", "rhythm"):
            t_idx = active_target_by_part.get(part)
            solo_wav = solo_wav_by_part.get(part)
            if t_idx is None or solo_wav is None or t_idx >= orig_track_count or t_idx >= len(merged_doc.list_tracks()):
                continue
            skip_bars = folded_lead_bars if part == "lead" else (folded_rhy_bars if part == "rhythm" else set())
            rep_s = audit_tab_against_audio(
                merged_doc, None, [t_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav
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
    guitars_reverted_to_master = False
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
        g_pair = [i for i in (l_idx, r_idx) if i is not None and i < orig_track_count and i < len(merged_doc.list_tracks())]
        if g_pair:
            m_scores: list[float] = []
            s_scores: list[float] = []
            if l_idx is not None and l_idx in g_pair and "lead" in solo_wav_by_part:
                m_scores.append(score_audit_report(audit_tab_against_audio(
                    master_doc_preview, None, [l_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["lead"]
                )))
                s_scores.append(score_audit_report(audit_tab_against_audio(
                    merged_doc, None, [l_idx], cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["lead"]
                )))
            if "rhythm" in solo_wav_by_part:
                m_scores.append(score_audit_report(audit_tab_against_audio(
                    master_doc_preview, None, g_pair, cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["rhythm"]
                )))
                s_scores.append(score_audit_report(audit_tab_against_audio(
                    merged_doc, None, g_pair, cache_dir=cache_dir, sync_map_path=sync_map_path, stem_wav=solo_wav_by_part["rhythm"]
                )))
            if m_scores and s_scores:
                avg_m = sum(m_scores) / len(m_scores)
                avg_s = sum(s_scores) / len(s_scores)
                if avg_m > avg_s + 0.01:
                    for gi in g_pair:
                        restore_track_from_master(merged_doc, gi, master_doc_preview, gi)
                    guitars_reverted_to_master = True
                    best_source_notes.append(f"Guitars {g_pair}: kept Master ({avg_m:.3f} > Stem {avg_s:.3f})")
                else:
                    best_source_notes.append(f"Guitars {g_pair}: kept Stem ({avg_s:.3f} >= Master {avg_m:.3f})")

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
            if t_idx is None or solo_wav is None or t_idx >= len(merged_doc.list_tracks()):
                continue
            is_uploaded_stem = part in uploaded_parts
            ctx_tracks = (
                surviving_guitars
                if (is_uploaded_stem and part in ("lead", "rhythm") and surviving_guitars)
                else [t_idx]
            )
            prot_bars: frozenset[int] = frozenset()
            if not guitars_reverted_to_master:
                if part == "lead":
                    prot_bars = frozenset(folded_lead_bars)
                elif part == "rhythm":
                    prot_bars = frozenset(folded_rhy_bars)
            ref_cfg = (
                RefineConfig(protected_ghost_bars=prot_bars)
                if is_uploaded_stem
                else RefineConfig(min_fill_rms_db=-15.0, protected_ghost_bars=prot_bars)
            )
            ref_res = refine_track_against_audio(
                merged_doc,
                resolved_audio,
                t_idx,
                context_tracks=ctx_tracks,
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
    opt_res = optimize_tracks(merged_doc, fretted, apply=True) if fretted else []
    reloc = sum(r.relocated_notes for r in opt_res)
    tot = sum(r.total_notes for r in opt_res)

    out_path = out if out is not None else master_gp.with_name(f"{master_gp.stem}-assembled{master_gp.suffix}")
    merged_doc.save(out_path)

    details = [
        f"Master: [cyan]{master_gp.name}[/cyan]",
        f"Merged stem GPs: [bold green]{len(merge_res.tracks)}[/bold green] "
        + "(" + ", ".join(f"T{t.target_track_idx}<-{Path(t.source_gp).name}[{t.mode}]" for t in merge_res.tracks) + ")",
        f"Final tracks: [bold cyan]{len(merged_doc.list_tracks())}[/bold cyan] | "
        f"Bars: [bold cyan]{merged_doc.num_bars}[/bold cyan] | "
        f"Fretboard optimized: [green]{reloc}/{tot}[/green] notes relocated across tracks {fretted}",
    ]
    if swap_notice:
        details.append(swap_notice)
    if unscramble_notice:
        details.append(unscramble_notice)
    if unhalve_info is not None:
        ob, nb, tcs = unhalve_info
        bpm_lbl = ", ".join(f"{o:g}->{n:g} BPM" for o, n in tcs[:3])
        details.append(f"Half-time tempo fix: [bold green]{ob} -> {nb} bars[/bold green] ({bpm_lbl})")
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
    details.append(f"Saved final GP: [bold green]{out_path}[/bold green]")

    console.print(Panel("\n".join(details), title="Stem Assembly Complete", expand=False))


if __name__ == "__main__":
    app()

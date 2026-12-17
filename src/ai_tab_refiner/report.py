"""HTML and Markdown bar-by-bar review report generators for audio-grounded audits."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Sequence

from ai_tab_refiner.ears import AuditReport, BarAudit


@dataclass(frozen=True)
class HotspotCluster:
    """Contiguous or nearby cluster of flagged bars worth reviewing together."""

    start_bar: int  # 1-based
    end_bar: int    # 1-based
    start_sec: float
    end_sec: float
    flagged_bars: list[BarAudit]
    mean_jaccard: float
    primary_flags: list[str]


def format_timestamp(seconds: float) -> str:
    """Format seconds as `m:ss` (or `h:mm:ss` for >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def youtube_timestamp_url(video_id: str | None, start_sec: float) -> str | None:
    """Build a YouTube watch URL anchored at `int(start_sec)` seconds."""
    if not video_id:
        return None
    sec = max(0, int(start_sec))
    return f"https://www.youtube.com/watch?v={video_id}&t={sec}s"


def find_hotspot_clusters(
    bars: Sequence[BarAudit],
    *,
    max_gap_bars: int = 2,
    min_cluster_size: int = 2,
) -> list[HotspotCluster]:
    """Group nearby flagged bars (within `max_gap_bars` of each other) into review clusters."""
    flagged = [b for b in bars if b.is_flagged]
    if not flagged:
        return []

    raw_groups: list[list[BarAudit]] = [[flagged[0]]]
    for b in flagged[1:]:
        if b.bar_index - raw_groups[-1][-1].bar_index <= max_gap_bars + 1:
            raw_groups[-1].append(b)
        else:
            raw_groups.append([b])

    clusters: list[HotspotCluster] = []
    for grp in raw_groups:
        # Keep any multi-bar cluster OR any single-bar missing-guitar gap
        is_missing = any("empty_tab_active_audio" in b.flags for b in grp)
        if len(grp) < min_cluster_size and not is_missing:
            continue
        flag_set = sorted({fl for b in grp for fl in b.flags})
        clusters.append(
            HotspotCluster(
                start_bar=grp[0].bar_index + 1,
                end_bar=grp[-1].bar_index + 1,
                start_sec=grp[0].start_sec,
                end_sec=grp[-1].end_sec,
                flagged_bars=grp,
                mean_jaccard=round(sum(b.jaccard for b in grp) / len(grp), 3),
                primary_flags=flag_set,
            )
        )

    clusters.sort(key=lambda c: (-len(c.flagged_bars), c.mean_jaccard, c.start_bar))
    return clusters


def write_markdown_report(report: AuditReport, output_path: str | Path) -> Path:
    """Write a readable Markdown bar-by-bar review report with YouTube timestamp links."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    gp_name = Path(report.gp_file).name if report.gp_file else "Unknown .gp"
    strong_count = sum(1 for b in report.bars if _bar_agreement_score(b) >= 0.72 and not b.is_flagged)
    missing_bars = [b for b in report.bars if "empty_tab_active_audio" in b.flags]
    bleed_bars = [b for b in report.bars if "silent_audio_active_tab" in b.flags]
    mismatch_bars = sorted(
        [b for b in report.bars if "pitch_mismatch" in b.flags],
        key=lambda b: (b.jaccard, b.bar_index),
    )
    clusters = find_hotspot_clusters(report.bars)

    def ts_cell(sec: float) -> str:
        label = format_timestamp(sec)
        url = youtube_timestamp_url(report.youtube_video_id, sec)
        return f"[{label}]({url})" if url else label

    lines: list[str] = [
        f"# Audio Audit Review — {gp_name}",
        "",
        f"- **Tracks audited:** `{', '.join(str(i) for i in report.track_indices)}` ({report.track_name})",
        f"- **Sync source:** `{report.sync_source}`",
        f"- **Bars:** {report.num_bars} total | **{strong_count}** strong match (Jaccard ≥ 0.70) | **{report.flagged_count}** flagged",
        f"- **Mean pitch-class Jaccard:** `{report.mean_jaccard:.3f}`",
        f"- **Flags:** missing-guitar=`{len(missing_bars)}`, pitch-mismatch=`{len(mismatch_bars)}`, silent-audio-bleed=`{len(bleed_bars)}`",
        "",
    ]

    if clusters:
        lines.extend(
            [
                "## Hotspot Clusters",
                "",
                "| Bars | Window | Flagged | Mean Jaccard | Flags |",
                "|---|---|---:|---:|---|",
            ]
        )
        for c in clusters[:20]:
            bar_rng = f"Bar {c.start_bar}" if c.start_bar == c.end_bar else f"Bars {c.start_bar}–{c.end_bar}"
            win_str = f"{ts_cell(c.start_sec)} – {format_timestamp(c.end_sec)}"
            lines.append(
                f"| {bar_rng} | {win_str} | {len(c.flagged_bars)} | `{c.mean_jaccard:.2f}` | {', '.join(c.primary_flags)} |"
            )
        lines.append("")

    if missing_bars:
        lines.extend(
            [
                "## Missing Guitar Bars (Tab Empty, Guitar Audio Active)",
                "",
                "| Bar | Time | Audio Notes | Audio Pitch Classes | Mean Conf |",
                "|---:|---|---:|---|---:|",
            ]
        )
        for b in missing_bars:
            lines.append(
                f"| {b.bar_index + 1} | {ts_cell(b.start_sec)} | {b.audio_note_count} | "
                f"`{' '.join(b.audio_pitch_classes)}` | `{b.audio_mean_confidence:.2f}` |"
            )
        lines.append("")

    if bleed_bars:
        lines.extend(
            [
                "## Silent Audio / Active Tab Bars (Possible Bleed or Hallucinated Notes)",
                "",
                "| Bar | Time | Tab Notes | Tab Pitch Classes |",
                "|---:|---|---:|---|",
            ]
        )
        for b in bleed_bars:
            lines.append(
                f"| {b.bar_index + 1} | {ts_cell(b.start_sec)} | {b.tab_note_count} | `{' '.join(b.tab_pitch_classes)}` |"
            )
        lines.append("")

    if mismatch_bars:
        lines.extend(
            [
                "## Pitch Mismatch Bars (Sorted Lowest Jaccard First)",
                "",
                "| Bar | Time | Jaccard | Tab PCs | Audio PCs | Missing from Tab | Extra in Tab |",
                "|---:|---|---:|---|---|---|---|",
            ]
        )
        for b in mismatch_bars:
            lines.append(
                f"| {b.bar_index + 1} | {ts_cell(b.start_sec)} | `{b.jaccard:.2f}` | "
                f"`{' '.join(b.tab_pitch_classes) or '-'}` | `{' '.join(b.audio_pitch_classes) or '-'}` | "
                f"`{' '.join(b.missing_pitch_classes) or '-'}` | `{' '.join(b.extra_pitch_classes) or '-'}` |"
            )
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _bar_agreement_score(b: BarAudit) -> float:
    return b.chroma_sim if b.chroma_sim is not None else b.jaccard


def _bar_status_class(b: BarAudit) -> str:
    if "empty_tab_active_audio" in b.flags:
        return "missing"
    if "silent_audio_active_tab" in b.flags:
        return "bleed"
    if "pitch_mismatch" in b.flags:
        return "mismatch"
    if _bar_agreement_score(b) >= 0.72:
        return "strong"
    return "partial"


def _render_pc_chips(pcs: Sequence[str], matched: set[str], role: str) -> str:
    if not pcs:
        return '<span class="muted">—</span>'
    chips = []
    for pc in pcs:
        cls = "chip-match" if pc in matched else ("chip-missing" if role == "audio" else "chip-extra")
        chips.append(f'<span class="chip {cls}">{escape(pc)}</span>')
    return "".join(chips)


def write_html_report(report: AuditReport, output_path: str | Path) -> Path:
    """Write a self-contained interactive HTML review report with timeline heatmap & YouTube links."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    gp_name = Path(report.gp_file).name if report.gp_file else "Unknown .gp"
    strong_count = sum(1 for b in report.bars if _bar_agreement_score(b) >= 0.72 and not b.is_flagged)
    missing_count = sum(1 for b in report.bars if "empty_tab_active_audio" in b.flags)
    mismatch_count = sum(1 for b in report.bars if "pitch_mismatch" in b.flags)
    bleed_count = sum(1 for b in report.bars if "silent_audio_active_tab" in b.flags)
    clusters = find_hotspot_clusters(report.bars)

    # Heatmap cells
    heatmap_cells: list[str] = []
    for b in report.bars:
        cls = _bar_status_class(b)
        title = (
            f"Bar {b.bar_index + 1} ({format_timestamp(b.start_sec)}) · "
            f"Jaccard {b.jaccard:.2f} · {', '.join(b.flags) if b.flags else 'ok'}"
        )
        heatmap_cells.append(
            f'<a class="hm-cell hm-{cls}" href="#bar-{b.bar_index + 1}" '
            f'data-bar="{b.bar_index + 1}" title="{escape(title)}"></a>'
        )

    # Hotspot cluster cards
    cluster_cards: list[str] = []
    for c in clusters[:16]:
        bar_rng = f"Bar {c.start_bar}" if c.start_bar == c.end_bar else f"Bars {c.start_bar}–{c.end_bar}"
        yt_url = youtube_timestamp_url(report.youtube_video_id, c.start_sec)
        yt_btn = (
            f'<a class="yt-link" href="{escape(yt_url)}" target="_blank" rel="noopener">▶ {format_timestamp(c.start_sec)}</a>'
            if yt_url
            else f'<span class="ts-plain">{format_timestamp(c.start_sec)}</span>'
        )
        flag_badges = "".join(
            f'<span class="flag-badge flag-{escape(fl)}">{escape(fl.replace("_", " "))}</span>'
            for fl in c.primary_flags
        )
        cluster_cards.append(
            f'<div class="cluster-card">'
            f'  <div class="cluster-top">'
            f'    <a class="cluster-bars" href="#bar-{c.start_bar}" onclick="jumpToBar({c.start_bar})">{bar_rng}</a>'
            f'    {yt_btn}'
            f'  </div>'
            f'  <div class="cluster-meta">{len(c.flagged_bars)} flagged · mean Jaccard <strong>{c.mean_jaccard:.2f}</strong></div>'
            f'  <div class="cluster-flags">{flag_badges}</div>'
            f'</div>'
        )

    # Table rows (all bars, filtered client-side)
    track_label_map = dict(zip(report.track_indices, report.track_names))
    table_rows: list[str] = []
    for b in report.bars:
        cls = _bar_status_class(b)
        matched = set(b.tab_pitch_classes) & set(b.audio_pitch_classes)
        yt_url = youtube_timestamp_url(report.youtube_video_id, b.start_sec)
        ts_range = f"{format_timestamp(b.start_sec)}–{format_timestamp(b.end_sec)}"
        ts_html = (
            f'<a class="yt-link" href="{escape(yt_url)}" target="_blank" rel="noopener">▶ {ts_range}</a>'
            if yt_url
            else f'<span class="ts-plain">{ts_range}</span>'
        )
        per_track_str = (
            ", ".join(
                f"{escape(track_label_map.get(tid, f'T{tid}').split()[0])}: {b.track_note_counts.get(tid, 0)}"
                for tid in report.track_indices
            )
            if len(report.track_indices) > 1
            else f"{b.tab_note_count}"
        )
        flags_html = (
            "".join(
                f'<span class="flag-badge flag-{escape(fl)}">{escape(fl.replace("_", " "))}</span>'
                for fl in b.flags
            )
            if b.flags
            else '<span class="ok-badge">ok</span>'
        )
        bend_tag = ' <span class="bend-badge" title="Pitch bend detected in isolated guitar audio">bend</span>' if b.audio_has_bends else ""
        pct = int(round(b.jaccard * 100))
        flags_attr = " ".join(b.flags) if b.flags else "ok"

        table_rows.append(
            f'<tr id="bar-{b.bar_index + 1}" class="bar-row row-{cls}" '
            f'data-bar="{b.bar_index + 1}" data-flagged="{"1" if b.is_flagged else "0"}" '
            f'data-flags="{escape(flags_attr)}" data-jaccard="{b.jaccard:.4f}">'
            f'  <td class="col-bar"><strong>{b.bar_index + 1}</strong></td>'
            f'  <td class="col-ts">{ts_html}</td>'
            f'  <td class="col-j"><div class="j-wrap"><div class="j-bar"><div class="j-fill j-{cls}" style="width:{pct}%"></div></div><span>{b.jaccard:.2f}</span></div></td>'
            f'  <td class="col-cnt">{per_track_str} / {b.audio_note_count}</td>'
            f'  <td class="col-pcs">{_render_pc_chips(b.tab_pitch_classes, matched, "tab")}</td>'
            f'  <td class="col-pcs">{_render_pc_chips(b.audio_pitch_classes, matched, "audio")}</td>'
            f'  <td class="col-flags">{flags_html}{bend_tag}</td>'
            f'</tr>'
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Audio Audit — {escape(gp_name)}</title>
<style>
  :root {{
    --bg: #0f1117; --surface: #171b24; --surface-2: #1f2533; --border: #2b3345;
    --text: #e6eaf2; --muted: #93a0b8; --accent: #58a6ff;
    --green: #3fb950; --amber: #d29922; --red: #f85149; --purple: #bc8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1360px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 1.5rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; }}
  .kpi-green {{ color: var(--green); }} .kpi-amber {{ color: var(--amber); }}
  .kpi-red {{ color: var(--red); }} .kpi-purple {{ color: var(--purple); }}
  .section {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .section h2 {{ margin: 0 0 10px; font-size: 1.05rem; }}
  .heatmap {{ display: flex; flex-wrap: wrap; gap: 2px; }}
  .hm-cell {{ width: 9px; height: 22px; border-radius: 2px; display: inline-block; opacity: 0.9; }}
  .hm-cell:hover {{ opacity: 1; transform: scaleY(1.2); outline: 1px solid #fff; }}
  .hm-strong {{ background: var(--green); }}
  .hm-partial {{ background: #6e8f5e; }}
  .hm-mismatch {{ background: var(--red); }}
  .hm-missing {{ background: var(--purple); }}
  .hm-bleed {{ background: var(--amber); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.8rem; color: var(--muted); margin-top: 10px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
  .clusters {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 10px; }}
  .cluster-card {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
  .cluster-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .cluster-bars {{ color: var(--text); font-weight: 700; text-decoration: none; }}
  .cluster-bars:hover {{ color: var(--accent); }}
  .cluster-meta {{ color: var(--muted); font-size: 0.82rem; margin: 4px 0 6px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }}
  .btn {{
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 0.85rem;
  }}
  .btn.active {{ background: var(--accent); color: #0b1018; border-color: var(--accent); font-weight: 600; }}
  .search {{
    margin-left: auto; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 0.85rem; width: 170px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th {{ text-align: left; color: var(--muted); font-weight: 600; padding: 8px 10px; border-bottom: 1px solid var(--border); position: sticky; top: 0; background: var(--surface); }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #222838; vertical-align: middle; }}
  tr.bar-row:hover {{ background: var(--surface-2); }}
  tr.hidden {{ display: none; }}
  .yt-link {{
    display: inline-block; background: #261922; color: #ff7b72; border: 1px solid #5c2832;
    border-radius: 5px; padding: 2px 8px; text-decoration: none; font-size: 0.8rem; font-weight: 600; white-space: nowrap;
  }}
  .yt-link:hover {{ background: #3b222d; color: #ffa198; }}
  .ts-plain {{ color: var(--muted); font-size: 0.82rem; white-space: nowrap; }}
  .j-wrap {{ display: flex; align-items: center; gap: 8px; }}
  .j-bar {{ width: 64px; height: 7px; background: #262e40; border-radius: 4px; overflow: hidden; }}
  .j-fill {{ height: 100%; }}
  .j-strong {{ background: var(--green); }} .j-partial {{ background: #7da66c; }}
  .j-mismatch {{ background: var(--red); }} .j-missing {{ background: var(--purple); }} .j-bleed {{ background: var(--amber); }}
  .chip {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 0.78rem; font-weight: 600; margin: 1px 2px 1px 0; }}
  .chip-match {{ background: rgba(63,185,80,0.18); color: #7ee787; border: 1px solid rgba(63,185,80,0.35); }}
  .chip-missing {{ background: rgba(248,81,73,0.18); color: #ffa198; border: 1px solid rgba(248,81,73,0.4); }}
  .chip-extra {{ background: rgba(88,166,255,0.15); color: #79c0ff; border: 1px solid rgba(88,166,255,0.35); }}
  .flag-badge {{ display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 0.74rem; font-weight: 600; margin-right: 4px; }}
  .flag-empty_tab_active_audio {{ background: rgba(188,140,255,0.2); color: #d2a8ff; }}
  .flag-pitch_mismatch {{ background: rgba(248,81,73,0.2); color: #ffa198; }}
  .flag-silent_audio_active_tab {{ background: rgba(210,153,34,0.2); color: #e3b341; }}
  .ok-badge {{ color: var(--green); font-size: 0.78rem; font-weight: 600; }}
  .bend-badge {{ color: var(--muted); border: 1px solid var(--border); border-radius: 8px; padding: 1px 6px; font-size: 0.7rem; }}
  .muted {{ color: var(--muted); }}
  .col-cnt {{ color: var(--muted); font-size: 0.8rem; white-space: nowrap; }}
</style>
</head>
<body>
<div class="container">
  <h1>Audio Audit Review — {escape(gp_name)}</h1>
  <div class="subtitle">
    Tracks: <strong>{escape(report.track_name)}</strong> (indices {", ".join(str(i) for i in report.track_indices)})
    &nbsp;·&nbsp; Sync: <code>{escape(report.sync_source)}</code>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-label">Mean Jaccard</div><div class="kpi-val">{report.mean_jaccard:.3f}</div></div>
    <div class="kpi"><div class="kpi-label">Strong Match (≥ 0.70)</div><div class="kpi-val kpi-green">{strong_count} / {report.num_bars}</div></div>
    <div class="kpi"><div class="kpi-label">Missing Guitar in Tab</div><div class="kpi-val kpi-purple">{missing_count}</div></div>
    <div class="kpi"><div class="kpi-label">Pitch Mismatch</div><div class="kpi-val kpi-red">{mismatch_count}</div></div>
    <div class="kpi"><div class="kpi-label">Silent Audio / Tab Bleed</div><div class="kpi-val kpi-amber">{bleed_count}</div></div>
  </div>

  <div class="section">
    <h2>Song Agreement Heatmap (click any bar to jump)</h2>
    <div class="heatmap">{"".join(heatmap_cells)}</div>
    <div class="legend">
      <span><i class="dot" style="background:var(--green)"></i> Strong (≥ 0.70)</span>
      <span><i class="dot" style="background:#6e8f5e"></i> Partial (0.50–0.69)</span>
      <span><i class="dot" style="background:var(--red)"></i> Pitch Mismatch (&lt; 0.50)</span>
      <span><i class="dot" style="background:var(--purple)"></i> Missing Guitar in Tab</span>
      <span><i class="dot" style="background:var(--amber)"></i> Silent Audio / Tab Active</span>
    </div>
  </div>

  <div class="section">
    <h2>Hotspot Clusters ({len(clusters)})</h2>
    <div class="clusters">{"".join(cluster_cards) if cluster_cards else '<span class="muted">No clustered discrepancies found.</span>'}</div>
  </div>

  <div class="section">
    <h2>Bar-by-Bar Details</h2>
    <div class="controls">
      <button class="btn active" data-filter="flagged">Flagged ({report.flagged_count})</button>
      <button class="btn" data-filter="empty_tab_active_audio">Missing Guitar ({missing_count})</button>
      <button class="btn" data-filter="pitch_mismatch">Pitch Mismatch ({mismatch_count})</button>
      <button class="btn" data-filter="silent_audio_active_tab">Silent Audio ({bleed_count})</button>
      <button class="btn" data-filter="all">All Bars ({report.num_bars})</button>
      <input class="search" id="barSearch" type="text" placeholder="Filter bar # (e.g. 135)">
    </div>
    <div class="legend" style="margin:0 0 10px">
      <span><span class="chip chip-match">E</span> Matched pitch class</span>
      <span><span class="chip chip-missing">D#</span> Heard in audio, missing from tab</span>
      <span><span class="chip chip-extra">A</span> In tab, not heard in audio</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Bar</th>
          <th>YouTube Window</th>
          <th>Jaccard</th>
          <th>Notes (Tab / Audio)</th>
          <th>Tab Pitch Classes</th>
          <th>Audio Pitch Classes</th>
          <th>Flags</th>
        </tr>
      </thead>
      <tbody id="auditBody">
        {"".join(table_rows)}
      </tbody>
    </table>
  </div>
</div>
<script>
  const buttons = document.querySelectorAll('.btn[data-filter]');
  const rows = Array.from(document.querySelectorAll('#auditBody tr.bar-row'));
  const searchInput = document.getElementById('barSearch');
  let activeFilter = 'flagged';

  function applyFilter() {{
    const q = searchInput.value.trim();
    for (const row of rows) {{
      const bar = row.dataset.bar;
      const flagged = row.dataset.flagged === '1';
      const flags = row.dataset.flags.split(' ');
      let show = true;
      if (q) {{
        show = bar.includes(q);
      }} else if (activeFilter === 'flagged') {{
        show = flagged;
      }} else if (activeFilter !== 'all') {{
        show = flags.includes(activeFilter);
      }}
      row.classList.toggle('hidden', !show);
    }}
  }}

  buttons.forEach(btn => {{
    btn.addEventListener('click', () => {{
      buttons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeFilter = btn.dataset.filter;
      searchInput.value = '';
      applyFilter();
    }});
  }});

  searchInput.addEventListener('input', applyFilter);

  function jumpToBar(barNum) {{
    const row = document.getElementById('bar-' + barNum);
    if (!row) return;
    if (row.classList.contains('hidden')) {{
      buttons.forEach(b => b.classList.toggle('active', b.dataset.filter === 'all'));
      activeFilter = 'all';
      searchInput.value = '';
      applyFilter();
    }}
    row.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
  }}

  document.querySelectorAll('.hm-cell').forEach(cell => {{
    cell.addEventListener('click', (e) => {{
      e.preventDefault();
      jumpToBar(cell.dataset.bar);
    }});
  }});

  applyFilter();
</script>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out

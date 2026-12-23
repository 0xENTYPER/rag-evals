"""Draws media/ranks.png from the runs saved in results/: for each configuration, where the right chunk
landed. Run after `python -m rag_evals eval ...`:  python tools/make_figures.py   (needs playwright)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONTS = Path(__file__).resolve().parent / "fonts"
PAPER, DOT, INK, SOFT, PURPLE, WASH = "#f3f1f4", "#dccfe5", "#2c2132", "#5d5166", "#7748b8", "#eaddef"


def page(body: str, number: int, name: str, tagline: str, height: int = 750) -> str:
    """A 1200px-wide figure: dotted paper, a framed plate with an offset shadow, and a caption line."""
    face = "".join(
        f"@font-face{{font-family:OS;font-weight:{w};font-style:{s};src:url('{(FONTS / f).as_uri()}')}}"
        for w, s, f in ((400, "normal", "old-standard-tt-latin-400-normal.woff2"),
                        (400, "italic", "old-standard-tt-latin-400-italic.woff2"),
                        (700, "normal", "old-standard-tt-latin-700-normal.woff2")))
    return f"""<!doctype html><meta charset="utf-8"><style>{face}
*{{box-sizing:border-box}}html,body{{margin:0}}
body{{width:1200px;height:{height}px;background:{PAPER};background-image:radial-gradient({DOT} 1.2px,transparent 1.3px);
background-size:24px 24px;font-family:OS,Georgia,serif;color:{INK};position:relative;overflow:hidden}}
.plate{{position:absolute;left:64px;top:54px;width:1072px;height:{height - 198}px;background:{PAPER};border:2px solid {INK}}}
.shadow{{position:absolute;left:80px;top:70px;width:1072px;height:{height - 198}px;border:1.5px solid {PURPLE};
background:{WASH};background-image:radial-gradient({DOT} 1px,transparent 1.1px);background-size:6px 6px}}
.cap{{position:absolute;left:64px;bottom:34px;font-size:34px;letter-spacing:.5px}}.cap b{{font-weight:700}}
.cap i{{color:{PURPLE};margin-left:10px}}
</style><div class="shadow"></div><div class="plate">{body}</div>
<div class="cap"><b>Figure {number}. {name}.</b><i>{tagline}</i></div>"""


def render(html: str, out: Path, height: int = 750) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        tab = browser.new_page(viewport={"width": 1200, "height": height})
        tab.set_content(html)
        tab.evaluate("document.fonts.ready")
        tab.screenshot(path=str(out))
        browser.close()

# One hue, dark to light as the rank gets worse; a miss is a neutral grey.
BUCKETS = [("rank 1", 1, 1, "#43256f", "#fff"), ("2 to 5", 2, 5, "#7748b8", "#fff"), ("6 to 10", 6, 10, "#a98bd8", INK),
           ("11 to 30", 11, 30, "#d6c6ee", INK), ("outside the top 30", None, None, "#cdc8d1", INK)]


def bucket_counts(rows: list[dict]) -> list[int]:
    counts = [0] * len(BUCKETS)
    for r in rows:
        rank = r["rank"]
        counts[next((i for i, (_, lo, hi, *_c) in enumerate(BUCKETS[:-1]) if rank and lo <= rank <= hi), len(BUCKETS) - 1)] += 1
    return counts


def figure(number: int = 1) -> str:
    runs = [json.loads(p.read_text()) for p in sorted((ROOT / "results").glob("*.json"))]
    runs.sort(key=lambda r: (-r["hit"]["5"], -r["mrr"], r["retriever"], r["reranker"]))
    runs = runs[:7]
    n = runs[0]["questions"]
    bar_x, bar_w, gap = 250, 560, 2
    row_h = min(74, 380 // len(runs))
    top = 150 + (380 - row_h * len(runs)) // 2
    parts = [f'<text x="40" y="62" font-size="33" font-weight="700">Is the right chunk in the top 5?</text>',
             f'<text x="40" y="96" font-size="21" fill="{SOFT}">{n} labelled questions; each bar shows where the correct chunk landed</text>',
             f'<text x="{bar_x + bar_w + 28}" y="{top - 16}" font-size="19" fill="{SOFT}">in the top 5</text>']
    for i, run in enumerate(runs):
        y = top + i * row_h
        label = run["retriever"] + ("" if run["reranker"] == "none" else f" + {run['reranker']} rerank")
        parts.append(f'<text x="{bar_x - 18}" y="{y + 20}" font-size="22" text-anchor="end">{label}</text>')
        x = float(bar_x)
        for (name, *_r, fill, ink), count in zip(BUCKETS, bucket_counts(run["rows"])):
            if not count:
                continue
            w = bar_w * count / n
            parts.append(f'<rect x="{x + gap / 2:.1f}" y="{y}" width="{max(w - gap, 1):.1f}" height="28" rx="4" fill="{fill}"/>')
            if w > 44:
                parts.append(f'<text x="{x + 9:.1f}" y="{y + 20}" font-size="18" fill="{ink}">{count / n:.0%}</text>')
            x += w
        parts.append(f'<text x="{bar_x + bar_w + 28}" y="{y + 22}" font-size="27" font-weight="700">{run["hit"]["5"]:.0%}</text>')
    lx = bar_x
    for name, *_r, fill, _ink in BUCKETS:
        parts.append(f'<rect x="{lx}" y="497" width="16" height="16" rx="3" fill="{fill}"/>'
                     f'<text x="{lx + 24}" y="511" font-size="19" fill="{SOFT}">{name}</text>')
        lx += 44 + len(name) * 10.5
    svg = f'<svg width="1068" height="548" viewBox="0 0 1068 548" font-family="OS,Georgia,serif" fill="{INK}">{"".join(parts)}</svg>'
    return page(svg, number, "rag-evals", "retrieval, measured")


if __name__ == "__main__":
    number = int(sys.argv[1]) if len(sys.argv) > 1 else 1          # optional: figure number, output path
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "media" / "ranks.png"
    render(figure(number), out)
    print(out)

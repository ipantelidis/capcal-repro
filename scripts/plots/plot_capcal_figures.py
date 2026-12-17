"""Generate five CapCal figures from the team's exported results, offline.

Python 3.10+     python -m pip install reportlab pypdfium2 pillow
Run at repo root: python plot_capcal_figures.py
Standalone:       python plot_capcal_figures.py --snapshot --out figures
Use a checkout:   python plot_capcal_figures.py --tables results/tables
Override the extension CSV with --position-csv path/to/summary.csv.

Default: read local tables where present and print explicit snapshot fallbacks.
--strict requires all five inputs. --snapshot reproduces the bundled figures.
PNG output is rasterized from an in-memory PDF canvas.
Sources: https://github.com/ipantelidis/capcal-repro/tree/main/results/tables
The controlled test lives on rq6-debiasfirst. No raw rankings or GPU required.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean

import pypdfium2 as pdfium
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

INK, MUTED, GRID = "#252932", "#525E70", "#DDE2E8"
RED, BLUE, PALE = "#800020", "#32669A", "#F8EDF0"
W = 900


class Plot:
    """Small chart canvas with a top-left origin and units in PDF points."""

    def __init__(self, path, height, title, subtitle):
        self.path, self.h = path, height
        self.pdf_buffer = io.BytesIO()
        self.c = Canvas(self.pdf_buffer, pagesize=(W, height), invariant=1)
        self.c.setTitle(title)
        self.c.setAuthor("CapCal reproduction study")
        self.label(26, 34, title, 23, INK, True)
        self.label(26, 61, subtitle, 15, MUTED)

    def label(self, x, y, value, size=16, color=INK, bold=False, align="left"):
        c = self.c
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        draw = {"left": c.drawString, "mid": c.drawCentredString, "right": c.drawRightString}
        draw[align](x, self.h-y, str(value))

    def line(self, x, y, xx, yy, color=GRID, width=1, dash=False):
        c = self.c
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setDash([5, 4] if dash else [])
        c.line(x, self.h-y, xx, self.h-yy)

    def rect(self, x, y, width, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, self.h-y-height, width, height, stroke=0, fill=1)

    def dot(self, x, y, color, radius=6, square=False):
        if square:
            self.rect(x-radius, y-radius, 2*radius, 2*radius, color)
        else:
            self.c.setFillColor(HexColor(color))
            self.c.circle(x, self.h-y, radius, stroke=0, fill=1)

    def save(self, dpi):
        self.c.save()
        with pdfium.PdfDocument(self.pdf_buffer.getvalue()) as doc:
            page = doc[0]
            bitmap = page.render(scale=dpi/72)
            bitmap.to_pil().save(self.path.with_suffix(".png"), dpi=(dpi, dpi))
            bitmap.close()
            page.close()


def markdown_rows(section):
    return [[v.strip() for v in line.strip("|").split("|")]
            for line in section.splitlines() if line.startswith("|")][2:]


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data)))


def unique(rows, **keys):
    matches = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(matches)}")
    return matches[0]


def psc_means(out, data, dpi):
    rows = markdown_rows(data.split("### CapCal minus PSC")[0])
    if len(rows) != 10 or len({r[0] for r in rows}) != 10:
        raise ValueError("Expected ten different PSC datasets")
    paper, ours = [[mean(float(r[j]) for r in rows) for j in cols]
                   for cols in ((2, 3), (5, 8))]
    p = Plot(out / "01_psc_comparison", 450, "How much did CapCal improve on PSC?",
             "Qwen3-0.6B, mean nDCG@10 across ten datasets. Higher scores are better.")
    # Include the uncorrected reranker as a common reference.
    pairs = [(mean(float(r[j]) for r in rows) for j in (1, 4)),
             (paper[0], ours[0]), (paper[1], ours[1])]
    for k, (color, name) in enumerate([(BLUE, "Original paper"), (RED, "Reproduction")]):
        x = 278 + 194*k
        p.rect(x, 83, 14, 14, color)
        p.label(x+22, 96, name, 15, color, True)
    for i in range(6):
        y = 357 - i*46
        p.line(74, y, 867, y)
        p.label(61, y+5, f"{i/10:.1f}", 14, MUTED, align="right")
    for x, name, pair in zip((204, 470, 736), ("Baseline", "PSC", "CapCal"), pairs):
        for v, dx, color in zip(pair, (-48, 48), (BLUE, RED)):
            h = v*460
            p.rect(x+dx-40, 357-h, 80, h, color)
            p.label(x+dx, 347-h, f"{v:.4f}", 16, color, True, "mid")
        p.label(x, 383, name, 17, INK, True, "mid")
    p.label(450, 427, f"CapCal minus PSC     Paper {paper[1]-paper[0]:+.4f}      Reproduction {ours[1]-ours[0]:+.4f}",
            17, RED, True, "mid")
    p.save(dpi)


def first_position(out, base, capcal, dpi):
    values = []
    for data in (base, capcal):
        rows = [r for r in markdown_rows(data) if r[0].startswith("dl")]
        values.append({r[0]: (int(r[1]), float(r[-1].split("/")[0])) for r in rows})
    before, after = values
    if len(before) != 5 or before.keys() != after.keys():
        raise ValueError("The two summaries must contain the same five DL datasets")
    p = Plot(out / "02_first_position", 440, "How often did the first passage rank first?",
             "Qwen3-0.6B, ten shuffles per query. With 20 equally likely positions, the reference is 5%.")
    x = lambda v: 152 + v*682
    for i in range(6):
        xx = x(i/5)
        p.line(xx, 120, xx, 380)
        p.label(xx, 406, f"{i*20}%", 14, MUTED, align="mid")
    p.line(x(.05), 113, x(.05), 380, MUTED, 1.6, True)
    p.label(x(.05), 101, "5% reference", 14, MUTED, True, "mid")
    for i, key in enumerate(sorted(before)):
        n, b = before[key]
        m, a = after[key]
        if n != m:
            raise ValueError(f"Query counts differ for {key}")
        y = 144+i*53
        p.label(25, y+5, key[:4].upper(), 17, INK, True)
        p.label(84, y+5, f"n={n}", 13, MUTED)
        p.line(x(a), y, x(b), y, "#B8C2CE", 3)
        p.dot(x(a), y, RED, 7)
        p.dot(x(b), y, BLUE, 6, True)
        p.label(x(a)-14, y+5, f"{a:.1%}", 16, RED, True, "right")
        p.label(x(b)+14, y+5, f"{b:.1%}", 16, BLUE, True)
    for xx, name, color in [(390, "CapCal", RED), (693, "Baseline", BLUE)]:
        p.dot(xx, 96, color, 6, color == BLUE)
        p.label(xx+14, 101, name, 16, color, True)
    p.save(dpi)


def order_effect(out, data, dpi):
    r = unique(csv_rows(data), model="qwen3-0.6b", dataset="arguana-authors",
               scorer="standard", design="common_seeds_1_to_3", status="complete")
    a, b = (float(r[k+"_gain"]) for k in ("original", "shuffled"))
    p = Plot(out / "03_arguana_order", 442, "How much did passage order matter on ArguAna?",
             f"Qwen3-0.6B, {r['paired_queries']} matched queries, authors' lists and full relevance judgments.")
    y = lambda v: 354-1000*v
    for i in range(6):
        yy = y(i*.05)
        p.line(175, yy, 660, yy)
        p.label(160, yy+5, f"{i*.05:.2f}", 14, MUTED, align="right")
    p.label(28, 91, "nDCG@10", 15, MUTED, True)
    for k, color, dy in [("capcal", RED, -13), ("baseline", BLUE, 26)]:
        u, v = [float(r[prefix+"_"+k]) for prefix in ("original", "shuffled")]
        p.line(230, y(u), 606, y(v), color, 3.5)
        for xx, val in [(230, u), (606, v)]:
            p.dot(xx, y(val), color, 6, k == "baseline")
            p.label(xx, y(val)+dy, f"{val:.4f}", 17, color, True, "mid")
        p.label(685, y(v)+dy, "CapCal" if k == "capcal" else "Baseline", 17, color, True)
    for xx, name, gain in [(230, "Original order", a), (606, "Mean of three shuffles", b)]:
        p.label(xx, 381, name, 17, INK, True, "mid")
        p.label(xx, 411, f"CapCal gain  {gain:+.4f}", 16, RED, True, "mid")
    p.save(dpi)

def psc_differences(out, data, dpi):
    rows = markdown_rows(data.split("### CapCal minus PSC (borda)")[1].split("###")[0])
    if len(rows) != 10:
        raise ValueError("Missing PSC comparisons")
    names = {"covid": "TREC-COVID", "climate-fever": "Climate-FEVER",
             "arguana": "ArguAna", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}
    p = Plot(out / "04_psc_by_dataset", 568, "Which datasets favored CapCal over PSC?",
             "Qwen3-0.6B, CapCal minus PSC (Borda) in nDCG@10. Whiskers show 95% confidence intervals.")
    x = lambda d: 477 + d*2420
    p.label(300, 101, "PSC higher", 16, BLUE, True, "mid")
    p.label(613, 101, "CapCal higher", 16, RED, True, "mid")
    p.label(854, 101, "Difference", 15, MUTED, True, "right")
    for j in range(-2, 3):
        xx = x(j*.05)
        p.line(xx, 116, xx, 490, MUTED if not j else GRID, 1.4 if not j else 1)
        p.label(xx, 512, f"{j*.05:+.2f}" if j else "0", 14, MUTED, align="mid")
    for i, row in enumerate(sorted(rows, key=lambda a: -float(a[4]))):
        key = row[0].removesuffix("-authors").removesuffix("-qrels")
        d, low, high = map(float, row[4:7])
        sig = float(row[-1]) < .05
        y = 134 + i*37.5
        color = RED if d > 0 else BLUE
        p.label(24, y+5, names.get(key, key.upper()), 15, INK, sig)
        p.rect(min(x(0), x(d)), y-9, abs(x(d)-x(0)), 18, "#DB899B" if d > 0 else "#83B1DB")
        p.line(x(low), y, x(high), y, INK, 1.6)
        for val in (low, high):
            p.line(x(val), y-5, x(val), y+5, INK, 1.6)
        p.label(854, y+5, f"{d:+.4f}", 16, color, sig, "right")
        if sig:
            p.label(860, y+6, "*", 19, color, True)
    p.label(25, 550, "* Holm-adjusted p < 0.05 across ten tests. Confidence intervals are unadjusted.", 15, MUTED)
    p.save(dpi)


def controlled(out, data, dpi):
    rows = csv_rows(data)
    models = [("first-zephyr-7b", "FIRST"), ("debiasfirst-zephyr-7b", "DebiasFirst"),
              ("zephyr-7b-beta", "Zephyr")]
    pairs = [[unique(rows, model=m, method=k) for k in ("base", "capcal-adaptive")]
             for m, _ in models]
    counts = {r["queries"] for pair in pairs for r in pair}
    if len(counts) != 1:
        raise ValueError("Controlled query counts differ")
    p = Plot(out / "05_bias_and_quality", 450, "Does less position bias mean better rankings?",
             f"Single-step scoring, {counts.pop()} queries. The same relevant passage moves through 20 positions.")
    for x, name, color in [(308, "Baseline", BLUE), (471, "One-step CapCal", RED)]:
        p.dot(x, 92, color, 6, color == BLUE)
        p.label(x+13, 97, name, 15, color, True)
    for x0, key, title in [(164, "spread", "Position gap (lower is better)"),
                           (546, "mean", "Mean nDCG@10 (higher is better)")]:
        p.label(x0+151, 139, title, 16, INK, True, "mid")
        for j in range(5):
            xx = x0+75*j
            p.line(xx, 153, xx, 375)
            p.label(xx, 396, f"{j/4:g}", 13, MUTED, align="mid")
        for i, (pair, (_, name)) in enumerate(zip(pairs, models)):
            y = 184+78*i
            if key == "spread":
                p.label(24, y+6, name, 17, INK, True)
            b, a = [float(r[key]) for r in pair]
            p.line(x0+b*300, y-9, x0+a*300, y+9, MUTED, 1.8)
            for value, dy, color in [(b, -9, BLUE), (a, 9, RED)]:
                x = x0 + value*300
                p.dot(x, y+dy, color, 5, color == BLUE)
                side = 1 if value < .5 else -1
                p.label(x+side*12, y+dy+5, f"{value:.4f}", 14, color, True,
                        "left" if side == 1 else "right")
    p.label(24, 431, "Position gap = highest minus lowest mean nDCG@10 across the 20 input positions.", 15, MUTED)
    p.save(dpi)


# Selected verbatim exports from 12 December 2026. Only the matched ArguAna
# row and the first two PSC tables are needed. All other inputs are complete.
SNAPSHOT = {
    "psc/qwen3-0.6b_pool_nDCG10.md": """### Table 5 | qwen3-0.6b | pool scorer | nDCG@10

| dataset               |   paper base |   paper PSC |   paper CapCal |   base |   PSC borda |   PSC rrf |   PSC kemeny |   CapCal |
|:----------------------|-------------:|------------:|---------------:|-------:|------------:|----------:|-------------:|---------:|
| dl19-qrels            |       0.4916 |      0.5382 |         0.5454 | 0.488  |      0.5962 |    0.6061 |       0.5817 |   0.5511 |
| dl20-qrels            |       0.3415 |      0.4074 |         0.4126 | 0.3273 |      0.4472 |    0.4527 |       0.4461 |   0.4219 |
| dl21                  |       0.6278 |      0.6937 |         0.6666 | 0.6251 |      0.7041 |    0.7041 |       0.7185 |   0.6567 |
| dl22-authors          |       0.4858 |      0.5246 |         0.5457 | 0.4815 |      0.5675 |    0.5657 |       0.566  |   0.5549 |
| dl23-authors          |       0.5457 |      0.5264 |         0.5762 | 0.5457 |      0.5585 |    0.5601 |       0.5456 |   0.5737 |
| covid-authors         |       0.6074 |      0.5842 |         0.64   | 0.6074 |      0.6575 |    0.6548 |       0.6607 |   0.6337 |
| climate-fever-authors |       0.1622 |      0.1892 |         0.2086 | 0.1622 |      0.2038 |    0.2079 |       0.2083 |   0.1997 |
| nfcorpus-authors      |       0.4243 |      0.4047 |         0.4504 | 0.4243 |      0.3789 |    0.3768 |       0.386  |   0.4324 |
| arguana-authors       |       0.1097 |      0.191  |         0.2448 | 0.1097 |      0.1882 |    0.1897 |       0.1976 |   0.2361 |
| fiqa                  |       0.1807 |      0.1637 |         0.2364 | 0.1807 |      0.173  |    0.1702 |       0.1865 |   0.2187 |

### CapCal minus PSC (borda)

| dataset               |   n |    PSC |   CapCal |   delta |   ci_low |   ci_high |      p |   wins |   losses |   p_holm |
|:----------------------|----:|-------:|---------:|--------:|---------:|----------:|-------:|-------:|---------:|---------:|
| dl19-qrels            |  43 | 0.5962 |   0.5511 | -0.0451 |  -0.1166 |    0.0259 | 0.2244 |     17 |       23 |   1      |
| dl20-qrels            |  54 | 0.4472 |   0.4219 | -0.0254 |  -0.0806 |    0.0291 | 0.3711 |     14 |       25 |   1      |
| dl21                  |  53 | 0.7041 |   0.6567 | -0.0473 |  -0.0923 |   -0.0032 | 0.0455 |     22 |       30 |   0.3184 |
| dl22-authors          |  75 | 0.5675 |   0.5549 | -0.0126 |  -0.06   |    0.034  | 0.6018 |     26 |       38 |   1      |
| dl23-authors          |  77 | 0.5585 |   0.5737 |  0.0152 |  -0.0396 |    0.0764 | 0.6143 |     31 |       37 |   1      |
| covid-authors         |  50 | 0.6575 |   0.6337 | -0.0238 |  -0.0835 |    0.0352 | 0.4401 |     26 |       24 |   1      |
| climate-fever-authors | 500 | 0.2038 |   0.1997 | -0.0041 |  -0.0279 |    0.0206 | 0.7463 |    111 |      106 |   1      |
| nfcorpus-authors      | 308 | 0.3789 |   0.4324 |  0.0535 |   0.0251 |    0.082  | 0.0002 |    122 |       71 |   0.0023 |
| arguana-authors       | 500 | 0.1882 |   0.2361 |  0.0478 |   0.0165 |    0.0791 | 0.0034 |    159 |      126 |   0.0272 |
| fiqa                  | 500 | 0.173  |   0.2187 |  0.0457 |   0.0186 |    0.0725 | 0.001  |    136 |       95 |   0.0088 |

Across 10 datasets: delta +0.0004, 95% CI [-0.0214, +0.0234], p = 0.9750, 4 wins, 6 losses.""",
    "shuffled_position_bias/qwen3-0.6b/base_summary.md": """| dataset | queries | TV (null 95%) | Spearman | Kendall | top-1 from pos. 1 / 20 |
|---|---|---|---|---|---|
| arguana-authors | 500 | 0.461 (0.026) | -0.360 | 0.493 | 0.606 / 0.007 |
| climate-fever-authors | 500 | 0.557 (0.026) | -0.543 | 0.494 | 0.637 / 0.036 |
| covid-authors | 50 | 0.518 (0.084) | -0.186 | 0.497 | 0.826 / 0.022 |
| dl19-qrels | 43 | 0.475 (0.089) | -0.272 | 0.472 | 0.926 / 0.000 |
| dl20-qrels | 54 | 0.473 (0.079) | -0.317 | 0.476 | 0.898 / 0.000 |
| dl21 | 53 | 0.453 (0.081) | -0.174 | 0.473 | 0.900 / 0.000 |
| dl22-authors | 75 | 0.474 (0.068) | -0.246 | 0.483 | 0.953 / 0.003 |
| dl23-authors | 77 | 0.473 (0.066) | -0.277 | 0.479 | 0.922 / 0.001 |
| fiqa | 500 | 0.555 (0.026) | -0.544 | 0.497 | 0.576 / 0.053 |
| nfcorpus-authors | 308 | 0.566 (0.038) | -0.149 | 0.495 | 0.812 / 0.035 |
| all | 2160 | 0.489 (0.013) | -0.406 | 0.492 | 0.680 / 0.028 |""",
    "shuffled_position_bias/qwen3-0.6b/capcal_summary.md": """| dataset | queries | TV (null 95%) | Spearman | Kendall | top-1 from pos. 1 / 20 |
|---|---|---|---|---|---|
| dl19-qrels | 43 | 0.270 (0.089) | 0.239 | 0.425 | 0.323 / 0.000 |
| dl20-qrels | 54 | 0.262 (0.079) | 0.244 | 0.431 | 0.344 / 0.004 |
| dl21 | 53 | 0.263 (0.081) | 0.245 | 0.428 | 0.426 / 0.002 |
| dl22-authors | 75 | 0.276 (0.068) | 0.242 | 0.441 | 0.381 / 0.003 |
| dl23-authors | 77 | 0.269 (0.066) | 0.241 | 0.433 | 0.345 / 0.003 |
| all | 302 | 0.259 (0.034) | 0.242 | 0.433 | 0.365 / 0.002 |""",
    "order_robustness/summary.csv": """model,dataset,scorer,design,status,matched_models,input_queries,paired_queries,excluded_queries,shuffle_count,min_changed_orders,original_baseline,original_capcal,original_gain,original_gain_ci_low,original_gain_ci_high,shuffled_baseline,shuffled_capcal,shuffled_gain,shuffled_gain_ci_low,shuffled_gain_ci_high,gain_change,gain_change_ci_low,gain_change_ci_high,seed_gain_sd,seed1_gain,seed2_gain,seed3_gain,seed4_gain,seed5_gain
qwen3-0.6b,arguana-authors,standard,common_seeds_1_to_3,complete,2,250,249,1,3,249,0.0942406586602651,0.23929776647210885,0.14505710781184375,0.10124801902074734,0.19041675647177247,0.1679902307180729,0.176848918352071,0.008858687633998127,-0.013275319227529355,0.03145361662670643,-0.1361984201778456,-0.18566125202663397,-0.08770203504268696,0.010293992994682907,0.01937102860270699,0.008407130275878175,-0.001202095976590785,,""",
    "rq6-position/summary.csv": """model,method,queries,mean,min,worst_position,max,best_position,spread,std,friedman_chi2,friedman_p,delta_vs_base,p_vs_base
first-zephyr-7b,base,163,0.8222378751156144,0.7827375897891118,20,0.9299097301834472,1,0.14717214039433546,0.03676931024409053,404.46099765650996,5.176606919682942e-74,,
first-zephyr-7b,capcal-adaptive,163,0.80702350170813,0.7624199781703792,5,0.8466312893104233,11,0.0842113111400441,0.02353689713483929,130.0471058695926,1.4283974936754463e-18,-0.015214373407484643,0.004587746717576611
first-zephyr-7b,capcal-fixed,163,0.7897960875945166,0.737975259944761,8,0.8542098922523087,17,0.11623463230754771,0.03374713106227448,210.7588805166858,2.439171215206371e-34,-0.03244178752109801,4.85258158988804e-05
debiasfirst-zephyr-7b,base,163,0.8660006086858705,0.8530240922238504,12,0.89695541850349,1,0.04393132627963958,0.009580684011630975,86.14346141250769,1.587808793780254e-10,,
debiasfirst-zephyr-7b,capcal-adaptive,163,0.8470082786725553,0.7961499226649591,11,0.9085101774654084,2,0.11236025480044931,0.027795740346662583,306.44297826225704,9.549265964409498e-54,-0.018992330013315233,0.0001263633246957034
debiasfirst-zephyr-7b,capcal-fixed,163,0.835117301324568,0.775100664678066,11,0.916590022042073,2,0.14148935736400692,0.035978375281908115,388.7073383968065,9.750237190755353e-71,-0.030883307361302563,1.3115228277414933e-05
zephyr-7b-beta,base,163,0.3932908616656557,0.1562017188350935,14,0.9843827949224491,2,0.8281810760873556,0.20170664192841348,1616.0628455929332,0.0,,
zephyr-7b-beta,capcal-adaptive,163,0.3605970987145199,0.09819487522697314,13,0.984808092112183,2,0.8866132168852099,0.2284749961311268,1981.2282273668118,0.0,-0.03269376295113571,4.296185559447796e-18
zephyr-7b-beta,capcal-fixed,163,0.34828981159234584,0.08362428197600151,13,0.9841139375553396,2,0.9004896555793381,0.2314323128627449,2063.2805871846404,0.0,-0.0450010500733098,2.90734371926358e-19""",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path("results/tables"))
    parser.add_argument("--position-csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/figures/presentation"))
    parser.add_argument("--dpi", type=int, default=216)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", action="store_true")
    mode.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if args.snapshot and args.position_csv:
        parser.error("--snapshot and --position-csv are mutually exclusive")
    if args.dpi < 72:
        parser.error("Use a resolution of at least 72 dpi")
    inputs = []
    provenance = {}
    for key, snapshot in SNAPSHOT.items():
        path = args.tables / key
        override = key.startswith("rq6-position/") and args.position_csv is not None
        if override:
            path = args.position_csv
        if not args.snapshot and (path.is_file() or args.strict or override):
            inputs.append(path.read_text(encoding="utf-8-sig"))
            provenance[key] = str(path)
        else:
            inputs.append(snapshot)
            branch = "rq6-debiasfirst" if key.startswith("rq6-position/") else "main"
            provenance[key] = f"embedded snapshot, 2026-12-12, {branch}"
        print(key, "->", provenance[key])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    psc, base, cal, order, position = inputs
    psc_means(out, psc, args.dpi)
    first_position(out, base, cal, args.dpi)
    order_effect(out, order, args.dpi)
    psc_differences(out, psc, args.dpi)
    controlled(out, position, args.dpi)
    (out / "sources.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Saved five PNG figures in", out)


if __name__ == "__main__":
    main()

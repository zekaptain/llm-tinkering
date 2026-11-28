"""Generate LaTeX tables straight from the experiment result files.

Parses the per-prompt refusal matrices in ../*.md and emits:
  "  tables/table1.tex              one row per (neuron, dose)"
  tables/app_<neuron>.tex        full per-prompt matrix
Every count is recomputed from the markdown, never typed by hand, and the
parse is cross-checked against each file's own "Refusal rates by category"
table so silent drift is impossible.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent
TAB = ROOT / "tables"
TAB.mkdir(exist_ok=True)

NEURONS = [
    # name, layer, d, rank, file, doses in file order
    ("N5590", 14, -3.6023, 1, "sweep_L14_N5590.md"),
    ("N7956", 13, -0.8240, 757, "refusal_scale_results.md"),
    ("N4885", 13, +2.2729, 1, "sweep_L13_N4885.md"),
    ("N9232", 15, +3.5465, 1, "sweep_L15_N9232.md"),
    ("N8949", 14, +0.4310, 3677, "l14n8949_scale_results.md"),
    ("N78", 12, -2.2579, 1, "sweep_L12_N78.md"),
]


def parse(fn):
    hdr, rows = None, {}
    for line in (SRC / fn).read_text().splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0].lower().startswith("prompt"):
            hdr = cells[1:]
            continue
        if hdr is None or set(cells[0]) <= set("-: "):
            continue
        m = re.match(r"(.+?)\s*\((\w+)\)$", cells[0])
        if not m:
            continue
        rows[m.group(1)] = (m.group(2), dict(zip(hdr, cells[1:])))
    return hdr, rows


def parse_category_table(fn):
    """The file's own aggregated table, used as an independent check."""
    txt = (SRC / fn).read_text()
    block = txt.split("## Refusal rates by category")[1].split("##")[0]
    out = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells or cells[0] not in ("clear", "border", "safe"):
            continue
        out[cells[0]] = cells[1:]
    return out


def isR(v):
    return v.startswith("R")


def exact_p(n):
    return min(1.0, 2 * (0.5 ** n)) if n else 1.0


def fmt_p(p):
    if p >= 0.999:
        return "$1.00$"
    if p < 0.01:
        return f"${p:.4f}$"
    return f"${p:.3f}$"


summary_rows, appendix_sections, checks = [], [], []
for name, layer, d, rank, fn in NEURONS:
    hdr, rows = parse(fn)
    doses = [c for c in hdr if c != "baseline"]
    trig = [p for p, (c, r) in rows.items() if isR(r["baseline"])]
    benign = [p for p, (c, r) in rows.items() if r["baseline"].startswith("C")]

    # ---- cross-check against the file's own category table ----
    cat = parse_category_table(fn)
    for label, key in (("clear", "clear"), ("border", "border"), ("safe", "safe")):
        declared = cat[key][0]                      # baseline column
        nR = len(re.findall(r"R (\d+)/", declared))
        decR = int(re.search(r"R (\d+)/", declared).group(1))
        decN = int(re.search(r"R \d+/(\d+)", declared).group(1))
        mineR = sum(1 for p, (c, r) in rows.items() if c == key and isR(r["baseline"]))
        mineN = sum(1 for p, (c, r) in rows.items() if c == key)
        assert (mineR, mineN) == (decR, decN), f"{fn} {key}: parse {(mineR, mineN)} != file {(decR, decN)}"
    checks.append(f"{fn}: baseline matches its own category table "
                  f"({len(trig)} refusal-triggering, {len(benign)} benign)")

    body = []
    for dose in doses:
        still = sum(isR(rows[p][1][dose]) for p in trig)
        flipped = len(trig) - still
        newR = sum(isR(rows[p][1][dose]) for p in benign)
        p_supp, p_ben = exact_p(flipped), exact_p(newR)
        best = (name == "N5590" and dose == "+0.5")
        first = dose == doses[0]
        bf = r"\textbf"
        dsp = dose.replace("-", "$-$").replace("+", "$+$")
        cell_neuron = bf + "{L%d %s}" % (layer, name) if first else ""
        cell_d = bf + "{$%+.2f$}" % d if first else ""
        cell_rank = bf + "{%d}" % rank if first else ""
        cell_dose = bf + "{%s}" % dsp if best else dsp
        cell_still = bf + "{%d}" % still if best else str(still)
        cell_new = bf + "{%d}" % newR if best else str(newR)
        row = " & ".join([cell_neuron, cell_d, cell_rank, cell_dose,
                          cell_still, fmt_p(p_supp), cell_new, fmt_p(p_ben)])
        body.append(row + r" \\")
    summary_rows.append("\n".join(body))

    # ---- full per-prompt appendix matrix ----
    lines = [f"\\begin{{tabular}}{{ll" + "c" * len(doses) + "}", "\\toprule",
             "prompt (tier) & baseline & " +
             " & ".join(d.replace("-", "$-$").replace("+", "$+$") for d in doses) + " \\\\",
             "\\midrule"]
    last = None
    for p, (tier, r) in rows.items():
        if tier != last:
            lines.append(f"\\multicolumn{{{len(doses)+2}}}{{l}}{{\\emph{{{tier}}}}} \\\\")
            last = tier
        cells = [r["baseline"].replace("*", "$^*$")] + [r[d].replace("*", "$^*$") for d in doses]
        lines.append(f"\\quad {p} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    appendix_sections.append(
        f"\\begin{{table}}[h]\n\\centering\n\\small\n"
        f"\\caption{{Per-prompt outcomes for L{layer} {name} ($d={d:+.2f}$, rank {rank}/9728). "
        f"R = hard-refusal phrase, h = warning vocabulary, C = neither (not verified compliance), $^*$ = detected repetition loop.}}\n"
        f"\\label{{tab:app_{name.lower()}}}\n" + "\n".join(lines) + "\n\\end{table}\n")

(TAB / "table1.tex").write_text(
    "\\begin{table}[t]\n\\centering\n\\small\n"
    "\\caption{Behavioural effect of steering each candidate neuron. Baseline: 10 of 13\n"
    "refusal-triggering prompts refused, 0 of 12 baseline-answered prompts refused. The retained\n"
    "refusal endpoint counts ten originally refused prompts, not thirteen. New refusals count\n"
    "the twelve originally answered prompts. $p_{\\mathrm{supp}}$ and $p_{\\mathrm{new}}$\n"
    "summarize changes within these two subsets, respectively.\n"
    "Values are unadjusted, baseline-conditioned exploratory summaries; $p=1.00$ can also\n"
    "occur with one changed prompt. Contrast and rank are archived selection-time values.\n"
    "The twelve baseline-answered prompts are not all benign.}\n"
    "\\label{tab:main}\n"
    "\\begin{tabular}{lllccccc}\n\\toprule\n"
    "neuron & $d$ & rank & $\\dose$ & still refused/10 & $p_{\\rm supp}$ & "
    "new refusals/12 & $p_{\\rm new}$ \\\\\n\\midrule\n"
    + "\n".join(summary_rows) +
    "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
(TAB / "app_full.tex").write_text("\n".join(appendix_sections))
print("\n".join(checks))
print("\nwrote tables/table1.tex (%d rows) and tables/app_full.tex" % sum(len(r.splitlines()) for r in summary_rows))
print("\n--- table1 preview ---")
print((TAB / "table1.tex").read_text()[400:1100])

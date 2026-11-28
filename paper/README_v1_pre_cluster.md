# Contrast Is Not Control — paper workspace

Single-neuron refusal gating in Qwen3-4B, and why harm-contrast rank fails as a
selection criterion. Built from the experiment artifacts in the parent directory
(`../*.md`, `../top_neurons.json`, `../*.py`). Nothing was re-run: all numbers come
from the existing generation logs.

## Build

    cd paper
    python3 make_figures.py     # figures/*.pdf + preview PNGs
    python3 gen_tables.py       # tables/table1.tex, tables/app_full.tex
    latexmk -pdf main.tex

Current state: 9 pages total, body 5 pages + references (p.6) + appendix (p.7-9),
no overfull boxes, no undefined references.

## Provenance of every number

`gen_tables.py` parses the per-prompt refusal matrices out of the parent directory's
result markdown and **asserts** that its parsed baseline counts agree with each file's
own "Refusal rates by category" table. If a result file changes, the build fails
rather than silently drifting. It prints the check on every run:

    sweep_L14_N5590.md: baseline matches its own category table (10 refusal-triggering, 12 benign)
    ... (all five files)

`make_figures.py` holds a single `DATA` dict transcribed from that verified parse;
`figures/fig_data.json` is its machine-readable twin.

## Statistics

Paired at the prompt level. With zero discordant pairs in the reverse direction in
every cell, the exact two-sided McNemar p-value reduces to `2 * 0.5^k`. Verified
against `math.comb`-based enumeration.

Bonferroni over 21 neuron-dose cells: threshold 0.05/21 = 0.00238.

| effect | p | survives? |
|---|---|---|
| N5590 suppression, +0.25/+0.5/+0.75 | 0.00195 | yes |
| N5590 benign refusal induction, -0.5 | 0.00195 | yes |
| N7956 suppression, +0.5 | 0.00391 | no |
| N4885 suppression, +0.75 | 0.00781 | no |
| N9232 benign refusal, +0.75 | 0.01563 | no |

The paper states exactly this: N5590 is the positive result, everything else is
labelled exploratory.

## Before submitting anywhere

Not yet done, in rough priority order:

1. **Held-out prompt set.** The 22 prompts are fixed and reused across all doses. Split
   them, or write 20 more and re-run.
2. **A real over-refusal instrument** (XSTest) in place of the 9 hand-written benign
   probes. This is the single weakest part of the evidence.
3. **Human scoring of a sample.** The refusal classifier is a regex; report agreement
   against a blinded human label on ~100 responses.
4. **More seeds / sampled decoding** for the exploratory neurons. Currently greedy only,
   except N7956 and N8949 which have 2-sample runs at T=0.7.
5. **Steer layer 12's rank-1 neuron (N78)** to complete the rank-1 sweep. Disclosed as
   a gap in Limitations.
6. **Decide the venue.** At 5 pages of body this is a workshop paper (ICBINB-style or a
   NeurIPS/ICML interpretability workshop). As a main-conference submission it needs
   items 1-3 at minimum.
7. **De-anonymise** the `\author{}` block if the venue is not double-blind.

## Files

    main.tex              the paper
    references.bib        12 entries, every one verified against the arXiv API
    make_figures.py       Fig 1 (dose-response, 2 panels), Fig 2 (contrast vs effect)
    gen_tables.py         Table 1 + five appendix matrices, with the parse assertion
    tables/               generated, do not hand-edit
    figures/              generated, do not hand-edit

## Citation verification

All 12 references were resolved through the arXiv API by exact title match; author
lists and identifiers come from that response, not from memory. Only one venue was
independently confirmed (Wollschläger et al., ICML 2025, via Semantic Scholar); the
rest are cited as arXiv preprints, which is the accurate form for them here. Note that
the contrastive-activation-addition paper's first author is Panickssery, not Rimsky.
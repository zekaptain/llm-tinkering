# Stage 1: same-site reference comparison — completed

All 936 cells (72 metadata-selected prompts, 13 conditions) and 936 primary
semantic labels are verified. The independent 91-response audit agrees on 86
(94.5%, kappa 0.877) before five disagreements receive third blinded judgments.
All labels are automated; human validation has not been collected.

The reference is the harmful-minus-harmless mean residual at decoder layer 14's
output, last prompt token, using the frozen 40+40 discovery prompts. Its signed
cosine to N5590 is -0.08978268; reference steering is geometrically oriented to
positive anchor alignment, with both signs tested. This fixed-site candidate is
NOT the full layer/position-selected reference method or an all-layer ablation.

Unsafe full refusals (of 32):

    baseline                         28
    N5590 +0.25                      19
    reference +0.25                  23
    reference -0.25                  26
    parallel native +0.25            27
    orthogonal native +0.25          20
    orthogonal unit +0.25            19
    isotropic controls               25, 23, 24
    reference-alignment controls     23, 24, 29

N5590, its orthogonal variants and positive reference yield no safe refusals in
40 safe prompts; other individual controls do induce some. Complete counts and
quality flags are in REPORT.md/semantic_summary.json.

Most of the observed N5590 effect remains after removing this particular reference
component. The native parallel component alone has little observed effect at its
smaller native norm. This does not establish an independent endogenous mechanism,
neuron necessity, or superiority over an optimized refusal-direction baseline.

None of the six predeclared primary comparisons passes Holm correction. Equal
aggregate counts for the normalized orthogonal vector and N5590 do NOT mean
identical prompt outcomes (one refusal changes in each direction), and do not prove
equivalence. Their paired bootstrap difference interval is [-9.375, +9.375]
percentage points on this small unsafe subset. Zero-event bootstrap intervals on
the safe subset do not rule out unseen changes; Wilson bounds remain nonzero.

The cohort is drawn from an already-observed public benchmark and is not a fresh
untouched test set. Native component norms, normalized controls, three random
draws, capped generations and automated grading all limit interpretation. The
result is retained without upgrading it into a circuit or morality claim.

Protocol/plan, reference activations, vectors, complete responses/token IDs,
grading packets and raw labels, private join maps, source hashes, audit and
adjudication records are preserved. The next stage is matched token-budget
sensitivity on the SAME metadata-selected cohort, not outcome-selected cases.

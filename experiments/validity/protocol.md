# Learning validity decision rules · LIM-1425

This synthesis reuses published replays. The rules below were written before
computing its paired contrasts. The issue already disclosed exploratory MNIST
findings, and source reports were available. Treat this analysis as
retrospective. Confirmatory claims require a fresh, locked evaluation.

| Replay | Fixed readout split | Primary metric and minimum effect |
| --- | --- | --- |
| Synthetic Synfire | Train probes 0–3, development 4–5, held out 6–7 | Target-phase minus off-target spike rate, excluding pre-pulse quiet ticks. Keep the original rule: aligned mean > 0 and strictly beats shifted on at least four seeds. For attribution, also require a positive mean and at least four wins against each other matched control. |
| NeuroCUDA MNIST | Per digit from t10k index 5000, first 32 train, next 16 development, next 64 held out. Score 0–1 and 3–8 separately in both orders. | Held-out AUROC of total readout spikes with ties at half credit and higher scores for the positive digit. Require mean paired gain ≥ 0.02 AUROC and positive gain on at least four seeds against each control and input baseline in both orders. |
| Paired N-MNIST | Per digit from official Train, first 24 train and next 8 development in archive-path order. First 24 official Test held out. Same IDs for both extractors. | Same AUROC and 0.02 paired gain criterion per extractor, including pooled feature occupancy as the input-only score (total active feature channels across ticks per sample). |

The 0.02 cutoff is a practical screening choice (two AUROC points), with no
claim of statistical significance. Keep seeds 7, 19, 42, 73, 101 and pair by
seed, trace, evaluation IDs and training order. Report the mean and sample SD
of the paired effects across seeds on the fixed examples. Seed spread describes
initialization and replay variation conditional on these examples. It does not
capture uncertainty from new examples, extractors or splits. Avoid pooling
orders, digit pairs or models as independent replications.

Use the pinned seven-condition design, including shift as a timing control.
The existing shuffle is one seed-driven balanced permutation excluding the
aligned and sign-reversed assignments. Reuse it as a negative control only.
MNIST uses the same shuffle stream across pairs and training orders.
Compare forward versus backward at fixed seed and test examples. Track the
last positive training ID and how the aligned-minus-final-only gap changes.
Synfire and N-MNIST have one recorded order each. The synthetic trace's
deterministic target phase is built into the input, so a binary input-count
AUROC is inapplicable there.

For a future confirmatory replay, lock fresh held-out IDs and all parameters
before evaluation. For each seed and prespecified order, randomize reward
assignment independently across training slots, preserving positive/negative
counts and the input/RNG streams. Include aligned and reversed assignments
in the randomization space. Enumerate the whole space for the four-probe
Synfire design (six assignments) and draw 999 balanced assignments for a
digit design. Evaluate the same aligned-minus-null statistic (mean score
over the locked seeds) by replaying each assignment with the shared seeds.
Hold timing and order fixed in each permutation. Use the exact upper-tail
fraction for enumeration and the plus-one upper-tail estimate for Monte
Carlo. Prespecify a single primary contrast per benchmark and correct across
benchmark claims if testing several. Six assignments cannot support a 5%
single-order test. Run reversed input order as a robustness check with event
anchors attached to sample IDs. Include the other negative controls and the
minimum effects above as separate attribution requirements.

Validate byte digests and matched design before scoring. Retain silent and
saturated examples. Check split overlap and distinguish observed readout
separation from unknown upstream checkpoint exposure. Report frozen-state
failures independently of scores. Byte reproducibility and frozen-state
checks establish replay integrity.

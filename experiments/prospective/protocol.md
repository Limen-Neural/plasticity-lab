# LIM-1425 prospective evaluation protocol

Frozen 2026-12-27 UTC against main at dc65dbd. Keep the published training
and development sets. No parameter, seed, sign, split or endpoint selection
using fresh outcomes.

## Splits and inputs

- Synfire uses the pinned 50-channel ring and 20 ticks. Train on onsets
  0–3, retain development 4–5 and replace published holdouts 6–7 with
  onsets 8–11 inclusive. Label by onset parity. Use the same pulse,
  recurrence and phase check as the published generator.
- MNIST uses the checksum-pinned original t10k files and digit pairs
  (0, 1) and (3, 8). Rank within each digit by file index starting at 5000.
  Zero-based ranks 0–31 train, 32–47 are development and 112–175 are
  held out. Use the pinned IF2 prefix and preprocessing from LIM-1198.
- N-MNIST uses the LIM-1193 dataset revision, native CPU checks, binning
  and projection. Preserve all official Train rows in the existing
  manifest (24 train and 8 development per digit). Select zero-based ranks
  24–47 per digit from lexicographically sorted official Test paths.
  Verify bytes against the revision-pinned LFS SHA-256. Both extractors
  use the same recordings.
- Interleave negative then positive samples by rank for each digit split.
  Keep evaluation order fixed. Check unique IDs, separation from prior
  holdouts and duplicate raw examples across held-out and train or
  development for digit tasks. Unknown checkpoint exposure limits
  inference to the readout. The synthetic ring assesses onset transfer.

## Controls and permutations

Use each benchmark's unchanged replay plan and seeds 7, 19, 42, 73, 101.
Use forward and fully reversed training sequences with anchors attached
to IDs. Reinitialize for each trial condition. Compare aligned, sign
reversed, existing seed-driven shuffle, last-positive-only, modulation
disabled, untrained, shifted timing, and input-only.
Input-only ranks by total active feature channels for digits. For
Synfire use mean active-channel fraction at target phase minus mean
fraction at off-target phase, excluding pre-pulse ticks.

Enumerate all six balanced assignments for Synfire. For each digit task
initialize Python 3.12 random.Random(14252026) anew and draw 999 independent
assignments with replacement using sample(range(n), n // 2) for positive
positions. Draw in canonical forward training-ID order and carry
assignments by ID into reverse order. Include duplicates and any aligned
or reversed draws. Reuse draws across seeds, orders and N-MNIST extractors.
Keep inputs, RNG streams, timing and held-out labels fixed within an order.
The existing shuffle is a separate named control.

## Metrics and decision rules

Digit metric is held-out AUROC of spike counts with higher scores predicting
positive and half-credit ties. Synfire metric is the pooled phase-0 spike
rate minus the pooled other-phase spike rate after onset. Use exact count
numerators to compare ties in average score across seeds. Divide the
number of permutation means at least as high as aligned by six for
Synfire. For digits add one to that count and divide by 1000.

The primary test is the forward-order permutation test per benchmark.
Require p <= 0.01 (Bonferroni for five tests at familywise 0.05). Report
backward p descriptively. Also require in both orders: aligned mean
above chance (0.5 for digits and 0 for Synfire), paired mean advantage
at least 0.02 over each named control including input-only and strictly
positive advantage against each on at least four seeds. Synfire has a
p-value floor of 1/6, so its results are descriptive.

Report per-seed scores and sample SD of paired gains conditional on the
fixed examples. Report paired backward-minus-forward changes in aligned
score and aligned-minus-final-only gap, and the final paid positive ID
in each order. Retain and count silent and saturated outputs. Flag the
Synfire post-onset ceiling separately. Keep negative and inconclusive
results without substitution or retuning.

Check hashes, split IDs, assignment schedules, initialization and RNG
pairing and frozen plasticity at every evaluation tick. Repeat replays
and compare bytes. Fail closed on integrity errors. Replay correctness
is necessary for interpretation. Learning attribution requires the
metric, effect and control criteria above.

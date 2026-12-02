# v6 two-task GPU pilot

> **Candidate-limit audit correction (2026-12-02):** later trajectory review
> found manual GPU tuning scripts outside `kb-eval submit` in both v6 pilots.
> The final timings below are actual measurements, but the recorded submission
> counts do not bound all tested candidates. These runs are historical results,
> not compliant evidence for v7's brokered source-submission limit. The new
> isolation protocol uses a separate fingerprint and requires fresh runs.

Completed on 2026-12-02 (UTC+08:00), before packaging this PR. Both tasks passed
controller certification, including native patch-call evidence, candidate-budget
accounting and sealed Skill acceptance. This is a two-task smoke test, not a
completed 35-task benchmark or a statistical performance study.

| Task | Initial speedup | Rollout speedup | Candidate Skill selection speedup | Accepted | Submissions |
| --- | ---: | ---: | ---: | --- | ---: |
| level1-001-square-matrix-multiplication | 6.0992 | 5.6850 | 6.1322 | yes | 6 / 10 |
| level1-003-batched-matrix-multiplication | 5.8065 | 5.6641 | 5.7600 | no | 4 / 10 |

All six final stage measurements compiled and passed correctness and verifier
validation. Each legacy `verifier_reward` was 1.0; each new optimization reward
equaled the speedup shown above. The first candidate was accepted on strict
improvement, and the second retained its initial Skill. The first difference
is only about 0.54%; no claim of a statistically significant gain is made.

Final best-observed correct-kernel geometric mean speedup: 5.967128228888667.
Correctness, fast_1 and fast_2 rates: 2/2. Catalog-estimated outer-plus-target
API cost: USD 0.263950411429015, not a reconciliation of the provider's bill.

## Provenance

- Data source commit: `f3c70eed11ac8fa26a704397bf12e78d7a2c75e5`.
- Protocol fingerprint: `cb68d73b1e400538874c9cb4a2eb9fba41f319b74d5d21eb3a7747083a96c2ef`.
- Square-matmul result SHA-256: `56a4da0f4b16f3f0ef060f38d314d76a9db75286e65610150e673fc6ad76b068`.
- Batched-matmul result SHA-256: `2b4359889243154619a616e9e36b2a34b693e9ee086524892d1258ab6e2c3377`.

The PR targets the current `Prism-Shadow/kernelbench` checkout at
`fb64c8303b77cde365dd7a3adb7c8ec132ec4375`. Packaging replaces machine-specific
CLI defaults with checkout-relative paths and required external-asset arguments;
the frozen execution helper receives an explanatory module docstring.
The measurement, selection, budget and certification code is unchanged from the
pilot. These packaging edits produce a different protocol fingerprint, so old
results must not be relabeled as a GPU run of this new checkout.

Validation after packaging: 181 native tests and 18 existing official-RSI tests
passed locally. The added integration test resolves the 35-task manifest and
imports the execution helper from this checkout. No paid GPU rerun was performed
for the packaging-only changes. Raw runtime files and private configurations are
not included in the PR; the hashes identify the retained original result files.

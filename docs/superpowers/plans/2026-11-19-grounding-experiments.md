# Grounding staged experiments implementation plan

> **For agentic workers:** Execute inline, using test-driven development. The user has authorized implementing and running the stages in the existing research report.

**Goal:** Produce measured evidence for the first data/interface changes and determine whether function-conditioned residue localization is learning useful signal.

**Architecture:** Keep existing modules and add a strict protein_1m adapter. Preserve residue sets and unknown labels, project unequal feature widths explicitly, then train the small text/location components over frozen ESM features. Run each contrast with the same examples, initialization and update budget.

**Tech Stack:** Python 3.12, PyTorch, pytest, Transformers ESM-2; local CPU/MPS fallback because cluster SSH is unavailable.

**Spec:** `docs/数据对接与阶段实验建议.md`.

## Global constraints

- Keep the explanatory comments already written and all unrelated working changes.
- Work on `codex/staged-grounding-experiments`; no publishing, merging, or dataset rewriting.
- Native training data live in `/Users/edy/Documents/GitHub/danbai/data/protein_1m`.
- Remove only exact site-ID suffixes; merge same-protein same-description positives; exclude overlapping/same-semantic positives from candidate negatives. Do not claim candidate negatives are experimentally established negatives.
- Do not count unknown positions as negative labels. Reject invalid coordinates; skip overlong proteins for this first round and record counts.
- Use protein-disjoint holdout if enough proteins; explicitly state it is not a homology-separated benchmark.
- Save selected IDs, preprocessing counts, hyperparameters, seeds, exact commands, metrics and cases.
- Small ESM results are feasibility evidence, not validation of ESM-650M/Qwen or the complete paper claim.

## Review focus

- Last selected protein must include all its site records, including records across shard boundaries.
- Same-function ID-suffixed records must not become contradictory localization pairs.
- Unknown and padding logits must have no gradient from masked localization BCE.
- Projection changes must work with deliberately unequal encoder/text/decoder widths.
- The locator must never receive the answer region as an input; text-shuffle controls and validation grouping must be explicit.

## Tasks

1. Write real-data-format fixtures and tests for residue-set preservation, semantic merging, unknown masking and shape mismatch; watch failures before fixes.
2. Implement the adapter and explicit projected feature interfaces; run full tests after each coherent change.
3. Run stage 0 input audit, saving selected cases and counts. Run stage 1 small-sample fit with frozen ESM-2 8M.
4. Compare old all-other-residues-negative supervision against corrected known-label supervision, same initialization and budget. Evaluate both on the same known-label mask; record prediction bias and unknown behavior separately.
5. Evaluate correct versus swapped query and a trained protein-only control; if a change is not supported, report the failure rather than adding complexity until metrics look good.
6. Review the whole diff, rerun the full suite, write a result report with limitations and next architectural decision.

## Execution notes

- Existing checkout contains user-reviewed comments and an untracked architecture PDF. A separate branch in the existing checkout preserves these changes without copying or dropping them.
- Cluster probe: `ssh -o BatchMode=yes -o ConnectTimeout=10 pjlab ...` returned connection closed. No remote training job was submitted.
- Do not modify Qwen/Megatron or claim generation improvements in this first localization-focused iteration. These remain later stages after the data/interface evidence.

## Completion ledger

- Tasks 1–2 complete: old suite 4 passed; new regression set initially 8 failed / 1 passed for expected missing behavior. Adapter/projection/mask changes yielded 13 passed across the whole suite.
- Tasks 3–5 complete: frozen pretrained ESM-2 8M; 118 train cases/39 proteins, 33 validation cases/9 proteins; 3 variants × 3 seeds × 300 updates saved in runs/stage1-grounding.
- Stage 2 followed the measured train/validation gap: predeclared cosine head with fixed scale 10, same q/k parameters, data, seeds and budget; 3 additional trained models in runs/stage2-cosine. No consistent pooled validation AP gain; default dot retained.
- Independent reviewer found clean-query eligibility and missing grouped reporting. Added failing tests, fixed both, retained provenance, and reevaluated all 9 existing stage-1 checkpoints without retraining. Pooled AP unchanged. Full suite: 16 passed.
- Decision: interface/data correctness changes retained. Current known-label classification improves, but full-sequence Recall@5 does not; no claim of completed biological validation. Detailed results and uncertainty in docs/experiments/2026-11-19-grounding/README.md.
- Intentional limits: no homology separation, no Qwen generation/cycle/Megatron run, no automatic promotion to larger models. Development validation was used to examine the head change; a fresh final test split is still needed.

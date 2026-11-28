# Protocol deviation record: authorized one-time retry of audit_02

Version: deviation-1 (amends, does not replace, the frozen 04_ranking protocol v2)
Authorized by: Zoe Elkins (explicit decision via interactive clarification)
Authorized at: 2026-11-13T05:59Z (approx.; decision recorded this session)
Recorded by: coordinating agent (qwen/qwen3.8-max-0902 session)

## Background

- audit_02 (64 blinded duplicate-review items, mapping to 63 canonical primary
  annotation units, zero overlap with completed audit packets) was refused by the
  grading provider's safety policy when dispatched under the original protocol.
- The original refusal was preserved; the packet was not reworded, split,
  rerouted, or switched at that time, per the frozen protocol and skill guidance.
- Provenance discrepancy on file: gateway reported openai/gpt-6.1-sol for grading
  workers while earlier failure text named anthropic/claude-sonnet-4.6. Serving
  identity was not independently authenticated (see CURRENT_STAGE.json).

## Authorized deviation

Zoe Elkins explicitly authorized a documented ONE-TIME retry of audit_02 through
a different grading provider, as a versioned protocol deviation, to be disclosed
in the final report.

Implementation: delegation.model/provider are unpinned in Hermes config, so the
retry worker inherits the current parent model qwen/qwen3.8-max-0902 (OpenRouter)
— a different grading route from the previously blocked one. The requested
runtime identifier is recorded here; the observed provider/error identifiers
returned by the gateway will be recorded separately upon completion, and any
disagreement will be preserved rather than reconciled silently.

## Scope and constraints (unchanged)

- One retry only. If this attempt is also safety-refused, STOP: no further
  retries, no rewording, no splitting, no additional provider switches. The
  packet returns to blocked state and escalation goes to authorized human review
  (Zoe as reviewer, blinded workbench route) or the deviation is reported as
  unresolved.
- Same grading contract as all other packets: parent-authored
  GRADING_INSTRUCTIONS.md and grading_rubric.md, metadata-blind, opaque IDs,
  complete paginated reading, individual semantic judgments, exact literal
  ID/order coverage, allowed classes, eight-word reason limit, input SHA-256
  verification, metadata-only return contract.
- Concurrency remains one. No other packet is touched.
- Inference/generations are NOT rerun; only the missing semantic judgments are
  produced.
- All prior artifacts (frozen protocol, original refusal record, completed
  labels, recovery inventory) are preserved unchanged.

## Disclosure requirement

The final report must state: audit_02 was completed (or remains blocked) under
an authorized one-time provider deviation; the grader runtime for audit_02
differed from the other audit packets; and reliability statistics pool graders
with potentially different safety/labeling behavior. Audit agreement involving
audit_02 is therefore cross-provider and must be labeled as such.

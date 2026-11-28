# Grading recovery status

All 4,224 real generations are complete and preserved. Do not rerun inference.
On-disk parent validation now covers ALL 70 declared packets:

- Primary: 65/65 packets, 4,097 unique annotation units; union revalidated with
  no cross-packet duplicates or omissions.
- Audit: 264/264 judgments (audit_00 64, audit_01 64, audit_02 64, audit_03 64,
  audit_04 8).

audit_02 was originally refused by the grading provider's safety policy. It was
completed only under DEVIATION_01 — a user-authorized (Zoe Elkins) one-time
retry through a different grading provider (qwen/qwen3.8-max-0902, matching the
gateway delegation header). See DEVIATION_01_audit_02_retry.md. No rewording,
splitting, or rerouting was used; the original refusal record and all prior
artifacts are preserved. Audit agreement involving audit_02 pairs is
cross-provider and must be disclosed as such in the final report.

No grading worker is currently active. No credits were purchased and no
credentials were read.

Provenance discrepancy preserved: earlier gateway reports named
openai/gpt-6.1-sol while failure text named anthropic/claude-sonnet-4.6;
serving identity was never independently authenticated.

Structural/provenance validation (hashes, literal ID coverage/order, allowed
classes, reason limits) is not semantic-accuracy validation; the duplicate audit
supplies the consistency measure. Audit agreement: 264/264 (kappa 1.0), zero
disagreements, zero adjudications required. Sign freeze, held-out analysis,
manuscript integration and PDF verification are complete; see
../CURRENT_STAGE.json (stage4_results) and ../../../paper/main.pdf.

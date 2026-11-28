# Post-review data-integrity hardening

The independent implementation review passed with no blocking finding. It explicitly
limited its provenance claim: joined held-out semantic labels were not themselves
hash-bound by the inspected rank-analysis loader.

Before any stage-4 semantic grading, the shared grader now records the SHA-256 of
`graded_responses.jsonl` in semantic completion metadata. The rank loader requires
that hash and fails on missing/mismatched joined-label data. A new regression
accepts the original fixture bytes and rejects a one-byte mutation. The synthetic
CLI integration fixture was updated to use this real checksum contract.

This is provenance hardening, not a change to the frozen hypotheses, candidate
selection, prompts, doses, sign-selection rule or conditional estimator. The
original review and source snapshot remain intact. All 45 regression tests pass;
no real stage-4 label or scientific result was fabricated for these tests.

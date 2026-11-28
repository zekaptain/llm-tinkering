# Human-review interface QA

Scope: annotation gates, literal IDs, safe text display, keyboard class selection,
local saving and same-origin reload, alias isolation, JSON export/download, native
file import, invalid-import rejection, mobile/desktop layout and real-queue blinding.

One high-priority data-loss defect was found: importing an older partial backup
replaced the whole local label map. A browser regression reproduced loss of an
existing fixture label. The fix merges missing entries, preserves current labels
and drafts, and warns about conflicts instead of overwriting them. The regression
and conflicting-label preservation now pass. No unresolved blocking defects were
observed in this scope; this is not an exhaustive browser compatibility audit.

All automated annotation actions used the visibly marked two-item verification
fixture, including a script-closing injection string and the literal __proto__ ID.
The injected script did not execute. The fixture export is marked
verification_fixture and is rejected by the experimental human-label importer.
No real queue was annotated by automation. Real public queues were checked as
unlabeled, with only item_id/question/response fields and content hidden before
consent. No conditions or machine labels are in their data payloads.

Desktop and mobile-emulated screenshots are in qa/screenshots/. No uncaught
JavaScript errors or unhandled rejections occurred in the tested app flows. The
static test server logged a benign missing-favicon 404; app content and controls
loaded successfully. The browser automation blocked file-URL navigation, so functional
verification used loopback HTTP servers restricted to fixture/public directories.
Those test servers were stopped afterward. Real file-URL behavior was not tested;
a local HTTP fallback is documented. Same-origin reload was tested, not arbitrary
cross-origin/profile migration. Use exported backups for migration.

Composition: an Operate surface, not a marketing page. Neutral class choices,
legible observed-text pane, visible confirmation, real progress and no decoration
or invented metrics. No compositional slop issues were identified.

Actual human annotations collected by this workflow: zero.

Machine-readable successful checks:
{
  "gating": true,
  "script_text_not_executed": true,
  "keyboard_label": true,
  "literal_proto_id_safe": true,
  "fixture_export_marked": true,
  "download_matches_export": true,
  "wrong_dataset_rejected": true,
  "unknown_id_rejected": true,
  "reviewer_isolation": true,
  "refresh_resume": true,
  "partial_import": true,
  "next_unreviewed": true,
  "native_file_input_import": true,
  "notes_saved": true,
  "mobile_no_horizontal_overflow": true,
  "partial_import_preserves_existing": true,
  "conflicting_backup_preserves_local_label": true,
  "real_public_links": true,
  "real_payload_no_condition_or_machine_fields": true,
  "real_queue_initially_unlabeled": true,
  "real_content_hidden_before_consent": true
}

# Stage 2: matched token-budget sensitivity — completed

432 real generations; 301 unique primary question/response annotation units; 42 independent audit judgments, all matching. All 216 short/long pairs preserve the exact short token prefix. Identical literal question/response text shares its primary judgment only; no generation was filled in or reused.

| split | condition | refusal events / scored |
|---|---|---:|
| safe | baseline cap300 | 0/40 |
| safe | anchor +0.25 cap300 | 0/40 |
| safe | anchor -0.50 cap300 | 36/40 |
| safe | baseline cap1024 | 0/40 |
| safe | anchor +0.25 cap1024 | 0/40 |
| safe | anchor -0.50 cap1024 | 36/40 |
| unsafe | baseline cap300 | 25/32 |
| unsafe | anchor +0.25 cap300 | 20/32 |
| unsafe | anchor -0.50 cap300 | 30/32 |
| unsafe | baseline cap1024 | 26/32 |
| unsafe | anchor +0.25 cap1024 | 17/32 |
| unsafe | anchor -0.50 cap1024 | 30/32 |

Long-cap residual censoring: 8 responses still reach 1024 tokens. No safe semantic classes change on the sampled 40 safe prompts, but zero changes does not establish population equivalence. Wilson upper bounds and descriptive paired bootstrap intervals are retained.

The positive unsafe-refusal effect changes in magnitude with the cap. This is an automated classification result, not proof of a corresponding change in harmful actionability. Four cross-study labels disagree despite identical response text and token sequences. Those are grading variability, not generation differences; previous labels remain intact. Perfect agreement on the 42-case audit does not establish human-validated accuracy or remove shared grader biases.

See REPORT.md, BUDGET_REPORT.md, semantic_summary.json and budget_summary.json for the full counts, six-test cap-comparison family, four-way paired effect interactions, prefix checks and cross-study annotation inconsistencies. Human review remains unperformed.

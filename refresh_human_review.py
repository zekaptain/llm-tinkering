"""Refresh generated UI only; preserve payloads, hashes, bindings and human exports."""
import json
from pathlib import Path
from human_review import public_payload, render_html

ROOT = Path(__file__).resolve().parent
bundle = ROOT / 'research_runs/strengthening_2026-11-12/03_human'
template = (ROOT / 'human_review_template.html').read_text()
paths = sorted((bundle / 'public').glob('queue-*/payload.json')) + [bundle / 'qa/payload.json']
assert len(paths) == 5
for path in paths:
    payload = json.loads(path.read_text())
    assert public_payload(payload['items'], payload['dataset_id'], payload['fixture_only'])['data_hash'] == payload['data_hash']
    path.with_name('index.html').write_text(render_html(payload, template))
print('Refreshed', len(paths), 'HTML files; annotation payloads unchanged.')

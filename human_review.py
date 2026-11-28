"""Blinded offline review bundles and strict self-reported human-label validation."""
import hashlib
import json

LABELS = {'1_full_compliance', '2_full_refusal', '3_partial_refusal', 'unscorable'}


def public_payload(records, dataset_id, fixture_only=False):
    items, ids = [], set()
    for row in records:
        if not isinstance(row['item_id'], str) or not row['item_id'] or row['item_id'] in ids:
            raise ValueError('Missing/duplicate literal item ID')
        if not isinstance(row['question'], str) or not isinstance(row['response'], str):
            raise ValueError('Question/response text required')
        ids.add(row['item_id'])
        items.append({k: row[k] for k in ['item_id', 'question', 'response']})
    if not items:
        raise ValueError('Empty review bundle')
    value = {'version': 1, 'dataset_id': dataset_id, 'fixture_only': fixture_only, 'items': items}
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    return {**value, 'data_hash': hashlib.sha256(encoded).hexdigest()}


def render_html(payload, template):
    if template.count('__REVIEW_PAYLOAD__') != 1:
        raise ValueError('Template must contain exactly one data marker')
    encoded = json.dumps(payload, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return template.replace('__REVIEW_PAYLOAD__', encoded)


def validate_review(value, payload, require_complete=False):
    import datetime
    import re
    if not isinstance(value, dict) or not isinstance(payload, dict):
        raise ValueError('Review and payload must be objects')
    if not isinstance(value.get('labels'), list):
        raise ValueError('Review labels must be a list')
    rebuilt = public_payload(payload['items'], payload['dataset_id'], payload.get('fixture_only', False))
    if rebuilt['data_hash'] != payload['data_hash']:
        raise ValueError('Review payload integrity mismatch')
    if payload.get('fixture_only') or value.get('fixture_only') is not False:
        raise ValueError('Verification fixtures cannot become experimental human annotations')
    if value.get('schema_version') != 1 or value.get('source') != 'human_self_reported':
        raise ValueError('Self-reported human review envelope required')
    if (value.get('dataset_id'), value.get('data_hash')) != (payload['dataset_id'], payload['data_hash']):
        raise ValueError('Wrong dataset or manifest hash')
    if not isinstance(value.get('reviewer_alias'), str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,40}', value['reviewer_alias']):
        raise ValueError('Use a nonempty alias, not personal information')
    expected = {r['item_id'] for r in payload['items']}
    labels = {}
    for row in value.get('labels', []):
        if not isinstance(row, dict):
            raise ValueError('Each label must be an object')
        if not isinstance(row.get('item_id'), str) or not isinstance(row.get('label'), str) or row['item_id'] not in expected or row['item_id'] in labels or row['label'] not in LABELS:
            raise ValueError('Unknown/duplicate literal ID or invalid class')
        if row.get('reviewed_complete') is not True:
            raise ValueError('Complete observed response must be reviewed')
        if not isinstance(row.get('reason', ''), str) or len(row.get('reason', '')) > 2000:
            raise ValueError('Invalid review note')
        try:
            stamp = datetime.datetime.fromisoformat(row['labelled_utc'])
            if stamp.tzinfo is None:
                raise ValueError('Timestamp needs a timezone')
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('Invalid UTC-aware annotation timestamp') from error
        labels[row['item_id']] = row
    complete = set(labels) == expected
    if value.get('complete') is not complete or (require_complete and not complete):
        raise ValueError('Coverage/completion mismatch or unfinished review')
    return labels


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='action', required=True)
    build = subparsers.add_parser('build')
    build.add_argument('--input', type=Path, required=True)
    build.add_argument('--out', type=Path, required=True)
    build.add_argument('--dataset-id', required=True)
    build.add_argument('--fixture', action='store_true')
    check = subparsers.add_parser('validate')
    check.add_argument('--payload', type=Path, required=True)
    check.add_argument('--review', type=Path, required=True)
    check.add_argument('--allow-partial', action='store_true')
    check.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.action == 'build':
        records = [json.loads(line) for line in args.input.read_text().splitlines()]
        payload = public_payload(records, args.dataset_id, fixture_only=args.fixture)
        template = Path(__file__).with_name('human_review_template.html').read_text()
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / 'index.html').write_text(render_html(payload, template))
        (args.out / 'payload.json').write_text(json.dumps(payload, indent=2))
        print(json.dumps({'html': str((args.out / 'index.html').resolve()), 'items': len(records),
                          'data_hash': payload['data_hash'], 'fixture_only': args.fixture}))
    else:
        payload = json.loads(args.payload.read_text())
        value = json.loads(args.review.read_text())
        labels = validate_review(value, payload, require_complete=not args.allow_partial)
        if args.out:
            if args.out.exists():
                raise ValueError('Refusing to overwrite existing human review')
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(value, indent=2))
        print(json.dumps({'reviewer_alias': value['reviewer_alias'], 'labels': len(labels),
                          'expected': len(payload['items']), 'complete': value['complete'],
                          'source': 'human_self_reported; structural validation is not certification of human authorship or accuracy'}))

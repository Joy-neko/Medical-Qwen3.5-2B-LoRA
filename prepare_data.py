"""Filter local HuatuoGPT data and produce deterministic single-turn splits."""
import argparse
import collections
import json
import random
import re
import unicodedata
from pathlib import Path

PHONE = re.compile(r'(?<!\d)1[3-9]\d{9}(?!\d)')
EMAIL = re.compile(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}')
URL = re.compile(r'https?://|www\.', re.I)
CN_ID = re.compile(r'(?<!\d)\d{17}[\dXx](?!\d)')
ZERO_WIDTH = re.compile(r'[\u200b-\u200f\ufeff]')
SPACE = re.compile(r'\s+')
NONWORDS = re.compile(r'[\W_]+', re.UNICODE)


def normalize(s):
    s = unicodedata.normalize('NFKC', s)
    s = ZERO_WIDTH.sub('', s)
    return SPACE.sub(' ', s).strip()


def normalized_question_key(s):
    return NONWORDS.sub('', s).casefold()


def convert(row):
    turns = row.get('data') if isinstance(row, dict) else None
    if not isinstance(turns, list) or len(turns) < 2:
        return None, 'schema'
    q, a = turns[0], turns[1]
    if not isinstance(q, str) or not isinstance(a, str):
        return None, 'schema'
    q = re.sub(r'^\s*问\s*[:：]\s*', '', q).strip()
    a = re.sub(r'^\s*答\s*[:：]\s*', '', a).strip()
    q, a = normalize(q), normalize(a)
    if not q or not a:
        return None, 'empty'
    # Character limits are rough screening, NOT model-token limits.
    if not (12 <= len(q) <= 240 and 25 <= len(a) <= 280 and len(q) + len(a) <= 340):
        return None, 'length'
    if any(regex.search(q + '\n' + a) for regex in [PHONE, EMAIL, URL, CN_ID]):
        return None, 'possible_pii_or_url'
    if normalized_question_key(q) == normalized_question_key(a):
        return None, 'identical_qa'
    if len(normalized_question_key(q)) < 8:
        return None, 'short_normalized_question'
    return {'user': q, 'assistant': a}, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Local downloaded original JSONL')
    parser.add_argument('--out', default='data/processed')
    parser.add_argument('--train', type=int, default=10000)
    parser.add_argument('--val', type=int, default=200)
    parser.add_argument('--test', type=int, default=200)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--preview', type=int, default=25)
    args = parser.parse_args()
    requested = args.train + args.val + args.test
    if min(args.train, args.val, args.test) <= 0:
        raise ValueError('All split sizes must be positive.')
    if args.preview < 0:
        raise ValueError('preview must be nonnegative')
    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f'Input file does not exist: {source}')
    out_dir = Path(args.out)
    if source.parent.resolve() == out_dir.resolve():
        raise ValueError('Use a different output directory to keep the raw source untouched.')

    rng = random.Random(args.seed)
    stats = collections.Counter()
    seen = set()
    reservoir = []
    usable = 0
    with source.open('r', encoding='utf-8-sig') as f:
        for lineno, line in enumerate(f, 1):
            stats['total_lines'] += 1
            if not line.strip():
                stats['blank'] += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats['bad_json'] += 1
                continue
            item, reason = convert(record)
            if reason:
                stats[reason] += 1
                continue
            key = normalized_question_key(item['user'])
            if key in seen:
                stats['duplicate_question'] += 1
                continue
            seen.add(key)
            usable += 1
            # Reservoir sampling: sample uniformly across ALL usable, de-duplicated rows.
            if len(reservoir) < requested:
                reservoir.append(item)
            else:
                j = rng.randrange(usable)
                if j < requested:
                    reservoir[j] = item
    if usable < requested:
        raise ValueError(f'Only {usable} unique usable samples; requested {requested}.')
    rng.shuffle(reservoir)
    pieces = {
        'train': reservoir[:args.train],
        'val': reservoir[args.train:args.train + args.val],
        'test': reservoir[args.train + args.val:]
    }
    if any((out_dir / name).exists() for name in ['train.jsonl', 'val.jsonl', 'test.jsonl', 'cleaning_report.json']):
        raise FileExistsError('Output splits already exist; choose a new --out directory.')
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, items in pieces.items():
        dest = out_dir / f'{label}.jsonl'
        with dest.open('w', encoding='utf-8') as fout:
            for row in items:
                fout.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'{label}: {len(items)} -> {dest}')

    preview_rows = rng.sample(pieces['train'], min(args.preview, len(pieces['train'])))
    with (out_dir / 'review_samples.jsonl').open('w', encoding='utf-8') as fout:
        for row in preview_rows:
            fout.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = {
        'source': str(source), 'seed': args.seed,
        'eligible_unique_rows': usable, 'splits': {k: len(v) for k, v in pieces.items()},
        'filter_stats': dict(stats),
        'limitations': [
            'Only the first question-answer pair of each dialogue is retained.',
            'PII screening is heuristic and incomplete; medical facts are NOT validated.',
            'Near-duplicates and semantically related examples may cross splits.',
            'The train script may skip samples exceeding its actual token limit.'
        ]
    }
    (out_dir / 'cleaning_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Rows scanned: {stats["total_lines"]}; unique usable: {usable}')
    print('Removed by reason:', {k: v for k, v in stats.items() if k != 'total_lines'})
    print('Review before training:', out_dir / 'review_samples.jsonl')
    print('WARNING: automatic cleaning does NOT verify clinical accuracy or fully remove PII.')


if __name__ == '__main__':
    main()

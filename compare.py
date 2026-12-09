"""Compare base and LoRA with identical prompts and greedy decoding."""
import argparse
import json
from pathlib import Path
from runtime import generate, load_model, text_message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='models/Qwen3.5-2B')
    parser.add_argument('--adapter', default='adapters/final')
    parser.add_argument('--test', default='data/processed/test.jsonl')
    parser.add_argument('--out', default='outputs/test_comparison.jsonl')
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--max-new-tokens', type=int, default=160)
    args = parser.parse_args()
    if min(args.limit, args.max_new_tokens) <= 0:
        parser.error('limit 和 max-new-tokens 必须为正数。')
    dest = Path(args.out)
    if dest.exists():
        raise FileExistsError(f'输出已存在，请指定新的 --out：{dest}')
    rows = []
    with Path(args.test).open(encoding='utf-8-sig') as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in ['user', 'assistant']):
                raise ValueError('每条记录需包含非空的 user / assistant 字符串。')
            rows.append(row)
            if len(rows) == args.limit:
                break
    if not rows:
        raise ValueError('测试集为空。')
    processor, model = load_model(args.model, args.adapter)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as output:
        for index, row in enumerate(rows, 1):
            messages = [text_message('user', row['user'])]
            with model.disable_adapter():
                base, _, _ = generate(processor, model, messages, args.max_new_tokens)
            tuned, _, _ = generate(processor, model, messages, args.max_new_tokens)
            output.write(json.dumps({
                'question': row['user'], 'reference': row['assistant'],
                'base': base, 'lora': tuned,
            }, ensure_ascii=False) + '\n')
            output.flush()
            print(f'Compared {index}/{len(rows)}')
    print(f'Saved: {dest}。回答对比不等于医疗有效性评估。')


if __name__ == '__main__':
    main()

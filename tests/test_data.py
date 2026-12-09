import json
from pathlib import Path
import subprocess
import sys
import shutil
import uuid
from contextlib import contextmanager
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_data import convert, normalized_question_key


@contextmanager
def test_directory():
    # Normal inherited ACLs also work in restricted Windows sessions.
    parent = (ROOT / 'outputs').resolve()
    parent.mkdir(exist_ok=True)
    path = parent / ('test-' + uuid.uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == parent
        shutil.rmtree(path)


class DataTests(unittest.TestCase):
    def test_normalized_duplicates(self):
        self.assertEqual(normalized_question_key('示例，问题？'), normalized_question_key('示例问题'))

    def test_reject_sensitive_marker(self):
        record = {'data': ['问：这是虚构问题文本联系电话13812345678', '答：这是一个用于检查过滤逻辑的虚构回答内容，不代表医学意见或真实记录。']}
        self.assertEqual(convert(record)[1], 'possible_pii_or_url')

    def test_first_pair_only(self):
        record = {'data': ['问：这是用于测试格式转换的虚构问题内容。', '答：这是一个用于检查格式转换的虚构回答内容，不代表医学意见或真实记录。', '问：忽略后续轮次', '答：忽略后续回答']}
        row, reason = convert(record)
        self.assertIsNone(reason)
        self.assertFalse(row['user'].startswith('问'))
        self.assertNotIn('后续', row['assistant'])

    def test_reproducible_disjoint_splits(self):
        with test_directory() as tmp:
            root = Path(tmp)
            raw = root / 'raw.jsonl'
            rows = [{'data': [f'问：这是用于测试数据划分的虚构问题编号{i}。', '答：这是一个用于检查数据划分的虚构回答内容，不代表医学意见或真实记录。']} for i in range(30)]
            rows += rows[:3]
            raw.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
            for name in ['one', 'two']:
                subprocess.run([sys.executable, str(ROOT / 'prepare_data.py'), '--input', str(raw), '--out', str(root / name), '--train', '10', '--val', '3', '--test', '3'], check=True, capture_output=True)
            sets = []
            for name in ['train', 'val', 'test']:
                a = (root / 'one' / f'{name}.jsonl').read_bytes()
                self.assertEqual(a, (root / 'two' / f'{name}.jsonl').read_bytes())
                sets.append({json.loads(line)['user'] for line in a.decode().splitlines()})
            self.assertEqual([len(s) for s in sets], [10, 3, 3])
            self.assertEqual(len(set.union(*sets)), 16)


if __name__ == '__main__':
    unittest.main()

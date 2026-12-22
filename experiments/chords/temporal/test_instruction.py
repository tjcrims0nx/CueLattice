"""Check actual saved measurements and reject inconsistent copies."""
import json
from pathlib import Path
import unittest

from check_instruction import verify


def read(name='results'):
    return json.loads(Path(__file__).with_name(f'qwen-{name}.json').read_text())


class InstructionEvidence(unittest.TestCase):
    def test_saved_evidence(self):
        for name in ('results', 'recall'):
            data = read(name)
            summary = verify(data)
            self.assertEqual(len(summary), 3)
            for label in ('product', 'temporal'):
                row = summary[label]
                self.assertLessEqual(row['shifted_prompts'], row['edited_prompts'])
                self.assertEqual(row['correct'], summary['stock']['correct']-row['lost']+row['gained'])

    def test_inconsistent_counts(self):
        data = read()
        data['arithmetic']['temporal']['lost'] += 1
        with self.assertRaisesRegex(ValueError,'counts'):
            verify(data)

    def test_incorrect_labels(self):
        data = read('recall')
        data['traces']['expected'][3] += 1
        with self.assertRaisesRegex(ValueError,'digit'):
            verify(data)

    def test_missing_offset(self):
        data = read()
        data['projection'].pop()
        with self.assertRaisesRegex(ValueError,'offset'):
            verify(data)

    def test_unexplained_logit_change(self):
        data = read('recall')
        data['traces']['changed_rows']['temporal'][0] = 0
        data['traces']['max_logit_difference']['temporal'][0] = 1.0
        with self.assertRaisesRegex(ValueError,'upstream'):
            verify(data)

    def test_invalid_drift(self):
        data = read()
        data['projection'][0]['product']['worst'] = float('nan')
        with self.assertRaisesRegex(ValueError,'projection'):
            verify(data)


if __name__=='__main__':
    unittest.main()

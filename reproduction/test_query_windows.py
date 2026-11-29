"""Check complete source coverage without model weights or GPU dependencies."""
import types
import unittest

from reproduction.runtime_models import QueryModel


class QueryWindowTests(unittest.TestCase):
    def test_all_lines_covered_and_each_prompt_within_budget(self):
        class CharacterTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]['content']

            def encode(self, text, **kwargs):
                return list(range(len(text)))

        model = QueryModel.__new__(QueryModel)
        model.args = types.SimpleNamespace(max_input_tokens=9000)
        model.tokenizer = CharacterTokenizer()
        code = ''.join(f'int source_{index}(int input) {{return input + {index};}}\n' for index in range(500))
        chunks = model.code_chunks(code)
        self.assertGreater(len(chunks), 1)
        covered = set()
        lines = code.splitlines(keepends=True)
        for chunk in chunks:
            covered.update(range(chunk['start_line'], chunk['end_line'] + 1))
            self.assertEqual(chunk['code'], ''.join(lines[chunk['start_line'] - 1:chunk['end_line']]))
            self.assertLessEqual(len(model.tokenizer.encode(model.prompt_for(chunk['code']))), 7200)
        self.assertEqual(covered, set(range(1, 501)))
        repaired = model.prompt_for(chunks[0]['code'], 'invalid .where(Boolean)', 'previous JSON')
        self.assertIn('invalid .where(Boolean)', repaired)
        self.assertIn(chunks[0]['code'], repaired)


if __name__ == '__main__':
    unittest.main()

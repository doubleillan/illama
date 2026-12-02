import unittest
from pathlib import Path

import math_tools
from runtime_metrics import generation_metrics, openai_metrics, sanitize_generation_metrics


class TokenCounts(unittest.TestCase):
    def test_cache_hits_count_towards_input_but_not_prefill_speed(self):
        live = {'timings': {'prompt_n': 200, 'cache_n': 800, 'prompt_ms': 1000, 'predicted_n': 6, 'predicted_ms': 1000}}
        partial = generation_metrics(openai_metrics(live))
        self.assertEqual((partial['output_tokens'], partial['prefill_tps']), (6, 200))
        self.assertNotIn('total_tokens', partial)
        final = {**live, 'usage': {'prompt_tokens': 1000, 'completion_tokens': 7, 'total_tokens': 1007}}
        saved = generation_metrics(openai_metrics(final), completed=True)
        self.assertEqual((saved['prompt_tokens'], saved['output_tokens'], saved['total_tokens']), (1000, 7, 1007))
        self.assertEqual(saved['generation_tps'], 6)
        self.assertEqual(saved, sanitize_generation_metrics(saved))

    def test_zero_is_measured_and_unknown_input_is_preserved(self):
        self.assertEqual(generation_metrics({'prompt_eval_count': 0, 'eval_count': 0}, completed=True)['total_tokens'], 0)
        timings = {'timings': {'prompt_n': 3, 'predicted_n': 0}}
        missing = generation_metrics(openai_metrics(timings), completed=True)
        self.assertEqual(missing['output_tokens'], 0)
        self.assertIsNone(missing['total_tokens'])
        self.assertNotIn('total_tokens', sanitize_generation_metrics({'output_tokens': 12}))

    def test_provider_total_without_a_breakdown(self):
        metrics = generation_metrics(openai_metrics({'usage': {'total_tokens': 18}}), completed=True)
        self.assertEqual(metrics['total_tokens'], 18)
        self.assertIsNone(metrics['prompt_tokens'])
        self.assertIsNone(metrics['output_tokens'])

    def tool_turn(self, second_input):
        tool_call = '```tool\n{"tool":"calculate","arguments":{"expression":"2+2"}}\n```'
        rounds = iter([
            [{'message': {'content': tool_call}, 'eval_count': 4},
             {'message': {}, 'done': True, 'eval_count': 5, 'prompt_eval_count': 10}],
            [{'message': {'thinking': 'check'}, 'eval_count': 2},
             {'message': {'content': '4'}, 'done': True, 'eval_count': 3, **second_input}]
        ])
        def invoke(_):
            yield from next(rounds)
        chunks = list(math_tools.stream({'messages': []}, invoke, Path('.')))
        return chunks

    def test_tool_turns_accumulate_once_including_reasoning(self):
        chunks = self.tool_turn({'prompt_eval_count': 15})
        counts = [chunk['request_output_tokens'] for chunk in chunks]
        self.assertEqual(counts, sorted(counts))
        self.assertIn(7, counts)
        final = generation_metrics(chunks[-1], completed=True)
        self.assertEqual((final['prompt_tokens'], final['output_tokens'], final['total_tokens']), (25, 8, 33))

    def test_unreported_tool_round_cannot_produce_a_partial_total(self):
        final = generation_metrics(self.tool_turn({})[-1], completed=True)
        self.assertEqual(final['output_tokens'], 8)
        self.assertIsNone(final['total_tokens'])


if __name__ == '__main__':
    unittest.main()

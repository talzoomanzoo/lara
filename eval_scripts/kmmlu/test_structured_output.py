"""Exercise escaping and all perturbation-array call paths without network access."""
import json
import os
import unittest
from unittest.mock import Mock, patch
os.environ.setdefault('OPENROUTER_API_KEY', 'offline-test')
from detectors.utils.structured_output import json_array_completion
from detectors.utils import make_incomplete_questions as incomplete
from detectors.utils import make_incomplete_questions_rsi as variants
from detectors.utils import make_similar_questions as similar


class StructuredOutputTests(unittest.TestCase):
    def test_latex_and_korean_survive_json_round_trip_without_mutating_request(self):
        text = r'생산함수 \(Y=\frac{K}{L}\times E\)의 [BLANK]'
        callback = Mock(return_value=json.dumps({'items': [text]}))
        data = {'model': 'test', 'messages': [{'role': 'user', 'content': 'Return an array.'}]}
        before = json.dumps(data)
        result = json_array_completion(callback, headers={}, data=data)
        self.assertEqual(json.loads(result), [text])
        self.assertEqual(json.dumps(data), before)
        request = callback.call_args.kwargs['data']
        self.assertEqual(request['response_format'], {'type': 'json_object'})
        self.assertEqual(request['messages'][0]['role'], 'system')

    def test_invalid_payloads_are_rejected(self):
        for payload in [[], {'items': 'text'}, {'items': [1]}, {'wrong': []}]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                json_array_completion(Mock(return_value=json.dumps(payload)), headers={}, data={'messages': []})

    def test_importance_batch_preserves_latex_and_enforces_blank_count(self):
        text = r'값 \(\theta\times x\)와 [BLANK]'
        with patch.object(incomplete, '_openrouter_chat_completion_content',
                          return_value=json.dumps({'item_0': text})):
            self.assertEqual(incomplete.generate_incomplete_questions_by_importance_batch(['q']), [text])
        with patch.object(incomplete, 'OPENROUTER_MAX_RETRIES', 0), \
                patch.object(incomplete, '_openrouter_chat_completion_content',
                             return_value=json.dumps({'item_0': 'no blank'})):
            with self.assertRaisesRegex(ValueError, 'Incorrect.*count'):
                incomplete.generate_incomplete_questions_by_importance_batch(['q'])

    def test_long_korean_variants_receive_space_for_all_five_outputs(self):
        text = ('긴 한국어 문제와 보기 ' * 100) + '[BLANK]'
        callback = Mock(return_value=json.dumps({f'item_{i}': text for i in range(5)}))
        with patch.object(variants, '_openrouter_chat_completion_content', callback):
            self.assertEqual(variants.generate_incomplete_variants_batch(text), [text] * 5)
        request = callback.call_args.kwargs['data']
        self.assertGreater(request['max_tokens'], 2000)
        self.assertLessEqual(request['max_tokens'], 16000)

    def test_incomplete_variants_reject_lost_mask(self):
        response = json.dumps({f'item_{i}': 'mask removed' for i in range(5)})
        with patch.object(variants, '_openrouter_chat_completion_content', return_value=response):
            with self.assertRaisesRegex(ValueError, 'placeholders'):
                variants.generate_incomplete_variants_batch('question [BLANK]')

    def test_variants_treat_answer_choices_as_part_of_one_complete_question(self):
        question = 'Question [BLANK]\n1. choice A\n2. choice B'
        callback = Mock(return_value=json.dumps({f'item_{i}': question for i in range(5)}))
        with patch.object(variants, '_openrouter_chat_completion_content', callback):
            self.assertEqual(variants.generate_incomplete_variants_batch(question), [question] * 5)
        prompt = callback.call_args.kwargs['data']['messages'][-1]['content']
        self.assertIn(json.dumps(question, ensure_ascii=False), prompt)
        self.assertIn('ENTIRE problem', prompt)
        self.assertIn('Do not return individual answer choices', prompt)

    def test_fixed_schema_requires_every_item_and_retains_order(self):
        callback = Mock(return_value=json.dumps({'item_1': 'second', 'item_0': 'first'}))
        result = json_array_completion(callback, headers={}, data={'messages': []}, expected_count=2)
        self.assertEqual(json.loads(result), ['first', 'second'])
        schema = callback.call_args.kwargs['data']['response_format']['json_schema']
        self.assertTrue(schema['strict'])
        self.assertEqual(schema['schema']['required'], ['item_0', 'item_1'])
        self.assertFalse(schema['schema']['additionalProperties'])
        with self.assertRaisesRegex(ValueError, 'exactly'):
            json_array_completion(Mock(return_value='{"item_0":"only one"}'),
                                  headers={}, data={'messages': []}, expected_count=2)

    def test_numbered_subparts_remain_within_each_input_question(self):
        questions = ['1. subpart A\n2. subpart B', '1. answer A\n2. answer B']
        callback = Mock(return_value=json.dumps({'item_0': '[BLANK] A', 'item_1': '[BLANK] B'}))
        with patch.object(incomplete, '_openrouter_chat_completion_content', callback):
            result = incomplete.generate_incomplete_questions_by_importance_batch(questions)
        self.assertEqual(len(result), 2)
        prompt = callback.call_args.kwargs['data']['messages'][-1]['content']
        self.assertIn(json.dumps(questions, ensure_ascii=False), prompt)
        self.assertIn('Return exactly 2 strings', prompt)
        self.assertIn('Do not split numbered subparts', prompt)

    def test_similar_and_variant_arrays_use_structured_response(self):
        items = [r'문제 \(x\times y\)'] * 5
        response = json.dumps({f'item_{i}': text for i, text in enumerate(items)})
        with patch.object(similar, '_openrouter_chat_completion_content', return_value=response):
            self.assertEqual(similar.generate_similar_questions('q'), items)
        with patch.object(variants, '_openrouter_chat_completion_content', return_value=response):
            self.assertEqual(variants._openrouter_batch_json_array(headers={}, data={'messages': []}, expected_count=5), items)


if __name__ == '__main__':
    unittest.main()

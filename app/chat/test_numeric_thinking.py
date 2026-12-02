"""Numeric thinking controls, from declared support to the request body."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2] / 'dev/tools/illama'
sys.path[:0] = [str(TOOLS / 'cluster'), str(TOOLS)]

import app_api
from api_providers import ProviderManager
from dsv41_encoding import encode_messages
from illama_inference import MODEL_ID, ROUTE, IllamaThinkingRegistry
from model_reasoning import capabilities
from thinking_controls import api_metadata, controls, selected_value
from unified_inference import UnifiedTransport


class NumericThinking(unittest.TestCase):
    def test_chat_keeps_the_prepared_context_in_generation(self):
        from unified_inference import chat_context
        for selected, expected in [(262144,262144), ('8192',8192), (12,256), (None,None)]:
            payload={'model':'illama/qwen-preset','messages':[{'role':'user','content':'test'}],
                     'options':{'num_ctx':selected},'format':{'type':'object'}}
            with patch('unified_inference.deepseek',return_value=False):
                for stream in (False,True):
                    request=UnifiedTransport(None).wire(payload,stream)
                    self.assertEqual(request.get('context'), expected)
                    self.assertEqual(request.get('context'), chat_context(payload['options']))
                    self.assertEqual(request['response_format']['type'], 'json_schema')

    def test_deepseek_selection_reaches_the_template_as_an_integer(self):
        info = IllamaThinkingRegistry(None, None, None).get(ROUTE)
        self.assertEqual(info['numeric_range'], capabilities({'engine': 'moe'})['numeric_range'])
        self.assertEqual(selected_value(info, 'level:low'), 'low')
        self.assertIsNone(selected_value(info, 'default'))
        for selection, expected in (('effort:1', 1), ('effort:40', 40), ('effort:100', 100)):
            with self.subTest(selection=selection):
                payload = {'model': ROUTE, 'messages': [{'role': 'user', 'content': 'Test.'}],
                           'think': selected_value(info, selection), 'options': {'num_predict': 128}}
                wire = UnifiedTransport(None).wire(payload, stream=True)
                self.assertIs(type(wire['reasoning_effort']), int)
                command, *_ = app_api.prepare(wire, MODEL_ID)
                options = command['template_options']
                self.assertTrue(options['enable_thinking'])
                self.assertEqual(command['max_tokens'], 128)
                rendered = encode_messages(command['messages'], thinking_mode='thinking',
                                           reasoning_effort=options['reasoning_effort'])
                self.assertIn(f'Reasoning Effort: {expected} ', rendered)

    def test_invalid_or_unsupported_custom_selection(self):
        info = IllamaThinkingRegistry(None, None, None).get(ROUTE)
        for selection in ('effort:', 'effort:0', 'effort:101', 'effort:1.5', 'effort:true', 'effort:' + '9' * 100):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                selected_value(info, selection)
        with self.assertRaises(ValueError):
            selected_value(controls(['low']), 'effort:40')

    def test_provider_uses_its_declared_range_and_sends_a_number(self):
        info = api_metadata({'reasoning_effort': {'numeric_range': {'min': 5, 'max': 60, 'initial': 100}}})
        self.assertTrue(info['known'])
        self.assertEqual(info['numeric_range'], {'min': 5, 'max': 60, 'initial': 5})
        self.assertNotIn('numeric_range', api_metadata({'reasoning_effort': {'numeric_range': {'min': True, 'max': 100}}}))
        manager = object.__new__(ProviderManager)
        payload = {'model': 'api/test/example', 'messages': [{'role': 'user', 'content': 'Test.'}],
                   'thinking_selection': 'effort:40'}
        row = {'type': 'openai', 'baseUrl': 'http://127.0.0.1:1', 'modelThinking': {'example': info}}
        for protocol in ('chat', 'responses'):
            with self.subTest(protocol=protocol), patch.object(manager, 'route', return_value=(dict(row, protocol=protocol), 'example')), \
                    patch.object(manager, 'headers', return_value={}):
                _, _, _, body = manager.build_request(payload)
                effort = body['reasoning_effort'] if protocol == 'chat' else body['reasoning']['effort']
                self.assertIs(type(effort), int)
                self.assertEqual(effort, 40)


if __name__ == '__main__':
    unittest.main()

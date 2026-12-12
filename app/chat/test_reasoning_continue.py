import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import illama_chat as chat
from chat_generation import Generation
from illama_inference import MODEL_ID
from unified_inference import UnifiedTransport


class ChatContinuation(unittest.TestCase):
    model = 'illama/' + MODEL_ID

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch.object(chat, 'ATTACHMENTS_DIR', Path(folder.name)))
        local = SimpleNamespace(nodes=SimpleNamespace(resolve_model=lambda node, name: name))
        self.enterContext(patch.object(chat, 'local_inference', return_value=local))
        self.history = {'id': 'room', 'model': self.model, 'settings': {'output_ctx': 512},
                        'messages': [{'role': 'user', 'content': 'question'}]}
        self.checkpoint = {'prompt': [10, 11], 'generated': [50, 51], 'thinking': True}
        self.inputs = []

    def generate(self, thinking='', content='', checkpoint=None, **options):
        def stream(request, **_):
            self.inputs.append(copy.deepcopy(request))
            chunk = {'message': {'thinking': thinking, 'content': content}, 'eval_count': 2, 'done': True}
            if checkpoint is not None:
                chunk['reasoning_checkpoint'] = checkpoint
            yield chunk

        data = {'messages': self.history['messages'], 'chat_id': 'room', 'model': self.model, 'think': True, **options}
        job = Generation(SimpleNamespace(persist=lambda job: None), data, self.history)
        with patch.object(chat, 'stream_chat', stream):
            self.history = chat.execute_chat_generation(data, job)['chat']
        return self.history['messages'][-1]

    def test_new_model_raw_force_offset_and_history(self):
        from chat_generation import GenerationConflict
        job = Generation(SimpleNamespace(persist=lambda _:None), {}, dict(self.history,model='illama/new-architecture'))
        body = ' 중복🙂\n</think>'
        job.publish({'type':'delta','thinking':body})
        notes, note = [], 'e'*32
        with self.assertRaises(GenerationConflict):
            job.send_input(note, '/강제  ', lambda *args:notes.append(args))
        job.send_input(note, '/강제 '+body, lambda *args:notes.append(args))
        self.assertEqual(notes,[('illama/new-architecture',job.id,body,note)])
        job.publish({'type':'delta','thinking':body})
        self.assertEqual(job.applied_inputs(),[])
        for piece, done in [(body[:4],False),(body[4:],True)]:
            job.publish({'type':'delta','thinking':piece,'forced_thought':{'id':note,'text':piece,'done':done}})
        msg = job.view()['chat']['messages'][-1]
        merged = chat.merge_generation_messages([dict(role='assistant',thinking='앞🙂',content='')],msg,0)[0]
        saved = chat.sanitize_message(merged)
        receipt, = saved['live_inputs']
        self.assertEqual(receipt['start'],2+2*len(body))
        self.assertEqual(saved['thinking'][receipt['start']:],body)
        self.assertEqual(receipt['inserted'],body)
        self.assertEqual(chat.compact_for_ollama([saved]),[])

    def test_initial_thinking_request_does_not_advertise_live_input(self):
        self.generate(thinking='first step', math_tools=False, system_prompt='Keep this instruction.')
        request = self.inputs[-1]
        self.assertEqual(request['messages'], [
            {'role': 'system', 'content': 'Keep this instruction.'},
            {'role': 'user', 'content': 'question'},
        ])
        self.assertTrue(request['think'])
        self.assertTrue(request['illama_live_id'])

    def test_live_input_receipt_survives_continue_and_future_chat_history(self):
        job = Generation(SimpleNamespace(persist=lambda _:None), {}, self.history)
        def thought(value):
            job.publish({'type':'delta', 'thinking':value, 'content':''})
        thought('before')
        notes = []
        ident = 'a' * 32
        deliver = lambda model,run,wire: notes.append(wire)
        self.assertEqual(job.send_input(ident, '수정🙂 </think>', deliver), 'pending')
        self.assertEqual(job.send_input(ident, '수정🙂 </think>', deliver), 'pending')
        self.assertEqual(len(notes), 1)
        self.assertNotIn('</think>', notes[0])
        thought(notes[0][:15])
        thought(notes[0][15:])
        self.assertEqual(job.applied_inputs(), [])
        thought('after')
        msg = job.view()['chat']['messages'][-1]
        self.assertEqual(msg['live_inputs'][0]['text'], '수정🙂 </think>')
        merged = chat.merge_generation_messages([msg], {'role':'assistant','content':'answer','thinking':'more'}, 0)
        restored = chat.sanitize_messages(merged)
        self.assertEqual(chat.compact_for_ollama(restored)[0], {'role':'user','content':'수정🙂 </think>'})
        self.assertEqual(restored[0]['live_inputs'], msg['live_inputs'])
        job.publish({'type':'delta','content':'answer'})
        with self.assertRaises(chat.GenerationConflict):
            job.send_input('b'*32,'late',deliver)

    def test_store_resume_repeat_and_output_budget(self):
        self.generate(thinking='중간', checkpoint=self.checkpoint, output_ctx=128)
        self.history['messages'] = chat.sanitize_messages(self.history['messages'])  # browser save round trip
        second_checkpoint = dict(self.checkpoint, generated=[50, 51, 52])
        message = self.generate(thinking=' 단계', checkpoint=second_checkpoint, hidden_continue=True,
                                append_to_index=1, num_predict=7, web_search=True)
        self.assertEqual(message['thinking'], '중간 단계')
        request = self.inputs[-1]
        self.assertEqual(request['messages'][-1], {'role': 'assistant', 'content': '', 'reasoning_content': '중간'})
        self.assertEqual(request['illama_continue_reasoning'], self.checkpoint)
        self.assertEqual(UnifiedTransport(None).wire(request, True)['max_tokens'], 512)
        message = self.generate(content='정답', hidden_continue=True, append_to_index=1, output_ctx=768)
        self.assertEqual(self.inputs[-1]['illama_continue_reasoning'], second_checkpoint)
        self.assertEqual(self.inputs[-1]['options']['num_predict'], 768)
        self.assertEqual((message['thinking'], message['content']), ('중간 단계', '정답'))
        self.assertEqual(len(self.history['messages']), 2)
        self.assertNotIn('reasoning_checkpoint', message)

    def test_older_tab_uses_saved_thought_and_edited_history_invalidates_tokens(self):
        self.generate(thinking='생각', checkpoint=self.checkpoint)
        self.history['messages'][0]['content'] = 'edited question'
        self.generate(content='answer', hidden_continue=True, append_to_index=1, messages=self.history['messages'][:1])
        request = self.inputs[-1]
        self.assertEqual(request['illama_continue_reasoning'], {})
        self.assertEqual(request['messages'][-1]['reasoning_content'], '생각')
        self.assertEqual(len(self.history['messages']), 2)

    def test_normal_next_turn_omits_hidden_thought_and_other_provider_uses_text_on_continue(self):
        self.generate(thinking='partial', checkpoint=self.checkpoint)
        self.assertEqual(chat.compact_for_ollama(self.history['messages']), [{'role': 'user', 'content': 'question'}])
        self.generate(content='answer', hidden_continue=True, append_to_index=1, model='api/test/model')
        request = self.inputs[-1]
        self.assertIn('partial', request['messages'][-1]['content'])
        self.assertNotIn('illama_continue_reasoning', request)
        self.assertNotIn('illama_capture_reasoning', request)

    def test_all_local_models_resume_the_assistant_role_and_use_the_selected_budget(self):
        for name in ('gemma4-e2b-q4','qwen3.8-flash-next-iq3_s','custom-new-model'):
            with self.subTest(name=name):
                self.history['messages'] = [{'role':'user','content':'question'}]
                model = 'illama/' + name
                self.generate(model=model, thinking='partial', checkpoint=self.checkpoint)
                self.generate(model=model, thinking='more', hidden_continue=True, append_to_index=1, output_ctx=384)
                request = self.inputs[-1]
                self.assertEqual(request['messages'][-1], {'role':'assistant', 'content':'', 'reasoning_content':'partial'})
                wire = UnifiedTransport(None).wire(request, True)
                self.assertEqual((wire['continue_final_message'],wire['add_generation_prompt'],wire['max_tokens']),
                                 ('reasoning_content',False,384))
                self.assertEqual(wire['illama_continue_reasoning'], self.checkpoint)
                self.assertEqual(self.history['messages'][-1]['thinking'],'partialmore')

    def test_math_tool_followup_completes_the_resumed_turn_once(self):
        partial = {'role': 'assistant', 'content': '', 'reasoning_content': 'earlier'}
        payload = {'model': self.model, 'options': {'num_predict': 128}, 'messages': self.history['messages'] + [partial],
                   'illama_continue_reasoning': self.checkpoint}
        calls = []
        def invoke(request):
            calls.append(copy.deepcopy(request))
            if len(calls) == 1:
                tool = '```tool\n{"tool":"calculate","arguments":{"expression":"2+2"}}\n```'
                yield {'done': True, 'eval_count': 103, 'message': {'content': tool, 'thinking': ' later'}}
            else:
                yield {'done': True, 'eval_count': 1, 'message': {'content': '4'}}
        chunks = list(chat.math_tools.stream(payload, invoke, chat.ATTACHMENTS_DIR, output_budget=128))
        self.assertEqual(''.join(c['message']['content'] for c in chunks), '4')
        self.assertNotIn('illama_continue_reasoning', calls[1])
        assistant = [m for m in calls[1]['messages'] if m['role'] == 'assistant']
        self.assertEqual([m['reasoning_content'] for m in assistant], ['earlier later'])
        self.assertEqual([c['options']['num_predict'] for c in calls], [128, 25])
        self.assertEqual(chunks[-1]['request_output_tokens'], 104)
        calls.clear()
        chunks = list(chat.math_tools.stream(dict(payload, options={'num_predict': 103}), invoke, chat.ATTACHMENTS_DIR,
                                             output_budget=103))
        self.assertEqual(len(calls), 1)
        self.assertEqual(chunks[-1]['math_tool_results'][0]['tool'], 'calculate')


if __name__ == '__main__':
    unittest.main()

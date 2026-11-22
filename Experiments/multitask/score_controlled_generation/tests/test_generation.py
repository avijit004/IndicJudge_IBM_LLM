"""Offline checks for selection parity, task inputs, transport and durable resume."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset import SOURCE, load_inputs, prepare
from generate import FIELDS, generate, load_config, request_for, validated_rows
from prompts import INPUT_FIELDS, LANGUAGES, LANGUAGE_NAMES, PROMPTS, messages_for
from storage import checkpoint_rows, read_rows
from transport import Client, CompletionError, parse_completion


def completion(content='નમૂનો', reasoning=''):
    return {'choices': [{'message': {'content': content, 'reasoning_content': reasoning},
                         'finish_reason': 'stop'}], 'usage': {'completion_tokens': 3}}


class FakeClient:
    calls = []
    fail = False

    def __init__(self, model, config):
        self.model = model

    def preflight(self):
        pass

    def close(self):
        pass

    def complete(self, payload):
        self.calls.append(copy.deepcopy(payload))
        if self.fail:
            raise CompletionError('Truncated', raw={'choices': [{'finish_reason': 'length'}]})
        raw = completion(reasoning='Preserved internal text')
        return dict(parse_completion(raw), raw_completion=raw)


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def raise_for_status(self):
        pass

    def json(self):
        return self.value


class FakeSession:
    def __init__(self, alias='Gemma-4-26B', context=32768, tokens=20, results=None):
        self.alias, self.context, self.tokens = alias, context, tokens
        self.results = list(results or [completion()])
        self.calls = []
        self.headers = {}

    def close(self):
        pass

    def request(self, method, url, json=None, timeout=None):
        self.calls.append((method, url, copy.deepcopy(json)))
        if url.endswith('/v1/models'):
            result = {'data': [{'id': self.alias}]}
        elif url.endswith('/props'):
            result = {'default_generation_settings': {'n_ctx': self.context}}
        elif url.endswith('/apply-template'):
            result = {'prompt': 'rendered input'}
        elif url.endswith('/tokenize'):
            result = {'tokens': [1] * self.tokens}
        else:
            result = self.results.pop(0)
        return FakeResponse(result)


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.input_path = Path(cls.shared.name) / 'inputs.json'
        with contextlib.redirect_stdout(io.StringIO()):
            cls.inputs = prepare(SOURCE, cls.input_path)

    @classmethod
    def tearDownClass(cls):
        cls.shared.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'outputs'
        self.config_path = Path(self.temp.name) / 'config.json'
        self.config = load_config(ROOT / 'config.json')
        self.config['delay_seconds'] = 0
        self.config_path.write_text(json.dumps(self.config))
        FakeClient.calls = []
        FakeClient.fail = False

    def args(self, **overrides):
        values = dict(model='gemma26b', inputs=self.input_path, config=self.config_path,
                      output_dir=self.output, languages=['gu'], tasks=['qa'],
                      prompts=['P0'], api_model=None, limit=1,
                      check_data=False, dry_run=False, show_responses=False)
        values.update(overrides)
        return SimpleNamespace(**values)

    def run_generation(self, **overrides):
        with contextlib.redirect_stdout(io.StringIO()):
            return generate(self.args(**overrides), FakeClient)

    def test_same_selection_and_replacements_without_candidate_text(self):
        source = json.loads(SOURCE.read_text())
        self.assertEqual({i['sample_id'] for i in source['items']},
                         {s['sample_id'] for s in self.inputs['samples']})
        self.assertEqual(len(self.inputs['samples']), 2000)
        ids = {s['sample_id'] for s in self.inputs['samples']}
        self.assertIn('summarization:kn:crosssum-kn-490', ids)
        self.assertIn('summarization:ta:crosssum-ta-116', ids)
        for sample in self.inputs['samples']:
            self.assertEqual(set(sample['task_input']), set(INPUT_FIELDS[sample['task']]))
            self.assertNotIn('candidate_response', sample)
            self.assertNotIn('reference', sample['task_input'])

    def test_all_task_variants_both_models_have_full_inputs_and_languages(self):
        count = 0
        for sample in self.inputs['samples']:
            for target in range(6):
                for model in self.config['models'].values():
                    request = request_for(sample, target, model)
                    self.assertEqual(request['temperature'], 0.7)
                    self.assertEqual(request['max_tokens'], 8192)
                    self.assertEqual(len(request['messages']), 2)
                    messages = request['messages']
                    inputs = sample['task_input']
                    lang = LANGUAGE_NAMES[inputs['target_lang']] if sample['task'] == 'translation' else LANGUAGES[sample['language_code']]
                    self.assertIn('Required output language: ' + lang, messages[0]['content'])
                    self.assertIn(PROMPTS[sample['task']][target], messages[1]['content'])
                    if sample['task'] == 'reasoning':
                        for option in inputs['options'].values():
                            self.assertIn(option, messages[1]['content'])
                        self.assertIn(inputs['premise'], messages[1]['content'])
                        self.assertIn(inputs['relation'], messages[1]['content'])
                    count += 1
        self.assertEqual(count, 24000)

    def test_resume_skips_saved_and_rejects_changed_settings(self):
        self.assertEqual(self.run_generation(), 1)
        first = FakeClient.calls[0]
        self.assertEqual(self.run_generation(), 1)
        self.assertEqual(len(FakeClient.calls), 2)
        self.assertNotEqual(first['messages'], FakeClient.calls[1]['messages'])
        rows = checkpoint_rows(self.output / 'gemma26b_checkpoint.sqlite3')
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['reasoning_content'], 'Preserved internal text')
        self.assertEqual(len(read_rows(self.output / 'gemma26b_responses.csv', FIELDS)), 2)
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.run_generation(api_model='Different-Weights')

    def test_completed_checkpoint_restores_missing_csv_without_new_requests(self):
        self.assertEqual(self.run_generation(limit=None), 0)
        path = self.output / 'gemma26b_responses.csv'
        path.write_text('simulated stale or torn export')
        self.assertEqual(self.run_generation(limit=None), 0)
        self.assertEqual(len(FakeClient.calls), 50)
        self.assertEqual(len(read_rows(path, FIELDS)), 50)

    def test_checkpoint_tampering_is_rejected(self):
        self.run_generation()
        path = self.output / 'gemma26b_checkpoint.sqlite3'
        row = checkpoint_rows(path)[0]
        row['response'] = 'tampered'
        with contextlib.closing(sqlite3.connect(path)) as connection:
            with connection:
                connection.execute('UPDATE responses SET data_json=?', (json.dumps(row),))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.run_generation()

    def test_failures_remain_pending_and_have_no_actual_score(self):
        FakeClient.fail = True
        self.assertEqual(self.run_generation(), 1)
        self.assertEqual(checkpoint_rows(self.output / 'gemma26b_checkpoint.sqlite3'), [])
        errors = Path(str(self.output / 'gemma26b_responses.csv') + '.errors.jsonl')
        error = json.loads(errors.read_text().splitlines()[0])
        self.assertIn('raw_completion', error)
        FakeClient.fail = False
        self.run_generation()
        self.assertEqual(len(checkpoint_rows(self.output / 'gemma26b_checkpoint.sqlite3')), 1)
        self.assertEqual(FakeClient.calls[0], FakeClient.calls[1])

    def test_models_have_separate_checkpoints_and_identity(self):
        self.run_generation()
        self.run_generation(model='gemma31b')
        a = checkpoint_rows(self.output / 'gemma26b_checkpoint.sqlite3')[0]
        b = checkpoint_rows(self.output / 'gemma31b_checkpoint.sqlite3')[0]
        self.assertNotEqual(a['evaluation_id'], b['evaluation_id'])
        self.assertEqual(a['sample_id'], b['sample_id'])
        self.assertEqual(b['api_model'], 'Gemma-4-31B')

    def test_preview_and_checks_are_offline(self):
        self.assertEqual(self.run_generation(dry_run=True), 0)
        self.assertEqual(self.run_generation(check_data=True), 0)
        self.assertFalse(self.output.exists())
        self.assertFalse(FakeClient.calls)

    def test_parse_preserves_thinking_and_rejects_incomplete_output(self):
        parsed = parse_completion(completion('<think>internal</think>visible'))
        self.assertEqual(parsed['reasoning_content'], 'internal')
        self.assertEqual(parsed['response'], 'visible')
        for raw in (completion(''), completion('<think>never closed'),
                    {'choices': [{'finish_reason': 'length'}]},
                    {'choices': [{'finish_reason': 'stop', 'message': {'reasoning_content': 'only thinking'}}]}):
            with self.assertRaises(CompletionError):
                parse_completion(raw)

    def make_client(self, session):
        model = self.config['models']['gemma26b']
        with patch.dict(os.environ, {model['api_url_env']: 'http://localhost:8080/v1/chat/completions'}):
            return Client(model, self.config, session=session)

    def test_alias_and_context_checks_prevent_generation(self):
        for session in (FakeSession(alias='Old-26B'), FakeSession(context=8192)):
            with self.assertRaises(ValueError):
                self.make_client(session).preflight()
            self.assertFalse(any(url.endswith('/chat/completions') for _, url, _ in session.calls))
        session = FakeSession(tokens=30000)
        client = self.make_client(session)
        with contextlib.redirect_stdout(io.StringIO()):
            client.preflight()
        payload = request_for(self.inputs['samples'][0], 0, self.config['models']['gemma26b'])
        with self.assertRaisesRegex(ValueError, 'Context budget exceeded'):
            client.complete(payload)
        self.assertFalse(any(url.endswith('/chat/completions') for _, url, _ in session.calls))

    def test_truncated_completion_retry_uses_identical_request(self):
        session = FakeSession(results=[{'choices': [{'finish_reason': 'length'}]}, completion('complete')])
        client = self.make_client(session)
        payload = request_for(self.inputs['samples'][0], 5, self.config['models']['gemma26b'])
        with patch('transport.time.sleep'), contextlib.redirect_stdout(io.StringIO()):
            client.preflight()
            result = client.complete(payload)
        self.assertEqual(result['response'], 'complete')
        calls = [p for _, url, p in session.calls if url.endswith('/chat/completions')]
        self.assertEqual(calls, [payload, payload])


if __name__ == '__main__':
    unittest.main()

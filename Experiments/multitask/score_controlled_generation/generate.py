"""Generate P0–P5 for the same 2,000 benchmark inputs using either new candidate."""
import argparse
import copy
import csv
import json
from pathlib import Path
import sqlite3
import sys
import time

import requests

from dataset import DEFAULT_INPUTS, ROOT, SOURCE, load_inputs, prepare
from prompts import LANGUAGES, PROMPTS, SYSTEM_PROMPT, TASKS, messages_for
from judge.rubrics import RUBRICS
from storage import (atomic_json, atomic_rows, canonical, checkpoint_rows, digest, now,
                     open_checkpoint, output_lock, read_rows, save_checkpoint)
from transport import Client, parse_completion

MODELS = ('gemma26b', 'gemma31b')
FIELDS = [
    'evaluation_id', 'sample_id', 'source_model', 'task', 'language_code',
    'prompt_id', 'target_score', 'sample_hash', 'inputs_hash', 'run_fingerprint',
    'api_model', 'task_input_json', 'prompt', 'request_json',
    'reasoning_content', 'response', 'finish_reason', 'raw_completion_json',
    'elapsed_seconds', 'created_at', 'response_hash',
]


def load_config(path, expected_models=MODELS):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if set(config['models']) != set(expected_models):
        raise ValueError(f'Config must define {expected_models}')
    for key in ('minimum_context_tokens', 'timeout_seconds', 'max_retries'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    delay = config['delay_seconds']
    if type(delay) not in (int, float) or not 0 <= delay <= 60:
        raise ValueError('delay_seconds must be between 0 and 60')
    for name, model in config['models'].items():
        if not isinstance(model['alias'], str) or not model['alias'].strip():
            raise ValueError('An explicit model alias is required')
        if model['api_url_env'] != 'SC_' + name.upper() + '_API_URL':
            raise ValueError('Unexpected endpoint environment variable')
        parameters = model['parameters']
        if set(parameters) & {'messages', 'stream', 'model', 'n', 'response_format'}:
            raise ValueError('Generation parameters cannot replace reserved request fields')
        if type(parameters.get('max_tokens')) is not int or not 0 < parameters['max_tokens'] < config['minimum_context_tokens']:
            raise ValueError('Invalid max_tokens')
        if type(parameters.get('temperature')) not in (int, float) or not 0 <= parameters['temperature'] <= 2:
            raise ValueError('Invalid temperature')
        if type(parameters.get('seed')) is not int:
            raise ValueError('An explicit integer seed is required')
    return config


def fingerprint(inputs, model):
    return digest({'version': 1, 'inputs_hash': inputs['inputs_hash'], 'model': model,
                   'system_prompt': SYSTEM_PROMPT, 'prompts': PROMPTS, 'rubrics': RUBRICS})


def request_for(sample, target, model):
    return dict(copy.deepcopy(model['parameters']), model=model['alias'],
                messages=messages_for(sample, target), stream=False)


def identity(sample, target, model_key, inputs, model, run_fingerprint=None):
    return {
        'evaluation_id': digest([sample['sample_id'], model_key, f'P{target}'])[:24],
        'sample_id': sample['sample_id'], 'source_model': model_key,
        'task': sample['task'], 'language_code': sample['language_code'],
        'prompt_id': f'P{target}', 'target_score': str(target),
        'sample_hash': sample['sample_hash'], 'inputs_hash': inputs['inputs_hash'],
        'run_fingerprint': run_fingerprint or fingerprint(inputs, model), 'api_model': model['alias'],
        'task_input_json': canonical(sample['task_input']), 'prompt': PROMPTS[sample['task']][target],
        'request_json': canonical(request_for(sample, target, model)),
    }


def row_hash(row):
    return digest({key: str(value) for key, value in row.items() if key != 'response_hash'})


def validated_rows(path, inputs, model_key, model):
    rows = checkpoint_rows(Path(path).with_name(f'{model_key}_checkpoint.sqlite3'))
    if rows is None:
        rows = read_rows(path, FIELDS)
    samples = {s['sample_id']: s for s in inputs['samples']}
    seen = set()
    run_fingerprint = fingerprint(inputs, model)
    for row in rows:
        if set(row) != set(FIELDS):
            raise ValueError('Unexpected saved response fields')
        sample = samples.get(row['sample_id'])
        if sample is None or row['target_score'] not in tuple(str(n) for n in range(6)):
            raise ValueError('Unknown saved sample/target')
        expected = identity(sample, int(row['target_score']), model_key, inputs, model, run_fingerprint)
        if row['evaluation_id'] in seen or any(str(row[k]) != v for k, v in expected.items()):
            raise ValueError('Saved metadata, prompts, model settings or input changed; use a separate output directory')
        if row['response_hash'] != row_hash(row):
            raise ValueError('Saved response hash mismatch')
        parsed = parse_completion(json.loads(row['raw_completion_json']))
        if any(row[key] != parsed[key] for key in ('response', 'reasoning_content', 'finish_reason')):
            raise ValueError('Saved text differs from the raw completion')
        seen.add(row['evaluation_id'])
    return rows


def generate(args, client_factory=Client):
    inputs = load_inputs(args.inputs)
    config = load_config(args.config)
    return generate_selected(args, inputs, config, client_factory)


def generate_selected(args, inputs, config, client_factory=Client):
    key = args.model
    model = copy.deepcopy(config['models'][key])
    if args.api_model:
        model['alias'] = args.api_model
    selected = [s for s in inputs['samples']
                if (not args.languages or s['language_code'] in args.languages)
                and (not args.tasks or s['task'] in args.tasks)]
    targets = sorted(int(p[1:]) for p in (args.prompts or [f'P{n}' for n in range(6)]))
    path = args.output_dir / f'{key}_responses.csv'
    if args.dry_run:
        sample = selected[0]
        print(canonical({'sample_id': sample['sample_id'], 'prompt_id': f'P{targets[0]}',
                         'target_score': targets[0], 'payload': request_for(sample, targets[0], model)}))
        return 0
    # Read-only status also validates every saved row, even outside the selected scope.
    if args.check_data:
        rows = validated_rows(path, inputs, key, model)
        selected_ids = {s['sample_id'] for s in selected}
        count = sum(r['sample_id'] in selected_ids and int(r['target_score']) in targets for r in rows)
        print(f'{key}: {count}/{len(selected) * len(targets)} selected responses saved; offline checks passed.')
        return 0
    with output_lock(path):
        rows = validated_rows(path, inputs, key, model)
        record = {'model_key': key, 'model': model, 'inputs_hash': inputs['inputs_hash'],
                  'run_fingerprint': fingerprint(inputs, model),
                  'target_score_is_ground_truth': False}
        run_path = args.output_dir / f'{key}_run.json'
        if run_path.exists():
            if json.loads(run_path.read_text()) != record:
                raise ValueError('Run metadata differs; choose a separate --output-dir')
        else:
            atomic_json(run_path, record)
        done = {(r['sample_id'], int(r['target_score'])) for r in rows}
        pending = [(s, t) for s in selected for t in targets if (s['sample_id'], t) not in done]
        expected = len(selected) * len(targets)
        already = expected - len(pending)
        print(f'{key}: {already}/{expected} selected responses saved, {len(pending)} pending.', flush=True)
        if not pending:
            atomic_rows(path, FIELDS, rows)
            return 0
        checkpoint = open_checkpoint(args.output_dir / f'{key}_checkpoint.sqlite3', rows)
        client = None
        failures = 0
        try:
            client = client_factory(model, config)
            client.preflight()
            for index, (sample, target) in enumerate(pending[:args.limit] if args.limit else pending, start=1):
                print(f"[{already + index}/{expected}] {key} {sample['sample_id']} P{target}", flush=True)
                metadata = identity(sample, target, key, inputs, model, record['run_fingerprint'])
                start = time.monotonic()
                try:
                    result = client.complete(request_for(sample, target, model))
                    # Validate even when using a custom/mock client.
                    parsed = parse_completion(result['raw_completion'])
                    row = dict(metadata, **parsed,
                               raw_completion_json=canonical(result['raw_completion']),
                               elapsed_seconds=f'{time.monotonic() - start:.3f}', created_at=now())
                    row['response_hash'] = row_hash(row)
                except (ValueError, RuntimeError, requests.RequestException) as exc:
                    failures += 1
                    error = {'created_at': now(), 'sample_id': sample['sample_id'],
                             'source_model': key, 'prompt_id': f'P{target}',
                             'run_fingerprint': record['run_fingerprint'], 'error': str(exc)}
                    if getattr(exc, 'raw', None) is not None:
                        error['raw_completion'] = exc.raw
                    with Path(str(path) + '.errors.jsonl').open('a', encoding='utf-8') as handle:
                        handle.write(canonical(error) + '\n')
                    print(f'FAILED: {exc}', flush=True)
                else:
                    # Commit every response before updating the exported CSV.
                    save_checkpoint(checkpoint, row)
                    rows.append(row)
                    done.add((sample['sample_id'], target))
                    if len(rows) % 100 == 0:
                        atomic_rows(path, FIELDS, rows)
                    if args.show_responses:
                        print(row['response'], flush=True)
                time.sleep(config['delay_seconds'])
        finally:
            checkpoint.close()
            if client is not None:
                client.close()
            # Also export on Ctrl+C; a hard kill is recovered from SQLite on resumption.
            atomic_rows(path, FIELDS, rows)
        completed = sum((s['sample_id'], t) in done for s in selected for t in targets)
        print(f'{key}: {completed}/{expected} selected responses saved; {failures} failed this run.\nOutput: {path}')
        if completed != expected:
            print('Selected scope is incomplete. Rerun the same command to resume.')
        return int(completed != expected)


def main(argv=None, default_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, default=default_model, required=default_model is None)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--prepare', action='store_true', help='Freeze inputs offline, then exit')
    parser.add_argument('--source-snapshot', type=Path, default=SOURCE)
    parser.add_argument('--tasks', nargs='+', choices=TASKS)
    parser.add_argument('--languages', nargs='+', choices=tuple(LANGUAGES))
    parser.add_argument('--prompts', nargs='+', choices=[f'P{n}' for n in range(6)])
    parser.add_argument('--api-model', help='Actual server alias; must match on every resumed run')
    parser.add_argument('--limit', type=int, help='Maximum NEW attempts; incomplete scope exits with status 1')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-data', action='store_true', help='Validate inputs and saved CSV; no HTTP calls')
    modes.add_argument('--dry-run', action='store_true', help='Print first selected request; no HTTP calls or outputs')
    parser.add_argument('--show-responses', action='store_true')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    for name in ('languages', 'tasks', 'prompts'):
        value = getattr(args, name)
        if value and len(value) != len(set(value)):
            parser.error(f'--{name} cannot contain duplicates')
    if args.prepare:
        prepare(args.source_snapshot, args.inputs)
        return 0
    if not args.inputs.exists():
        raise ValueError('Inputs are not prepared. First run generate_gemma26b.py --prepare (offline).')
    return generate(args)


def cli_entry(default_model=None):
    try:
        return main(default_model=default_model)
    except KeyboardInterrupt:
        print('\nInterrupted. Saved responses remain available; rerun to resume.')
        return 130
    except (ValueError, OSError, RuntimeError, csv.Error, sqlite3.DatabaseError, requests.RequestException) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(cli_entry())

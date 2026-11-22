"""Freeze exactly the 2,000 task inputs in the completed multitask benchmark."""
import json
from collections import Counter
from pathlib import Path

from prompts import INPUT_FIELDS, LANGUAGES, LANGUAGE_NAMES, TASKS
from storage import atomic_json, digest, output_lock

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'judges/data/inputs_4000.json'
DEFAULT_INPUTS = ROOT / 'data/inputs.json'


def validate_sample(sample):
    if set(sample) != {'sample_id', 'task', 'language_code', 'task_input', 'sample_hash'}:
        raise ValueError('Unexpected sample fields')
    if sample['task'] not in TASKS or sample['language_code'] not in LANGUAGES:
        raise ValueError('Unknown task or language')
    if not isinstance(sample['sample_id'], str) or not sample['sample_id'].startswith(
            f"{sample['task']}:{sample['language_code']}:"):
        raise ValueError('Invalid sample identity')
    if sample['sample_hash'] != digest({k: v for k, v in sample.items() if k != 'sample_hash'}):
        raise ValueError('Changed sample content')
    inputs = sample['task_input']
    if not isinstance(inputs, dict) or set(inputs) != set(INPUT_FIELDS[sample['task']]):
        raise ValueError('Missing task fields or unexpected fields (possible reference leakage)')
    for key, value in inputs.items():
        if key == 'options':
            if not isinstance(value, dict) or set(value) != {'1', '2'}:
                raise ValueError('Reasoning must include both options')
            if any(not isinstance(v, str) or not v.strip() for v in value.values()):
                raise ValueError('Empty reasoning option')
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f'Empty task input: {key}')
    if sample['task'] == 'reasoning' and inputs['relation'] not in ('cause', 'effect'):
        raise ValueError('Invalid causal relation')
    if sample['task'] == 'translation':
        if any(inputs[k] not in LANGUAGE_NAMES for k in ('source_lang', 'target_lang')):
            raise ValueError('Unknown translation language')
        if inputs['source_lang'] == inputs['target_lang']:
            raise ValueError('Translation requires different source and target languages')


def validate_inputs(value):
    if set(value) != {'version', 'source_snapshot_hash', 'samples', 'inputs_hash'} or value['version'] != 1:
        raise ValueError('Invalid input snapshot')
    if value['inputs_hash'] != digest({k: v for k, v in value.items() if k != 'inputs_hash'}):
        raise ValueError('Changed input snapshot')
    seen = set()
    for sample in value['samples']:
        validate_sample(sample)
        if sample['sample_id'] in seen:
            raise ValueError('Duplicate sample')
        seen.add(sample['sample_id'])
    counts = Counter((s['language_code'], s['task']) for s in value['samples'])
    if counts != Counter({(lang, task): 50 for lang in LANGUAGES for task in TASKS}):
        raise ValueError('Expected 50 inputs per language/task: 2,000 in total')
    return value


def load_inputs(path=DEFAULT_INPUTS):
    return validate_inputs(json.loads(Path(path).read_text(encoding='utf-8')))


def prepare(source=SOURCE, destination=DEFAULT_INPUTS):
    original = json.loads(Path(source).read_text(encoding='utf-8'))
    if original.get('snapshot_hash') != digest({k: v for k, v in original.items() if k != 'snapshot_hash'}):
        raise ValueError('Original benchmark snapshot hash mismatch')
    if original.get('original_candidate_target') != 4000 or original.get('missing_candidates'):
        raise ValueError('Use the complete 4,000-response benchmark snapshot')
    grouped = {}
    for item in original['items']:
        if item.get('item_hash') != digest({k: v for k, v in item.items() if k != 'item_hash'}):
            raise ValueError('Original benchmark item hash mismatch')
        body = {k: item[k] for k in ('sample_id', 'task', 'language_code', 'task_input')}
        sample = dict(body, sample_hash=digest(body))
        validate_sample(sample)
        record = grouped.setdefault(sample['sample_id'], {'sample': sample, 'models': set()})
        if sample != record['sample'] or item['source_model'] in record['models']:
            raise ValueError('Mismatched or duplicate original candidate input')
        record['models'].add(item['source_model'])
    if any(r['models'] != {'gemma26b', 'gemma31b'} for r in grouped.values()):
        raise ValueError('Expected both original candidates on every selected input')
    body = {'version': 1, 'source_snapshot_hash': original['snapshot_hash'],
            'samples': sorted((r['sample'] for r in grouped.values()), key=lambda s: s['sample_id'])}
    value = validate_inputs(dict(body, inputs_hash=digest(body)))
    with output_lock(destination):
        if Path(destination).exists():
            if load_inputs(destination) != value:
                raise ValueError('Existing selection differs; choose a separate --inputs path')
        else:
            atomic_json(destination, value)
    print(f'Frozen 2,000 original inputs (including replacements): {destination}')
    return value

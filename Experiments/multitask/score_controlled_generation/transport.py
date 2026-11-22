"""llama-server transport: check alias, context, template size and completion."""
import os
import time
from urllib.parse import urlsplit

import requests


class CompletionError(ValueError):
    def __init__(self, message, raw=None):
        super().__init__(message)
        self.raw = raw


def extract_text(value):
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get('text'), str):
                parts.append(block['text'])
            else:
                raise ValueError('Unsupported completion content block')
        return '\n'.join(parts)
    raise ValueError('Expected text completion content')


def parse_completion(data):
    try:
        if not isinstance(data, dict) or not isinstance(data.get('choices'), list) or len(data['choices']) != 1:
            raise ValueError('Expected exactly one completion choice')
        choice = data['choices'][0]
        if not isinstance(choice, dict) or choice.get('finish_reason') != 'stop':
            raise ValueError(f"Incomplete generation: finish_reason={choice.get('finish_reason') if isinstance(choice, dict) else None!r}")
        message = choice.get('message')
        if not isinstance(message, dict):
            raise ValueError('Missing completion message')
        content = extract_text(message.get('content'))
        reasoning = extract_text(message.get('reasoning_content'))
        if not reasoning:
            reasoning = extract_text(message.get('reasoning'))
        stripped = content.lstrip()
        for opening, closing in (('<think>', '</think>'), ('[THINK]', '[/THINK]')):
            if stripped.startswith(opening):
                if closing not in stripped:
                    raise ValueError('Unclosed thinking block')
                internal, content = stripped[len(opening):].split(closing, 1)
                reasoning = '\n'.join(v for v in (reasoning, internal.strip()) if v)
                break
        if not content.strip():
            raise ValueError('Empty visible response; internal reasoning cannot replace it')
        return {'response': content, 'reasoning_content': reasoning, 'finish_reason': 'stop'}
    except ValueError as exc:
        raise CompletionError(str(exc), raw=data) from exc


class Client:
    def __init__(self, model, config, session=None):
        self.model, self.config = model, config
        self.url = os.environ.get(model['api_url_env'], '').strip().rstrip('/')
        parsed = urlsplit(self.url)
        if (parsed.scheme not in ('http', 'https') or not parsed.netloc or parsed.query or
                parsed.fragment or parsed.username or parsed.password or
                not parsed.path.endswith('/v1/chat/completions')):
            raise ValueError(f"Set {model['api_url_env']} to a URL ending in /v1/chat/completions")
        self.base = self.url[:-len('/v1/chat/completions')]
        self.session = session or requests.Session()
        if os.environ.get('SC_API_KEY'):
            self.session.headers['Authorization'] = 'Bearer ' + os.environ['SC_API_KEY']
        self.context = None

    def close(self):
        self.session.close()

    def request(self, method, url, payload=None):
        response = self.session.request(method, url, json=payload,
                                        timeout=(10, self.config['timeout_seconds']))
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, dict):
            raise ValueError(f'Expected a JSON object from {url}')
        return value

    def preflight(self):
        models = self.request('GET', self.base + '/v1/models')
        aliases = [m.get('id') for m in models.get('data', []) if isinstance(m, dict)]
        if self.model['alias'] not in aliases:
            raise ValueError(f"Expected alias {self.model['alias']!r}; server advertises {aliases!r}. Set --api-model to the actual alias.")
        props = self.request('GET', self.base + '/props')
        context = props.get('default_generation_settings', {}).get('n_ctx')
        if type(context) is not int or context < self.config['minimum_context_tokens']:
            raise ValueError(f"Context per slot is {context!r}; need >= {self.config['minimum_context_tokens']}. Check server context and parallel slots.")
        self.context = context
        print(f"Server ready: {self.model['alias']}, {context} context tokens per slot.", flush=True)

    def complete(self, payload):
        if self.context is None:
            raise RuntimeError('Server preflight has not passed')
        request = {'messages': payload['messages'], 'add_generation_prompt': True}
        if 'chat_template_kwargs' in payload:
            request['chat_template_kwargs'] = payload['chat_template_kwargs']
        prompt = self.request('POST', self.base + '/apply-template', request).get('prompt')
        if not isinstance(prompt, str) or not prompt:
            raise ValueError('Server must support /apply-template and return the rendered prompt')
        tokens = self.request('POST', self.base + '/tokenize',
                              {'content': prompt, 'add_special': True, 'parse_special': True}).get('tokens')
        if not isinstance(tokens, list):
            raise ValueError('Server must support /tokenize and return token IDs')
        if len(tokens) + payload['max_tokens'] + 256 > self.context:
            raise ValueError(f"Context budget exceeded: {len(tokens)} input + {payload['max_tokens']} output + 256 margin > {self.context}; increase server context. No input was truncated.")
        for attempt in range(1, self.config['max_retries'] + 1):
            try:
                raw = self.request('POST', self.url, payload)
                parsed = parse_completion(raw)
                return dict(parsed, raw_completion=raw)
            except (ValueError, requests.RequestException) as exc:
                if attempt == self.config['max_retries']:
                    raise
                print(f"Attempt {attempt}/{self.config['max_retries']} failed: {exc}", flush=True)
                time.sleep(3 * attempt)

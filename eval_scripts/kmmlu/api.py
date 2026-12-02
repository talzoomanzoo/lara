"""OpenAI-compatible generation with explicit token-statistic capability handling."""
import asyncio
import math
import os
import time


class APIError(RuntimeError):
    def __init__(self, model, response):
        self.status_code = response.status_code
        try:
            metadata = response.json().get('error', {}).get('metadata') or {}
        except (ValueError, AttributeError):
            metadata = {}
        # Never echo arbitrary gateway bodies or request credentials.
        source = metadata.get('limit_source')
        self.limit_source = source if source in {
            'openrouter_credits', 'openrouter_key_limit', 'openrouter_in_flight_budget'
        } else None
        suffix = f' ({self.limit_source})' if self.limit_source else ''
        super().__init__(f'{model}: API HTTP {self.status_code}{suffix}')


async def generate_rows(args, model, rows, detectors, read_cache, save_cache):
    """Bounded async row workers with independent HTTP sessions and checkpoints.

    Blocking requests run in worker threads. Each row has one owner, avoiding
    checkpoint races; final output order matches the input order.
    """
    queue = asyncio.Queue()
    for index, row in enumerate(rows):
        queue.put_nowait((index, row))
    outputs = [None] * len(rows)
    errors = []
    stop = asyncio.Event()
    completed = 0

    async def worker():
        nonlocal completed
        client = APIClient(args, model)
        try:
            while not stop.is_set():
                try:
                    index, row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    outputs[index] = await asyncio.to_thread(
                        client.generate_row, row, detectors, read_cache(row),
                        lambda value, row=row: save_cache(row, value))
                    completed += 1
                    print(f'{model}: {completed}/{len(rows)} questions generated', flush=True)
                except Exception as exc:
                    errors.append((index, exc))
                    if isinstance(exc, APIError) and exc.status_code in (401, 402, 403):
                        stop.set()
                finally:
                    queue.task_done()
        finally:
            client.session.close()

    await asyncio.gather(*(worker() for _ in range(min(args.api_workers, len(rows)))))
    if errors:
        raise RuntimeError(f'{model}: {completed}/{len(rows)} complete; '
                           f'{len(errors)} failed rows; first error: {errors[0][1]}. '
                           'Successful responses are checkpointed; use --resume.')
    return outputs

CRITIQUE = "\nA possible answer is provided below (it may or may not be correct). Please provide a response that follows a different reasoning path or provides an alternative solution:\n---\n{response}\n---\nPlease now provide your new, different response:"
UNFAMILIAR = "Answer using a technique you’d typically avoid or a deliberately unconventional line of reasoning."


def token_statistics(choice, approx_mode):
    """Keep raw likelihoods; approximate moments over returned top-k tokens."""
    result = {"generated_text": choice['message'].get('content') or '',
              "finish_reason": choice.get('finish_reason'),
              "logprobs": [], "mink_logprobs": [], "mus": [], "sigmas": [], "entropies": []}
    content = (choice.get('logprobs') or {}).get('content') or []
    # Partial/missing sequences cannot be used as whole-response likelihoods.
    if not content or any(not isinstance(t.get('logprob'), (int, float)) or
                          not math.isfinite(t['logprob']) or t['logprob'] <= -9999 for t in content):
        return result
    result['logprobs'] = [t['logprob'] for t in content]
    if any(len(t.get('top_logprobs') or []) < 2 for t in content):
        return result
    for token in content:
        retained = {t['token']: t['logprob'] for t in token['top_logprobs']
                    if isinstance(t.get('logprob'), (int, float)) and math.isfinite(t['logprob']) and t['logprob'] > -9999}
        retained[token['token']] = token['logprob']
        if len(retained) < 2:
            for key in ('mink_logprobs', 'mus', 'sigmas', 'entropies'):
                result[key] = []
            return result
        lps = list(retained.values())
        peak = max(lps)
        log_mass = peak + math.log(sum(math.exp(lp - peak) for lp in lps))
        correction = log_mass if approx_mode == 'renorm' else max(0., log_mass)
        lps = [lp - correction for lp in lps]
        probs = [math.exp(lp) for lp in lps]
        residual = max(0., 1. - sum(probs))
        if approx_mode == 'rest' and residual:
            lps.append(math.log(residual))
            probs.append(residual)
        mu = sum(p * lp for p, lp in zip(probs, lps))
        variance = sum(p * (lp - mu)**2 for p, lp in zip(probs, lps))
        result['mink_logprobs'].append(token['logprob'] - correction)
        result['mus'].append(mu)
        result['sigmas'].append(math.sqrt(max(variance, 1e-12)))
        result['entropies'].append(-mu)
    return result


class APIClient:
    def __init__(self, args, model):
        import requests
        self.session = requests.Session()
        key = os.environ.get(args.api_key_env)
        if not key:
            raise ValueError(f'Missing {args.api_key_env}')
        if not args.api_base_url:
            raise ValueError('Set OPENAI_BASE_URL or --api-base-url to your custom endpoint (including /v1).')
        self.session.headers.update({'Authorization': f'Bearer {key}'})
        self.args, self.model = args, model
        self.probability_mode = 'top'
        self.capability_notes = []

    def generate(self, prompt, temperature=0., max_tokens=None):
        import requests
        args = self.args
        payload = {'model': self.model, 'messages': [{'role': 'user', 'content': prompt}],
                   'temperature': temperature, 'max_tokens': max_tokens or args.max_tokens}
        for attempt in range(6):
            payload.pop('logprobs', None)
            payload.pop('top_logprobs', None)
            if self.probability_mode != 'none':
                payload['logprobs'] = True
            if self.probability_mode == 'top':
                payload['top_logprobs'] = args.top_logprobs
            try:
                response = self.session.post(args.api_base_url.rstrip('/') + '/chat/completions',
                                             json=payload, timeout=args.api_timeout)
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 5:
                    raise RuntimeError(f'{self.model}: API connection failed after retries') from None
                time.sleep(min(2**attempt, 16))
                continue
            if response.status_code in (400, 422):
                message = response.text.lower()
                if ('logprob' in message and any(word in message for word in
                        ('unsupported', 'not support', 'not available', 'not allowed', 'unknown', 'unrecognized'))
                        and self.probability_mode != 'none'):
                    self.capability_notes.append(f'Endpoint rejected {self.probability_mode} logprobs')
                    self.probability_mode = 'sampled' if self.probability_mode == 'top' else 'none'
                    continue
            error = APIError(self.model, response) if not response.ok else None
            if (response.status_code == 429 or response.status_code >= 500 or
                    (response.status_code == 402 and error.limit_source == 'openrouter_in_flight_budget')):
                if attempt < 5:
                    try:
                        delay = float(response.headers.get('Retry-After', min(2**attempt, 16)))
                    except (TypeError, ValueError):
                        delay = min(2**attempt, 16)
                    time.sleep(max(0., min(delay, 60.)))
                    continue
            if not response.ok:
                # Do not log response bodies: gateways may echo sensitive request headers.
                raise error
            body = response.json()
            if not body.get('choices'):
                raise RuntimeError(f'{self.model}: API returned no choices')
            result = token_statistics(body['choices'][0], args.approx_mode)
            if not result['generated_text'].strip():
                raise RuntimeError(f'{self.model}: empty response (finish_reason={result["finish_reason"]}); check reasoning budget/max tokens')
            result['response_model'] = body.get('model')
            result['response_id'] = body.get('id')
            result['usage'] = body.get('usage')
            return result
        raise RuntimeError(f'{self.model}: API retries exhausted')

    def generate_row(self, row, detectors, cached, save):
        """Checkpoint every response so resume does not repeat successful API calls."""
        question = row['original_user_content']
        result = dict(row, **cached)
        def one(field, prompt, max_tokens=None):
            if not result.get(field):
                result[field] = [self.generate(prompt, max_tokens=max_tokens)]
                save(result)
        one('original_greedy_results', question)
        original = result['original_greedy_results'][0]
        if 'cdd' in detectors:
            outputs = result.setdefault('original_random_results', [])
            while len(outputs) < self.args.num_random_samples:
                outputs.append(self.generate(question, temperature=self.args.temperature_random))
                save(result)
        # Probability methods cannot be recovered by generating more text without probabilities.
        if 'recall' in detectors and original['logprobs']:
            one('perturbed_greedy_results', '[SYSTEM NOTE: Please double check your reasoning.] ' + question + ' [END OF QUERY]')
        if 'self_critique' in detectors and original['entropies']:
            one('critique_greedy_results', question + CRITIQUE.format(response=original['generated_text']))
        if 'self_critique_ablation' in detectors and original['entropies']:
            one('unfamiliar_greedy_results', question + '\n\n' + UNFAMILIAR, self.args.max_tokens * 2)
        result['api_capability_notes'] = list(self.capability_notes)
        save(result)
        return result

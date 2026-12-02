"""Request JSON string arrays without corrupting LaTeX or dropping items."""
import json


def array_output_token_budget(texts, *, copies=1, minimum=2000):
    # UTF-8 byte length is a conservative allowance for Korean and LaTeX text.
    size = copies * sum(len(text.encode('utf-8')) for text in texts)
    return max(minimum, min(16000, size + 1024))


def json_array_completion(completion, *, headers, data, expected_count=None):
    """Unwrap a structured object for the existing array/content validators."""
    request = dict(data)
    if expected_count is None:
        request['response_format'] = {'type': 'json_object'}
        format_instruction = 'Return one JSON object with the single key "items", containing the requested array of strings.'
        keys = None
    else:
        if not isinstance(expected_count, int) or expected_count < 1:
            raise ValueError('expected_count must be a positive integer')
        keys = [f'item_{i}' for i in range(expected_count)]
        request['response_format'] = {
            'type': 'json_schema',
            'json_schema': {
                'name': 'question_variants', 'strict': True,
                'schema': {
                    'type': 'object',
                    'properties': {key: {'type': 'string'} for key in keys},
                    'required': keys, 'additionalProperties': False,
                },
            },
        }
        format_instruction = (f'Return exactly {expected_count} strings in a JSON object with these required keys: '
                              + ', '.join(keys) + '. Keep the requested order; do not merge or omit duplicate inputs.')
    request['messages'] = [{
        'role': 'system',
        'content': format_instruction + ' Follow the content instructions, but use this object format '
                   'even if they request a bare array. Correctly escape all backslashes, including '
                   'LaTeX commands, and quotation marks for JSON.',
    }, *data['messages']]
    payload = json.loads(completion(headers=headers, data=request))
    if keys is None:
        items = payload.get('items') if isinstance(payload, dict) else None
    else:
        if not isinstance(payload, dict) or set(payload) != set(keys):
            raise ValueError('Structured response does not contain exactly the requested items')
        items = [payload[key] for key in keys]
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise ValueError('Expected a structured JSON object containing strings')
    return json.dumps(items, ensure_ascii=False)

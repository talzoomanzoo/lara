"""Per-question reuse and a shared API-attempt budget for sequential scoring.

The evaluation loop owns one scope at a time. Worker threads share its API budget;
model inference and preparation memoization stay on the evaluation thread.
"""
from contextlib import contextmanager
import threading
import time
import requests
import warnings


class PerturbationBudgetExceeded(RuntimeError):
    pass


_active = None


@contextmanager
def sample_scope(max_requests=24, timeout_seconds=30):
    global _active
    previous = _active
    _active = {"memo": {}, "representations": {}, "remaining": max_requests,
               "lock": threading.Lock(), "warned": set(),
               "max_requests": max_requests, "timeout_seconds": timeout_seconds,
               "started": time.monotonic()}
    try:
        yield _active
    finally:
        _active = previous


def check_budget():
    if _active is not None and _active["remaining"] <= 0:
        raise PerturbationBudgetExceeded("per-question perturbation API budget exhausted")


def post(*args, **kwargs):
    if _active is not None:
        with _active["lock"]:
            check_budget()
            _active["remaining"] -= 1
        kwargs["timeout"] = min(kwargs.get("timeout", 90), _active["timeout_seconds"])
    return requests.post(*args, **kwargs)


def memoize(key, compute):
    if _active is None:
        return compute()
    cache = _active["memo"]
    if key not in cache:
        try:
            cache[key] = (True, compute())
        except Exception as exc:
            cache[key] = (False, exc)
    success, value = cache[key]
    if not success:
        raise value
    return value


def representation(model, tokenizer, device, text, layer_idx):
    import torch
    key = (id(model), id(tokenizer), str(device), text)
    cache = _active["representations"] if _active is not None else {}
    if key not in cache:
        inputs = tokenizer(text, return_tensors="pt", padding=False,
                           truncation=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            cache[key] = tuple(hidden.mean(dim=1).squeeze(0).detach()
                               for hidden in outputs.hidden_states)
    return cache[key][layer_idx + 1]


def warn_once(message):
    if _active is not None:
        if message in _active["warned"]:
            return
        _active["warned"].add(message)
    warnings.warn(message, RuntimeWarning)

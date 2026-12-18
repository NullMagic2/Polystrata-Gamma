"""Desktop-wide sampling defaults and history-aware DRY for native token engines."""
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
import json
import math
import os
import random
import subprocess
from pathlib import Path

from serve import logit_bias

DEFAULTS = dict(temperature=0.6, dry_multiplier=0.8, dry_base=1.75,
                dry_allowed_length=2, dry_penalty_last_n=-1)


class _WireDry(str):
    """Only server-generated values can become native protocol keys."""


def wire_keys(sampling):
    value = sampling.get("_gamma_dry_keys")
    return value if isinstance(value, _WireDry) else ""


def validate(data, *, partial=False):
    if not isinstance(data, dict):
        raise ValueError("Sampling settings must be an object")
    result = {} if partial else dict(DEFAULTS)
    for key, default in DEFAULTS.items():
        if data.get(key) is None:
            continue
        value = data[key]
        minimum = -1 if key == "dry_penalty_last_n" else 1 if key == "dry_base" else 0
        integer = isinstance(default, int)
        if (isinstance(value, bool) or not isinstance(value, int if integer else (int, float))
                or not minimum <= value <= (2147483647 if integer else 3.4028234e38)):
            raise ValueError(f"Invalid sampling setting: {key}")
        result[key] = value
    return result


def read_defaults():
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    try:
        data = json.loads((config / "polystrata/sampling.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = dict(DEFAULTS, model_temperature=True, dry_multiplier=0)
    # Keep fractional edits on disk. Match the desktop when converting to token counts.
    if isinstance(data, dict):
        for key in ("dry_allowed_length", "dry_penalty_last_n"):
            value = data.get(key)
            minimum = -1 if key == "dry_penalty_last_n" else 0
            if isinstance(value, float) and minimum <= value <= 2147483647:
                data[key] = math.floor(value + 0.5)
    values = validate(data)
    if data.get("model_temperature") is True:
        # The model card chooses the temperature using the actual thinking state.
        del values["temperature"]
    return values


class DryHistory:
    """Index earlier occurrences of the current suffix's final token, including overlapping matches."""

    def __init__(self, tokens, settings, breakers):
        self.tokens = []
        self.positions = defaultdict(list)
        self.base = settings["dry_base"]
        self.multiplier = settings["dry_multiplier"]
        self.allowed = settings["dry_allowed_length"]
        self.window = settings["dry_penalty_last_n"]
        self.breakers = breakers
        self.segment_start = 0
        for token in tokens:
            self.append(token)

    def append(self, token):
        index = len(self.tokens)
        self.tokens.append(token)
        self.positions[token].append(index)
        if token in self.breakers:
            self.segment_start = index + 1

    def penalties(self):
        n = len(self.tokens)
        window_start = max(0, n - self.window) if self.window >= 0 else 0
        min_match = max(1, self.allowed)
        suffix_start = max(self.segment_start, window_start)
        if self.multiplier == 0 or n - suffix_start < min_match or n - window_start <= min_match:
            return {}
        tokens = self.tokens
        ends = self.positions[tokens[-1]]
        lengths = {}
        lower = bisect_left(ends, window_start + min_match - 1)
        # Finite protocol biases approach a ban at 100. Longer matches cannot affect the result.
        limit = min_match
        if self.base > 1 and self.multiplier < 200:
            limit += math.ceil((math.log(200) - math.log(self.multiplier)) / math.log(self.base))
        for i in range(lower, len(ends) - 1):
            end = ends[i]
            following = tokens[end + 1]
            if following in self.breakers or lengths.get(following, 0) >= limit:
                continue
            cap = min(n - suffix_start, end + 1 - window_start, limit)
            length = 1
            while length < cap and tokens[end-length] == tokens[n-1-length]:
                length += 1
            if length >= min_match:
                lengths[following] = max(lengths.get(following, 0), length)
        return {token: math.exp(min(math.log(200), math.log(self.multiplier)
                                    + (length - self.allowed) * math.log(self.base)))
                for token, length in lengths.items()}


def generate(engine, tokenizer, prompt, count, settings, cancel, embeddings=None):
    """Keep a native generation open while its bias is valid. Recompute at each accepted token."""
    if isinstance(settings.get("_hy4_flash_raw"), tuple):
        yield from engine.generate(prompt, count, settings, cancel)
        return
    # Do not invent a temperature when the engine deliberately kept greedy
    # decoding for drafting, or owns the default for an unknown family.
    checked = validate(settings)
    if settings.get("temperature") is None and not checked["dry_multiplier"]:
        checked.pop("temperature")
    settings = {**settings, **checked}
    kwargs = {"embeddings": embeddings} if embeddings else {}
    if settings.get("dry_multiplier", 0) <= 0 or settings.get("dry_penalty_last_n", 0) == 0:
        yield from engine.generate(prompt, count, settings, cancel, **kwargs)
        return
    info = getattr(engine, "info", None) or {}
    can_bias = info.get("logit_bias") == 1 and not any(
        getattr(engine, name, False) is True for name in ("split_engine", "q4s_engine", "ling32_engine", "inkling_engine", "hy4_engine")
    )
    breakers = set()
    for text in ('\n', ':', '"', '*'):
        ids = tokenizer.encode(text)
        if len(ids) == 1:
            breakers.add(ids[0])
    if info.get("dry_sampling") == 1 and not getattr(engine, "batch", 0):
        keys = " ".join(f"{name}={settings[name]}" for name in DEFAULTS if name.startswith("dry_"))
        if breakers:
            keys += " dry_breakers=" + ",".join(map(str, sorted(breakers)))
        yield from engine.generate(prompt, count, {**settings, "_gamma_dry_keys": _WireDry(" " + keys)}, cancel, **kwargs)
        return
    history = DryHistory(prompt, settings, breakers)
    if not can_bias:
        yield from sample_candidates(engine, history, count, settings, cancel, kwargs)
        return
    fixed = logit_bias.normalize(settings.get("logit_bias"))
    delta = history.penalties()
    emitted = 0
    while emitted < count and not cancel.is_set():
        params = dict(settings)
        if delta:
            bias = dict(fixed)
            for token, penalty in delta.items():
                # -100 represents an explicit ban. Keep finite DRY penalties finite on the wire.
                if bias.get(token) != -100:
                    bias[token] = max(-99.999, bias.get(token, 0.0) - penalty)
            params["logit_bias"] = bias
        if emitted and params.get("seed"):
            params["seed"] = 1 + (int(params["seed"]) - 1 + emitted) % 2147483647
        if emitted and "_strata_hold" in params:
            remaining, stop = params["_strata_hold"]
            params["_strata_hold"] = (max(1, remaining - emitted), stop)
        # A single biased step ends naturally. In unpenalized stretches the engine keeps drafting.
        steps = 1 if delta else count - emitted
        accepted = 0
        restart = False
        # Generators may retain their input for slot/prompt-cache bookkeeping.
        with closing(engine.generate(history.tokens.copy(), steps, params, cancel, **kwargs)) as stream:
            for token in stream:
                if token is None:
                    yield None
                    continue
                accepted += 1
                emitted += 1
                history.append(token)
                yield token
                if cancel.is_set():
                    return
                if emitted == count:
                    continue
                next_delta = history.penalties()
                changed = next_delta != delta
                delta = next_delta
                if changed and accepted < steps:
                    restart = True
                    break
        if not restart and accepted < steps:
            return


def sample_candidates(engine, history, count, settings, cancel, kwargs):
    """For token-only engines, sample from p_native(token) * exp(-dry_penalty / temperature).

    Rejected proposals never reach the caller or its history. This applies DRY after the
    backend's truncation filters. Engines exposing logits apply it before those filters.
    """
    rng = random.Random(settings.get("seed") or None)
    temp = settings["temperature"]
    generated = 0
    retries = 0
    while generated < count and not cancel.is_set():
        params = dict(settings)
        if generated or retries:
            params["seed"] = rng.randrange(1, 2147483647)
        if generated and "_strata_hold" in params:
            limit, stop = params["_strata_hold"]
            params["_strata_hold"] = (max(1, limit-generated), stop)
        with closing(engine.generate(history.tokens.copy(), count-generated, params, cancel, **kwargs)) as stream:
            for token in stream:
                if token is None:
                    yield None
                    continue
                penalty = history.penalties().get(token, 0)
                if penalty:
                    if temp <= 0:
                        raise ValueError("This engine exposes only its chosen token. DRY on this engine requires a positive temperature or a zero DRY multiplier.")
                    if rng.random() >= math.exp(-penalty / temp):
                        retries += 1
                        if retries >= 64:
                            raise ValueError("This engine proposed penalized repetitions 64 times for one token. Lower the DRY multiplier or widen its candidate pool.")
                        break
                generated += 1
                retries = 0
                history.append(token)
                yield token
                if cancel.is_set():
                    return
            else:
                return

def drain_loading_engine(proc):
    if proc.poll() is not None:
        return
    try:
        proc.stdin.write("STOP\nQUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        proc.wait(timeout=12)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        # The lifeline owns the process until it has been reaped.
        pass

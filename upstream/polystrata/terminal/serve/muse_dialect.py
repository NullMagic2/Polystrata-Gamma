"""Meta Muse Glimmer (1.0 / 1.5) channel, template, and schema-aware ATEM tool-call helpers.

Ports upstream fixes from parent Strata (`0cb3b56f` #10918, `497e8ae9` #10919, `6759a391` #10978,
`8f301fa6` #11144, `fbe70b9d` #11237, `flat_tool_template`, `force_text`), `llama.cpp` (`#35590`
union/nullable-string ATEM coercion, `#35795` `response_format`), and Unsloth Studio (`#24605` / `#25893`).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata

MSG = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
EOS = "<|end_of_text|>"
START = "<|start|>"
LEAD = " to="
CALLS_OPEN, CALLS_CLOSE = "<atem:function_calls>", "</atem:function_calls>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
WRAP_UP = EOM + LEAD + "user" + MSG

# Matches `<atem:invoke name="...">` (including `<|message|>` fumbled in place of `">` or inside the name),
# `<function=NAME>`, and `<function name="NAME">`.
_OPENS = re.compile(
    r'<atem:invoke\s+name="([^"\n<>]+?)(?:"\s*>|<\|message\|>"?\s*>?)'
    r"|<atem:invoke\s+name=([^\s\"'>]+?)(?:\s*>|<\|message\|>\s*>?)"
    r"|<function=([^>\s]+)\s*>"
    r'|<function\s+name="?([^"\s>]+)"?\s*>',
    re.S,
)
_P_OPEN = re.compile(
    r'<atem:parameter\s+name="?([^"\s>]+)"?[^>]*>'
    r"|<parameter\s*=\s*([^>\s]+)\s*>"
    r'|<parameter\s+name="?([^"\s>]+)"?[^>]*>'
    r"|<arguments>"
)
_P_LIMIT = re.compile(
    r"<atem:parameter\b|<parameter\b|<arguments>|</atem:invoke>|</function>|</atem:function_calls>|</tool_call>"
)
_NEXT_OPEN = re.compile(r"<atem:parameter\b|<parameter\b|<arguments>|<atem:invoke\b|<function\b")
_CLOSES_ATEM = ("</atem:invoke>",)
_CLOSES_FUNC = ("</function>", "</atem:invoke>")
_INT_RE = re.compile(r"-?(?:0|[1-9]\d*)")


def flat_tool_template(source: str) -> str | None:
    """Adapt Muse Glimmer's two hardcoded namespaced examples when a request declares only flat tools.

    Without this rewrite, Glimmer 1.5 can address `to=Bash` and then emit `<atem:invoke name="Bash.Bash">`.
    Modifies only the two exact example strings in the template source, never rendered client messages.
    """
    note = (
        "(If the tool namespace is not specified, invoke the function directly as "
        "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)"
    )
    if source.count(note) != 1:
        return None
    source = source.replace(note, "(These tools have no namespace. Use each function name exactly as declared.)")
    for i in (1, 2):
        name = f"example_function_name_{i}"
        qualified = f"example_tool_name_{i}.{name}"
        for prefix in ("to=", '<atem:invoke name="'):
            if source.count(prefix + qualified) != 1:
                return None
            source = source.replace(prefix + qualified, prefix + name)
    return source


def flat_tools(tools: list[dict] | None) -> bool:
    if not tools:
        return False
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") == "namespace":
            return False
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name or "." in name:
            return False
    return True


def force_text(force):
    """Translate `forced_call`'s Qwen-shaped opening into Muse Glimmer's recipient-channel + ATEM prefix."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    name = m.group(1)
    if not name:
        return LEAD
    return f'{LEAD}{name}{MSG}{CALLS_OPEN}\n<atem:invoke name="{name}">\n'


def _declared_types(prop, depth: int = 0) -> list[str] | None:
    """Resolve a JSON Schema property's declared type(s) across `type`, type arrays, and nested `anyOf`/`oneOf`."""
    if not isinstance(prop, dict) or depth > 8:
        return None
    t = prop.get("type")
    if t is not None:
        if isinstance(t, str):
            return [t]
        if isinstance(t, list) and t and all(isinstance(x, str) for x in t):
            out: list[str] = []
            for x in t:
                if x not in out:
                    out.append(x)
            return out
        return None
    for key in ("anyOf", "oneOf"):
        branches = prop.get(key)
        if isinstance(branches, list) and branches:
            out = []
            for b in branches:
                bt = _declared_types(b, depth + 1)
                if bt is None:
                    return None
                for x in bt:
                    if x not in out:
                        out.append(x)
            return out
    return None


def _declared(prop):
    """Return `'kind'`, `'nullable kind'`, `('union', tuple_of_kinds)`, or `None` for open schemas."""
    kinds = _declared_types(prop)
    if not kinds:
        return None
    nullable = "null" in kinds
    non_null = [k for k in kinds if k != "null"]
    if not non_null:
        return "null"
    if len(non_null) == 1:
        kind = non_null[0]
        return f"nullable {kind}" if nullable else kind
    return ("union", tuple(kinds))


def _extract_tool_entries(tools) -> list[tuple[str, dict]]:
    entries: list[tuple[str, dict]] = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace" and isinstance(t.get("tools"), list):
            ns = t.get("name") if isinstance(t.get("name"), str) else ""
            for sub_name, sub_props in _extract_tool_entries(t["tools"]):
                entries.append((sub_name, sub_props))
                if ns and "." not in sub_name:
                    entries.append((f"{ns}.{sub_name}", sub_props))
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        schema = fn.get("parameters") or fn.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        prop_map = {k: _declared(v) for k, v in (props or {}).items() if isinstance(v, dict)}
        entries.append((fn["name"].strip(), prop_map))
    return entries


def tool_types(tools) -> dict[str, dict]:
    """Per-tool declared JSON Schema property types, indexed by exact name and unambiguous aliases."""
    out: dict[str, dict] = {}
    for name, prop_map in _extract_tool_entries(tools):
        if name:
            out[name] = prop_map
    exact = dict(out)
    claimed: dict[str, set[str]] = {}
    for name in exact:
        if "." in name:
            ns, member = name.rsplit(".", 1)
            for alias in (f"{ns}__{member}", f"{ns}={member}", f"{ns}_{member}", member):
                claimed.setdefault(alias, set()).add(name)
        if "__" in name:
            claimed.setdefault(name.replace("__", "_"), set()).add(name)
            last = name.rsplit("__", 1)[1]
            if last:
                claimed.setdefault(last, set()).add(name)
        for prefix in ("tools.", "functions.", "default_api."):
            claimed.setdefault(prefix + name, set()).add(name)
    for alias, names in claimed.items():
        if len(names) == 1 and alias not in out:
            out[alias] = exact[next(iter(names))]
    return out


def clean_tool_name(raw: str) -> str:
    """Strip fumbled `<|message|>` boundary tokens and surrounding quotes/whitespace from a raw tool name."""
    return raw.replace(MSG, "").strip().strip("\"'")


def cf_candidates(name: str) -> list[str]:
    """Generate candidate tool names by stripping or separator-collapsing Unicode format (`Cf`) characters (#10919)."""
    if not any(unicodedata.category(ch) == "Cf" for ch in name):
        return []
    stripped = "".join(ch for ch in name if unicodedata.category(ch) != "Cf")
    cands = [stripped] if stripped else []
    for sep in (".", "_", " "):
        parts: list[str] = []
        in_cf = False
        for ch in name:
            if unicodedata.category(ch) == "Cf":
                if not in_cf:
                    parts.append(sep)
                    in_cf = True
            else:
                parts.append(ch)
                in_cf = False
        cand = "".join(parts).strip()
        if cand and cand not in cands:
            cands.append(cand)
    return cands


def lookup_tool_types(types: dict[str, dict] | None, name: str) -> dict | None:
    """Look up a tool's property types with exact-name priority and unambiguous Unicode `Cf` normalization."""
    if not types or not isinstance(name, str):
        return None
    name = clean_tool_name(name)
    if name in types:
        return types[name]
    if "." in name:
        short = name.rsplit(".", 1)[-1]
        if short in types:
            return types[short]
    matched: list[dict] = []
    for cand in cf_candidates(name):
        schema = types.get(cand)
        if schema is None and "." in cand:
            schema = types.get(cand.rsplit(".", 1)[-1])
        if schema is not None and not any(m is schema for m in matched):
            matched.append(schema)
    return matched[0] if len(matched) == 1 else None


def _norm_key(k: str) -> str:
    return k.strip().lower().replace("-", "_")


def declared_for_key(types: dict | None, key: str):
    if not types:
        return None
    if key in types:
        return types[key]
    want = _norm_key(key)
    for k, v in types.items():
        if _norm_key(k) == want:
            return v
    return None


def _typed_fallback(value: str):
    """Coerce an untyped ATEM parameter value safely (preserving raw strings and rejecting non-finite floats)."""
    s = value.strip()
    if not s:
        return value
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if s[0] in ("[", "{"):
        try:
            parsed = json.loads(s)
            json.dumps(parsed, allow_nan=False)
            return parsed
        except ValueError:
            return value
    if _INT_RE.fullmatch(s):
        try:
            return int(s)
        except ValueError:
            return value
    if s[0] in "-0123456789" and any(c in s for c in ".eE"):
        try:
            n = float(s)
            return n if math.isfinite(n) else value
        except ValueError:
            return value
    return value


def coerce_param(value: str, want):
    """Coerce an ATEM/XML parameter value according to its declared JSON Schema type (#10918, #11144, llama.cpp #35590)."""
    text = value.strip()
    if isinstance(want, tuple) and len(want) == 2 and want[0] == "union":
        kinds = want[1]
        if "null" in kinds and text == "null":
            return None
        if "boolean" in kinds and text in ("true", "false"):
            return text == "true"
        if "object" in kinds and text.startswith("{"):
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    json.dumps(obj, allow_nan=False)
                    return obj
            except ValueError:
                pass
        if "array" in kinds and text.startswith("["):
            try:
                arr = json.loads(text)
                if isinstance(arr, list):
                    json.dumps(arr, allow_nan=False)
                    return arr
            except ValueError:
                pass
        if "integer" in kinds and _INT_RE.fullmatch(text):
            try:
                return int(text)
            except ValueError:
                pass
        if "number" in kinds:
            if _INT_RE.fullmatch(text):
                try:
                    return int(text)
                except ValueError:
                    pass
            try:
                n = float(text)
                if math.isfinite(n):
                    return n
            except ValueError:
                pass
        if "string" in kinds:
            return value
        return _typed_fallback(value)

    if isinstance(want, str) and want.startswith("nullable "):
        if text == "null":
            return None
        want = want[len("nullable ") :]
    if want == "null":
        return None if text == "null" else value
    if want == "string":
        return value
    if want in ("boolean", "bool"):
        return text == "true" if text in ("true", "false") else value
    if want == "object":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                json.dumps(obj, allow_nan=False)
                return obj
        except ValueError:
            pass
        return value
    if want == "array":
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                json.dumps(arr, allow_nan=False)
                return arr
        except ValueError:
            pass
        return value
    if want == "integer":
        try:
            return int(text)
        except ValueError:
            return value
    if want == "number":
        try:
            return int(text)
        except ValueError:
            pass
        try:
            n = float(text)
            return n if math.isfinite(n) else value
        except ValueError:
            return value
    return _typed_fallback(value)


def scan_params(text: str):
    """Yield `(start, end, name, value, closed)` for every parameter or `<arguments>` block in `text`.

    Uses `rfind(close, m.end(), limit_pos)` before the next parameter/call boundary so literal closing tags
    inside a parameter value (such as code editing XML/ATEM parsers) never truncate the value early.
    """
    pos = 0
    while True:
        m = _P_OPEN.search(text, pos)
        if m is None:
            return
        name = next((g for g in m.groups() if g), None)
        close = "</arguments>" if name is None else ("</atem:parameter>" if m.group(1) is not None else "</parameter>")
        limit_pos = len(text)
        search = m.end()
        while True:
            lim = _P_LIMIT.search(text, search)
            if lim is None:
                break
            cand_j = text.rfind(close, m.end(), lim.start())
            if cand_j >= 0 and text[cand_j + len(close) : lim.start()].strip() == "":
                if lim.group(0).startswith("</"):
                    nxt = _NEXT_OPEN.search(text, lim.end())
                    tail_end = nxt.start() if nxt is not None else len(text)
                    if text.find(close, lim.end(), tail_end) >= 0:
                        search = lim.end()
                        continue
                limit_pos = lim.start()
                break
            search = lim.end()
        j = text.rfind(close, m.end(), limit_pos)
        if j < 0:
            j = text.find(close, m.end())
            if j < 0:
                yield m.start(), len(text), name, text[m.end() :], False
                return
        yield m.start(), j + len(close), name, text[m.end() : j], True
        pos = j + len(close)


def find_outside_params(text: str, tag: str, start: int = 0, *, allow_unclosed: bool = False) -> int:
    """First index of `tag` at or after `start` that does not lie inside a scanned parameter value."""
    spans = [(a, b) for a, b, _, _, closed in scan_params(text) if closed or not allow_unclosed]
    j = text.find(tag, start)
    while j >= 0 and any(a <= j < b for a, b in spans):
        j = text.find(tag, j + 1)
    return j


def parse_invocations(body: str, resolve_fn, types_map: dict[str, dict] | None):
    """Parse `<atem:invoke>` and `<function>` calls in `body` using parameter-aware boundaries.

    Returns `(items, found_syntax)` where `items` is a list of `("call", resolved_name, args_dict)` or
    `("content", raw_text)`.
    """
    spans = [(a, b) for a, b, _, _, _ in scan_params(body)]
    ms = [m for m in _OPENS.finditer(body) if not any(a <= m.start() < b for a, b in spans)]
    if not ms:
        return [], False

    items: list[tuple] = []
    emitted_any = False
    for idx, m in enumerate(ms):
        is_atem = m.group(1) is not None or m.group(2) is not None
        raw_name = next(g for g in m.groups() if g)
        clean_name = clean_tool_name(raw_name)
        seg_end = ms[idx + 1].start() if idx + 1 < len(ms) else len(body)
        inner = body[m.end() : seg_end]
        closes = _CLOSES_ATEM if is_atem else _CLOSES_FUNC
        inner_scanned = list(scan_params(inner))
        inner_spans = [(a, b) for a, b, _, _, _ in inner_scanned]
        close_pos = -1
        close_tag = ""
        for c in closes:
            j = inner.find(c)
            while j >= 0 and any(a <= j < b for a, b in inner_spans):
                j = inner.find(c, j + 1)
            if j >= 0 and (close_pos < 0 or j < close_pos):
                close_pos, close_tag = j, c
        if close_pos < 0:
            items.append(("content", body[m.start() : seg_end]))
            continue
        raw_call = body[m.start() : m.end() + close_pos + len(close_tag)]
        body_inner = inner[:close_pos]
        closed_params = [s for s in inner_scanned if s[4] and s[1] <= close_pos]
        # #11237: plain-text body inside `<function name="...">prose</function>` with no parameters or
        # `<arguments>` block is prose XML, not a tool call (zero-argument empty body remains valid).
        if not is_atem and not closed_params and body_inner.strip():
            items.append(("content", raw_call))
            continue
        resolved = resolve_fn(clean_name)
        if not resolved:
            items.append(("content", raw_call))
            continue
        prop_types = lookup_tool_types(types_map, resolved) or lookup_tool_types(types_map, clean_name)
        args: dict = {}
        bad_xargs = False
        for _, _, pname, pval, _ in closed_params:
            if pname is None:
                try:
                    parsed = json.loads(pval.strip())
                except ValueError:
                    parsed = None
                if not isinstance(parsed, dict):
                    bad_xargs = True
                    break
                args.update(parsed)
            else:
                key = pname.strip()
                if key:
                    args[key] = coerce_param(pval, declared_for_key(prop_types, key))
        if bad_xargs:
            items.append(("content", raw_call))
            continue
        items.append(("call", resolved, args))
        emitted_any = True
    if not emitted_any and all(it[0] == "content" for it in items):
        return [("content", body)] if body else [], True
    return items, True

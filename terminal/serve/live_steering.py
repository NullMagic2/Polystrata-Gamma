"""Scoped follow-ups for a streaming Gamma chat. One pending message per turn."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import re
import threading
import uuid

_lock = threading.Lock()
_turns = {}


class Turn:
    pending = None

    def take(self, tokenizer, parser, remaining):
        item = self.pending
        if item is None:
            return None
        # Never tokenize user input as template control tokens. Keep an open
        # thought open, but give a correction during visible output a user role.
        text = item.text
        user_turn = getattr(parser, "live_user_tokens", None) if parser.state == "content" else None
        if parser.state == "reasoning":
            cue = "\n\n[User clarification received during this response: " + json.dumps(text, ensure_ascii=False) + "]\n\n"
            extra = tokenizer.encode(cue, parse_special=False, plain=[(0, len(cue))])
        elif user_turn:
            extra = user_turn(tokenizer, text)
        else:
            extra = (tokenizer.encode("<|im_end|>\n<|im_start|>user\n", parse_special=True)
                     + tokenizer.encode(text, parse_special=False, plain=[(0, len(text))])
                     + tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True))
        with _lock:
            if self.pending is not item:  # withdrawn while encoding
                return None
            self.pending = None
            item.accepted = len(extra) + 1 <= remaining
            item.done.set()
        if item.accepted:
            if user_turn:
                parser.start_reply()
            return ({"text": item.text, "at": datetime.now(timezone.utc).isoformat(),
                     "id": "steer-" + uuid.uuid4().hex}, extra)
        return None


class FollowUp:
    def __init__(self, text):
        self.text, self.accepted, self.done = text, False, threading.Event()


@contextmanager
def listen(server, key):
    if key is None:
        yield None
        return
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{48}", key):
        raise ValueError("Invalid live turn identifier")
    turn = Turn()
    with _lock:
        if (server, key) in _turns:
            raise ValueError("Duplicate live turn")
        _turns[server, key] = turn
    try:
        yield turn
    finally:
        with _lock:
            del _turns[server, key]
            if turn.pending:
                turn.pending.done.set()
                turn.pending = None


def submit(server, req, timeout=8):
    key, text = req.get("id"), req.get("text")
    if not isinstance(key, str) or not isinstance(text, str) or not text.strip() or len(text) > 16384:
        return False
    item = FollowUp(text)
    with _lock:
        turn = _turns.get((server, key))
        if turn is None or turn.pending is not None:
            return False
        turn.pending = item
    item.done.wait(timeout)
    with _lock:
        if turn.pending is item:
            turn.pending = None
        return item.accepted

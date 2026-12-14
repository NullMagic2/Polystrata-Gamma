"""Install the same turn continuation hooks in the two bundled server variants."""
from pathlib import Path
import shutil

MODULE = Path(__file__).resolve().parents[3] / "terminal/serve/live_steering.py"


def integrate_steering(serve):
    if (serve / MODULE.name).resolve() != MODULE:
        shutil.copy2(MODULE, serve / MODULE.name)
    path = serve / "server.py"
    text = path.read_text()
    if "from serve import live_steering" in text:
        return

    def before(marker, addition, after=""):
        nonlocal text
        start = text.index(after)
        pos = text.index(marker, start)
        text = text[:pos] + addition + text[pos:]

    before("from serve import global_sampling", "from serve import live_steering\n")
    before('                if path.startswith("/v1/responses/")', '''                if path == "/v1/gamma/steer":
                    delivered = live_steering.submit(self.server, req)
                    self._json(200 if delivered else 409, {"delivered": delivered})
                    return
''', 'raise ValueError("send a JSON object")')
    assert text.count('                    self._openai(req)') == 1
    text = text.replace('                    self._openai(req)', '''                    with live_steering.listen(self.server, req.pop("gamma_live_id", None)) as self._gamma_live:
                        self._openai(req)''')
    before('            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force', '''            if req.get("stream") and not tools and not use_mcp and validator is None:
                cancel._gamma_live = getattr(self, "_gamma_live", None)
''', 'def _openai(self, req)')
    before('                        recover_prompt = None', '''                        live = getattr(cancel, "_gamma_live", None)
                        correction = None
''', 'def _run(self, ids, thinking')
    before('                        except EngineNonFinite:', '''                                if (live is not None and live.pending is not None and not cancel.is_set()
                                        and not emb and not force and parser.state in ("reasoning", "content")
                                        and parser.clean and not detok.pending()):
                                    correction = live.take(self.tok, parser.state, max_new - n)
                                    if correction is not None:
                                        break
''', '                        correction = None')
    before('                        if nonfinite and not cancel.is_set():', '''                        if correction is not None and not cancel.is_set():
                            # The previous pass is drained. Preserve tokens, parser, FIFO
                            # ownership and thinking budget across the next decode pass.
                            message, extra = correction
                            prompt = prompt + seg + extra
                            max_new -= len(extra)
                            yield "gamma_follow_up", message
                            continue
''', '                        correction = None')
    before('        elif kind == "mcp":', '''        elif kind == "gamma_follow_up":
            yield from first()
            yield {**chunk({}), "gamma_follow_up": x}
''', 'def openai_chunks(')
    compile(text, str(path), 'exec')
    path.write_text(text)

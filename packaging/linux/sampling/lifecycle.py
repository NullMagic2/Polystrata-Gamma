"""Apply the same release barrier to the two bundled versions of Control."""
from pathlib import Path
import shutil

MODULE = Path(__file__).resolve().parents[3] / 'terminal/strata_control/release_memory.py'


def install_prompt_recovery(text):
    """Share Gamma's watchdog handling with both packaged server versions."""
    if "prompt_retried = False" in text:
        return text
    source = (MODULE.parents[1] / "serve/server.py").read_text()
    for start, end in (("    def _crash_tail(", "    def unload(self):"),
                       ("                        except EngineDied as e:\n", "                        except QueueWaitExpired:")):
        a, b = source.index(start), text.index(start)
        text = text[:b] + source[a:source.index(end, a)] + text[text.index(end, b):]
    for start, end in (("        prompt_retried = False", "        nf_retried = False"),
                       ("                        retry_prompt = False", "                        nonfinite = False"),
                       ("                        if retry_prompt:", "                        if nonfinite and not cancel.is_set():")):
        a = source.index(start)
        b = text.index(end)
        text = text[:b] + source[a:source.index(end, a)] + text[b:]
    return text


def integrate_lifecycle(root):
    runtime = root / 'strata_control/runtime.py'
    dest = runtime.with_name(MODULE.name)
    if runtime.is_file():
        if dest.resolve() != MODULE.resolve():
            shutil.copyfile(MODULE, dest)
        text = runtime.read_text()
        if 'from strata_control import release_memory' not in text:
            text = text.replace('from strata_control import owner_transport,', 'from strata_control import release_memory\nfrom strata_control import owner_transport,')
            start = text.index('        procs.end_leftovers(profile=name)')
            end = text.index('\n', start)
            text = text[:start] + '''        outcome = procs.end_leftovers(profile=name)
        if outcome["stuck"] or outcome["unverifiable"]:
            raise ProfileError("The previous model still owns resources. Wait before loading again.", 6)
        release_memory.wait(name, runtime_dir() / f"{name}.releasing")''' + text[end:]
            text = text.replace('    lost = _stop_lost(name)', '    release_memory.wait(name, runtime_dir() / f"{name}.releasing")\n    lost = _stop_lost(name)')
            old = '    def _stop_child(self) -> dict:\n'
            assert text.count(old) == 1
            text = text.replace(old, old + '''        # The server and engine have separate process groups. Capture both before
        # the server's reaper drops the records and wait for asynchronous KFD teardown.
        marker = runtime_dir() / f"{self.name}.releasing"
        release_memory.remember(self.name, marker)
        result = self._stop_server()
        if self.child is None or self.child.poll() is not None:
            procs.end_leftovers(profile=self.name)
            try:
                release_memory.wait(self.name, marker)
            except ProfileError as exc:
                return {"ok": False, "state": "failed", "error": str(exc), "exit_code": 6}
        return result

    def _stop_server(self) -> dict:
''')
            runtime.write_text(text)
    server = root / 'serve/server.py'
    original = server.read_text()
    text = install_prompt_recovery(original)
    if 'drain_loading_engine' not in text:
        start = text.index('        while True:\n', text.index('        ready_q: queue.Queue = queue.Queue()'))
        end = text.index('        loading.set()\n', start)
        block = text[start:end]
        assert 'ready_q.get(' in block and 'proc = self.proc' in text[start-1800:start]
        text = text[:start] + '''        try:
''' + ''.join('    ' + line for line in block.splitlines(True)) + '''        except KeyboardInterrupt:
            # A stop during initialization precedes Service.close(). Queue a clean
            # exit before the lifeline's bounded terminate/kill fallback.
            loading.set()
            global_sampling.drain_loading_engine(proc)
            raise
''' + text[end:]
    if text != original:
        server.write_text(text)


if __name__ == '__main__':
    import sys
    for arg in sys.argv[1:]:
        integrate_lifecycle(Path(arg))

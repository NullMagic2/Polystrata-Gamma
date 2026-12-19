"""Apply the common sampler to compatible PolyStrata and Strata Control serving trees."""
from pathlib import Path
import shutil

MODULE = Path(__file__).resolve().parents[3] / "terminal/serve/global_sampling.py"


def integrate(serve):
    path = serve / "server.py"
    text = path.read_text()
    original = text
    # The Control seed predates Strata c65f7f2e (Qwen4 accepts an explicit zero).
    text = text.replace("not isinstance(mp, bool) and 0.0 < float(mp) <= 1.0",
                        "not isinstance(mp, bool) and 0.0 <= float(mp) <= 1.0")
    if "from serve import global_sampling" not in text:
        def change(old, new):
            nonlocal text
            if text.count(old) != 1:
                raise ValueError(f"Unexpected server layout in {path} around {old!r}")
            text = text.replace(old, new)

        change("from serve import logit_bias as bias_api", "from serve import global_sampling\nfrom serve import logit_bias as bias_api")
        change("return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get(\"logit_bias\"))",
               "return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get(\"logit_bias\")) + global_sampling.wire_keys(sampling)")
        change("defaults = {**card, **self.sampling_defaults, **self.shared}",
               "defaults = {**card, **self.sampling_defaults, **self.shared, **global_sampling.read_defaults()}")
        change("**svc.sampling_defaults, **svc.shared}", "**svc.sampling_defaults, **svc.shared, **global_sampling.read_defaults()}")
        change('"presence_penalty", "frequency_penalty", "penalty_last_n")}', '"presence_penalty", "frequency_penalty", "penalty_last_n", *global_sampling.DEFAULTS)}')
        start = text.index("                        gen = self.engine.generate(prompt, max_new - n, pass_sampling, cancel, embeddings=emb)")
        end = text.index("else self.engine.generate(prompt, max_new - n, pass_sampling, cancel)", start)
        end = text.index("\n", end)
        text = text[:start] + ("                        gen = global_sampling.generate(self.engine, self.tok, prompt, max_new - n,\n"
                               "                                                       pass_sampling, cancel, embeddings=emb)") + text[end:]
    if text != original:
        path.write_text(text)
    api = serve / "server_parts/http_api.py"
    if api.is_file():
        http = api.read_text()
        if "from serve import global_sampling" not in http:
            marker = '    for key, integer in (("temperature", False),'
            if http.count(marker) != 1:
                raise ValueError(f"Unexpected sampling validator in {api}")
            http = http.replace("from __future__ import annotations", "from __future__ import annotations\n\nfrom serve import global_sampling")
            http = http.replace(marker, '    global_sampling.validate({k: v for k, v in (req or {}).items() if k.startswith("dry_")}, partial=True)\n' + marker)
            api.write_text(http)
    dest = serve / MODULE.name
    if dest.resolve() != MODULE.resolve():
        shutil.copyfile(MODULE, dest)


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:]:
        integrate(Path(arg))

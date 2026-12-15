"""Apply the same launch and monitor policies to both bundled Control trees."""
from pathlib import Path
import shutil

SOURCE = Path(__file__).resolve().parents[3] / "terminal/serve/slate_memory.py"


def apply(root):
    target = root / "serve" / SOURCE.name
    if target.resolve() != SOURCE:
        shutil.copy2(SOURCE, target)
    server = root / "serve/server.py"
    s = server.read_text()
    if "from serve import slate_memory" not in s:
        marker = "from serve import logit_bias as bias_api"
        assert s.count(marker) == 1
        s = s.replace(marker, "from serve import slate_memory\n" + marker)
        pos = s.index("    return env\n", s.index("def child_env("))
        s = s[:pos] + "    slate_memory.apply_env(cfg, env)\n" + s[pos:]
        pos = s.index("        self.spawn = (exe, list(args)")
        s = s[:pos] + '''        if env and env.get("POLYSTRATA_DRIVER_RESERVE") == "1":
            args = slate_memory.launch_args(exe, args)
''' + s[pos:]
        server.write_text(s)
    for path in (root / "setup.py", root / "tools/strata_mcp.py"):
        s = path.read_text()
        field = '"driver": "amdgpu", "vendor": "amd"'
        if '"reservation_driver"' not in s:
            assert s.count(field) == 1, path
            path.write_text(s.replace(field, field + ', "reservation_driver": (dev / "driver").resolve().name if (dev / "driver").is_symlink() else None'))
    path = root / "strata_cli/launch/monitor_ext.py"
    s = path.read_text()
    if "engine_update.start_daily_check" in s:
        start = s.index("        self._note_refresh()")
        end = s.index("    @property\n",start)
        s = s[:start] + "\n" + s[end:]
        start = s.index('        if event.key == "u":')
        end = s.index("        if not self.connect_open:",start)
        s = s[:start]+s[end:]
        s = "".join(line for line in s.splitlines(True) if not any(term in line for term in ('self.quiet_note', 'self.updating', '# ---- a newer engine')))
        path.write_text(s)
    path = root / "strata_cli/launch/app.py"
    s = path.read_text()
    if '"daily_check": True' in s:
        lines = [line.split('     #')[0].replace('info={**info, "daily_check": True}', 'info=info') if '"daily_check": True' in line else line for line in s.splitlines()]
        path.write_text("\n".join(lines)+"\n")

    path = root / "strata_cli/launch/screens.py"
    s = path.read_text()
    if "line = engine_update.notice_line()" in s:
        pos = s.index("            line = engine_update.notice_line()")
        a = s.rindex("        try:", 0, pos)
        b = s.index('        self.query_one("#intro", Static).update(intro)', pos)
        path.write_text(s[:a] + s[b:])

    path = root / "strata_cli/launch/runner.py"
    s = path.read_text()
    if "def refuse_other_models_launch(" not in s:
        source = (SOURCE.parents[1] / "strata_cli/launch/runner.py").read_text()
        helper = source[source.index("def refuse_other_models_launch("):source.index("def launch_dir(")]
        s = s.replace("def launch_dir(", helper + "def launch_dir(", 1)
        marker = '        out = launch_dir() / f"{self.name}.json"\n        from strata_control import arg_layers'
        assert s.count(marker) == 1, path
        path.write_text(s.replace(marker, marker.replace("        from", "        refuse_other_models_launch(previous, cfg, out)\n        from")))

    path = root / "strata_cli/update_cmd.py"
    s = path.read_text()
    marker = "    root = Path(a.components_dir) if a.components_dir else default_components_dir(ec)"
    if "Gamma is updated through its system package" not in s:
        assert s.count(marker) == 1, path
        s = s.replace(marker, '    if getattr(a, "app", False) or (getattr(a, "no_engine", False) and not getattr(a, "check", False)):\n'
                              '        return fail("Polystrata-Gamma is updated through its system package.", 2)\n'
                              '    a.no_control = True  # The package owns Gamma Control.\n' + marker)
        path.write_text(s)

    # Starting a model may acquire a missing engine. An existing engine comes
    # from the user's package or explicit engine install.
    path = root / "strata_control/shape_engine.py"
    s = path.read_text()
    start = s.index("def ensure(")
    marker = "    have = newest_version(shape, components)\n"
    if "return installed.exe" not in s[start:]:
        pos = s.index(marker, start) + len(marker)
        s = s[:pos] + '''    if have:
        try:
            installed = find(shape, components, backend=hw.get("backend"), full=False, title=title)
        except (ShapeEngineMissing, ec.EngineIntegrityError):
            pass
        else:
            return installed.exe
''' + s[pos:]
        path.write_text(s)

    path = root / "strata_cli/launch/runner.py"
    s = path.read_text()
    marker = "        if stale:\n            blocked = self.stale_update_blocked(stale)"
    if marker in s:
        a = s.index(marker)
        b = s.index("        argv = self._cli(", a)
        s = s[:a] + '''        if stale:
            raise LaunchError(stale, "Install a compatible engine, then start the model again.")
        self.emit("engine", "No engine is installed yet. Getting the one for your graphics card…", 0)
''' + s[b:]
        path.write_text(s)

    server = root / "serve/server.py"
    s = server.read_text()
    if "resources.gpu_environment(cfg, env)" not in s:
        pos = s.index("    return env\n", s.index("def child_env("))
        s = s[:pos] + '    package = env.get("POLYSTRATA_PACKAGE_ROOT")\n    if package and env.get("POLYSTRATA_GPU_RUNTIME_DIR") and cfg.get("backend") == "hip":\n        integrations = str(Path(package) / "integrations")\n        if integrations not in sys.path:\n            sys.path.insert(0, integrations)\n        import gamma_model_resources as resources\n        resources.gpu_environment(cfg, env)\n' + s[pos:]
        server.write_text(s)
    old_preserve = '"preserve_thinking": cfg.get("preserve_thinking") is True,'
    if old_preserve in s:
        s = s.replace(
            old_preserve,
            '"preserve_thinking": (cfg.get("preserve_thinking") is not False) if (str(cfg.get("arch") or "").lower().startswith("qwen4") or "qwen4" in str(cfg.get("model_name") or "").lower()) else (cfg.get("preserve_thinking") is True),',
            1,
        )
        server.write_text(s)

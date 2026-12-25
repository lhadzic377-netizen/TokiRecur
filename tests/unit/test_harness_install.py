"""Tests for the official harness install recipes and install engine."""

from __future__ import annotations

import os
import subprocess
import threading
import time

from tokirecur import harness_install as hi
from tokirecur.launch_catalog import LAUNCH_APPS, get_launch_app

_BUILTIN_OR_WRAPPER = {"toki", "web", "dsh-web"}


def _fake_spec(
    key: str = "cline",
    *,
    steps=(),
    bin_dirs=("~/.local/bin",),
    binary: str = "cline",
    env=(),
    post_install_note: str = "",
):
    plan = hi.InstallPlan(
        display="fake",
        steps=tuple(steps),
        env=tuple(env),
        bin_dirs=tuple(bin_dirs),
    )
    return hi.HarnessInstall(
        key=key,
        title=key.title(),
        binary=binary,
        docs_url="https://example.invalid/",
        notes="fake",
        posix=plan,
        windows=plan,
        post_install_note=post_install_note,
    )


def test_every_launchable_harness_has_an_install_route_or_a_manual_hint():
    auto = []
    for app in LAUNCH_APPS:
        if app.key in _BUILTIN_OR_WRAPPER:
            assert hi.install_spec_for(app) is None
            continue
        spec = hi.install_spec_for(app)
        if app.key == "tokirecur":
            assert spec is None
            hint = hi.manual_hint(app.key)
            assert hint and "desktop" in hint.lower()
            continue
        assert spec is not None, app.key
        auto.append(app.key)
        assert spec.key == app.key
        assert spec.binary == app.command
        assert spec.docs_url.startswith("https://")
        assert spec.notes
        assert spec.posix.display
        assert spec.posix.steps
        assert spec.posix.bin_dirs
        for step in spec.posix.steps:
            assert step.argv
        assert spec.windows.display or spec.windows.manual_note
        assert spec.windows.steps or spec.windows.manual_note
    assert len(auto) == 20
    assert set(auto) == set(hi.INSTALLS)


def test_install_commands_are_official_and_headless():
    by_key = hi.INSTALLS
    hermes = by_key["hermes"].posix
    assert "--non-interactive" in hermes.display
    assert "--no-gateway-service" in hermes.display
    assert "--skip-browser" in hermes.display
    assert "--skip-computer-use" in hermes.display

    openclaw = by_key["openclaw"].posix
    assert "--no-onboard" in openclaw.display and "--no-prompt" in openclaw.display

    assert dict(by_key["codex"].posix.env)["CODEX_NON_INTERACTIVE"] == "1"
    assert dict(by_key["goose"].posix.env)["CONFIGURE"] == "false"
    pool = by_key["pool"]
    assert pool.requires_eula and pool.eula_url == "https://poolside.ai/eula"
    pool_env = dict(pool.posix.env)
    assert pool_env["POOL_INSTALL_ACCEPT_EULA"] == "1"
    assert pool_env["POOL_INSTALL_UPDATE_PATH"] == "1"
    assert pool_env["POOL_INSTALL_SPLASH"] == "0"

    # Every shell installer is fetched to a file first (never piped into a
    # shell), and every URL in a step is HTTPS.
    for spec in hi.INSTALLS.values():
        for plan in (spec.posix,):
            for step in plan.steps:
                joined = " ".join(step.argv)
                assert "http://" not in joined
        if spec.posix.steps and spec.posix.steps[0].argv[:2] == ("curl", "-fsSL"):
            fetch = spec.posix.steps[0].argv
            assert "-o" in fetch and "{script}" in fetch
            assert spec.posix.steps[1].argv[1] == "{script}"
            url = fetch[-1]
            assert url.startswith("https://")

    # Windows routes name a real official command or explain the manual path.
    for spec in hi.INSTALLS.values():
        for step in spec.windows.steps:
            assert step.argv[0] in ("powershell", "npm")
        if spec.windows.steps and spec.windows.steps[0].argv[0] == "powershell":
            assert "https://" in " ".join(spec.windows.steps[0].argv)

    opencode_win = by_key["opencode"].windows
    assert not opencode_win.steps
    assert "standalone binary" in opencode_win.manual_note


def test_deepseek_harness_declares_node_requirement_and_npm_prefix():
    dsh = hi.INSTALLS["dsh"]
    assert dsh.node_requirement == ("^24.22.3", ">=26.13.1")
    assert "allow-scripts" in dsh.posix.display
    assert "--prefix" in dsh.posix.steps[0].argv
    assert "tui profile" in dsh.post_install_note


def test_version_satisfies_supported_range():
    assert hi.version_satisfies((24, 22, 3), ("^24.22.3", ">=26.13.1"))
    assert hi.version_satisfies((24, 24, 0), ("^24.22.3", ">=26.13.1"))
    assert hi.version_satisfies((26, 13, 1), ("^24.22.3", ">=26.13.1"))
    assert hi.version_satisfies((27, 0, 0), ("^24.22.3", ">=26.13.1"))
    assert not hi.version_satisfies((24, 22, 2), ("^24.22.3", ">=26.13.1"))
    assert not hi.version_satisfies((25, 0, 0), ("^24.22.3", ">=26.13.1"))
    assert not hi.version_satisfies((26, 13, 0), ("^24.22.3", ">=26.13.1"))
    assert hi.version_satisfies((22, 0, 0), (">=22.0.0",))


def test_node_check_blocks_old_or_missing_node(monkeypatch):
    monkeypatch.setattr(hi.shutil, "which", lambda _: None)
    result = hi.install_harness("dsh", windows=False)
    assert not result.ok
    assert "Node.js" in result.message and "not found" in result.message

    monkeypatch.setattr(hi.shutil, "which", lambda name: "/usr/bin/node")
    monkeypatch.setattr(
        hi.subprocess, "run",
        lambda *a, **kw: subprocess.CompletedProcess(a, 0, "v22.23.5\n", ""),
    )
    result = hi.install_harness("dsh", windows=False)
    assert not result.ok
    assert "24.22.3" in result.message and "v22.23.5" in result.message


def test_manual_and_windows_manual_harnesses_never_run(monkeypatch):
    called = []
    monkeypatch.setattr(hi.subprocess, "Popen", lambda *a, **kw: called.append(a))

    tokirecur = hi.install_harness("tokirecur")
    assert not tokirecur.ok and "desktop" in tokirecur.message.lower()

    opencode = hi.install_harness("opencode", windows=True)
    assert not opencode.ok and "standalone binary" in opencode.message
    assert called == []


def _isolated_path(monkeypatch, tmp_path, home):
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("SHELL", "/bin/bash")
    tools = tmp_path / "tools"
    tools.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")


def test_installer_runs_steps_updates_path_and_persists_shell_path(
    monkeypatch, tmp_path,
):
    home = tmp_path / "home"
    home.mkdir()
    _isolated_path(monkeypatch, tmp_path, home)
    spec = _fake_spec(steps=(
        hi.InstallStep((
            "sh", "-c",
            "echo downloading; echo installing; mkdir -p {home}/.local/bin; "
            "printf '#!/bin/sh\\necho ok\\n' > {home}/.local/bin/cline; "
            "chmod +x {home}/.local/bin/cline",
        )),
    ))
    monkeypatch.setitem(hi.INSTALLS, "cline", spec)
    output: list[str] = []
    result = hi.install_harness("cline", windows=False, on_output=output.append)

    assert result.ok, result.message
    assert result.binary_path == str(home / ".local" / "bin" / "cline")
    assert result.rcfile == str(home / ".bashrc")
    assert "downloading" in output and "installing" in output
    assert result.output_tail == ("downloading", "installing")
    # The current process can find it immediately.
    assert os.environ["PATH"].split(os.pathsep)[0] == str(home / ".local" / "bin")
    # And a new bash shell picks it up from the generated profile block.
    rc = home / ".bashrc"
    assert rc.is_file()
    assert "toki harness PATH" in rc.read_text()
    checked = subprocess.run(
        ["bash", "-n", str(rc)], capture_output=True, text=True,
    )
    assert checked.returncode == 0, checked.stderr
    shell = subprocess.run(
        ["env", "-i", f"HOME={home}", "PATH=/usr/bin:/bin", "bash", "-c",
         f". {rc}; command -v cline"],
        capture_output=True, text=True,
    )
    assert shell.stdout.strip() == str(home / ".local" / "bin" / "cline")

    # A second install in a fresh shell does not add a duplicate block.
    monkeypatch.setenv("PATH", f"{tmp_path / 'tools'}:/usr/bin:/bin")
    result2 = hi.install_harness("cline", windows=False)
    assert result2.ok
    assert rc.read_text().count("toki harness PATH") == 1


def test_existing_profile_reference_avoids_duplicate_path_block(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text(
        'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; '
        '*) export PATH="$HOME/.local/bin:$PATH" ;; esac\n'
    )
    _isolated_path(monkeypatch, tmp_path, home)
    spec = _fake_spec(steps=(
        hi.InstallStep((
            "sh", "-c",
            "mkdir -p {home}/.local/bin; "
            "printf '#!/bin/sh\\n' > {home}/.local/bin/cline; chmod +x {home}/.local/bin/cline",
        )),
    ))
    monkeypatch.setitem(hi.INSTALLS, "cline", spec)
    result = hi.install_harness("cline", windows=False)
    assert result.ok
    assert result.rcfile is None
    assert "toki harness PATH" not in (home / ".bashrc").read_text()


def test_failed_step_stops_followup_and_reports_tail(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    _isolated_path(monkeypatch, tmp_path, home)
    marker = tmp_path / "should-not-exist"
    spec = _fake_spec(steps=(
        hi.InstallStep(("sh", "-c", "echo first-line; echo boom >&2; exit 7")),
        hi.InstallStep(("sh", "-c", f"touch {marker}")),
    ))
    monkeypatch.setitem(hi.INSTALLS, "cline", spec)
    result = hi.install_harness("cline", windows=False)
    assert not result.ok
    assert "boom" in result.message
    assert not marker.exists()
    assert "first-line" in result.output_tail


def test_success_without_binary_is_reported_as_failure(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    _isolated_path(monkeypatch, tmp_path, home)
    spec = _fake_spec(steps=(hi.InstallStep(("sh", "-c", "echo done")),))
    monkeypatch.setitem(hi.INSTALLS, "cline", spec)
    result = hi.install_harness("cline", windows=False)
    assert not result.ok
    assert "not found on PATH" in result.message


def test_cancel_terminates_running_installer(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    _isolated_path(monkeypatch, tmp_path, home)
    spec = _fake_spec(steps=(
        hi.InstallStep(("sh", "-c", "echo started; sleep 30; echo never")),
    ))
    monkeypatch.setitem(hi.INSTALLS, "cline", spec)
    started = threading.Event()
    holder: dict[str, hi.InstallResult] = {}

    def on_output(line: str) -> None:
        if line == "started":
            started.set()

    cancel = threading.Event()
    thread = threading.Thread(
        target=lambda: holder.setdefault(
            "result",
            hi.install_harness(
                "cline", windows=False, cancel=cancel, on_output=on_output,
            ),
        )
    )
    thread.start()
    assert started.wait(5)
    t0 = time.monotonic()
    cancel.set()
    thread.join(12)
    assert not thread.is_alive()
    assert time.monotonic() - t0 < 10
    result = holder["result"]
    assert result.cancelled and not result.ok
    assert "cancelled" in result.message.lower()
    # A cancelled install never records success output.
    assert "never" not in result.output_tail


def test_concurrent_install_is_refused(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    _isolated_path(monkeypatch, tmp_path, home)
    spec = _fake_spec(steps=(
        hi.InstallStep(("sh", "-c", "echo started; sleep 30")),
    ))
    monkeypatch.setitem(hi.INSTALLS, "cline", spec)
    started = threading.Event()
    cancel = threading.Event()
    holder: dict[str, hi.InstallResult] = {}
    thread = threading.Thread(
        target=lambda: holder.setdefault(
            "result",
            hi.install_harness(
                "cline", windows=False, cancel=cancel,
                on_output=lambda line: started.set() if line == "started" else None,
            ),
        )
    )
    thread.start()
    assert started.wait(5)
    second = hi.install_harness("cline", windows=False)
    assert not second.ok
    assert "already being installed" in second.message
    cancel.set()
    thread.join(12)
    assert holder["result"].cancelled


def test_out_of_order_platform_plan_uses_display_template(monkeypatch):
    """Windows npm recipes never rely on a POSIX shell being present."""
    spec = hi.INSTALLS["copilot"]
    assert spec.windows.steps[0].argv[:4] == ("npm", "install", "-g", "@github/copilot")
    assert spec.windows_node_requirement == (">=22.0.0",)
    windows_plan = hi.plan_for(spec, windows=True)
    assert windows_plan is spec.windows
    assert hi.plan_for(spec, windows=False) is spec.posix


def test_windows_steps_go_through_winproc_resolver(monkeypatch):
    import io

    called: dict[str, object] = {}

    def fake_resolve(argv):
        called["resolved"] = tuple(argv)
        return "cmd.exe /c npm install -g @github/copilot"

    class FakeProc:
        pid = 1234

        def __init__(self) -> None:
            self.stdout = io.StringIO("installed\n")

        def poll(self) -> int:
            return 0

        def wait(self, timeout=None) -> int:
            return 0

    def fake_popen(argv, **kw):
        called["argv"] = argv
        called["creationflags"] = kw.get("creationflags")
        return FakeProc()

    monkeypatch.setattr(hi.winproc, "resolve_argv", fake_resolve)
    monkeypatch.setattr(hi.subprocess, "Popen", fake_popen)
    rc, cancelled, timed_out = hi._run_step(
        hi.InstallStep(("npm", "install", "-g", "@github/copilot")),
        env={},
        windows=True,
        cancel=None,
        on_output=None,
        tail=hi.deque(),
        deadline=time.monotonic() + 5,
        timeout_s=5,
    )
    assert (rc, cancelled, timed_out) == (0, False, False)
    assert called["resolved"] == ("npm", "install", "-g", "@github/copilot")
    assert called["argv"] == "cmd.exe /c npm install -g @github/copilot"
    assert called["creationflags"] == hi._CREATE_NO_WINDOW


def test_install_spec_lookup_returns_none_for_builtin():
    assert hi.install_spec_for(get_launch_app("toki")) is None
    web = next(a for a in LAUNCH_APPS if a.key == "web")
    assert hi.install_spec_for(web) is None
    assert hi.install_spec_for(None) is None
    assert hi.install_spec("does-not-exist") is None

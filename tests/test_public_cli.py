"""Exercise the installed defaults without network requests or a real profile."""

import os
from types import SimpleNamespace

import pytest

from youngerjesus_base_agents import cli


@pytest.fixture(autouse=True)
def isolated_profile(tmp_path, monkeypatch):
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HERMES_CLONE_HOME", str(tmp_path / ".isolated"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "ENV_FILE", tmp_path / ".unused")


def test_demo_never_opens_a_live_agent(monkeypatch, capsys):
    monkeypatch.setattr(cli, "live_agent", lambda *a, **kw: pytest.fail("unexpected provider"))
    assert cli.main(["--demo", "direct", "offline"]) == 0
    assert "offline" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "posix", reason="Persistent workspace tools use POSIX file descriptors.")
@pytest.mark.parametrize("mode, can_edit", [(["--chat"], False), (["--live", "."], False), (["--workspace", "."], True)])
def test_explicit_local_permissions(mode, can_edit, capsys):
    assert cli.main([*mode, "/permissions"]) == 0
    out = capsys.readouterr().out
    assert ("write_file · allow" in out) is can_edit
    assert "terminal · allow" not in out
    assert "execute_code · allow" not in out
    assert "프로젝트 스킬 · 신뢰 안 함" in out
    assert "유료 자동 평가 · 꺼짐" in out


@pytest.mark.skipif(os.name != "posix", reason="Windows has no file-backed CLI mode.")
def test_terminal_does_not_fall_back_to_an_unrestricted_shell(monkeypatch, capsys):
    from youngerjesus_base_agents.terminal_backends import local
    monkeypatch.setattr(local, "sys", SimpleNamespace(platform="linux"))
    assert cli.main(["--workspace", ".", "--terminal", "/permissions"]) == 1
    assert "sandbox-exec" in capsys.readouterr().err


def test_bare_command_prints_help_without_creating_a_profile(monkeypatch, capsys):
    from pathlib import Path

    monkeypatch.setattr(cli, "live_agent", lambda *a, **kw: pytest.fail("unexpected provider"))
    assert cli.main([]) == 0
    output = capsys.readouterr().out
    assert "--demo" in output and "--live" in output and "--workspace" in output
    assert not Path(os.environ["HERMES_CLONE_HOME"]).exists()


@pytest.mark.parametrize("argv", [["hello"], ["--model", "example", "hello"], ["--terminal", "hello"]])
def test_mode_required_before_contacting_provider(argv, monkeypatch):
    monkeypatch.setattr(cli, "live_agent", lambda *a, **kw: pytest.fail("unexpected provider"))
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2

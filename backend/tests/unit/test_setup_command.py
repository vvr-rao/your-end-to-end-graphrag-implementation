"""The one-command setup (scripts/setup.py), with an invented Docker, editor and
folder: no container is started and no real .env is read."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from backend.app.core.token_check import token_problem

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "setup.py"
SECRET = "sk-not-a-real-key-0123456789"


@pytest.fixture
def st(monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("yegi_setup", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "yegi_setup", mod)
    spec.loader.exec_module(mod)
    for name in (*mod.READABLE, "VISUAL", "EDITOR", "CLAUDECODE"):
        monkeypatch.delenv(name, raising=False)
    return mod


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    root = tmp_path / "yegi"
    (root / "scripts").mkdir(parents=True)
    (root / "source_documents").mkdir()
    (root / ".env.example").write_bytes((ROOT / ".env.example").read_bytes())
    (root / "scripts" / "new_token.py").write_bytes((ROOT / "scripts" / "new_token.py").read_bytes())
    return root


def _box(st, name, folder, *, image="yegi-chat:local", ports=(), project="yegi", running=True):
    return st.Container(name, image, running, list(ports), project, str(folder))


# --- the ports ---------------------------------------------------------------------

def test_another_clone_on_the_ports_is_named_with_the_command_that_stops_it(st, clone, tmp_path):
    other = tmp_path / "older"
    other.mkdir()
    found = [_box(st, "older-chat-1", other, ports=[8000], project="older"),
             _box(st, "older-ui-1", other, ports=[8080], project="older", image="yegi-ui:local"),
             # its database's image is not YEGI's own, but it is the same stack
             _box(st, "older-postgres-1", other, ports=[5432], project="older", image="pgvector/pgvector:0.8.7")]
    with pytest.raises(st.Stop) as stop:
        st.check_ports({}, ["postgres", "chat", "ingestion", "ui"], found, clone, lambda port: False)
    text = str(stop.value)
    assert "Another YEGI stack is already using ports 5432 (postgres), 8000 (chat), 8080 (ui)" in text
    assert str(other) in text and "docker compose -p older stop" in text and "Nothing was started" in text
    assert " down" not in text  # never a command that could remove data


def test_this_clones_own_stack_is_not_in_the_way(st, clone):
    st.check_ports({}, ["postgres", "chat"], [_box(st, "yegi-chat-1", clone, ports=[8000])], clone, lambda port: port == 8000)


def test_other_ports_let_two_clones_run(st, clone, tmp_path):
    (tmp_path / "older").mkdir()
    found = [_box(st, "older-chat-1", tmp_path / "older", ports=[8000], project="older")]
    st.check_ports({"YEGI_CHAT_PORT": "18000"}, ["chat"], found, clone, lambda port: False)
    stopped = [found[0]._replace(running=False)]
    st.check_ports({}, ["chat"], stopped, clone, lambda port: False)


def test_two_clones_with_one_stack_name_are_refused(st, clone, tmp_path):
    """Same folder name elsewhere: Docker would replace that clone's containers and use its data."""
    other = tmp_path / "elsewhere" / "yegi"
    other.mkdir(parents=True)
    found = [_box(st, "yegi-chat-1", other, running=False)]
    with pytest.raises(st.Stop, match="COMPOSE_PROJECT_NAME=yegi-2"):
        st.check_ports({}, ["chat"], found, clone, lambda port: False)
    st.check_ports({"COMPOSE_PROJECT_NAME": "yegi-2"}, ["chat"], found, clone, lambda port: False)
    other.rmdir()  # this clone was moved: the old folder is gone
    st.check_ports({}, ["chat"], found, clone, lambda port: False)


def test_another_program_or_container_on_a_port(st, clone, tmp_path):
    with pytest.raises(st.Stop, match=r"Port 5432 \(postgres\) is used by another program .* YEGI_POSTGRES_PORT"):
        st.check_ports({}, ["postgres"], [], clone, lambda port: True)
    db = _box(st, "my-db", "", ports=[5432], project="", image="postgres:16")
    with pytest.raises(st.Stop, match="Docker container my-db"):
        st.check_ports({}, ["postgres"], [db], clone, lambda port: True)
    with pytest.raises(st.Stop, match="YEGI_UI_PORT in .env is not a port number"):
        st.check_ports({"YEGI_UI_PORT": "abc"}, ["ui"], [], clone, lambda port: False)


def test_dockers_own_listing_is_read(st, monkeypatch):
    rows = ("a-ui-1\tyegi-ui:local\trunning\t127.0.0.1:8080->8080/tcp\ta\t/home/me/a\n"
            "db\tpostgres:16\trunning\t0.0.0.0:5432->5432/tcp, [::]:5432->5432/tcp\t\t\n"
            "a-migrate-1\tyegi-chat:local\texited\t\ta\t/home/me/a\n")
    monkeypatch.setattr(st, "docker", lambda *a, **k: subprocess.CompletedProcess(a, 0, rows, ""))
    ui, db, migrate = st.containers()
    assert ui == st.Container("a-ui-1", "yegi-ui:local", True, [8080], "a", "/home/me/a")
    assert set(db.ports) == {5432} and not migrate.running


# --- .env ----------------------------------------------------------------------------

def test_env_is_made_with_a_token_that_is_not_shown(st, clone):
    said = st.make_env(clone)
    token = next(line.split("=", 1)[1] for line in (clone / ".env").read_text(encoding="utf-8").splitlines()
                 if line.startswith("BEARER_TOKEN="))
    assert token_problem(token) is None and token not in said


def test_the_key_comes_early_in_the_example(st):
    """An editor that cannot open at a line still shows it near the top."""
    assert st.line_of(ROOT / ".env.example", "OPENAI_API_KEY") < 40


def test_a_setting_is_written_and_nothing_else_changes(st, tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(f"# YEGI_DOCUMENTS=no\r\nOPENAI_API_KEY={SECRET}\r\nYEGI_DOCUMENTS=old\r\nLAST=1".encode())
    st.set_line(env, "YEGI_DOCUMENTS", "/new")
    st.set_line(env, "YEGI_UI_PORT", "18080")
    assert env.read_bytes() == (f"# YEGI_DOCUMENTS=no\r\nOPENAI_API_KEY={SECRET}\r\nYEGI_DOCUMENTS=/new\r\nLAST=1\r\n"
                                "YEGI_UI_PORT=18080\r\n").encode()


def test_only_harmless_settings_are_taken_in(st, tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"OPENAI_API_KEY={SECRET}\nBEARER_TOKEN={SECRET}\nYEGI_SERVER_DATABASE_URL={SECRET}\n"
                   "YEGI_DOCUMENTS='/my docs'\nYEGI_UI_PORT=18080\n", encoding="utf-8")
    assert st.readable_settings(env) == {"YEGI_DOCUMENTS": "/my docs", "YEGI_UI_PORT": "18080"}
    assert not any(word in name for name in st.READABLE for word in ("KEY", "TOKEN", "PASSWORD", "SECRET", "URL"))


@pytest.mark.parametrize(("folder", "value"), [
    ("/home/me/docs", "/home/me/docs"), ("/home/me/My docs", "'/home/me/My docs'"), ("C:/Users/me/docs", "C:/Users/me/docs"),
    ("/data/$HOME", "'/data/$HOME'")])
def test_a_folder_as_env_takes_it(st, folder, value):
    from pathlib import PurePosixPath

    assert st.env_value(PurePosixPath(folder)) == value


def test_a_folder_docker_cannot_attach_is_refused(st):
    from pathlib import PurePosixPath

    for folder in ("/a:b", "/it's"):
        with pytest.raises(ValueError, match="Docker cannot attach"):
            st.env_value(PurePosixPath(folder))


def test_a_folder_dragged_into_the_terminal(st, tmp_path):
    (tmp_path / "My docs").mkdir()
    assert st.folder_from(f"'{tmp_path / 'My docs'}' ") == tmp_path / "My docs"
    if os.name != "nt":
        assert st.folder_from(str(tmp_path / "My docs").replace(" ", "\\ "), windows=False) == tmp_path / "My docs"


# --- the editor ------------------------------------------------------------------------

@pytest.mark.parametrize(("chosen", "tail", "in_terminal", "at_line"), [
    ("code --wait", ["--wait", "-g", "{env}:7"], False, True), ("vim", ["+7", "{env}"], True, True),
    ("/usr/bin/nano", ["+7", "{env}"], True, True), ("gedit", ["{env}"], False, False)])
def test_your_editor_opens_at_the_key(st, monkeypatch, tmp_path, chosen, tail, in_terminal, at_line):
    monkeypatch.setenv("EDITOR", chosen)
    env = tmp_path / ".env"
    editor = st.editor_for(env, 7, "linux", lambda name: None)
    assert editor.command == [chosen.split()[0], *(t.format(env=env) for t in tail)]
    assert (editor.in_terminal, editor.at_line) == (in_terminal, at_line)


def test_without_an_editor_set_the_systems_opens(st, tmp_path):
    env = tmp_path / ".env"
    assert st.editor_for(env, 7, "darwin", lambda n: None).command == ["open", "-t", str(env)]
    assert st.editor_for(env, 7, "win32", lambda n: None).command == ["notepad", str(env)]
    assert st.editor_for(env, 7, "darwin", lambda n: "/bin/code" if n == "code" else None).command[-1] == f"{env}:7"
    assert st.editor_for(env, 7, "linux", lambda n: None) is None


# --- the whole command --------------------------------------------------------------------

@pytest.fixture
def whole(st, clone, monkeypatch, tmp_path):
    """The command in an invented clone; `did` is what it asked Docker, the editor and the browser."""
    did: list = []
    docs = tmp_path / "My docs"
    docs.mkdir()
    replies = [str(docs), ""]

    def docker(*args, capture=False):
        did.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    def open_editor(command, **_):
        did.append(("editor", *command))
        st.set_line(clone / ".env", st.KEY, SECRET)  # the user pastes the key and saves

    monkeypatch.setattr(st, "ROOT", clone)
    monkeypatch.setattr(st, "docker", docker)
    monkeypatch.setattr(st.shutil, "which", lambda name: "/bin/code" if name == "code" else f"/bin/{name}")
    monkeypatch.setattr(st.subprocess, "Popen", open_editor)
    monkeypatch.setattr(st, "check_ports", lambda *a, **k: did.append(("ports",)))
    monkeypatch.setattr(st, "answer", lambda url: "ok")
    monkeypatch.setattr(st.webbrowser, "open", lambda url: did.append(("browser", url)))
    monkeypatch.setattr(st.sys, "stdin", type("Terminal", (), {"isatty": staticmethod(lambda: True)})())
    monkeypatch.setattr("builtins.input", lambda question="": did.append(("asked", question)) or replies.pop(0))
    return type("Whole", (), {"did": did, "docs": docs, "env": clone / ".env", "replies": replies})


def test_the_whole_setup_in_order_and_no_key_or_token_is_shown(st, whole, capfd):
    assert st.main([]) == 0
    steps = [d[:2] if d[0] == "compose" else d[:1] for d in whole.did]
    at = [steps.index(s) for s in (("ports",), ("editor",), ("compose", "build"), ("compose", "run"), ("compose", "up"),
                                   ("browser",))]
    assert at == sorted(at)
    assert ("browser", "http://localhost:8080") in whole.did
    text = whole.env.read_text(encoding="utf-8")
    assert f"YEGI_DOCUMENTS='{whole.docs.resolve().as_posix()}'" in text
    token = next(line.split("=", 1)[1] for line in text.splitlines() if line.startswith("BEARER_TOKEN="))
    out, err = capfd.readouterr()
    for secret in (SECRET, token):
        assert secret not in out + err and not any(secret in str(d) for d in whole.did)
    assert not any("--volumes" in d or "-v" in d or "down" in d for d in whole.did)


def test_run_again_it_keeps_the_key_and_the_folder(st, whole):
    assert st.main([]) == 0
    before = whole.env.read_bytes()
    whole.replies[:] = ["", ""]  # keep the folder, do not open .env
    assert st.main([]) == 0
    assert whole.env.read_bytes() == before


def test_a_refused_key_can_be_corrected(st, whole, monkeypatch):
    results = [False, True]
    monkeypatch.setattr(st, "key_works", lambda service: results.pop(0))
    whole.replies.extend(["y", ""])
    assert st.main([]) == 0
    assert results == [] and sum(d[0] == "editor" for d in whole.did) == 2


def test_chat_only_starts_no_ingestion(st, whole):
    whole.replies[:] = [""]  # no folder is asked for
    assert st.main(["--chat-only"]) == 0
    assert ("compose", "up", "-d", "chat", "ui") in whole.did
    assert not any("ingestion" in d for d in whole.did)


def test_a_service_that_refuses_to_start_says_why(st, whole, monkeypatch, capfd):
    monkeypatch.setattr(st, "answer", lambda url: "CHAT will not start: BEARER_TOKEN is not set in .env.")
    assert st.main([]) == 1
    assert "BEARER_TOKEN is not set" in capfd.readouterr().err
    assert not any(d[0] == "browser" for d in whole.did)


def test_claude_code_and_scripts_are_refused(st, whole, monkeypatch, capfd):
    monkeypatch.setenv("CLAUDECODE", "1")
    assert st.main([]) == 2
    monkeypatch.delenv("CLAUDECODE")
    monkeypatch.setattr(st.sys, "stdin", type("Pipe", (), {"isatty": staticmethod(lambda: False)})())
    assert st.main([]) == 2
    assert whole.did == [] and not whole.env.exists()
    assert "Run this yourself" in capfd.readouterr().err


def _denied(command: str) -> bool:
    """As Claude Code reads the rules: each part of a compound command on its own,
    `*` standing for any text."""
    rules = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["deny"]
    patterns = [re.escape(r[5:-1]).replace(r"\*", ".*") for r in rules if r.startswith("Bash(")]
    parts = [p.strip() for p in re.split(r"&&|\|\||[;|\n]", command)]
    return any(re.fullmatch(p, part, flags=re.S) for p in patterns for part in parts)


@pytest.mark.parametrize("command", [
    "python3 scripts/setup.py", "python scripts/setup.py --chat-only", "python3.12 -u scripts/setup.py",
    "python scripts\\setup.py", "py scripts\\setup.py", "/usr/bin/python3 scripts/setup.py", "uv run scripts/setup.py",
    "uv run python scripts/setup.py", "python3 -m scripts.setup", "uv run python -m scripts.setup",
    "./scripts/setup.py", "scripts/setup.py", "/Users/me/yegi/scripts/setup.py", "~/yegi/scripts/setup.py",
    "bash scripts/setup.py", "bash -c 'python3 scripts/setup.py'", "sh scripts/setup.py", "env -u X python3 scripts/setup.py",
    "EDITOR=true python3 scripts/setup.py", "nohup python3 scripts/setup.py", "cd scripts && python3 setup.py",
    "cd scripts; ./setup.py", "docker run --rm -v .:/w -w /w python:3.12-slim python scripts/setup.py"])
def test_claude_code_may_not_run_it(command):
    assert _denied(command)


@pytest.mark.parametrize("command", [
    "git add scripts/setup.py", "git add README.md scripts/setup.py backend/app/main.py", "git diff scripts/setup.py",
    "git commit -m 'Fix scripts/setup.py'", "cat scripts/setup.py", "sed -n 1,40p scripts/setup.py",
    "grep -n python3 scripts/setup.py", "python -m pytest backend/tests/unit/test_setup_command.py"])
def test_claude_code_may_read_and_stage_it(command):
    assert not _denied(command)


def test_claude_code_may_edit_it():
    rules = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["deny"]
    assert not [r for r in rules if not r.startswith("Bash(") and "setup" in r]


def test_it_runs_on_the_python_a_mac_comes_with():
    """Python 3.9, standard library only."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"), feature_version=(3, 9))
    used = {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    used |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert used <= set(sys.stdlib_module_names)

#!/usr/bin/env python3
"""Set YEGI up on this computer, in one command that you run yourself:

    python3 scripts/setup.py                (Windows: python scripts\\setup.py)
    python3 scripts/setup.py --chat-only    a small computer: questions only

It needs Docker and Python 3.9 or newer, and installs nothing. In order:

1. Docker is running, and no other YEGI (or other program) uses the ports.
2. .env is made from .env.example, with a fresh BEARER_TOKEN.
3. You name your documents folder.
4. .env opens in your editor at OPENAI_API_KEY; you paste the key and save.
5. The images are built, the key is checked with OpenAI's free model list, the
   stack starts, and the browser opens.

Run it again at any time: it keeps what is already set.

Keys: this program never shows, logs or keeps one, and does not look at the key
you pasted. Only the key check inside the container uses it. Of the settings in
.env it takes in only those in READABLE below. Claude Code may not run it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
KEY = "OPENAI_API_KEY"
PORTS = {"ui": ("YEGI_UI_PORT", 8080), "chat": ("YEGI_CHAT_PORT", 8000),
         "ingestion": ("YEGI_INGESTION_PORT", 8100), "postgres": ("YEGI_POSTGRES_PORT", 5432)}
# The only settings of .env this program takes in. Never a key, token, password or address.
READABLE = frozenset({"YEGI_DOCUMENTS", "COMPOSE_PROJECT_NAME", *(name for name, _ in PORTS.values())})
START_WAIT_S = 240.0


class Stop(Exception):
    """Setup cannot go on; the message says why and what to do."""


def say(text: str = "") -> None:
    print(text, flush=True)


def ask(question: str) -> str:
    return input(question).strip()


# --- .env ------------------------------------------------------------------------

def _name(line: bytes) -> str:
    """The setting a line of .env sets ("" for a comment); its value is not looked at."""
    head = line.split(b"=", 1)[0].strip() if b"=" in line else b""
    text = head.decode("utf-8", "replace")
    return text if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text) else ""


def readable_settings(env: Path) -> Dict[str, str]:
    """The settings in READABLE, from .env and then this terminal (as Docker Compose does)."""
    found: Dict[str, str] = {}
    if env.is_file():
        for line in env.read_bytes().splitlines():
            if (name := _name(line)) in READABLE:
                value = line.split(b"=", 1)[1].decode("utf-8", "replace").strip()
                if value[:1] in ("'", '"') and value[-1:] == value[:1] and len(value) > 1:
                    value = value[1:-1]
                found[name] = value
    found.update({n: os.environ[n] for n in READABLE if os.environ.get(n)})
    return found


def line_of(env: Path, name: str) -> int:
    """The line that sets `name`, counted from 1 (1 when there is none)."""
    for number, line in enumerate(env.read_bytes().splitlines(), 1):
        if _name(line) == name:
            return number
    return 1


def set_line(env: Path, name: str, value: str) -> None:
    """Write one setting; every other byte of the file stays as it is."""
    data = env.read_bytes()
    end = b"\r\n" if b"\r\n" in data else b"\n"
    new = "{}={}".format(name, value).encode("utf-8")
    lines = data.splitlines(keepends=True)
    at = [i for i, line in enumerate(lines) if _name(line) == name]
    if at:
        old = lines[at[-1]]
        lines[at[-1]] = new + old[len(old.rstrip(b"\r\n")):]
    else:
        if lines and not lines[-1].endswith((b"\n", b"\r")):
            lines[-1] += end
        lines.append(new + end)
    env.write_bytes(b"".join(lines))


def make_env(root: Path) -> str:
    """.env from the example, with a good token. Says what was done, never the token."""
    spec = importlib.util.spec_from_file_location("yegi_new_token", root / "scripts" / "new_token.py")
    if spec is None or spec.loader is None:
        raise Stop("scripts/new_token.py is missing: is this a complete clone?")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.write_token(root / ".env"))


# --- the documents folder ----------------------------------------------------------

def folder_from(typed: str, windows: bool = os.name == "nt") -> Path:
    """The folder someone typed, pasted or dragged into the terminal."""
    text = typed.strip()
    if text[:1] in ("'", '"') and text[-1:] == text[:1] and len(text) > 1:
        text = text[1:-1]
    path = Path(text).expanduser()
    if not windows and not path.exists() and "\\" in text:  # dragged in: "My\ documents"
        path = Path(re.sub(r"\\(.)", r"\1", text)).expanduser()
    return path


def env_value(folder: Path) -> str:
    """The folder as .env takes it: forward slashes, quoted when needed."""
    text = folder.as_posix()
    rest = text[2:] if re.match(r"[A-Za-z]:/", text) else text
    if any(c in rest for c in ":'\n\r"):
        raise ValueError("Docker cannot attach a folder with ':' or a quote (') in its path. Rename it, or choose another.")
    return text if re.fullmatch(r"[\w./:@+-]+", text) else "'{}'".format(text)


def choose_documents(env: Path, now: str) -> None:
    say("\nYour documents folder (PDF and text files; data tables can be in a subfolder).")
    say("YEGI only reads it: nothing in it is changed.")
    current = now or "./source_documents"
    while True:
        typed = ask("Folder [Enter keeps {}]: ".format(current))
        if not typed:
            folder = Path(current).expanduser()
            if (folder if folder.is_absolute() else ROOT / folder).is_dir():
                return
            say("There is no folder {}.".format(current))
            continue
        folder = folder_from(typed)
        if not folder.is_dir():
            say("There is no folder {}.".format(folder))
            continue
        try:
            value = env_value(folder.resolve())
        except ValueError as exc:
            say(str(exc))
            continue
        set_line(env, "YEGI_DOCUMENTS", value)
        say("Documents folder: {}".format(folder.resolve()))
        return


# --- the editor ----------------------------------------------------------------------

class Editor(NamedTuple):
    command: List[str]
    in_terminal: bool  # it takes over this terminal until it is closed
    at_line: bool      # it opens at the key's line


def editor_for(env: Path, line: int, platform: str = sys.platform, which=shutil.which) -> Optional[Editor]:
    """Your editor: $VISUAL or $EDITOR, else VS Code, else the system's text editor."""
    chosen = os.environ.get("VISUAL") or os.environ.get("EDITOR") or ""
    words = shlex.split(chosen, posix=platform != "win32") if chosen else []
    words = [w.strip('"') for w in words]
    if not words and which("code"):
        words = [str(which("code"))]
    if words:
        name = re.split(r"[\\/]", words[0])[-1].lower()
        name = re.sub(r"\.(exe|cmd|bat)$", "", name)
        if name in ("code", "code-insiders", "codium", "cursor", "windsurf"):
            return Editor([*words, "-g", "{}:{}".format(env, line)], False, True)
        if name in ("subl", "zed"):
            return Editor([*words, "{}:{}".format(env, line)], False, True)
        if name in ("vi", "vim", "nvim", "nano", "pico", "emacs", "micro"):
            return Editor([*words, "+{}".format(line), str(env)], True, True)
        return Editor([*words, str(env)], False, False)
    if platform == "darwin":
        return Editor(["open", "-t", str(env)], False, False)
    if platform == "win32":
        return Editor(["notepad", str(env)], False, False)
    if which("nano"):
        return Editor(["nano", "+{}".format(line), str(env)], True, True)
    return Editor(["xdg-open", str(env)], False, False) if which("xdg-open") else None


def edit_key(env: Path) -> None:
    """Open .env at the key and wait. What was typed there is not looked at."""
    line = line_of(env, KEY)
    editor = editor_for(env, line, which=shutil.which)
    say("\nPaste your OpenAI key right after {}= (line {} of .env), then save the file.".format(KEY, line))
    say("Make a key at https://platform.openai.com/api-keys. Never paste it into this terminal.")
    if editor and editor.in_terminal:
        ask("Press Enter to open {}. ".format(editor.command[0]))
    try:
        if editor is None:
            say("Open this file in your editor: {}".format(env))
        elif editor.in_terminal:
            subprocess.run(editor.command, check=False)
        else:
            subprocess.Popen(editor.command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not editor.at_line:
                say("Your editor opens the file at the top: go to line {}, or search for {}.".format(line, KEY))
    except OSError:
        say("The editor did not open. Open this file yourself: {}".format(env))
    ask("Press Enter here when the key is saved in .env. ")


# --- Docker --------------------------------------------------------------------------

def docker(*args: str, capture: bool = False) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(["docker", *args], cwd=str(ROOT), text=True, check=False, encoding="utf-8", errors="replace",
                          stdout=subprocess.PIPE if capture else None, stderr=subprocess.PIPE if capture else None)


def check_docker() -> None:
    if not shutil.which("docker"):
        raise Stop("Docker is not installed. Install Docker Desktop (macOS, Windows) or Docker Engine with the compose "
                   "plugin (Linux), start it, and run this again.")
    if docker("compose", "version", capture=True).returncode:
        raise Stop("`docker compose` does not work here. Update Docker (it needs the compose plugin) and run this again.")
    if docker("info", capture=True).returncode:
        raise Stop("Docker is installed but not running. Start it (Docker Desktop, or the docker service), wait until it "
                   "is ready, and run this again.")


class Container(NamedTuple):
    name: str
    image: str
    running: bool
    ports: List[int]
    project: str
    folder: str


_FORMAT = ("{{.Names}}\t{{.Image}}\t{{.State}}\t{{.Ports}}\t{{.Label \"com.docker.compose.project\"}}\t"
           "{{.Label \"com.docker.compose.project.working_dir\"}}")


def containers() -> List[Container]:
    done = docker("ps", "-a", "--format", _FORMAT, capture=True)
    if done.returncode:
        raise Stop("`docker ps` failed: {}".format((done.stderr or "").strip()[-300:]))
    out = []
    for row in (done.stdout or "").splitlines():
        cells = row.split("\t")
        if len(cells) == 6:
            ports = [int(p) for p in re.findall(r":(\d+)->", cells[3])]
            out.append(Container(cells[0], cells[1], cells[2] == "running", ports, cells[4], cells[5]))
    return out


def project_name(settings: Dict[str, str], root: Path) -> str:
    """The name Docker Compose gives this folder's stack."""
    name = settings.get("COMPOSE_PROJECT_NAME") or root.resolve().name
    return re.sub(r"[^a-z0-9_-]", "", name.lower()).lstrip("_-")


def _same(a: str, b: Path) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(str(b)))
    except OSError:
        return False


def taken(port: int) -> bool:
    """Does anything on this computer answer on this port?"""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def check_ports(settings: Dict[str, str], services: List[str], found: List[Container], root: Path = ROOT,
                busy=taken) -> None:
    """Stop when another YEGI stack, or another program, is in the way of this one."""
    mine = project_name(settings, root)
    for c in found:
        # Two clones in folders of the same name are one stack to Docker: starting
        # this one would replace the other's containers and use its data.
        if c.project == mine and c.folder and not _same(c.folder, root) and Path(c.folder).is_dir():
            raise Stop("Another clone already uses the stack name \"{0}\":\n  {1}\nDocker would mix the two: this clone "
                       "would take over its containers and data.\nGive this clone its own name: add the line\n"
                       "  COMPOSE_PROJECT_NAME={0}-2\nto .env here (copy .env.example to .env first if there is none), "
                       "and run this again.".format(mine, c.folder))
    yegi = {c.project for c in found if c.project and re.match(r"(?:.*/)?yegi-(?:chat|ui|ingestion)\b", c.image)}
    others: Dict[str, List[str]] = {}
    folders: Dict[str, str] = {}
    problems: List[str] = []
    for service in services:
        name, default = PORTS[service]
        text = settings.get(name) or str(default)
        if not text.isdigit() or not 0 < int(text) < 65536:
            raise Stop("{} in .env is not a port number.".format(name))
        port = int(text)
        holder = next((c for c in found if c.running and port in c.ports), None)
        if holder and holder.project and (holder.project == mine or _same(holder.folder, root)):
            continue  # this clone's own stack
        if holder and holder.project in yegi:
            others.setdefault(holder.project, []).append("{} ({})".format(port, service))
            folders[holder.project] = holder.folder
        elif holder:
            problems.append("Port {} ({}) is used by the Docker container {}. Stop it with `docker stop {}`, or set {} "
                            "to a free port in .env.".format(port, service, holder.name, holder.name, name))
        elif busy(port):
            problems.append("Port {} ({}) is used by another program on this computer. Close it, or set {} to a free "
                            "port in .env.".format(port, service, name))
    for project, ports in others.items():
        problems.insert(0, "Another YEGI stack is already using port{} {}:\n  {}\nOnly one can use them at a time. Stop that "
                           "one (its data is kept):\n  docker compose -p {} stop\nor give this clone other ports in .env "
                           "({}).".format("s" if len(ports) > 1 else "", ", ".join(ports), folders[project], project,
                                          ", ".join(PORTS[s][0] for s in services)))
    if problems:
        raise Stop("\n\n".join(problems) + "\n\nThen run this again. Nothing was started.")


# --- the key check, the start and the browser -----------------------------------------

def build(services: List[str]) -> None:
    say("\nBuilding YEGI (the first time takes several minutes)...")
    if docker("compose", "build", *services).returncode:
        raise Stop("The build failed; the reason is above. Nothing was started.")


def key_works(service: str) -> bool:
    """The free check, in a container that ends at once. It prints a status, never a key."""
    return docker("compose", "run", "--rm", "--no-deps", "-T", service, "python", "-m",
                  "backend.app.services.key_check").returncode == 0


def check_key(env: Path, service: str) -> None:
    say("\nChecking the key (free: the provider's list of models)...")
    while not key_works(service):
        say("\nWithout a working key YEGI starts, but it cannot answer questions or build a graph.")
        if ask("Open .env again to correct it? [Y/n] ").lower() in ("n", "no"):
            say("Going on. After correcting .env, run `docker compose up -d`.")
            return
        edit_key(env)
        say("\nChecking again...")


def answer(url: str) -> str:
    """"ok", the reason a service gives for not starting, or "" (no answer yet)."""
    try:
        with urllib.request.urlopen(url, timeout=5) as reply:
            return "ok" if reply.status == 200 else ""
    except urllib.error.HTTPError as exc:
        try:
            return str(json.loads(exc.read().decode("utf-8")).get("detail") or "")
        except (ValueError, AttributeError):
            return ""
    except (OSError, ValueError):
        return ""


def start(settings: Dict[str, str], services: List[str]) -> str:
    """Start the stack, wait until it answers, and give the browser's address."""
    say("\nStarting...")
    if docker("compose", "up", "-d", *services).returncode:
        raise Stop("The stack did not start; the reason is above. `docker compose ps` shows what runs.")
    base = {s: "http://localhost:{}".format(settings.get(PORTS[s][0]) or PORTS[s][1]) for s in services}
    until = time.monotonic() + START_WAIT_S
    for service in services:
        url = base[service] + ("/" if service == "ui" else "/health")
        while (said := answer(url)) != "ok":
            if said:
                raise Stop(said)
            if time.monotonic() > until:
                raise Stop("{} does not answer yet. See why with `docker compose logs {}`.".format(
                    service.upper(), service))
            time.sleep(1.5)
    return base["ui"]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Set YEGI up on this computer (run it yourself, in a terminal).")
    parser.add_argument("--chat-only", action="store_true",
                        help="Only CHAT and its database, for a small computer: questions, no graph building.")
    args = parser.parse_args(argv)
    if os.environ.get("CLAUDECODE") or not sys.stdin.isatty():
        print("Run this yourself, in your own terminal window: it asks you for a folder and opens .env, where your keys "
              "are.", file=sys.stderr)
        return 2
    env = ROOT / ".env"
    services = ["chat", "ui"] if args.chat_only else ["chat", "ingestion", "ui"]
    try:
        check_docker()
        check_ports(readable_settings(env), ["postgres", *services], containers())
        first = not env.is_file()
        say(make_env(ROOT))
        if not args.chat_only:
            choose_documents(env, readable_settings(env).get("YEGI_DOCUMENTS", ""))
        if first or ask("\nOpen .env to paste or change the OpenAI key? [y/N] ").lower() in ("y", "yes"):
            edit_key(env)
        settings = readable_settings(env)
        check_ports(settings, ["postgres", *services], containers())  # .env may have changed since
        build(services)
        check_key(env, "chat" if args.chat_only else "ingestion")
        url = start(settings, services)
    except Stop as stop:
        print("\n{}".format(stop), file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Run this again to go on.", file=sys.stderr)
        return 130
    say("\nYEGI is running: {}".format(url))
    say("The browser asks for the shared token: copy the value of BEARER_TOKEN from .env (line {}).".format(
        line_of(env, "BEARER_TOKEN")))
    say("Stop it with `docker compose stop`; start it again with `docker compose up -d`.")
    webbrowser.open(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

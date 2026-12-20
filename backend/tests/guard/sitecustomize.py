"""Keeps tests away from paid services and from the real .env.

Python loads a module of this name at start-up. conftest.py loads it for the
test process and puts this folder on PYTHONPATH, so every Python program a test
starts has it too. It stops, before anything is sent,

* a connection or a name lookup for any host but this computer, and
* opening the repository's own .env.

`Blocked` is not an `Exception`: the code under test cannot retry it or carry on
without it. Each attempt is also written to YEGI_TEST_BLOCKED_LOG, and conftest
fails the test it happened in even if something swallowed the error.

It covers Python code. A test must not start curl, docker or another program
that connects by itself.
"""
import ipaddress
import os
import sys

REAL_ENV = os.path.normcase(os.path.realpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".env")))


class Blocked(BaseException):
    """A test tried to reach the network or to read the real .env."""


def _is_this_computer(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not host or host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(str(host).split("%")[0])
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _stop(what: str) -> None:
    log = os.environ.get("YEGI_TEST_BLOCKED_LOG")
    if log:
        fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        os.write(fd, (what + "\n").encode("utf-8", "replace"))
        os.close(fd)
    raise Blocked(f"blocked in tests: {what}")


def _hook(event: str, args: tuple) -> None:
    if event == "open":
        path = args[0]
        if isinstance(path, str | bytes) and os.fsdecode(path).endswith(".env"):
            if os.path.normcase(os.path.realpath(os.fsdecode(path))) == REAL_ENV:
                _stop("reading the real .env")
        return
    if not event.startswith("socket.") or os.environ.get("YEGI_TEST_NETWORK") == "allowed":
        return
    if event in ("socket.getaddrinfo", "socket.gethostbyname"):
        if not _is_this_computer(args[0]):
            _stop(f"looking up {os.fsdecode(args[0]) if isinstance(args[0], bytes) else args[0]}")
    elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        address = args[1]
        # Other address types (a Unix socket's path) stay on this computer.
        if isinstance(address, tuple) and not _is_this_computer(address[0]):
            _stop(f"connecting to {address[0]}:{address[1]}")


if os.environ.get("YEGI_TEST_BLOCKED_LOG") and not getattr(sys, "_yegi_guard", False):
    sys._yegi_guard = True
    sys.addaudithook(_hook)

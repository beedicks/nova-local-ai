"""Start NOVA automatically when you sign in to Windows.

Why not a Windows service (the v0.5 approach with NSSM)? Services run in a
separate, hidden session ("session 0") that has no access to your microphone
or speakers, so a voice assistant can't work there. v0.5's service kept
failing for exactly that reason.

Instead NOVA registers a Task Scheduler task that runs at log-on, inside your
own session, with your audio devices available.
"""

from __future__ import annotations

import subprocess
import sys

TASK_NAME = "NOVA Assistant"


def task_command(python_exe: str | None = None, extra_args: str = "") -> str:
    """The command the scheduled task runs: NOVA in its own minimized console."""
    # pythonw would hide the window entirely; a minimized console is kept so you
    # can see what NOVA is doing and close it if you need to.
    python_exe = python_exe or sys.executable
    args = f" {extra_args.strip()}" if extra_args.strip() else ""
    return f'cmd /c start "NOVA" /min "{python_exe}" -m nova{args}'


def install_args(python_exe: str | None = None, extra_args: str = "") -> list[str]:
    """schtasks arguments that create (or replace) the log-on task."""
    return [
        "schtasks", "/Create", "/F",          # /F replaces an existing task
        "/TN", TASK_NAME,
        "/SC", "ONLOGON",                     # run each time you sign in
        "/RL", "LIMITED",                     # normal user rights, no admin
        "/DELAY", "0000:30",                  # give Ollama 30 s to start first
        "/TR", task_command(python_exe, extra_args),
    ]


def remove_args() -> list[str]:
    """schtasks arguments that delete the log-on task."""
    return ["schtasks", "/Delete", "/F", "/TN", TASK_NAME]


def _run(args: list[str]) -> str:
    if sys.platform != "win32":
        raise RuntimeError("Start-at-log-on uses Windows Task Scheduler and only works on Windows.")
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def install(extra_args: str = "") -> str:
    """Register NOVA to start at log-on."""
    return _run(install_args(extra_args=extra_args))


def remove() -> str:
    """Stop NOVA from starting at log-on."""
    return _run(remove_args())

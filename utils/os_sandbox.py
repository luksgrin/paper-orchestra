# Copyright 2026 luksgrin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OS-level sandboxes around the figure-code child process.

``utils.plot_sandbox`` already runs model-written code in a separate process
with a scratch directory, an allowlisted environment, a timeout and resource
limits. This module adds a kernel-enforced layer on top, when available:

* macOS: ``sandbox-exec`` with a generated profile (``macos_profile``).
  Deprecated by Apple but present and working on current macOS; if Apple
  removes it, ``auto`` falls back to process-level isolation with a warning.
* Linux: ``bwrap`` (bubblewrap) when installed and usable (``bwrap_prefix``).
  Written from the bubblewrap documentation and covered by tests of the
  generated command line only: it has not been run.

Both deny network access, allow writes only to the scratch directory, and
allow reads only of the scratch directory, the Python installation the
pipeline runs from (interpreter, standard library, site-packages), the TeX
installation when LaTeX runs, and system libraries, fonts and time-zone
data. The rest of the file system, including the user's home directory
(``~/.ssh``, ``~/.config``, credential stores, the repository and its
``.env``, other projects), is not readable.

They do not protect against a kernel exploit or a bug in the sandbox itself,
and on macOS the child can still learn whether some paths exist (``stat`` of
the parent directories of the allowed paths).

Isolation levels (``[plotting] sandbox``): ``auto`` (default) uses the OS
sandbox when available, else the process-level one with a one-line warning;
``os`` requires the OS sandbox and fails otherwise; ``process`` never uses it.
"""

import os
import shutil
import subprocess
import sys
import threading
from typing import Iterable, List, Optional, Sequence, Tuple

ISOLATION_LEVELS = ("auto", "os", "process")
DEFAULT_ISOLATION = "auto"

SANDBOX_EXEC = "/usr/bin/sandbox-exec"

# Read-only system paths on macOS, each needed by the interpreter or LaTeX:
_MACOS_SYSTEM_READ = (
    # The OS itself: dyld shared cache, system frameworks, fonts.
    ("subpath", "/System"),
    # libc and other system libraries, the zoneinfo database, terminfo.
    ("subpath", "/usr/lib"),
    ("subpath", "/usr/share"),
    # Fonts installed for all users (matplotlib scans font directories).
    ("subpath", "/Library/Fonts"),
    # Local time zone (time.localtime): the symlink and its target.
    ("literal", "/private/etc/localtime"),
    ("subpath", "/private/var/db/timezone"),
    # Entropy and the null device.
    ("literal", "/dev/null"),
    ("literal", "/dev/urandom"),
    ("literal", "/dev/random"),
    # The root directory listing: the dynamic loader reads it at startup
    # (without it Python aborts before running any code).
    ("literal", "/"),
)

# Read-only system paths bound into the bwrap sandbox on Linux.
_LINUX_SYSTEM_RO = (
    "/usr",
    "/lib",
    "/lib64",
    "/lib32",
    "/bin",
    "/sbin",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
    "/etc/fonts",
    "/etc/texmf",
    "/etc/alternatives",
    "/var/lib/texmf",
)


class SandboxUnavailableError(RuntimeError):
    """``sandbox = "os"`` was requested but no OS sandbox can be used."""


# --- detection ------------------------------------------------------------------

_lock = threading.Lock()
_detected: Optional[Tuple[Optional[str], str]] = None
_warned = False


def _probe(argv: Sequence[str]) -> bool:
    try:
        return (
            subprocess.run(
                list(argv),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def detect_os_sandbox() -> Tuple[Optional[str], str]:
    """("sandbox-exec" | "bwrap" | None, reason). Probed once per process."""
    global _detected
    with _lock:
        if _detected is not None:
            return _detected
        if sys.platform == "darwin":
            if not os.path.exists(SANDBOX_EXEC):
                _detected = (None, f"{SANDBOX_EXEC} is not present")
            elif _probe(
                [SANDBOX_EXEC, "-p", "(version 1)(allow default)", "/usr/bin/true"]
            ):
                _detected = ("sandbox-exec", "sandbox-exec works")
            else:
                _detected = (
                    None,
                    "sandbox-exec fails here (for example when already "
                    "running inside another sandbox)",
                )
        elif sys.platform.startswith("linux"):
            bwrap = shutil.which("bwrap")
            if bwrap is None:
                _detected = (None, "bwrap (bubblewrap) is not installed")
            elif _probe([bwrap, "--unshare-all", "--ro-bind", "/", "/", "true"]):
                _detected = ("bwrap", "bwrap works")
            else:
                _detected = (
                    None,
                    "bwrap is installed but cannot create a sandbox (user "
                    "namespaces may be disabled)",
                )
        else:
            _detected = (None, f"no OS sandbox is supported on {sys.platform}")
        return _detected


def resolve_isolation(level: Optional[str]) -> str:
    """The isolation to use: "sandbox-exec", "bwrap" or "process"."""
    global _warned
    level = level or DEFAULT_ISOLATION
    if level not in ISOLATION_LEVELS:
        raise ValueError(
            f"Unknown sandbox level {level!r}; use one of {', '.join(ISOLATION_LEVELS)}."
        )
    if level == "process":
        return "process"
    kind, reason = detect_os_sandbox()
    if kind is not None:
        return kind
    if level == "os":
        raise SandboxUnavailableError(
            f'[plotting] sandbox = "os" needs an OS-level sandbox, but {reason}. '
            "Install bubblewrap (Linux), run where sandbox-exec works (macOS), "
            'or set sandbox = "auto" or "process".'
        )
    with _lock:
        if not _warned:
            _warned = True
            print(
                f"Warning: reduced isolation for figure code: {reason}, so it "
                "runs in a separate process only, with network access and read "
                "access to your files."
            )
    return "process"


# --- path sets ----------------------------------------------------------------------


def python_read_paths() -> List[str]:
    """The Python installation(s) the child interpreter loads code from."""
    paths = {
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
        os.path.dirname(os.path.realpath(sys.executable)),
    }
    out = []
    for p in sorted(paths):
        if p and os.path.isdir(p):
            out.append(os.path.realpath(p))
            if os.path.realpath(p) != os.path.abspath(p):
                out.append(os.path.abspath(p))
    return sorted(set(out))


def tex_read_paths(pdflatex: Optional[str]) -> List[str]:
    """The TeX installation behind ``pdflatex``: the directory holding its
    ``texmf-dist`` tree and siblings (``texmf-local``), e.g. /usr/local/texlive."""
    if not pdflatex:
        return []
    real = os.path.realpath(pdflatex)
    paths = {os.path.dirname(real), os.path.dirname(os.path.abspath(pdflatex))}
    d = os.path.dirname(real)
    while d and d != os.path.dirname(d):
        if os.path.isdir(os.path.join(d, "texmf-dist")):
            paths.add(os.path.dirname(d))  # e.g. /usr/local/texlive (all years)
            break
        d = os.path.dirname(d)
    return sorted(p for p in paths if os.path.isdir(p))


def _ancestors(path: str) -> List[str]:
    out = []
    d = os.path.dirname(path)
    while d and d != os.path.dirname(d):
        out.append(d)
        d = os.path.dirname(d)
    return out


def _quote(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


# --- macOS -------------------------------------------------------------------------------


def macos_profile(
    scratch: str, read_paths: Iterable[str], exec_paths: Iterable[str]
) -> str:
    """A sandbox-exec profile: deny everything, then allow what is listed."""
    scratch = os.path.realpath(scratch)
    read_paths = sorted(set(read_paths))
    reads = [f"({kind} {_quote(p)})" for kind, p in _MACOS_SYSTEM_READ]
    reads += [f"(subpath {_quote(p)})" for p in read_paths]
    reads.append(f"(subpath {_quote(scratch)})")
    # stat() of the directories above the allowed paths, needed to resolve
    # them; no listing and no contents.
    meta = sorted({a for p in [scratch, *read_paths] for a in _ancestors(p)})
    lines = [
        "(version 1)",
        "(deny default)",
        # Run the interpreter or pdflatex, and children of the same binaries.
        "(allow process-fork)",
        "(allow process-exec "
        + " ".join(f"(subpath {_quote(p)})" for p in sorted(set(exec_paths)))
        + ")",
        "(allow signal (target same-sandbox))",
        # Hardware and OS information (CPU count, page size) read by Python
        # and NumPy at startup.
        "(allow sysctl-read)",
        "(allow file-read* " + " ".join(reads) + ")",
        "(allow file-read-metadata "
        + " ".join(f"(literal {_quote(a)})" for a in meta)
        + ")",
        f'(allow file-write* (subpath {_quote(scratch)}) (literal "/dev/null"))',
        # Nothing else is allowed: no network, no IPC with system services,
        # no reads or writes elsewhere.
    ]
    return "\n".join(lines) + "\n"


# --- Linux ----------------------------------------------------------------------------------


def bwrap_prefix(
    scratch: str, read_paths: Iterable[str], bwrap: str = "bwrap"
) -> List[str]:
    """The bwrap command line that runs a program inside the sandbox.

    New namespaces for everything (no network: ``--unshare-all`` includes the
    network namespace), the system directories read-only, an empty tmpfs as
    /tmp and as the user's home directory, the Python and TeX installations
    read-only (also when they live under the home directory), and the
    scratch directory as the only writable path.
    """
    scratch = os.path.realpath(scratch)
    home = os.path.expanduser("~")
    argv = [
        bwrap,
        "--unshare-all",
        "--die-with-parent",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    for p in _LINUX_SYSTEM_RO:
        argv += ["--ro-bind-try", p, p]
    if home and home != "/":
        argv += ["--tmpfs", home]
    for p in sorted(set(read_paths)):
        argv += ["--ro-bind", p, p]
    argv += ["--bind", scratch, scratch, "--chdir", scratch]
    return argv


# --- wrapping ---------------------------------------------------------------------------


def wrap(
    argv: Sequence[str], kind: str, scratch: str, read_paths: Iterable[str]
) -> List[str]:
    """``argv`` run inside the OS sandbox ``kind`` ("process" = unchanged)."""
    read_paths = list(read_paths)
    if kind == "process":
        return list(argv)
    if kind == "sandbox-exec":
        profile = macos_profile(scratch, read_paths, exec_paths=read_paths)
        path = os.path.join(scratch, ".sandbox.sb")
        with open(path, "w", encoding="utf-8") as f:
            f.write(profile)
        return [SANDBOX_EXEC, "-f", path, *argv]
    if kind == "bwrap":
        bwrap = shutil.which("bwrap") or "bwrap"
        return [*bwrap_prefix(scratch, read_paths, bwrap), *argv]
    raise ValueError(f"Unknown sandbox kind {kind!r}")

"""External tools: finding Blender and running a script inside it.

Blender runs as a subprocess with its own bundled Python, so the builder's scene script imports nothing from this
package and the two sides talk only through files. A failed script must fail the stage: `--python-exit-code 1`
makes Blender return non-zero when the script raises (by default it exits 0), and the return code is checked.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

MIN_BLENDER = (4, 2)  # first LTS with the Python API and EEVEE Next / Cycles features the builder uses

CANDIDATES = {
    "Darwin": ["/Applications/Blender.app/Contents/MacOS/Blender"],
    "Windows": [
        str(p) for p in sorted(Path("C:/Program Files/Blender Foundation").glob("Blender*/blender.exe"), reverse=True)
    ],
    "Linux": ["/usr/bin/blender", "/snap/bin/blender", "/opt/blender/blender"],
}


class ToolMissing(RuntimeError):
    """a required external tool is not installed, or too old."""


class ToolFailed(RuntimeError):
    def __init__(self, what: str, code: int, tail: str):
        super().__init__(f"{what} exited with code {code}:\n{tail}")
        self.code, self.tail = code, tail


def find_blender() -> str | None:
    """path to the Blender executable, or None. DREAMS_BLENDER wins, then PATH, then the usual install places."""
    env = os.environ.get("DREAMS_BLENDER")
    if env:
        return env if Path(env).exists() else None
    for c in [shutil.which("blender"), *CANDIDATES.get(platform.system(), [])]:
        if c and Path(c).exists():
            return c
    return None


def blender_version(exe: str) -> tuple[int, int, int] | None:
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"Blender (\d+)\.(\d+)(?:\.(\d+))?", out)
    return (int(m[1]), int(m[2]), int(m[3] or 0)) if m else None


def require_blender() -> str:
    exe = find_blender()
    if not exe:
        raise ToolMissing("Blender not found: install Blender 4.2 or newer, or set DREAMS_BLENDER to its executable")
    v = blender_version(exe)
    if v is None or v[:2] < MIN_BLENDER:
        found = ".".join(map(str, v)) if v else "unknown"
        raise ToolMissing(
            f"Blender {found} at {exe} is too old or did not start; need {MIN_BLENDER[0]}.{MIN_BLENDER[1]} or newer"
        )
    return exe


def run_blender(
    script: str | Path,
    args: tuple[str, ...] | list[str] = (),
    *,
    blend: str | Path | None = None,
    timeout: float = 1800,
    log: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """run a Python script inside Blender in the background; raises ToolFailed when the script fails.

    blender -b [blend] --factory-startup --python-exit-code 1 -P script -- args...
    The full output goes to `log` when given (build/blender.log), so a failure can be read without a rerun.
    """
    exe = require_blender()
    cmd = [
        exe,
        "-b",
        *([str(blend)] if blend else []),
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(script),
        "--",
        *map(str, args),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"$ {' '.join(cmd)}\n\n{p.stdout}\n--- stderr ---\n{p.stderr}", encoding="utf-8")
    if p.returncode != 0:
        tail = "\n".join((p.stdout + "\n" + p.stderr).strip().splitlines()[-25:])
        raise ToolFailed(f"Blender ({Path(script).name})", p.returncode, tail)
    return p

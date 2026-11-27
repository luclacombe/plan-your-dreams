"""Find and run external tools (Blender)."""
import os
import platform
import shutil
import subprocess
from pathlib import Path

CANDIDATES = {
    "Darwin": ["/Applications/Blender.app/Contents/MacOS/Blender"],
    "Windows": [str(p) for p in sorted(Path("C:/Program Files/Blender Foundation").glob("Blender*/blender.exe"),
                                        reverse=True)],
    "Linux": ["/usr/bin/blender", "/snap/bin/blender", "/opt/blender/blender"],
}


def find_blender():
    """path to the Blender executable, or None. PYD_BLENDER wins, then PATH, then the usual install places."""
    env = os.environ.get("PYD_BLENDER")
    if env:
        return env if Path(env).exists() else None
    for c in [shutil.which("blender"), *CANDIDATES.get(platform.system(), [])]:
        if c and Path(c).exists():
            return c
    return None


def run_blender(script, args=(), timeout=1800, blend=None):
    """run a Python script inside Blender in the background: blender -b [blend] -P script -- args..."""
    exe = find_blender()
    if not exe:
        raise RuntimeError("Blender not found: install Blender or set PYD_BLENDER to its executable")
    cmd = [exe, "-b", *([str(blend)] if blend else []), "--factory-startup", "-P", str(script), "--", *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

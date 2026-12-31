"""Which code is running: git commit and library versions, for provenance.

On a server the deploy script writes a build file (no .git there) and points
``SANDCASTLES_BUILD_FILE`` at it; in a checkout we ask git directly.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@cache
def build_info() -> dict:
    """{commit, commit_short, dirty, commit_time, branch, deployed_at, version, source}."""
    info: dict = {"version": _version("sandcastles")}
    path = os.environ.get("SANDCASTLES_BUILD_FILE")
    if path and Path(path).is_file():
        info.update(json.loads(Path(path).read_text()))
        info["source"] = "build-file"
    elif commit := _git("rev-parse", "HEAD"):
        info.update(
            commit=commit,
            dirty=bool(_git("status", "--porcelain", "--untracked-files=no")),
            commit_time=_git("show", "-s", "--format=%cI", "HEAD"),
            branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
            source="git",
        )
    else:
        info.update(commit=None, source="unknown")
    if info.get("commit"):
        info["commit_short"] = info["commit"][:7] + ("-dirty" if info.get("dirty") else "")
    return info


def _version(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


@cache
def runtime_info() -> dict:
    import cv2
    import numpy

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "numpy": numpy.__version__,
        "pillow": _version("pillow"),
        "fastapi": _version("fastapi"),
    }

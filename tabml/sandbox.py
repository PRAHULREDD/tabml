"""Run agent training trials in a child process with limits.

local: subprocess with rlimits (memory, cpu, file size) on Linux/macOS, clean env, cwd=out_dir.
On Windows only the wall-clock timeout applies. There is NO network or filesystem isolation: the worker only
ever runs tabml.worker on a validated declarative spec, never model-written code.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

try:  # Unix only. On Windows local mode has a wall-clock timeout but no memory/CPU/file limits.
    import resource
except ImportError:
    resource = None


@dataclass
class Limits:
    seconds: int = 300
    memory_mb: int = 2048
    cpus: float = 2.0
    pids: int = 256
    file_mb: int = 512


@dataclass
class Result:
    ok: bool
    mode: str
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def error(self) -> str:
        if self.timed_out:
            return "timeout"
        tail = (self.stderr or self.stdout).strip().splitlines()[-6:]
        return " | ".join(tail)[-600:] or f"exit code {self.returncode}"


def local_note() -> str:
    return ("local sandbox: rlimits only (memory, cpu, file size), no network/filesystem isolation" if resource
            else "local sandbox on Windows: wall-clock timeout ONLY, no memory/cpu/file limits, no isolation")


def run(args: list[str], in_dir: Path, out_dir: Path, limits: Limits | None = None) -> Result:
    """args: arguments after `python`, e.g. ['-m','tabml.worker','/in','/out']. Paths given as /in and /out."""
    in_dir, out_dir = Path(in_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return _local(args, in_dir, out_dir, limits or Limits())


def _local(args, in_dir, out_dir, lim: Limits) -> Result:
    def limit():  # runs in the child before exec
        mem = lim.memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CPU, (lim.seconds, lim.seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim.file_mb * 1024 * 1024,) * 2)
        os.setsid()

    def sub_path(a: str) -> str:
        for virt, real in (("/in", in_dir), ("/out", out_dir)):
            if a == virt or a.startswith(virt + "/"):
                return str(real) + a[len(virt):]
        return a

    sub = [sub_path(a) for a in args]
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(out_dir), "OMP_NUM_THREADS": "1", "PYTHONPATH": os.pathsep.join(sys.path)}
    for k in ("SYSTEMROOT", "TEMP", "TMP"):  # Windows python will not start without these
        if k in os.environ:
            env[k] = os.environ[k]
    try:
        p = subprocess.run([sys.executable, *sub], capture_output=True, text=True, timeout=lim.seconds + 5, cwd=out_dir, env=env,
                           **({"preexec_fn": limit} if resource else {}))
        return Result(p.returncode == 0, "local", p.returncode, p.stdout, p.stderr)
    except subprocess.TimeoutExpired:
        return Result(False, "local", None, "", "", timed_out=True)

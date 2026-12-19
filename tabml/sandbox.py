"""Run untrusted-ish work in isolation.

docker: no network, read-only root fs, dropped caps, memory/cpu/pids limits, input mounted read-only,
        only out_dir writable, hard wall-clock kill.
local : subprocess with rlimits (memory, cpu, file size), clean env, cwd=out_dir. NO network or filesystem
        isolation. Fallback for machines without Docker. Clearly labelled in trace.jsonl.
Mode: TABML_SANDBOX=docker|local|auto (auto = docker if the daemon answers and the image exists).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

try:  # Unix only. On Windows local mode has a wall-clock timeout but no memory/CPU/file limits.
    import resource
except ImportError:
    resource = None

IMAGE = os.environ.get("TABML_SANDBOX_IMAGE", "tabml-sandbox")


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
            else "local sandbox on Windows: wall-clock timeout ONLY, no memory/cpu/file limits, no isolation. Use Docker mode for untrusted work")


def docker_ready() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=10)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def resolve_mode(mode: str | None = None) -> str:
    mode = (mode or os.environ.get("TABML_SANDBOX", "auto")).lower()
    if mode == "auto":
        return "docker" if docker_ready() else "local"
    if mode not in ("docker", "local"):
        raise ValueError("sandbox must be docker, local or auto")
    return mode


def run(args: list[str], in_dir: Path, out_dir: Path, limits: Limits | None = None, mode: str | None = None) -> Result:
    """args: arguments after `python`, e.g. ['-m','tabml.worker','/in','/out']. Paths given as /in and /out."""
    limits, mode = limits or Limits(), resolve_mode(mode)
    in_dir, out_dir = Path(in_dir).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return _docker(args, in_dir, out_dir, limits) if mode == "docker" else _local(args, in_dir, out_dir, limits)


def _docker(args, in_dir, out_dir, lim: Limits) -> Result:
    name = f"tabml-{uuid.uuid4().hex[:10]}"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,size=256m",
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
           "--memory", f"{lim.memory_mb}m", "--memory-swap", f"{lim.memory_mb}m", "--cpus", str(lim.cpus), "--pids-limit", str(lim.pids),
           "-v", f"{in_dir}:/in:ro", "-v", f"{out_dir}:/out:rw", "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1",
           IMAGE, "python", *args]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=lim.seconds + 15)
        return Result(p.returncode == 0, "docker", p.returncode, p.stdout, p.stderr)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return Result(False, "docker", None, "", "", timed_out=True)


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

"""Where untrusted C++ is compiled and executed.

Every g++ / test binary / addr2line call in dpgen goes through `run()`, which delegates to the
sandbox that is active in the current context:

* LocalSandbox   (default): plain subprocess. For the notebook / CLI, where the user runs their own code
                 on their own machine. Never used by the web worker.
* DockerSandbox: one throw-away container per analysis job, created from a minimal image with g++ and
                 binutils only. No network, read-only root file system, all capabilities dropped,
                 no-new-privileges, unprivileged user (65534), CPU / memory / PID limits, and a wall-clock
                 timeout per command. Only the job's working directory is writable (a bind mount or named
                 volume shared with the worker), so the code never sees the host or the worker's files.

    with sandbox.use(DockerSandbox(image="algogen-sandbox", jobs_root="/data/jobs", mount_source="algogen_jobs")):
        pipeline.run(...)
"""
import contextlib
import contextvars
import logging
import os
import shlex
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

log = logging.getLogger("dpgen.sandbox")

# SIGKILL every process except PID 1 (the idle keeper) and this shell; repeat while a fork bomb is still
# spawning children; exit 1 if the container cannot be emptied (it is then recycled). When idle the count is 5:
# PID 1, this shell, the $(...) subshell, ls and wc
CLEANUP = ("for i in 1 2 3 4 5 6 7 8 9 10; do kill -9 -1 2>/dev/null; "
           "n=$(ls -d /proc/[0-9]* | wc -l); [ \"$n\" -le 5 ] && exit 0; sleep 0.2; done; exit 1")


@dataclass
class Result:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class SandboxError(RuntimeError):
    """The sandbox itself failed (not the user's program)."""


def _make_accessible(p: Path, bits: int) -> None:
    """Add permission bits to a job file or directory we own. Files created inside the sandbox belong to
    its user and are already readable, so they are left alone (and chmod would not be permitted)."""
    st = os.stat(p)
    if st.st_mode & bits == bits:
        return
    try:
        os.chmod(p, st.st_mode | bits)
    except PermissionError:
        if st.st_uid == os.getuid():
            raise


class LocalSandbox:
    name = "local"

    # resource limits for the compiler and the user's program (POSIX only; ignored on Windows)
    MEMORY_BYTES = 2 * 1024 ** 3
    FILE_BYTES = 256 * 1024 ** 2

    @classmethod
    def _limits(cls):
        try:
            import resource
        except ImportError:          # Windows
            return None

        def apply():
            for lim, val in ((resource.RLIMIT_AS, cls.MEMORY_BYTES), (resource.RLIMIT_FSIZE, cls.FILE_BYTES)):
                try:
                    resource.setrlimit(lim, (val, val))
                except (ValueError, OSError):
                    pass
            os.setsid()              # own process group, so a timeout kills every child
        return apply

    def run(self, argv: Sequence[str], cwd: Path, timeout: Optional[float] = None) -> Result:
        try:
            r = subprocess.run(list(argv), cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
                               errors="replace", preexec_fn=self._limits())
            return Result(r.returncode, r.stdout, r.stderr)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return Result(-9, out, "", timed_out=True)

    def close(self) -> None:
        pass


class DockerSandbox:
    """A per-job container; commands run with `docker exec` (about 0.1 s each instead of ~1 s per `docker run`)."""
    name = "docker"

    def __init__(self, image: str, jobs_root: str, mount_source: Optional[str] = None, cpus: float = 1.0,
                 memory: str = "1g", pids: int = 128, tmp_size: str = "256m", docker: str = "docker",
                 runtime: Optional[str] = None):
        self.image, self.jobs_root = image, Path(jobs_root).resolve()
        self.mount_source = mount_source or str(self.jobs_root)    # host path or named volume
        self.cpus, self.memory, self.pids, self.tmp_size, self.docker = cpus, memory, pids, tmp_size, docker
        self.runtime = runtime                     # e.g. "runsc" (gVisor) for kernel-level isolation
        self.container: Optional[str] = None

    # -- lifecycle
    def start(self) -> None:
        name = f"algogen-sbx-{uuid.uuid4().hex[:12]}"
        cmd = [self.docker, "run", "-d", "--rm", "--name", name,
               "--network", "none", "--read-only", "--tmpfs", f"/tmp:rw,size={self.tmp_size}",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
               "--cpus", str(self.cpus), "--memory", self.memory, "--memory-swap", self.memory,
               "--pids-limit", str(self.pids), "--ulimit", "fsize=268435456:268435456",
               "--mount", f"type={'volume' if '/' not in self.mount_source else 'bind'},"
                          f"src={self.mount_source},dst=/jobs",
               "--env", "HOME=/tmp"] + (["--runtime", self.runtime] if self.runtime else []) + [
               self.image, "sleep", "infinity"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SandboxError(f"could not start the sandbox container: {r.stderr.strip()[-500:]}")
        self.container = name
        log.info("sandbox container %s started (image %s)", name, self.image)

    def close(self) -> None:
        if self.container:
            subprocess.run([self.docker, "rm", "-f", self.container], capture_output=True)
            log.info("sandbox container %s removed", self.container)
            self.container = None

    # -- paths
    def _inside(self, p: str) -> str:
        try:
            rel = Path(p).resolve().relative_to(self.jobs_root)
        except ValueError:
            return p
        return str(Path("/jobs") / rel)

    def run(self, argv: Sequence[str], cwd: Path, timeout: Optional[float] = None) -> Result:
        if self.container is None:
            self.start()
        cwd = Path(cwd).resolve()
        if not str(cwd).startswith(str(self.jobs_root)):
            raise SandboxError("sandbox working directory must be inside the jobs root")
        r = self._exec(argv, cwd, timeout)
        if r is None:                       # the container could not start the command: recycle once
            self.close()
            self.start()
            r = self._exec(argv, cwd, timeout)
            if r is None:
                raise SandboxError("the sandbox could not run the command")
        return r

    def _exec(self, argv: Sequence[str], cwd: Path, timeout: Optional[float]) -> Optional[Result]:
        if not str(cwd).startswith(str(self.jobs_root)):
            raise SandboxError("sandbox working directory must be inside the jobs root")
        _make_accessible(cwd, 0o777)         # the sandbox user (65534) writes binaries / logs here
        for a in argv:                        # and must be able to read the job files it is given
            if a.startswith("/") and os.path.isfile(a) and str(Path(a).resolve()).startswith(str(self.jobs_root)):
                _make_accessible(Path(a), 0o444)
        for f in cwd.iterdir():
            if f.is_file():
                _make_accessible(f, 0o444)
        args = [self._inside(a) if a.startswith("/") else a for a in argv]
        t = timeout or 120.0
        inner = ["timeout", "-k", "1", f"{t:.1f}"] + args
        cmd = [self.docker, "exec", "-w", self._inside(str(cwd)), self.container] + inner
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=t + 15, errors="replace")
        except subprocess.TimeoutExpired:
            return Result(-9, "", "sandbox: hard timeout", timed_out=True)
        if r.returncode in (125, 126, 127) and ("Error response from daemon" in r.stderr or "OCI runtime" in r.stderr):
            log.warning("sandbox exec failed: %s", r.stderr.strip()[-200:])
            return None
        # kill anything the command left behind (background children, fork bombs) so it cannot hold
        # the PID / CPU budget of later commands; PID 1 (the idle keeper) is never signalled by kill -1
        try:
            k = subprocess.run([self.docker, "exec", self.container, "sh", "-c", CLEANUP],
                               capture_output=True, timeout=30)
            clean = k.returncode == 0
        except subprocess.TimeoutExpired:
            clean = False
        if not clean:
            # the container is saturated (e.g. a fork bomb holds every PID): throw it away; the job files
            # live on the mounted volume, so the next command simply gets a fresh container
            log.warning("sandbox container %s could not be cleaned; recycling it", self.container)
            self.close()
        timed_out = r.returncode == 124 or (r.returncode == 137 and time.time() - t0 >= t)
        log.debug("sandbox exec %s -> %s (%.2fs)", shlex.join(args[:3]), r.returncode, time.time() - t0)
        return Result(r.returncode, r.stdout, r.stderr, timed_out)


_current: contextvars.ContextVar = contextvars.ContextVar("dpgen_sandbox", default=LocalSandbox())


def current():
    return _current.get()


@contextlib.contextmanager
def use(sb) -> Iterator:
    token = _current.set(sb)
    try:
        yield sb
    finally:
        _current.reset(token)
        sb.close()


def run(argv: List[str], cwd: Path, timeout: Optional[float] = None) -> Result:
    return _current.get().run(argv, cwd, timeout)
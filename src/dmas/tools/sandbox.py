"""Esecuzione di codice Python non fidato in un sottoprocesso con limiti.

ATTENZIONE: e' un guard-rail contro loop infiniti / consumo eccessivo di risorse, NON un
confine di sicurezza. Per codice realmente ostile serve un container/VM (vedi docs).
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False

    def render(self, limit: int = 3000) -> str:
        parts: list[str] = []
        if self.stdout.strip():
            parts.append(self.stdout.strip())
        if self.stderr.strip():
            parts.append("[stderr]\n" + self.stderr.strip())
        if self.timed_out:
            parts.append("[timeout] esecuzione interrotta")
        text = "\n".join(parts) or "(nessun output)"
        return text if len(text) <= limit else text[: limit - 15] + "\n...[troncato]"


def _limits(cpu_seconds: int, mem_mb: int):  # pragma: no cover - eseguito nel child
    def apply() -> None:
        import resource

        for res, val in (
            (resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds)),
            (resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024)),
            (resource.RLIMIT_CORE, (0, 0)),
        ):
            try:
                resource.setrlimit(res, val)
            except (ValueError, OSError):
                pass
        if sys.platform.startswith("linux"):  # su macOS RLIMIT_AS non e' affidabile
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024,) * 2)
            except (ValueError, OSError):
                pass

    return apply


async def run_python(code: str, *, timeout: float = 10.0, mem_mb: int = 1024, max_output: int = 20_000) -> SandboxResult:
    """Esegue `code` in `python -I` dentro una directory temporanea."""
    with tempfile.TemporaryDirectory(prefix="dmas_sbx_") as tmp:
        script = Path(tmp) / "main.py"
        script.write_text(code, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(script),
            cwd=tmp,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            preexec_fn=_limits(int(timeout) + 2, mem_mb),
        )
        timed_out = False
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            out, err = await proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -1
        return SandboxResult(
            ok=(rc == 0 and not timed_out),
            stdout=out.decode("utf-8", "replace")[:max_output],
            stderr=err.decode("utf-8", "replace")[:max_output],
            returncode=rc,
            timed_out=timed_out,
        )

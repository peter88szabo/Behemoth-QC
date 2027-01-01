"""Public calculation API for input files, native text and Python settings."""

from __future__ import annotations

import codecs
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

from ._input import make_input


@dataclass(frozen=True)
class Result(Mapping):
    """Output of a single successful request.

    Index the result by a native field name or inspect data. The available
    fields depend on the driver. stdout and stderr preserve the native report
    and diagnostics even for tasks that only produce files or printed tables.
    files lists new or changed top-level entries in workdir.
    """

    driver: str
    data: dict[str, Any]
    stdout: str
    stderr: str
    workdir: Path
    files: Tuple[Path, ...]
    check_only: bool

    def __repr__(self):
        # A notebook should not print an entire Hessian or optimization log.
        return (f"Result(driver={self.driver!r}, check_only={self.check_only}, "
                f"fields={list(self.data)}, files={len(self.files)})")

    def __getitem__(self, key):
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


class CalculationError(RuntimeError):
    """Failed native job, with captured diagnostics and any partial files."""

    def __init__(self, message, *, stdout, stderr, workdir, files, returncode):
        super().__init__(message)
        self.stdout = stdout
        self.stderr = stderr
        self.workdir = workdir
        self.files = files
        self.returncode = returncode


def _snapshot(directory):
    """Track outputs without reading their contents or following symlinks."""
    entries = {}
    for path in directory.iterdir():
        try:
            st = path.lstat()
        except FileNotFoundError:
            continue
        entries[path] = (st.st_ino, st.st_mtime_ns, st.st_size)
    return entries


def _result_fields(record):
    """Expose the same single-point SCF energy across both native routes.

    Some SCF options use the method-specific driver and its labelled totals.
    Alias only a standalone SCF result. For a spectrum, active space, scan or
    other multi-step job the only labelled energy may be the reference.
    """
    data = record.get("data", {})
    if record["driver"] != "specialized":
        return data
    scf_fields = {"reference", "charge", "multiplicity", "dipole_au", "energies_hartree"}
    totals = data.get("energies_hartree", {})
    if len(totals) == 1 and data.keys() <= scf_fields:
        label, energy = next(iter(totals.items()))
        if label in {"RHF", "ROHF", "UHF", "RKS", "UKS"} and energy is not None:
            return dict(data, energy_hartree=energy)
    return data


def _relay(pipe, stream):
    """Retain the original bytes and forward each available chunk immediately.

    Native tables can use multibyte symbols and progress messages can lack a
    trailing newline. Decode across chunk boundaries, without line splitting
    or translating carriage returns. Keep draining if a display goes away.
    """
    data = bytearray()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while True:
        chunk = pipe.read1(65536)
        data.extend(chunk)
        if stream is not None:
            try:
                text = decoder.decode(chunk, final=not chunk)
                if text:
                    stream.write(text)
                    stream.flush()
            except (OSError, ValueError):
                stream = None
        if not chunk:
            return bytes(data)


def _execute_worker(command, directory, timeout, stream):
    """Run once and drain both pipes concurrently, also on failure or timeout.

    Only the worker changes directory. Respect redirected sys.stdout and
    sys.stderr (including notebooks), and keep both streams for the result.
    """
    out, err = (sys.stdout, sys.stderr) if stream else (None, None)
    with subprocess.Popen(command, cwd=directory, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        with ThreadPoolExecutor(max_workers=2) as readers:
            stdout = readers.submit(_relay, child.stdout, out)
            stderr = readers.submit(_relay, child.stderr, err)
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                code = None
            except BaseException:
                # Do not let the reader threads wait on an abandoned solver.
                child.kill()
                child.wait()
                raise
            return subprocess.CompletedProcess(command, code, stdout.result(), stderr.result())


def _invoke(args, directory, timeout, *, check_only=False, stream=True):
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be a positive number of seconds")
    before = _snapshot(directory)
    with tempfile.TemporaryDirectory(prefix="behemoth-result-") as temp:
        destination = Path(temp).resolve() / "result.json"
        worker = Path(__file__).resolve().with_name("_worker.py")
        command = [sys.executable, "-I", "-B", "-S", str(worker), str(destination), *args]
        process = _execute_worker(command, directory, timeout, stream)

        after = _snapshot(directory)
        outputs = tuple(sorted(p for p, stamp in after.items() if before.get(p) != stamp))
        stdout = (process.stdout or b"").decode("utf-8", "replace")
        stderr = (process.stderr or b"").decode("utf-8", "replace")
        diagnostics = dict(stdout=stdout, stderr=stderr, files=outputs, workdir=directory)
        if process.returncode is None:
            raise CalculationError(
                f"Behemoth exceeded the {timeout} s timeout", returncode=None, **diagnostics
            )
        if process.returncode:
            message = stderr.strip() or f"Behemoth exited with status {process.returncode}"
            raise CalculationError(message, returncode=process.returncode, **diagnostics)
        try:
            with destination.open(encoding="utf-8") as file:
                record = json.load(file)
        except (OSError, ValueError) as exc:
            raise CalculationError(
                "Behemoth returned no complete result", returncode=0, **diagnostics
            ) from exc
    return Result(
        driver=record["driver"], data=_result_fields(record),
        check_only=check_only, **diagnostics
    )


def _directory(workdir):
    """Keep normal CLI path semantics and allow a fresh job directory."""
    path = Path.cwd() if workdir is None else Path(workdir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _file(path, workdir, timeout, check_only, stream):
    """Resolve the input before changing the child's working directory."""
    source = Path(path).expanduser().absolute()
    if not source.is_file():
        raise FileNotFoundError(f"no Behemoth input file at {source}")
    if check_only and source.suffix.lower() == ".json":
        raise ValueError("matrix transport JSON supports run_file only, without --check")
    args = ["--check"] if check_only else []
    args.append(str(source))
    return _invoke(args, _directory(workdir), timeout, check_only=check_only, stream=stream)


def run_file(path, *, workdir=None, timeout=None, stream=True) -> Result:
    """Run an existing .inp, .kinetics.toml, .vibronic.toml or transport .json.

    Relative XYZ paths remain relative to the input. Outputs use workdir
    (the current directory by default). A timeout, if given, is in seconds.
    The native report prints live. Use stream=False to capture it silently.
    """
    return _file(path, workdir, timeout, False, stream)


def check_file(path, *, workdir=None, timeout=None) -> Result:
    """Preflight an existing input with the native --check command."""
    return _file(path, workdir, timeout, True, False)


def _text(source, settings, workdir, timeout, check_only, stream):
    """Use a unique input in workdir so relative filenames behave naturally."""
    if source is not None and settings:
        raise TypeError("supply either a complete input or keyword settings")
    if isinstance(source, Mapping):
        settings, source = source, None
    if source is None:
        source = make_input(**settings)
    if not isinstance(source, str):
        raise TypeError("expected input text or a mapping. For files use run_file or check_file")
    if not source.strip() or "\0" in source:
        raise ValueError("expected nonempty Behemoth input text without NUL characters")
    directory = _directory(workdir)
    file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".inp", prefix="behemoth-", dir=directory, delete=False
    )
    try:
        with file:
            file.write(source)
        return _file(file.name, directory, timeout, check_only, stream)
    finally:
        Path(file.name).unlink(missing_ok=True)


def run(text=None, *, workdir=None, timeout=None, stream=True, **settings) -> Result:
    """Run a native input string, a settings dictionary or keyword arguments.

    The native report prints live and is retained in the result. Pass
    stream=False to capture stdout and stderr without printing them.
    Nested dictionaries such as scf={"guess": "sad"} become input blocks.
    Use make_input to inspect the generated file. Choose a separate workdir
    for each job that writes files. Native errors raise CalculationError.
    """
    return _text(text, settings, workdir, timeout, False, stream)


def check(text=None, *, workdir=None, timeout=None, **settings) -> Result:
    """Validate a native input string or settings with the same CLI preflight."""
    return _text(text, settings, workdir, timeout, True, False)


def run_args(args, *, workdir=None, timeout=None, stream=True) -> Result:
    """Pass an argument list directly to the bundled command dispatcher.

    Omit the executable name. No shell is involved. Unlike run_file, all
    relative arguments are resolved from workdir, exactly as in a terminal.
    Prefer run or run_file for normal input calculations. Use stream=False
    to retain the report without printing it on the calling interpreter.
    """
    if isinstance(args, (str, bytes)) or not isinstance(args, Sequence):
        raise TypeError("expected an argument list without the program name")
    argv = [os.fsdecode(arg) for arg in args]
    return _invoke(argv, _directory(workdir), timeout, check_only="--check" in argv, stream=stream)


def input_help(topic: Optional[str] = None) -> str:
    """Read the installed engine's input guide, e.g. input_help("scf")."""
    args = ["--help"]
    if topic is not None:
        if not isinstance(topic, str) or not topic.strip() or topic.startswith("-"):
            raise ValueError("supply one help topic")
        args.append(topic)
    return run_args(args, stream=False).stdout


def catalog(topic: str) -> str:
    """Read a native listing, e.g. methods, basis, aux, func, xc or scf."""
    if not isinstance(topic, str) or not topic.strip() or topic.startswith("-"):
        raise ValueError("supply one catalog name")
    return run_args(["--list", topic], stream=False).stdout

"""Execute HumanEval checks in a fresh, resource-limited WebAssembly guest."""

import secrets
from functools import cache
from threading import Lock

_guest = Lock()
_TIMEOUT = 4


@cache
def sandbox_available() -> bool:
    try:
        import wasmtime  # noqa: F401 - Check the native WASM engine as well as the Python wrapper.
        from wasi_python import run
    except (ImportError, OSError):
        return False
    return callable(run)


def _execute(source: str):
    from wasi_python import run

    # Do not expose host files, environment, networking, or callbacks. Bound guest
    # concurrency independently of the number of simultaneous inference requests.
    with _guest:
        return run(
            ["-I", "-B", "-"],
            stdin=source.encode("utf-8"),
            root=False,
            env={},
            deadline_s=_TIMEOUT,
            memory_bytes=192 * 1024**2,
            output_bytes=16384,
        )


@cache
def prepare_sandbox() -> None:
    """Warm the runtime before model requests so startup errors don't count as wrong answers."""
    try:
        probe = _execute("print(6 * 7)")
        if probe.exit_code == 0 and probe.stdout.strip() == b"42" and probe.trapped is None:
            return
    except Exception as exc:
        raise ValueError("HumanEval 无法启动 Python 隔离环境，请检查 wasi-python 及 wasmtime。") from exc
    raise ValueError("HumanEval 隔离环境自检失败，请检查服务端运行环境。")


def check_solution(metadata: dict, completion: str) -> bool:
    prompt, tests, entry = (metadata.get(key) for key in ("prompt", "test", "entry_point"))
    if not all(isinstance(value, str) and value.strip() for value in (prompt, tests, entry)):
        raise ValueError("Incomplete HumanEval test data.")
    if not entry.isidentifier() or not isinstance(completion, str):
        raise ValueError("Invalid HumanEval entry point or response.")
    if not completion.strip() or "\x00" in completion:
        return False
    prepare_sandbox()
    # Use the original problem prefix, test and entry point, as in EvalScope.
    # Reaching the end of check() matters: a clean early exit is not a pass.
    marker = secrets.token_hex(16)
    code = f"{prompt}{completion}\n{tests}\ncheck({entry})\nprint({marker!r})"
    result = _execute(code)
    return (
        result.exit_code == 0
        and result.trapped is None
        and not result.truncated
        and result.stdout.rstrip().endswith(marker.encode("ascii"))
    )

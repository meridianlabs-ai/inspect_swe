from collections.abc import Callable, Sequence
from uuid import UUID

from inspect_ai.util import ExecResult, SandboxEnvironment, store

FIND_SESSION_FILES = """\
find_session_files() {
    case "$1" in
        /*) ;;
        *) root="./$1"; shift; set -- "$root" "$@" ;;
    esac
    if [ ! -d "$1" ]; then
        # test -d also fails when the parent cannot be traversed. Probe the
        # root alone so a missing descendant cannot hide an inspection error.
        if ! probe=$(LC_ALL=C find "$1" -prune 2>&1); then
            case "$probe" in
                *": No such file or directory") return 0 ;;
            esac
            printf '%s\n' "$probe" >&2
            return 1
        fi
    fi
    find "$@"
}
"""


def normalize_session_uuid(
    value: str, *, prefix: str = "", compact: bool = False
) -> str:
    if not value.startswith(prefix):
        raise ValueError
    session_id = UUID(value[len(prefix) :])
    return prefix + (session_id.hex if compact else str(session_id))


def validate_resume_session_id(
    value: str | None,
    *,
    headless: bool = True,
    normalize: Callable[[str], str] = normalize_session_uuid,
) -> str | None:
    if value is None:
        return None
    if not headless:
        raise ValueError("resume_session_id is only supported in headless mode.")
    try:
        if not isinstance(value, str):
            raise ValueError
        return normalize(value)
    except ValueError as ex:
        raise ValueError("resume_session_id must be a valid native session ID.") from ex


def owned_session_id(
    key: str, continuing: bool, requested_session_id: str | None
) -> str | None:
    recorded: str | None = store().get(key)
    if recorded is None:
        return requested_session_id
    return recorded if continuing else None


def missing_session_error(agent: str, session_id: str | None = None) -> RuntimeError:
    if not session_id:
        return RuntimeError(f"Cannot resume {agent}: no owned session ID.")
    return RuntimeError(f"Cannot resume {agent}: session {session_id} is missing.")


def session_lookup_output(agent: str, result: ExecResult[str]) -> str:
    if not result.success:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise RuntimeError(
            f"Cannot resume {agent}: failed to inspect sessions ({detail})."
        )
    return result.stdout.strip()


async def find_session_files(
    sandbox: SandboxEnvironment,
    agent: str,
    root: str,
    find_args: Sequence[str],
    user: str | None,
) -> str:
    result = await sandbox.exec(
        [
            "sh",
            "-c",
            FIND_SESSION_FILES + 'find_session_files "$@"',
            "sh",
            root,
            *find_args,
        ],
        user=user,
    )
    return session_lookup_output(agent, result)


def check_reported_session_id(
    agent: str, requested: str | None, reported: str | None
) -> None:
    if requested and reported and requested != reported:
        raise RuntimeError(
            f"Cannot resume {agent}: expected session {requested}, reported {reported}."
        )

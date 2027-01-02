"""Locate or materialize the version-bound RiffDB deployment tree for riffdb-langgraph."""

from __future__ import annotations

import argparse
import os
import re
import secrets
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

_PACKAGE_NAME = "riffdb-langgraph"
_CLIENT_REL = "src/riffdb_langgraph/generated/client.py"
_PACKAGED_REQUIRED_PATHS: tuple[str, ...] = (
    "riffdb.application.json",
    "riffdb.application.lock.json",
    "riffdb/contract.riff",
    "generated/riffdb.application.exact.json",
    "generated/riffdb.contract.bundle",
    _CLIENT_REL,
)
_OPTIONAL_SINGLE_FILES: tuple[str, ...] = ("riffdb.toml",)
_SYSTEM_SYMLINK_ROOTS = frozenset({Path("/tmp"), Path("/var"), Path("/etc")})


def _package_version() -> str:
    try:
        return version(_PACKAGE_NAME)
    except PackageNotFoundError:
        return "0.3.3"


def _has_no_symlinks(root: Path) -> bool:
    if root.is_symlink() or not root.is_dir():
        return False
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        parent = Path(dirpath)
        if parent.is_symlink():
            return False
        for dname in dirnames:
            if (parent / dname).is_symlink():
                return False
        for fname in filenames:
            if (parent / fname).is_symlink():
                return False
    return True


def _has_packaged_files(candidate: Path) -> bool:
    if candidate.is_symlink() or not candidate.is_dir():
        return False
    for subtree in ("riffdb", "generated", "src/riffdb_langgraph/generated"):
        if not _has_no_symlinks(candidate / subtree):
            return False
    return all(
        not (candidate / rel).is_symlink() and (candidate / rel).is_file()
        for rel in _PACKAGED_REQUIRED_PATHS
    )


def _locate_source_root() -> Path:
    package_dir = Path(__file__).resolve().parent
    packaged = package_dir / "_deployment"
    if _has_packaged_files(packaged):
        return packaged
    repo_root = package_dir.parents[1]
    if _has_packaged_files(repo_root):
        return repo_root
    raise RuntimeError(
        "riffdb-langgraph deployment artifacts were not found in the installed package or checkout"
    )


def deployment_root() -> Path:
    """Return the read-only directory containing ``riffdb.application.json`` and its artifacts."""
    return _locate_source_root().resolve()


def _validate_destination(raw_dest: Path, allowed_rel_files: set[str]) -> None:
    if raw_dest.is_symlink():
        raise ValueError(f"refusing symlink destination for deployment tree: {raw_dest}")
    for ancestor in raw_dest.parents:
        if ancestor in _SYSTEM_SYMLINK_ROOTS:
            continue
        if ancestor.is_symlink():
            raise ValueError(f"refusing symlink ancestor in deployment destination: {ancestor}")
    if not raw_dest.exists():
        return
    if not raw_dest.is_dir():
        raise ValueError(f"refusing non-directory deployment destination: {raw_dest}")
    for dirpath, dirnames, filenames in os.walk(raw_dest, followlinks=False):
        parent = Path(dirpath)
        if parent.is_symlink():
            raise ValueError(f"refusing symlink directory inside destination: {parent}")
        for dname in dirnames:
            child_dir = parent / dname
            if child_dir.is_symlink():
                raise ValueError(f"refusing symlink subdirectory inside destination: {child_dir}")
        for fname in filenames:
            child_file = parent / fname
            if child_file.is_symlink():
                raise ValueError(f"refusing symlink file inside destination: {child_file}")
            if fname.startswith(".riffdb-stage-"):
                continue
            rel = child_file.relative_to(raw_dest).as_posix()
            if rel not in allowed_rel_files:
                raise ValueError(
                    f"refusing destination containing unexpected file {rel!r}: {raw_dest}"
                )


def _collect_source_files(source: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for rel in (*_PACKAGED_REQUIRED_PATHS, *_OPTIONAL_SINGLE_FILES):
        src_file = source / rel
        if src_file.is_file() and not src_file.is_symlink():
            files[rel] = src_file
    riffdb_dir = source / "riffdb"
    for dirpath, _, filenames in os.walk(riffdb_dir, followlinks=False):
        parent = Path(dirpath)
        for fname in filenames:
            src_file = parent / fname
            if src_file.is_symlink():
                raise ValueError(f"refusing symlink in packaged deployment source: {src_file}")
            rel = src_file.relative_to(source).as_posix()
            files[rel] = src_file
    return files


def _ensure_safe_dir(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing symlink directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"refusing non-directory path: {path}")


def _atomic_copy_no_symlink(src: Path, dst: Path) -> None:
    _ensure_safe_dir(dst.parent)
    if dst.is_symlink():
        raise ValueError(f"refusing symlink destination file: {dst}")
    data = src.read_bytes()
    token = secrets.token_hex(8)
    tmp_path = dst.parent / f".riffdb-stage-{dst.name}.{os.getpid()}.{token}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
        if dst.is_symlink():
            raise ValueError(f"refusing symlink destination file: {dst}")
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def copy_deployment_tree(destination: str | os.PathLike[str]) -> Path:
    """Copy the complete RiffDB deployment tree into ``destination`` and return its path."""
    source = _locate_source_root()
    source_files = _collect_source_files(source)
    raw_dest = Path(destination)
    _validate_destination(raw_dest, set(source_files))
    _ensure_safe_dir(raw_dest)
    target = raw_dest.resolve()
    _validate_destination(target, set(source_files))
    for rel, src_file in sorted(source_files.items()):
        _atomic_copy_no_symlink(src_file, target / rel)
    return target


@contextmanager
def temporary_deployment_tree(*, version_tag: str | None = None) -> Iterator[Path]:
    """Create a private, version-isolated temporary deployment tree and remove it on exit."""
    raw_version = version_tag if version_tag is not None else _package_version()
    safe_version = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_version)
    temp_dir = Path(tempfile.mkdtemp(prefix=f"riffdb-langgraph-{safe_version}-"))
    temp_dir.chmod(0o700)
    try:
        yield copy_deployment_tree(temp_dir)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m riffdb_langgraph.deployment",
        description="Locate or copy the version-bound RiffDB deployment tree for riffdb-langgraph.",
    )
    parser.add_argument(
        "--copy-to",
        metavar="DIR",
        help="Copy the deployment tree into DIR and print DIR.",
    )
    parser.add_argument(
        "--manifest",
        action="store_true",
        help="Print the path to riffdb.application.json.",
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        help="Print the path to riffdb.application.lock.json.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = copy_deployment_tree(args.copy_to) if args.copy_to else deployment_root()
    if args.manifest:
        print(root / "riffdb.application.json")
    elif args.lock:
        print(root / "riffdb.application.lock.json")
    else:
        print(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

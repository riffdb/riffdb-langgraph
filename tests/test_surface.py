from __future__ import annotations

import pytest
from langgraph.checkpoint.conformance.capabilities import Capability, DetectedCapabilities

from riffdb_langgraph.saver import RiffDBCheckpointSaver


def test_all_conformance_capabilities_detected() -> None:
    saver = RiffDBCheckpointSaver("riffdb://langgraph-development")
    detected = DetectedCapabilities.from_instance(saver)
    assert detected.detected == set(Capability)


def test_saver_requires_secure_connection_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RIFFDB_LANGGRAPH_ENDPOINT", raising=False)
    monkeypatch.delenv("RIFFDB_ENDPOINT", raising=False)
    monkeypatch.delenv("RIFFDB_LANGGRAPH_CREDENTIAL_FILE", raising=False)
    monkeypatch.delenv("RIFFDB_CREDENTIAL_FILE", raising=False)
    saver = RiffDBCheckpointSaver("riffdb://langgraph-development")
    assert saver.database == "langgraph-development"
    assert saver.scope == "global"
    with pytest.raises(RuntimeError, match="Missing RiffDB LangGraph connection configuration"):
        saver.get_tuple({"configurable": {"thread_id": "t1"}})


def test_saver_validates_scope_bounds() -> None:
    with pytest.raises(ValueError, match=r"scope must be 1\.\.32 UTF-8 bytes"):
        RiffDBCheckpointSaver("riffdb://langgraph-development", scope="")
    with pytest.raises(ValueError, match=r"scope must be 1\.\.32 UTF-8 bytes"):
        RiffDBCheckpointSaver("riffdb://langgraph-development", scope="x" * 33)


def _resolve_required_riffdb_cli(repo_root: object) -> str:
    import os
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(str(repo_root))
    manifest = root / "riffdb.application.json"

    candidates: list[Path] = []
    env_bin = os.environ.get("RIFFDB_CLI_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    for sibling in (
        root.parent / "riffdb" / "target" / "release" / "riffdb",
        root.parent / "riffdb" / "target" / "debug" / "riffdb",
        Path("/tmp/riffdb-eval-worktree/target/release/riffdb"),
        Path("/tmp/riffdb-eval-worktree/target/debug/riffdb"),
    ):
        candidates.append(sibling)
    which_bin = shutil.which("riffdb")
    if which_bin:
        candidates.append(Path(which_bin))

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            res = subprocess.run(
                [str(candidate), "application", "lock", "--check", str(manifest)],
                cwd=root,
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                return str(candidate)
    raise AssertionError(
        "matching riffdb CLI (passing `application lock --check`) is required "
        "for packaging verification"
    )


def test_built_wheel_and_sdist_package_deployable_application_artifacts_without_repo_checkout(
    tmp_path: pytest.TempPathFactory,
) -> None:
    import os
    import stat
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    riffdb_bin = _resolve_required_riffdb_cli(repo_root)
    dist_dir = Path(tmp_path) / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["uv", "build", "--out-dir", str(dist_dir)],
        cwd=repo_root,
        check=True,
    )
    wheels = list(dist_dir.glob("riffdb_langgraph-*.whl"))
    sdists = list(dist_dir.glob("riffdb_langgraph-*.tar.gz"))
    assert len(wheels) == 1
    assert len(sdists) == 1

    # Also build a wheel from the sdist in isolation (no repo checkout available)
    # so both distributions are installed and exercised identically.
    sdist_wheel_dir = Path(tmp_path) / "sdist_wheel"
    sdist_wheel_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["uv", "build", "--wheel", str(sdists[0]), "--out-dir", str(sdist_wheel_dir)],
        cwd=tmp_path,
        check=True,
    )
    sdist_wheels = list(sdist_wheel_dir.glob("riffdb_langgraph-*.whl"))
    assert len(sdist_wheels) == 1

    def chmod_tree_readonly(root: Path) -> None:
        for dirpath, dirnames, filenames in os.walk(root, topdown=False):
            p = Path(dirpath)
            for fname in filenames:
                fp = p / fname
                if not fp.is_symlink():
                    fp.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            for dname in dirnames:
                dp = p / dname
                if not dp.is_symlink():
                    dp.chmod(
                        stat.S_IRUSR
                        | stat.S_IXUSR
                        | stat.S_IRGRP
                        | stat.S_IXGRP
                        | stat.S_IROTH
                        | stat.S_IXOTH
                    )
        root.chmod(
            stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        )

    def chmod_tree_writable(root: Path) -> None:
        if not root.exists():
            return
        for dirpath, dirnames, filenames in os.walk(root):
            p = Path(dirpath)
            if not p.is_symlink():
                p.chmod(stat.S_IRWXU)
            for dname in dirnames:
                dp = p / dname
                if not dp.is_symlink():
                    dp.chmod(stat.S_IRWXU)
            for fname in filenames:
                fp = p / fname
                if not fp.is_symlink():
                    fp.chmod(stat.S_IRUSR | stat.S_IWUSR)

    for dist_kind, wheel_path in (("wheel", wheels[0]), ("sdist", sdist_wheels[0])):
        clean_site = Path(tmp_path) / f"clean_site_{dist_kind}"
        with zipfile.ZipFile(wheel_path) as zf:
            zf.extractall(clean_site)

        # Make site-packages completely read-only BEFORE first import/invocation.
        chmod_tree_readonly(clean_site)
        try:
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("RIFFDB_")
            }
            env["PYTHONPATH"] = str(clean_site)
            proc = subprocess.run(
                [sys.executable, "-m", "riffdb_langgraph.deployment"],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            deploy_dir = Path(proc.stdout.strip())
            assert deploy_dir.is_dir()
            # Must resolve directly inside the read-only site-packages without falling back to /tmp.
            assert clean_site.resolve() in deploy_dir.resolve().parents, (
                f"{dist_kind} fell back outside read-only site-packages: {deploy_dir}"
            )
            assert (deploy_dir / "riffdb.application.json").is_file()
            assert (deploy_dir / "riffdb.application.lock.json").is_file()
            assert (deploy_dir / "riffdb" / "contract.riff").is_file()
            assert (deploy_dir / "generated" / "riffdb.application.exact.json").is_file()
            assert (deploy_dir / "generated" / "riffdb.contract.bundle").is_file()
            assert (deploy_dir / "src" / "riffdb_langgraph" / "generated" / "client.py").is_file()

            # Validate directly against the read-only in-package deployment tree.
            subprocess.run(
                [riffdb_bin, "application", "check", str(deploy_dir / "riffdb.application.json")],
                cwd=tmp_path,
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    riffdb_bin,
                    "application",
                    "lock",
                    "--check",
                    str(deploy_dir / "riffdb.application.json"),
                ],
                cwd=tmp_path,
                env=env,
                check=True,
            )

            copied_dir = Path(tmp_path) / f"copied_deployment_{dist_kind}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "riffdb_langgraph.deployment",
                    "--copy-to",
                    str(copied_dir),
                ],
                cwd=tmp_path,
                env=env,
                check=True,
            )
            subprocess.run(
                [riffdb_bin, "application", "check", str(copied_dir / "riffdb.application.json")],
                cwd=tmp_path,
                env=env,
                check=True,
            )
            subprocess.run(
                [
                    riffdb_bin,
                    "application",
                    "lock",
                    "--check",
                    str(copied_dir / "riffdb.application.json"),
                ],
                cwd=tmp_path,
                env=env,
                check=True,
            )
        finally:
            chmod_tree_writable(clean_site)


def test_deployment_extraction_refuses_symlinks_isolates_versions_and_supports_concurrency(
    tmp_path: pytest.TempPathFactory,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from riffdb_langgraph.deployment import (
        copy_deployment_tree,
        temporary_deployment_tree,
    )

    base = Path(tmp_path)

    # 1. Symlink destination directory must be refused without modifying target.
    victim_dir = base / "victim_dir"
    victim_dir.mkdir()
    victim_canary = victim_dir / "riffdb.application.json"
    victim_canary.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    symlink_dest = base / "symlink_dest"
    symlink_dest.symlink_to(victim_dir)
    with pytest.raises(ValueError, match="symlink"):
        copy_deployment_tree(symlink_dest)
    assert victim_canary.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    # 2. Existing directory containing a symlinked file or subdirectory must be refused.
    dir_with_symlink_file = base / "dir_with_symlink_file"
    dir_with_symlink_file.mkdir()
    victim_file = base / "victim_file.json"
    victim_file.write_text("SAFE_CONTENT", encoding="utf-8")
    (dir_with_symlink_file / "riffdb.application.json").symlink_to(victim_file)
    with pytest.raises(ValueError, match="symlink"):
        copy_deployment_tree(dir_with_symlink_file)
    assert victim_file.read_text(encoding="utf-8") == "SAFE_CONTENT"

    dir_with_symlink_subdir = base / "dir_with_symlink_subdir"
    dir_with_symlink_subdir.mkdir()
    (dir_with_symlink_subdir / "riffdb").symlink_to(victim_dir)
    with pytest.raises(ValueError, match="symlink"):
        copy_deployment_tree(dir_with_symlink_subdir)

    # 3. Private temporary deployment trees have explicit lifetime management and version isolation.
    with (
        temporary_deployment_tree(version_tag="0.2.5") as tree_v1,
        temporary_deployment_tree(version_tag="0.2.6") as tree_v2,
    ):
        assert tree_v1 != tree_v2
        assert "0.2.5" in tree_v1.name
        assert "0.2.6" in tree_v2.name
        assert (tree_v1.stat().st_mode & 0o777) == 0o700
        assert (tree_v2.stat().st_mode & 0o777) == 0o700
        assert (tree_v1 / "riffdb.application.lock.json").is_file()
        assert (tree_v2 / "riffdb.application.lock.json").is_file()
    assert not tree_v1.exists()
    assert not tree_v2.exists()

    # 4. Concurrent extraction into both shared and separate destinations is race-free.
    shared_dest = base / "concurrent_shared"
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(copy_deployment_tree, shared_dest) for _ in range(8)]
        results = [f.result() for f in futures]
    assert all(r == shared_dest.resolve() for r in results)
    assert (shared_dest / "riffdb.application.lock.json").is_file()
    assert (shared_dest / "src" / "riffdb_langgraph" / "generated" / "client.py").is_file()


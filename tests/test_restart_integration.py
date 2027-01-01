"""Live integration coverage for LangGraph interrupt/resume across a full riffdbd restart."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from riffdb_langgraph.deployment import copy_deployment_tree


def _write_private(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    os.chmod(path, 0o600)


def _resolve_binaries() -> tuple[str | None, str | None]:
    riffdb_bin = os.environ.get("RIFFDB") or shutil.which("riffdb")
    riffdbd_bin = os.environ.get("RIFFDBD") or shutil.which("riffdbd")
    if riffdb_bin and not riffdbd_bin:
        sibling = Path(riffdb_bin).resolve().with_name("riffdbd")
        if sibling.is_file():
            riffdbd_bin = str(sibling)
    return riffdb_bin, riffdbd_bin


def _start_riffdbd(
    *,
    riffdbd_bin: str,
    db_path: Path,
    backups_dir: Path,
    projections_dir: Path,
    cap_keys_path: Path,
    idem_keys_path: Path,
    cwd: Path,
) -> tuple[subprocess.Popen[str], str]:
    proc = subprocess.Popen(
        [
            riffdbd_bin,
            "--database",
            str(db_path),
            "--listen",
            "127.0.0.1:0",
            "--environment",
            "local-dev",
            "--audience",
            "riffdb-grpc-loopback",
            "--backup-root",
            str(backups_dir),
            "--projections-root",
            str(projections_dir),
            "--capability-keys",
            str(cap_keys_path),
            "--idempotency-keys",
            str(idem_keys_path),
        ],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        trimmed = line.rstrip("\r\n")
        if trimmed.startswith("riffdbd-ready-v1\t"):
            address = trimmed.removeprefix("riffdbd-ready-v1\t")
            return proc, f"http://{address}"
    stderr = proc.stderr.read() if proc.stderr is not None else ""
    proc.terminate()
    proc.wait(timeout=10)
    raise RuntimeError(f"riffdbd did not become ready: {stderr}")


def _stop_riffdbd(proc: subprocess.Popen[str]) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def test_interrupt_resume_survives_full_riffdbd_and_process_restart() -> None:
    riffdb_bin, riffdbd_bin = _resolve_binaries()
    if riffdb_bin is None or riffdbd_bin is None:
        pytest.skip("requires riffdb and riffdbd binaries (via RIFFDB/RIFFDBD or PATH)")

    with tempfile.TemporaryDirectory(prefix="riffdb-langgraph-restart-") as tmp:
        root = Path(tmp)
        app_dir = root / "app"
        copy_deployment_tree(app_dir)

        lock_check = subprocess.run(
            [
                riffdb_bin,
                "application",
                "check",
                str(app_dir / "riffdb.application.json"),
            ],
            capture_output=True,
            text=True,
        )
        if lock_check.returncode != 0 and "CLI version mismatch" in lock_check.stderr:
            pytest.skip(f"installed riffdb CLI version does not match lock: {lock_check.stderr}")
        assert lock_check.returncode == 0, (
            f"application check failed: {lock_check.stdout}\n{lock_check.stderr}"
        )

        data_dir = root / "data"
        backups_dir = root / "backups"
        projections_dir = root / "projections"
        deployments_dir = root / "deployments"
        for directory in (data_dir, backups_dir, projections_dir, deployments_dir):
            directory.mkdir(parents=True, exist_ok=True)

        cap_keys = root / "capability.keys"
        idem_keys = root / "idempotency.keys"
        _write_private(cap_keys, f"riffdb-capability-digest-keys-v1\n1:{secrets.token_hex(32)}\n")
        _write_private(idem_keys, f"riffdb-idempotency-digest-keys-v1\n1:{secrets.token_hex(32)}\n")
        db_path = data_dir / "riffdb.redb"

        # Phase 1: start riffdbd, bootstrap operator + deploy LangGraph application, and pause a
        # StateGraph at interrupt(...) in a separate Python process.
        server_1, endpoint_1 = _start_riffdbd(
            riffdbd_bin=riffdbd_bin,
            db_path=db_path,
            backups_dir=backups_dir,
            projections_dir=projections_dir,
            cap_keys_path=cap_keys,
            idem_keys_path=idem_keys,
            cwd=root,
        )
        app_cred = root / "langgraph.credential"
        try:
            bootstrap_cred = root / "bootstrap.credential"
            operator_cred = root / "operator.credential"
            boot = subprocess.run(
                [
                    riffdb_bin,
                    "capability",
                    "bootstrap",
                    "--operator",
                    "--endpoint",
                    endpoint_1,
                    "--output",
                    "json",
                    "--generate",
                    str(bootstrap_cred),
                    "--bearer-output",
                    str(operator_cred),
                ],
                capture_output=True,
                text=True,
            )
            assert boot.returncode == 0, f"bootstrap failed: {boot.stdout}\n{boot.stderr}"
            deploy = subprocess.run(
                [
                    riffdb_bin,
                    "application",
                    "deploy",
                    str(app_dir / "riffdb.application.json"),
                    "--lock",
                    str(app_dir / "riffdb.application.lock.json"),
                    "--endpoint",
                    endpoint_1,
                    "--provision-role",
                    "LangGraphCheckpointer",
                    "--credential-file",
                    str(operator_cred),
                    "--deployment-dir",
                    str(deployments_dir),
                    "--credential-output",
                    str(app_cred),
                ],
                capture_output=True,
                text=True,
            )
            assert deploy.returncode == 0, f"deploy failed: {deploy.stdout}\n{deploy.stderr}"

            pause_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "riffdb_langgraph",
                    endpoint_1,
                    str(app_cred),
                    "default",
                    "--interrupt-pause",
                ],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "RIFFDB_TENANT": ""},
            )
            pause_out = json.loads(pause_proc.stdout.strip().splitlines()[-1])
            assert pause_out["interrupt_restart"]["phase"] == "paused"
            assert pause_out["interrupt_restart"]["interrupt"] == {
                "action": "approve_draft",
                "draft": "draft:launch-plan",
            }
        finally:
            _stop_riffdbd(server_1)

        # Phase 2: restart riffdbd from the exact same persisted riffdb.redb database and resume
        # the paused thread from a brand-new Python process & RiffDBCheckpointSaver.
        server_2, endpoint_2 = _start_riffdbd(
            riffdbd_bin=riffdbd_bin,
            db_path=db_path,
            backups_dir=backups_dir,
            projections_dir=projections_dir,
            cap_keys_path=cap_keys,
            idem_keys_path=idem_keys,
            cwd=root,
        )
        try:
            resume_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "riffdb_langgraph",
                    endpoint_2,
                    str(app_cred),
                    "default",
                    "--interrupt-resume-only",
                ],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "RIFFDB_TENANT": ""},
            )
            resume_out = json.loads(resume_proc.stdout.strip().splitlines()[-1])
            assert resume_out["interrupt_restart"]["phase"] == "resumed"
            assert resume_out["interrupt_restart"]["log"] == [
                "start",
                "prepared",
                "reviewed:operator-after-restart",
                "finalized:approved:draft:launch-plan",
            ]
            assert resume_out["interrupt_restart"]["history_depth"] >= 3
        finally:
            _stop_riffdbd(server_2)

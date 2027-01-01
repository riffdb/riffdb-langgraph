# riffdb-langgraph

`riffdb-langgraph` is a compiled RiffDB checkpoint-saver adapter
(`RiffDBCheckpointSaver`) for LangGraph (`langgraph>=1.1.0`,
`langgraph-checkpoint>=4.0.0`). It is an out-of-tree integration: no
LangGraph-specific code or vocabulary belongs in the RiffDB repository.

The adapter implements both synchronous and asynchronous `BaseCheckpointSaver`
surfaces and passes all eight capability suites (81 tests) in the upstream
`langgraph-checkpoint-conformance` package:

- `put` (`put`, `aput`)
- `put_writes` (`put_writes`, `aput_writes`)
- `get_tuple` (`get_tuple`, `aget_tuple`)
- `list` (`list`, `alist`)
- `delete_thread` (`delete_thread`, `adelete_thread`)
- `delete_for_runs` (`delete_for_runs`, `adelete_for_runs`)
- `copy_thread` (`copy_thread`, `acopy_thread`)
- `prune` (`prune`, `aprune`)

## Usage

```python
from langgraph.graph import START, END, StateGraph
from riffdb_langgraph import RiffDBCheckpointSaver

with RiffDBCheckpointSaver("riffdb://langgraph-development") as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)
    result = graph.invoke(
        {"messages": ["hello"]},
        config={"configurable": {"thread_id": "thread-1"}},
    )
```

RiffDB TLS and credential material is supplied through protected environment
configuration (`RIFFDB_LANGGRAPH_ENDPOINT`,
`RIFFDB_LANGGRAPH_CREDENTIAL_FILE`, and for direct TLS with a custom trust root,
both `RIFFDB_LANGGRAPH_TRUST_ROOT` and `RIFFDB_LANGGRAPH_SERVER_NAME`)
described in [DESIGN.md](DESIGN.md); it is never embedded in the checkpointer
URI.

## Deploying from an Installed Distribution

Built wheels and source distributions include the exact version-bound
`riffdb.application.json`, `riffdb.application.lock.json`, `riffdb/` contract
and query sources, and `generated/` artifacts. You do not need a repository
checkout to deploy the adapter schema and provision its role:

```bash
LANGGRAPH_APP_DIR="$(python -m riffdb_langgraph.deployment)"
riffdb application check "$LANGGRAPH_APP_DIR/riffdb.application.json"
riffdb application deploy \
  "$LANGGRAPH_APP_DIR/riffdb.application.json" \
  --endpoint https://riffdbd:7443 \
  --database langgraph \
  --provision-role LangGraphCheckpointer \
  --tls-trust-root /etc/riffdb/tls/ca.pem \
  --tls-server-name riffdbd \
  --credential-file /etc/riffdb/credentials/admin.cred \
  --deployment-dir /var/lib/riffdb-langgraph/deployments \
  --credential-output /etc/riffdb/credentials/langgraph.cred
```

In Python code, `riffdb_langgraph.deployment_root()` returns the `Path` to the
installed deployment directory, and `riffdb_langgraph.copy_deployment_tree(dst)`
(or `python -m riffdb_langgraph.deployment --copy-to <dir>`) materializes a
writable copy when needed. Always deploy the artifacts packaged in the installed
adapter release rather than cloning the repository default branch.

## Development and Verification

```bash
make check
make conformance
```

`make test` runs unit tests plus `test_restart_integration.py` (which starts a
persistent `riffdb dev` server, pauses a `StateGraph` at `interrupt(...)` in a
separate process, stops and restarts `riffdbd` against the persisted
`.riffdb/dev` directory, and resumes with `Command(resume=...)` from a fresh
process and `RiffDBCheckpointSaver`). `make conformance` runs interrupt/resume,
sync and async `StateGraph` fan-out smoke tests, and the full
`langgraph-checkpoint-conformance` validation suite against a live server.

## RiffDB compatibility CI

This adapter owns its RiffDB compatibility checks. Pull requests compile the
application sources and verify existing locks and generated artifacts against
the full commit in `.github/riffdb-revision`. Scheduled checks use RiffDB
`main`; manual dispatch accepts a full commit or `main`. Failures are reported
here and do not block RiffDB itself.

To upgrade, update the pin, migrate sources as needed, review the result of
`riffdb application lock --write`, and verify with `riffdb application check`.
Commit the pin and migration together in this repository.

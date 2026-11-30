# Local private media lifecycle v1

Pure lifecycle contract: 512 MiB per-owner staging budget (including partial
files), 500 MiB maximum single item, orphan inventory, explicit discard, saved
checkpoint cleanup, and checkpoint retention on deletion failure. Local discard
does not delete a server asset. Caller must serialize per-owner operations.
No automatic deletion of ambiguous files. Native inventory and clear adapters now enumerate only the owner directory,
reject unknown entries, and clear SecureStore after local cleanup. Native backup exclusion, account deletion, secure ID generation, provider acceptance,
and UI integration are outstanding. This core remains disconnected from live
capture until those gates are qualified.

A module-wide owner lock now coordinates inspect, stage, synchronize and
explicit cleanup. It rejects concurrent same-owner work and releases on error.
The coordinator takes an injected UUID generator; no native random source is
wired yet. It binds transport to the checkpoint pet and checks local bytes
immediately before PUT, allowing status-only recovery of missing local files.
SAVED is retained until explicit cleanup. One checkpoint per owner; not a
multi-item queue. App restart and cross-process behavior remain unqualified.

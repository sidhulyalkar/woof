# Local private media lifecycle v1

Pure lifecycle contract: 512 MiB per-owner staging budget (including partial
files), 500 MiB maximum single item, orphan inventory, explicit discard, saved
checkpoint cleanup, and checkpoint retention on deletion failure. Local discard
does not delete a server asset. Caller must serialize per-owner operations.
No automatic deletion of ambiguous files. Native inventory and clear adapters now enumerate only the owner directory,
reject unknown entries, and clear SecureStore after local cleanup. Native backup exclusion, account deletion, secure ID generation, provider acceptance,
and UI integration are outstanding. This core remains disconnected from live
capture until those gates are qualified.

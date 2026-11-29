# Durable private media checkpoint core v1

This increment implements the single-item, foreground recovery state machine and
an account-keyed SecureStore checkpoint adapter. It is not wired into the native
media screen. The caller must stage explicitly selected bytes into app-private
durable storage, mint a cryptographically random request ID and file ID, save
PREPARED, and serialize one worker per account before running this engine.

Only metadata, a local opaque file ID, request ID, server asset ID and stage
are persisted. No signed URL, authorization token, absolute local URI or raw
media is stored in the checkpoint. Keychain writes can fail; the runner stops
before starting the next transfer stage. Keychain device-only protection is
requested on iOS; Android backup and device behavior require qualification.

The engine recovers reservation response loss, conditional PUT response loss,
completion response loss, and expired reservations that may contain a valid
object. It never renews an expired upload, silently generates a new request,
overwrites an existing object, or initiates a new network stage after session
invalidation. A failed completion remains recoverable. It rejects inconsistent
asset/pet identities and foreign checkpoints.

No background upload or automatic replay. A separate staging module now copies
explicitly selected local files into an owner-specific app document directory,
checks size, then writes PREPARED. The opaque file ID is used to reconstruct the
path. Copy or metadata write failure may leave an orphan; no automatic deletion.
The document directory is app-sandboxed but backup exclusion and device-level
file protection are not established. Do not enable staging until those and
orphan/account deletion cleanup are qualified. Remaining work: queue lifecycle,
explicit abandonment, deleted-asset tombstones, request ID generation, provider
qualification, or native UI integration yet. The next increment must address
these before enabling this protocol. Test real S3-compatible conditional PUT
behavior and physical-device persistence; this is contract-level coverage only.

Account-bound transport: a dedicated native Axios client verifies /auth/me with
an explicitly captured token and checks the credential before/after each stage.
No global interceptor can substitute a newer account token. Signed storage PUT
uses only allowlisted storage headers and HTTPS, not API authorization. Known
asset recovery first reads owner-scoped status, and completion checks status
and pet identity separately because the completion response omits petId.
Deleted known assets fail closed; atomic deletion versus reservation replay
and unknown-asset tombstones remain server-side prerequisites. An in-flight
signed PUT may finish after logout, but no subsequent stage starts. This adapter
is not wired into UI; real provider, redirect behavior and device acceptance
remain required.

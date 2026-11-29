# Private standalone journal notes v1

An independent owner-authored record, not a CareEvent or reward transaction.
POST /journal/notes takes an explicit owned pet ID, request UUID, reviewed text
(up to 4000 chars), source TYPED or VOICE_REVIEWED and optional occurrence time.
The server normalizes future times to receipt time, returns no private digest
and rejects conflicting request-ID reuse. An owner/request transaction lock
serializes lookup and create; a unique index enforces the same identity. VOICE_REVIEWED is a client-reported
source label, not proof of transcription or animal behavior.

GET /journal/notes?petId=... lists up to 50 records with owner/pet-scoped
keyset pagination. DELETE /journal/notes/:id deletes only an owned record.
Foreign keys cascade on account or pet deletion. No raw audio, provider secrets,
public publication, game currency, canonical CareEvent or automated evidence
writes. Story feature gate and JWT required.

This backend foundation does not yet render notes in Story or support editing,
raw-audio playback, native capture or provider provenance receipts. Deleted
request IDs are not tombstoned. Verify real PostgreSQL migration and concurrent
request replay; mocked tests do not establish database concurrency behavior.

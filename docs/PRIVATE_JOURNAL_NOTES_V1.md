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

The web standalone notes surface at /journey/notes supports typed and opt-in Cartesia voice capture, explicit
owned pet selection, paginated history and confirmed deletion. A failed save freezes
the original request until retry or explicit abandonment, preventing duplicate
creation in the current session. Pet switching and saving are blocked while audio
is being recorded, retained for review, or transcribed. Transcribed text remains
editable before saving; raw audio and verified provider provenance are not stored. It is not yet a durable offline queue. Notes
are not yet interleaved in Story, editable after saving, or linked to raw audio,
native capture or provider provenance receipts. Deleted
request IDs are not tombstoned. Verify real PostgreSQL migration and concurrent
request replay; mocked tests do not establish database concurrency behavior.

# Private media completion recovery v1

The 15-minute signed PUT window governs authorization to upload bytes, not the
deadline for verifying an existing object. Previously, a late completion request
deleted the object without inspecting it. This release permits completion of
a previously uploaded object after the signed URL expires, provided the existing
owner, status, size and content-type checks pass.

GET /media-library/uploads/:assetId/status is an authenticated owner-scoped read.
It returns the asset ID, pet ID, state and whether the pending upload window
has expired. It does not return storage keys, signed URLs or inspect object
storage. Unknown and foreign IDs receive the same not-found response.

Completion of an already READY asset remains idempotent. If HEAD fails, the
pending record and object remain unchanged. Existing size/content-type mismatch
handling is unchanged. The caller-provided digest is not independently verified
by this change.

## Boundaries

This is a recovery primitive for a known asset ID, not a new upload protocol.
No new signing authority is issued. Lost initial intent responses, restart-safe
local queue persistence, expired incomplete uploads, abandoned reservation cleanup,
concurrent completion fencing and signed-PUT overwrite protection remain open.
No automatic deletion of local photos or videos is introduced.

Tests cover expired valid completion, unavailable verification, READY replay,
minimal status and owner isolation. Real storage and native network interruption
acceptance remain required.

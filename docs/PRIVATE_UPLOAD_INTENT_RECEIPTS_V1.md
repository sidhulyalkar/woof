# Private upload intent receipts v1

Optional requestId (UUID v4) makes direct upload reservation replayable for
new clients. The authenticated owner and request ID define the receipt; a
SHA-256 digest of the original metadata detects conflicting reuse. An owner
transaction lock serializes keyed reservation, quota check and album writes.
The database unique index enforces one row for a given owner/request ID.

An exact replay returns the same asset, without reserving quota again.
An active PENDING receipt may re-sign the same object key for no longer than
the remaining authorization window. Keyed PUTs require If-None-Match: * to
prevent overwrite of an existing object. A READY, FAILED or expired receipt
returns status without write authority. Existing clients without requestId
retain their existing upload flow. This is not content-hash deduplication.

## Qualification boundaries

The native client does not yet send request IDs. It must persist the ID and
original metadata before sending the first request, understand replay status,
and reconcile conditional PUT conflicts with completion. The exact S3-compatible
provider must be tested for signed conditional PUT enforcement before enabling
keyed uploads in native clients. No broad legacy quota serialization, expired
incomplete intent renewal, delete tombstones, abandoned reservation cleanup,
or restart-safe queue is included. Deleting an asset removes its receipt.

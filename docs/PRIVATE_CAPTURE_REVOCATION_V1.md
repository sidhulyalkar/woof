# Private capture revocation v1

An explicit deletion of a keyed media asset or journal note revokes its
owner-scoped request ID. Retained data is only owner ID, capture kind, request
ID and revocation time, with account-deletion cascade. No note content, digest,
file name, object key or signed URL is retained in the receipt. Existing
previously deleted records cannot be backfilled.

Media deletion commits the revocation under the same per-owner advisory lock
as reservation before attempting object deletion. A failed object deletion
leaves the original asset available for an explicit deletion retry but blocks
new reservations using its old request ID. Journal note deletion and revocation
commit together under the existing per-request lock. Foreign IDs create no
receipts. A new intentional capture needs a new request ID.

This is not signed URL revocation: previously issued PUT URLs can remain
usable until expiration and may create orphan bytes. Pet deletion cascades,
concurrent completion/deletion, object cleanup and quota reconciliation need
separate qualification. The native transport also now permits the canonical
x-amz-meta-expected-size header. Native durable UI remains disabled.

Regression tests are mock-based; real PostgreSQL concurrent transaction and
object-storage acceptance are required before enabling durable native capture.

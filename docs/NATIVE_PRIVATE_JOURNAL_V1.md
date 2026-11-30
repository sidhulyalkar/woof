# Native private journal v1

Owner-only typed notes from Story through a dedicated guardian stack route.
Verified captured session credential, owner-specific pet selection, explicit
save and deletion, bounded pagination and stable in-session retry. Native asks
the authenticated Story-gated server for a cryptographic UUIDv4 immediately
before the first save; no text is sent during ID allocation and allocation
writes no record. The UUID is not an authorization credential. No cache.
The native interface does not store drafts across restart or support offline
submission, microphone capture, raw audio or automatic behavioral inference.
No production activation or physical-device acceptance is implied.

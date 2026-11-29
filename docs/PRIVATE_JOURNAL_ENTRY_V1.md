# Private journal entry v1

Story opens the existing native private media library with an optional selected pet.
The server pet list authorizes that hint; if multiple dogs exist and none matches,
the owner must choose. All-dogs Story remains unchanged. Private assets still use
the existing MediaAsset upload and READY verification path, never social Post.

The library clears old pet results on scope changes, rejects late responses,
distinguishes failed reads from empty libraries, and prevents pet switches during
an import. Sharing requires an explicit button. Videos without a poster use an
icon rather than sending video originals to an image renderer.

## Acceptance

- iPhone: open Story, choose a dog, Keep a moment, pick a photo and a video,
  return to Story and verify the private media memories are present.
- Two dogs: open from All dogs, choose one, delay its library response, switch
  dogs, and verify old results cannot become visible. Switch disabled during import.
- Deny photo selection, cancel picker, interrupt upload, fail the library request,
  and retry the read. A failed read is not presented as an empty successful library.
- Confirm no social post is created. Verify unauthorized pet/asset access on API.
- Android: library read remains available; Apple-only import/share controls are
  disabled or absent, not represented as working Android integrations.

## In-session upload checkpoint

A selected batch now owns its pet identity and a per-item stage: NEW, REQUESTING,
UPLOAD, COMPLETE, SAVED. Replays skip saved items and reuse known intents. A lost
intent response is ambiguous and blocks retry rather than creating another intent.
A failed PUT repeats the same signed upload; a failed completion repeats only the
same asset ID. An expired intent is not automatically replaced. The owner may end
an import after acknowledging that completed or ambiguous items may already exist.
No new network stage starts after the screen unmounts. A request already in flight
may still complete.

Behavioral tests exercise failed completion, interrupted PUT, ambiguous intent and
session termination using a fake transport. Real object storage, picker, and
physical iPhone acceptance remain outstanding. The checkpoint is memory-only:
leaving the screen or killing the app loses it. Durable recovery, server intent
idempotency, cleanup of abandoned intents, capture timestamps, captions, direct
camera capture, workout import, and photo analysis remain future work.

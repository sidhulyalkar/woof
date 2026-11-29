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

This increment does not implement offline upload persistence, atomic batch retry,
capture timestamps, captions, direct camera capture, workout imports, or photo
analysis. A partial upload may have succeeded; check the library before retrying.
Physical-device and real-object-storage acceptance are outstanding.

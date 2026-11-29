# Story voice notes v1

First slice: web Journey > saved moment > Add note > Record voice note.
Record at most 60 seconds and 4 MB in tab memory. Stop, then explicitly choose
Transcribe with Cartesia; review/edit the text and save via existing private
Story curation. No raw audio is persisted by Woof in this increment. A failed
transcription retains the clip while the editor remains open. Closing the editor
or switching accounts stops recording and abandons local audio. No background mic,
automatic upload, social post, behavioral inference, reward or health claim.

Server defaults off. Configure ENABLE_STORY_VOICE_NOTES=true and CARTESIA_API_KEY
in the API secret environment after approving provider data handling. Key never
enters the browser. Uses POST https://api.cartesia.ai/stt, ink-whisper,
Cartesia-Version 2026-08-14, English, multipart. Documentation:
https://docs.cartesia.ai/api-reference/stt/transcribe

Authenticated and Story-gated; bounded multipart body, rate limit and timeout.
Provider failures are sanitized. The browser sends only after an explicit action.
Existing note length limit remains 500 chars; longer transcripts must be edited,
not silently truncated. The saved note is owner-reviewed text, not an automated
measurement. Transcript provenance is returned by the API but not persisted yet.

Acceptance: exercise Chrome and iPhone Safari recording format support,
permission refusal, stop/discard, provider failure/retry, session switch,
long transcript, note save and privacy. Test real Cartesia response and MIME
compatibility before enabling. Native audio recording, standalone voice moments,
persistent original clips, playback, durable upload, evidence extraction and
provider retention verification remain separate tasks.

The web Permissions-Policy permits same-origin microphone use only on full-document
/journey and /journey/notes routes. A soft navigation from another document may
retain the stricter policy; save a draft before reopening Story directly. Camera
permissions and other routes remain unchanged.

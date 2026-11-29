'use client';

import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { apiClient } from '@/lib/api/client';
import { useAuthStore } from '@/lib/stores/auth-store';

const MAX_BYTES = 4 * 1024 * 1024;
const MAX_MS = 60_000;

export function StoryVoiceNote({
  onTranscript,
  onCaptureActive,
  disabled = false,
}: {
  onTranscript: (text: string) => void;
  onCaptureActive?: (active: boolean) => void;
  disabled?: boolean;
}) {
  const [available, setAvailable] = useState(false);
  const [recording, setRecording] = useState(false);
  const [starting, setStarting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [clip, setClip] = useState<Blob | null>(null);
  const [message, setMessage] = useState('');
  const captureActive = useRef(false);
  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const request = useRef<AbortController | null>(null);
  const alive = useRef(false);
  const session = useRef(useAuthStore.getState().token);

  function validSession() {
    return alive.current && Boolean(session.current) && useAuthStore.getState().token === session.current;
  }

  useEffect(() => {
    alive.current = true;
    const controller = new AbortController();
    const cleanup = () => {
      alive.current = false;
      controller.abort();
      request.current?.abort();
      if (timer.current) clearTimeout(timer.current);
      if (recorder.current?.state === 'recording') recorder.current.stop();
      stream.current?.getTracks().forEach((track) => track.stop());
    };
    const unsubscribe = useAuthStore.subscribe((state) => {
      if (state.token !== session.current) {
        cleanup();
        setClip(null);
        setAvailable(false);
        setRecording(false);
        setStarting(false);
        setBusy(false);
      }
    });
    if (typeof MediaRecorder !== 'undefined' && typeof navigator.mediaDevices?.getUserMedia === 'function') {
      void apiClient.get<{ available: boolean }>('/story/voice/capability', {
        signal: controller.signal,
      }).then((result) => {
        if (alive.current) setAvailable(result.available);
      }).catch(() => {});
    }
    return () => {
      unsubscribe();
      cleanup();
    };
  }, []);

  function stop() {
    if (recorder.current?.state === 'recording') recorder.current.stop();
    if (timer.current) clearTimeout(timer.current);
  }

  function releaseCapture() {
    captureActive.current = false;
    onCaptureActive?.(false);
  }

  async function start() {
    if (!validSession() || disabled || captureActive.current || starting || recording || busy || clip) return;
    captureActive.current = true;
    onCaptureActive?.(true);
    setStarting(true);
    setMessage('');
    try {
      const mimeType = ['audio/webm;codecs=opus', 'audio/mp4'].find((type) =>
        MediaRecorder.isTypeSupported(type)
      );
      if (!mimeType) throw new Error('Unsupported recorder');
      const media = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!validSession()) {
        media.getTracks().forEach((track) => track.stop());
        return;
      }
      stream.current = media;
      const next = new MediaRecorder(media, { mimeType, audioBitsPerSecond: 64000 });
      recorder.current = next;
      const chunks: Blob[] = [];
      let size = 0;
      let failed = false;
      next.ondataavailable = (event) => {
        if (failed || !validSession()) return;
        size += event.data.size;
        if (size > MAX_BYTES) {
          failed = true;
          setMessage('Recording too large. Try a shorter note.');
          stop();
        } else if (event.data.size) {
          chunks.push(event.data);
        }
      };
      next.onerror = () => {
        failed = true;
        if (validSession()) setMessage('Recording interrupted. Try again.');
        stop();
      };
      next.onstop = () => {
        media.getTracks().forEach((track) => track.stop());
        if (timer.current) clearTimeout(timer.current);
        if (!validSession()) return;
        setRecording(false);
        if (!failed && size > 0) setClip(new Blob(chunks, { type: next.mimeType }));
        else releaseCapture();
      };
      next.start(250);
      setRecording(true);
      timer.current = setTimeout(stop, MAX_MS);
    } catch {
      stream.current?.getTracks().forEach((track) => track.stop());
      if (validSession()) releaseCapture();
      if (validSession()) setMessage('Microphone unavailable. Check browser permission, or reopen Story directly after saving any draft. You can still type your note.');
    } finally {
      if (validSession()) setStarting(false);
    }
  }

  async function transcribe() {
    if (!clip || !validSession() || request.current) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setMessage('');
    try {
      const form = new FormData();
      form.append('file', clip, clip.type.startsWith('audio/mp4') ? 'note.m4a' : 'note.webm');
      const result = await apiClient.upload<{ text: string }>('/story/voice/transcribe', form, {
        signal: controller.signal,
        timeout: 30_000,
      });
      if (!validSession() || controller.signal.aborted) return;
      onTranscript(result.text);
      setClip(null);
      releaseCapture();
      setMessage('Review the transcript before saving. Shorten it if needed.');
    } catch {
      if (validSession() && !controller.signal.aborted) setMessage('Transcription failed. Retry or discard the recording.');
    } finally {
      request.current = null;
      if (validSession()) setBusy(false);
    }
  }

  if (!available) return null;
  return (
    <div className="mt-2 space-y-2">
      <p className="text-xs text-muted-foreground">
        Record up to 60 seconds. Audio stays in this tab until you choose to send it to Cartesia.
        Only the reviewed text is saved. Avoid recording other people without permission.
      </p>
      <div className="flex flex-wrap gap-2">
        {recording ? (
          <Button size="sm" type="button" onClick={stop}>Stop recording</Button>
        ) : clip ? (
          <>
            <Button size="sm" type="button" disabled={busy} onClick={() => void transcribe()}>
              {busy ? 'Transcribing…' : 'Transcribe with Cartesia'}
            </Button>
            <Button size="sm" type="button" variant="outline" disabled={busy} onClick={() => { setClip(null); releaseCapture(); }}>
              Discard audio
            </Button>
          </>
        ) : (
          <Button size="sm" type="button" variant="outline" disabled={disabled || starting} onClick={() => void start()}>
            {starting ? 'Opening microphone…' : 'Record voice note'}
          </Button>
        )}
      </div>
      {recording && <p role="status" className="text-sm">Recording…</p>}
      {message && <p role="status" className="text-xs text-muted-foreground">{message}</p>}
    </div>
  );
}

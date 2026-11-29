'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { StoryVoiceNote } from '@/components/story-voice-note';
import { Button } from '@/components/ui/button';
import { apiClient } from '@/lib/api/client';
import { journalNotesApi, type JournalNote, type JournalNoteInput } from '@/lib/api/journal-notes';
import { useAuthStore, type AuthPet } from '@/lib/stores/auth-store';

export function PrivateJournalNotes({ ownerId, token }: { ownerId: string; token: string }) {
  const [pets, setPets] = useState<AuthPet[]>([]);
  const [petId, setPetId] = useState('');
  const [petsLoading, setPetsLoading] = useState(true);
  const [petsError, setPetsError] = useState(false);
  const [petRevision, setPetRevision] = useState(0);
  const [draft, setDraft] = useState('');
  const [source, setSource] = useState<JournalNote['source']>('TYPED');
  const [voiceActive, setVoiceActive] = useState(false);
  const voiceLock = useRef(false);
  const setCaptureActive = useCallback((value: boolean) => {
    voiceLock.current = value;
    setVoiceActive(value);
  }, []);
  const [pending, setPending] = useState<JournalNoteInput | null>(null);
  const [notes, setNotes] = useState<JournalNote[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [listLoading, setListLoading] = useState(false);
  const [listError, setListError] = useState(false);
  const [working, setWorking] = useState(false);
  const [message, setMessage] = useState('');
  const operation = useRef<AbortController | null>(null);
  const listing = useRef<AbortController | null>(null);
  const active = useRef(false);

  const valid = useCallback(
    () => active.current && useAuthStore.getState().user?.id === ownerId &&
      useAuthStore.getState().token === token,
    [ownerId, token]
  );

  useEffect(() => {
    active.current = true;
    const controller = new AbortController();
    const cleanup = () => {
      active.current = false;
      controller.abort();
      operation.current?.abort();
      listing.current?.abort();
    };
    const unsubscribe = useAuthStore.subscribe((state) => {
      if (state.user?.id !== ownerId || state.token !== token) cleanup();
    });
    setPetsLoading(true);
    setPetsError(false);
    void apiClient.get<{ pets: (AuthPet & { ownerId: string })[] }>('/pets/me', { params: { take: 100 }, signal: controller.signal }).then((response) => {
      const rows = response.pets.filter((pet) => pet.ownerId === ownerId);
      if (!valid() || controller.signal.aborted) return;
      setPets(rows);
      setPetId((prior) => rows.some((pet) => pet.id === prior) ? prior : rows.length === 1 ? rows[0].id : '');
    }).catch(() => {
      if (valid() && !controller.signal.aborted) {
        setPets([]);
        setPetId('');
        setPetsError(true);
      }
    }).finally(() => {
      if (valid() && !controller.signal.aborted) setPetsLoading(false);
    });
    return () => {
      unsubscribe();
      cleanup();
    };
  }, [ownerId, token, petRevision, valid]);

  const load = useCallback(async (scope: string, cursor?: string) => {
    listing.current?.abort();
    if (!scope || !valid()) return;
    const controller = new AbortController();
    listing.current = controller;
    setListLoading(true);
    setListError(false);
    if (!cursor) {
      setNotes([]);
      setNextCursor(null);
    }
    try {
      const page = await journalNotesApi.list(scope, cursor, controller.signal);
      if (!valid() || controller.signal.aborted) return;
      setNotes((prior) => cursor
        ? [...new Map([...prior, ...page.notes].map((note) => [note.id, note])).values()]
        : page.notes);
      setNextCursor(page.nextCursor);
    } catch {
      if (valid() && !controller.signal.aborted) setListError(true);
    } finally {
      if (valid() && !controller.signal.aborted) setListLoading(false);
    }
  }, [valid]);

  useEffect(() => {
    void load(petId);
    return () => listing.current?.abort();
  }, [petId, load]);

  function choosePet(next: string) {
    if (pending || operation.current || voiceLock.current || draft.trim()) return;
    listing.current?.abort();
    setNotes([]);
    setNextCursor(null);
    setListError(false);
    setMessage('');
    setPetId(next);
  }

  async function save() {
    if (!valid() || operation.current || voiceLock.current || !petId || !draft.trim()) return;
    if (draft.length > 4000 || !pets.some((pet) => pet.id === petId)) return;
    let input = pending;
    if (!input) {
      try {
        input = {
          petId,
          requestId: crypto.randomUUID(),
          text: draft.trim(),
          source,
          occurredAt: new Date().toISOString(),
        };
      } catch {
        setMessage('A secure browser connection is required to save a note.');
        return;
      }
      setPending(input);
    }
    const controller = new AbortController();
    operation.current = controller;
    setWorking(true);
    setMessage('');
    try {
      const saved = await journalNotesApi.create(input, controller.signal);
      if (!valid() || controller.signal.aborted) return;
      setPending(null);
      setDraft('');
      setSource('TYPED');
      setMessage('Private note saved.');
      await load(saved.petId);
    } catch {
      if (valid() && !controller.signal.aborted) {
        setMessage('Save not confirmed. Retry the same note without creating another copy.');
      }
    } finally {
      operation.current = null;
      if (valid()) setWorking(false);
    }
  }

  async function remove(note: JournalNote) {
    if (!valid() || operation.current || voiceLock.current || pending || note.petId !== petId) return;
    if (!window.confirm('Delete this private note? This cannot be undone.')) return;
    const controller = new AbortController();
    operation.current = controller;
    setWorking(true);
    setMessage('');
    try {
      await journalNotesApi.remove(note.id, controller.signal);
      if (!valid() || controller.signal.aborted) return;
      setMessage('Note deleted.');
      await load(petId);
    } catch {
      if (valid() && !controller.signal.aborted) setMessage('Deletion not confirmed. Refresh your notes.');
    } finally {
      operation.current = null;
      if (valid()) setWorking(false);
    }
  }

  function abandon() {
    if (operation.current || !pending) return;
    if (!window.confirm('The earlier save may have succeeded. Stop retrying and check your journal before creating another note?')) return;
    setPending(null);
    setDraft('');
    setSource('TYPED');
    setMessage('Check the journal for the earlier note.');
    void load(petId);
  }

  return (
    <div className="space-y-5">
      <section className="surface-soft space-y-3 rounded-3xl p-4">
        <h2 className="text-lg font-semibold">Capture an observation</h2>
        <p className="text-sm text-muted-foreground">Only you can see these notes. They do not change training scores.</p>
        <label className="block text-sm font-medium">
          Dog
          <select
            value={petId}
            disabled={petsLoading || working || voiceActive || Boolean(pending) || Boolean(draft.trim())}
            onChange={(event) => choosePet(event.target.value)}
            className="mt-1 w-full rounded-xl border border-border bg-background p-2"
          >
            <option value="">{petsLoading ? 'Loading dogs…' : 'Choose a dog'}</option>
            {pets.map((pet) => <option key={pet.id} value={pet.id}>{pet.name}</option>)}
          </select>
        </label>
        {petsError && <Button variant="outline" onClick={() => setPetRevision((value) => value + 1)}>Retry dogs</Button>}
        {!petsLoading && !petsError && pets.length === 0 && <p className="text-sm">Add an owned pet to start a journal.</p>}
        {petId && (
          <>
            <label className="block text-sm font-medium">
              What happened?
              <textarea
                value={draft}
                disabled={working || Boolean(pending)}
                maxLength={4000}
                onChange={(event) => {
                  setDraft(event.target.value);
                  if (!event.target.value.trim()) setSource('TYPED');
                }}
                className="mt-1 min-h-28 w-full rounded-xl border border-border bg-background p-3"
                placeholder="A little moment worth remembering…"
              />
            </label>
            {!pending && (
              <StoryVoiceNote
                key={petId}
                disabled={working}
                onCaptureActive={setCaptureActive}
                onTranscript={(text) => {
                  if (!valid() || operation.current) return;
                  setDraft((prior) => (prior ? prior + '\n' + text : text));
                  setSource('VOICE_REVIEWED');
                }}
              />
            )}
            <p className="text-xs text-muted-foreground">{draft.length}/4000 characters</p>
            {draft.length > 4000 && <p role="status">Shorten your transcript before saving.</p>}
            <div className="flex flex-wrap gap-2">
              <Button disabled={working || voiceActive || !draft.trim() || draft.length > 4000} onClick={() => void save()}>
                {working ? 'Working…' : pending ? 'Retry same note' : 'Save private note'}
              </Button>
              {pending ? (
                <Button variant="outline" disabled={working} onClick={abandon}>Stop retrying</Button>
              ) : draft && (
                <Button variant="outline" disabled={working || voiceActive} onClick={() => { setDraft(''); setSource('TYPED'); }}>Clear draft</Button>
              )}
            </div>
          </>
        )}
        {message && <p role="status" className="text-sm text-muted-foreground">{message}</p>}
      </section>
      {petId && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">Private notes</h2>
            <Button size="sm" variant="outline" disabled={listLoading || working} onClick={() => void load(petId)}>Refresh</Button>
          </div>
          {listLoading && <p role="status" className="text-sm">Loading notes…</p>}
          {listError && <p role="alert" className="text-sm">Notes unavailable. Refresh to try again.</p>}
          {!listLoading && !listError && notes.length === 0 && <p className="text-sm text-muted-foreground">Your first observation starts here.</p>}
          {notes.map((note) => (
            <article key={note.id} className="surface-soft space-y-2 rounded-2xl p-4">
              <p className="text-xs text-muted-foreground">
                {new Date(note.occurredAt).toLocaleString()} · {note.source === 'VOICE_REVIEWED' ? 'Voice-reviewed' : 'Written'}
              </p>
              <p className="whitespace-pre-wrap break-words text-sm">{note.text}</p>
              <Button size="sm" variant="ghost" disabled={working || voiceActive || Boolean(pending)} onClick={() => void remove(note)}>Delete note</Button>
            </article>
          ))}
          {nextCursor && <Button variant="outline" disabled={listLoading || working} onClick={() => void load(petId, nextCursor)}>Load older notes</Button>}
        </section>
      )}
    </div>
  );
}

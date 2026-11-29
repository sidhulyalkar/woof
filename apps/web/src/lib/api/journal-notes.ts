import { apiClient } from './client';

export type JournalNote = {
  id: string;
  petId: string;
  text: string;
  source: 'TYPED' | 'VOICE_REVIEWED';
  occurredAt: string;
  createdAt: string;
};

export type JournalNoteInput = {
  petId: string;
  requestId: string;
  text: string;
  source: JournalNote['source'];
  occurredAt: string;
};

export type JournalNotesPage = { notes: JournalNote[]; nextCursor: string | null };

export const journalNotesApi = {
  list: (petId: string, cursor?: string, signal?: AbortSignal) =>
    apiClient.get<JournalNotesPage>('/journal/notes', {
      params: { petId, ...(cursor ? { cursor } : {}) },
      signal,
    }),
  create: (input: JournalNoteInput, signal?: AbortSignal) =>
    apiClient.post<JournalNote & { visibility: 'PRIVATE' }>('/journal/notes', input, {
      signal,
      timeout: 15_000,
    }),
  remove: (id: string, signal?: AbortSignal) =>
    apiClient.delete<{ deleted: boolean }>(`/journal/notes/${encodeURIComponent(id)}`, {
      signal,
    }),
};

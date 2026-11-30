import { create } from 'axios';
import * as SecureStore from 'expo-secure-store';
import { ACCESS_TOKEN_KEY, API_URL } from './client';
import { bindPrivateSession } from '../media/bound-private-session';

export type PrivateNote = {
  id: string; petId: string; text: string; source: 'TYPED' | 'VOICE_REVIEWED';
  occurredAt: string; createdAt: string;
};
export type NoteInput = {
  petId: string; requestId: string; text: string; source: 'TYPED'; occurredAt: string;
};
export type JournalPet = { id: string; name: string; ownerId: string };
export async function bindNativeJournal(ownerId: string, active: () => boolean) {
  const client = create({ baseURL: API_URL, timeout: 15_000 });
  const headers = (token: string) => ({ Authorization: `Bearer ${token}` });
  const session = await bindPrivateSession(ownerId, {
    active,
    readToken: () => SecureStore.getItemAsync(ACCESS_TOKEN_KEY),
    verifyOwner: async (token) => {
      try {
        return (await client.get<{ id: string }>('/auth/me', { headers: headers(token) })).data.id;
      } catch {
        throw new Error('Private journal account could not be verified');
      }
    },
  });
  return {
    pets: () => session.run(async (token) => {
      const result = await client.get<{ pets: JournalPet[] }>('/pets/me', { headers: headers(token), params: { take: 100 } });
      return result.data.pets.filter((pet) => pet.ownerId === ownerId);
    }),
    requestId: () => session.run(async (token) => {
      const { data } = await client.get<{ requestId: string }>('/journal/notes/request-id', { headers: headers(token) });
      if (!/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(data.requestId)) {
        throw new Error('Invalid journal request identity');
      }
      return data.requestId;
    }),
    list: (petId: string, cursor?: string) => session.run(async (token) => {
      const { data } = await client.get<{ notes: PrivateNote[]; nextCursor: string | null }>('/journal/notes', {
        headers: headers(token), params: { petId, ...(cursor ? { cursor } : {}) },
      });
      if (data.notes.some((note) => note.petId !== petId)) throw new Error('Private journal scope mismatch');
      return data;
    }),
    save: (input: NoteInput) => session.run(async (token) => {
      const { data } = await client.post<PrivateNote & { visibility: string }>('/journal/notes', input, { headers: headers(token) });
      if (data.petId !== input.petId || data.visibility !== 'PRIVATE' || data.text !== input.text) {
        throw new Error('Private journal receipt mismatch');
      }
      return data;
    }),
    remove: (id: string) => session.run(async (token) => {
      const { data } = await client.delete<{ deleted: boolean }>(`/journal/notes/${encodeURIComponent(id)}`, { headers: headers(token) });
      if (!data.deleted) throw new Error('Private journal deletion not confirmed');
    }),
  };
}

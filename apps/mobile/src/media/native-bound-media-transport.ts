import { create } from 'axios';
import * as SecureStore from 'expo-secure-store';
import * as FileSystem from 'expo-file-system/legacy';
import { ACCESS_TOKEN_KEY, API_URL } from '../api/client';
import { bindPrivateSession } from './bound-private-session';
import type { MediaCheckpointTransport, Reservation } from './durable-media-checkpoint';
import { privateMediaFileUri } from './native-private-media-files';

type Status = { assetId: string; petId: string; status: string };

/** The isolated client never installs the mutable global authentication interceptor. */
export async function createBoundMediaTransport(
  ownerId: string,
  petId: string,
  active: () => boolean
): Promise<MediaCheckpointTransport> {
  const client = create({ baseURL: API_URL, timeout: 15_000 });
  const headers = (token: string) => ({ Authorization: `Bearer ${token}` });
  const session = await bindPrivateSession(ownerId, {
    active,
    readToken: () => SecureStore.getItemAsync(ACCESS_TOKEN_KEY),
    verifyOwner: async (token) => {
      try {
        const response = await client.get<{ id: string }>('/auth/me', { headers: headers(token) });
        return response.data.id;
      } catch {
        throw new Error('Private capture account could not be verified');
      }
    },
  });

  const status = (assetId: string) =>
    session.run(async (token) => {
      const response = await client.get<Status>(
        `/media-library/uploads/${encodeURIComponent(assetId)}/status`,
        { headers: headers(token) }
      );
      return response.data;
    });

  return {
    status,
    reserve: async (input) => {
      if (input.petId !== petId) throw new Error('Private capture pet mismatch');
      return session.run(async (token) => {
        const response = await client.post<Reservation>('/media-library/uploads/intents', input, {
          headers: headers(token),
        });
        return response.data;
      });
    },
    put: async (fileId, reservation) => {
      await session.assertCurrent();
      if (!reservation.uploadUrl) throw new Error('Private upload authorization unavailable');
      const url = new URL(reservation.uploadUrl);
      if (url.protocol !== 'https:' || url.username || url.password) {
        throw new Error('Invalid private upload authorization');
      }
      // Only the expected signed storage headers are allowed. Do not send the
      // API bearer token, cookies or arbitrary server-supplied credentials.
      const permitted = new Set(['content-type', 'content-length', 'if-none-match', 'x-amz-meta-expected-size']);
      if (Object.keys(reservation.requiredHeaders).some((name) => !permitted.has(name.toLowerCase()))) {
        throw new Error('Unexpected private upload headers');
      }
      const createOnly = Object.entries(reservation.requiredHeaders).some(
        ([name, value]) => name.toLowerCase() === 'if-none-match' && value === '*'
      );
      if (!createOnly) throw new Error('Create-only private upload required');
      return session.run(async () => {
        const result = await FileSystem.uploadAsync(
          reservation.uploadUrl!,
          privateMediaFileUri(ownerId, fileId),
          {
            httpMethod: 'PUT',
            uploadType: FileSystem.FileSystemUploadType.BINARY_CONTENT,
            headers: reservation.requiredHeaders,
          }
        );
        if (result.status === 412) return 'ALREADY_EXISTS';
        if (result.status >= 200 && result.status < 300) return 'STORED';
        throw new Error('Private media transfer not confirmed');
      });
    },
    complete: async (assetId) => {
      await session.run(async (token) => {
        const response = await client.post<{ id: string; status: string }>(
          '/media-library/uploads/complete',
          { assetId },
          { headers: headers(token) }
        );
        if (response.data.id !== assetId || response.data.status !== 'READY') {
          throw new Error('Private media completion not confirmed');
        }
      });
      const receipt = await status(assetId);
      if (receipt.assetId !== assetId || receipt.petId !== petId || receipt.status !== 'READY') {
        throw new Error('Private media completion identity changed');
      }
      return { id: receipt.assetId, petId: receipt.petId };
    },
  };
}

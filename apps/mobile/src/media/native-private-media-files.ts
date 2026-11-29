import * as FileSystem from 'expo-file-system/legacy';
import type { PrivateMediaFiles } from './private-media-staging';

const OWNER = /^[A-Za-z0-9_-]{1,128}$/;
const FILE = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function directory(ownerId: string) {
  if (!OWNER.test(ownerId) || !FileSystem.documentDirectory) {
    throw new Error('Private media staging directory unavailable');
  }
  return `${FileSystem.documentDirectory}woof-private-media-v1/${ownerId}/`;
}

export function privateMediaFileUri(ownerId: string, fileId: string) {
  if (!FILE.test(fileId)) throw new Error('Invalid private media file identity');
  return `${directory(ownerId)}${fileId.toLowerCase()}.media`;
}

export const nativePrivateMediaFiles: PrivateMediaFiles = {
  async exists(ownerId, fileId) {
    return (await FileSystem.getInfoAsync(privateMediaFileUri(ownerId, fileId))).exists;
  },
  async copy(ownerId, fileId, sourceUri) {
    const dest = privateMediaFileUri(ownerId, fileId);
    const partial = dest + '.partial';
    await FileSystem.makeDirectoryAsync(directory(ownerId), { intermediates: true });
    if ((await FileSystem.getInfoAsync(dest)).exists || (await FileSystem.getInfoAsync(partial)).exists) {
      throw new Error('Private media file identity already exists');
    }
    await FileSystem.copyAsync({ from: sourceUri, to: partial });
    // Same-directory move publishes the copied file only after copy returns.
    // No deletion on ambiguous failure; explicit orphan reconciliation is future work.
    await FileSystem.moveAsync({ from: partial, to: dest });
  },
  async size(ownerId, fileId) {
    const info = await FileSystem.getInfoAsync(privateMediaFileUri(ownerId, fileId));
    if (!info.exists || info.isDirectory || typeof info.size !== 'number') {
      throw new Error('Staged media is unavailable');
    }
    return info.size;
  },
};

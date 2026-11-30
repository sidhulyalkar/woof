import * as FileSystem from 'expo-file-system/legacy';
import type { LifecycleFiles } from './private-media-lifecycle';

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

export const nativePrivateMediaFiles: LifecycleFiles = {
  async list(ownerId) {
    const root = directory(ownerId);
    const info = await FileSystem.getInfoAsync(root);
    if (!info.exists) return [];
    if (!info.isDirectory) throw new Error('Invalid private media staging directory');
    const entries = [];
    for (const name of await FileSystem.readDirectoryAsync(root)) {
      const match = /^([0-9a-f-]+)\.media(\.partial)?$/.exec(name);
      if (!match || !FILE.test(match[1])) {
        throw new Error('Unexpected private media directory entry');
      }
      const child = await FileSystem.getInfoAsync(root + name);
      if (!child.exists || child.isDirectory || typeof child.size !== 'number') {
        throw new Error('Invalid private media directory entry');
      }
      entries.push({ fileId: match[1], partial: Boolean(match[2]), sizeBytes: child.size });
    }
    return entries;
  },
  async remove(ownerId, entry) {
    const uri = privateMediaFileUri(ownerId, entry.fileId) + (entry.partial ? '.partial' : '');
    const info = await FileSystem.getInfoAsync(uri);
    if (info.exists && info.isDirectory) throw new Error('Invalid staged media file');
    await FileSystem.deleteAsync(uri, { idempotent: true });
  },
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

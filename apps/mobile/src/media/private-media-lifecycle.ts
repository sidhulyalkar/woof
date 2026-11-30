import { decodeMediaCheckpoint, type MediaCheckpoint, type MediaCheckpointStore } from './durable-media-checkpoint';
import { stagePrivateMedia, type PrivateMediaFiles } from './private-media-staging';

export const LOCAL_LIMIT = 512 * 1024 * 1024;
export const ITEM_LIMIT = 500 * 1024 * 1024;
export type LocalEntry = { fileId: string; partial: boolean; sizeBytes: number };
export type LifecycleFiles = PrivateMediaFiles & {
  list(ownerId: string): Promise<LocalEntry[]>;
  remove(ownerId: string, entry: Pick<LocalEntry, 'fileId' | 'partial'>): Promise<void>;
};
export type LifecycleStore = MediaCheckpointStore & { clear(ownerId: string): Promise<void> };
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
function check(active: () => boolean) {
  if (!active()) throw new Error('Private media session ended');
}

// Caller must serialize staging, recovery, and cleanup for this owner.
export async function inspectLocalMedia(ownerId: string, store: LifecycleStore, files: LifecycleFiles, active: () => boolean) {
  check(active);
  const raw = await store.read(ownerId);
  check(active);
  const checkpoint = raw ? decodeMediaCheckpoint(raw, ownerId) : null;
  const entries = await files.list(ownerId);
  check(active);
  const seen = new Set<string>();
  let usedBytes = 0;
  for (const entry of entries) {
    const key = entry.fileId.toLowerCase() + ':' + entry.partial;
    if (!UUID.test(entry.fileId) || typeof entry.partial !== 'boolean' ||
        !Number.isSafeInteger(entry.sizeBytes) || entry.sizeBytes < 0 || seen.has(key)) {
      throw new Error('Invalid private media inventory');
    }
    seen.add(key);
    usedBytes += entry.sizeBytes;
    if (!Number.isSafeInteger(usedBytes)) throw new Error('Invalid private media inventory');
  }
  const referenced = (entry: LocalEntry) => entry.fileId.toLowerCase() === checkpoint?.fileId.toLowerCase();
  return { checkpoint, usedBytes, orphans: entries.filter((entry) => !referenced(entry)),
    missingFile: Boolean(checkpoint && !entries.some((entry) => !entry.partial && referenced(entry))) };
}

export async function stageBoundedPrivateMedia(input: MediaCheckpoint, uri: string, store: LifecycleStore, files: LifecycleFiles, active: () => boolean) {
  const checkpoint = decodeMediaCheckpoint(input, input.ownerId);
  if (checkpoint.sizeBytes > ITEM_LIMIT) throw new Error('Selected media exceeds local item limit');
  const inventory = await inspectLocalMedia(checkpoint.ownerId, store, files, active);
  if (inventory.usedBytes + checkpoint.sizeBytes > LOCAL_LIMIT) throw new Error('Private staging limit reached');
  return stagePrivateMedia(checkpoint, uri, store, files, active);
}

export async function finishLocalCapture(ownerId: string, requestId: string, mode: 'SAVED' | 'DISCARD_CONFIRMED', store: LifecycleStore, files: LifecycleFiles, active: () => boolean) {
  const { checkpoint } = await inspectLocalMedia(ownerId, store, files, active);
  if (!checkpoint || checkpoint.requestId !== requestId) throw new Error('Checkpoint identity changed');
  if (mode === 'SAVED' && checkpoint.stage !== 'SAVED') throw new Error('Capture is not confirmed saved');
  if (mode !== 'SAVED' && mode !== 'DISCARD_CONFIRMED') throw new Error('Explicit discard required');
  for (const partial of [false, true]) {
    check(active);
    await files.remove(ownerId, { fileId: checkpoint.fileId, partial });
  }
  check(active);
  await store.clear(ownerId);
  check(active);
}

export async function discardLocalOrphan(ownerId: string, entry: Pick<LocalEntry, 'fileId' | 'partial'>, confirmed: boolean, store: LifecycleStore, files: LifecycleFiles, active: () => boolean) {
  if (!confirmed) throw new Error('Explicit discard required');
  const { orphans } = await inspectLocalMedia(ownerId, store, files, active);
  const orphan = orphans.find((item) => item.fileId === entry.fileId && item.partial === entry.partial);
  if (!orphan) throw new Error('File is not an unreferenced local capture');
  check(active);
  await files.remove(ownerId, orphan);
  check(active);
}

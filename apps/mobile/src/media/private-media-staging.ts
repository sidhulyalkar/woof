import { decodeMediaCheckpoint, type MediaCheckpoint, type MediaCheckpointStore } from './durable-media-checkpoint';

export type PrivateMediaFiles = {
  exists: (ownerId: string, fileId: string) => Promise<boolean>;
  copy: (ownerId: string, fileId: string, sourceUri: string) => Promise<void>;
  size: (ownerId: string, fileId: string) => Promise<number>;
};

/**
 * Serialize all staging and recovery operations per owner at the calling boundary.
 * A file is durable before PREPARED becomes visible to the recovery engine.
 * Never delete an ambiguous copy or checkpoint automatically.
 */
export async function stagePrivateMedia(
  input: MediaCheckpoint,
  sourceUri: string,
  store: MediaCheckpointStore,
  files: PrivateMediaFiles,
  active: () => boolean
): Promise<MediaCheckpoint> {
  const checkpoint = decodeMediaCheckpoint(input, input.ownerId);
  function assertActive() {
    if (!active()) throw new Error('Private media session ended');
  }
  assertActive();
  if (checkpoint.stage !== 'PREPARED') throw new Error('Only new media may be staged');
  if (!sourceUri.startsWith('file://')) throw new Error('A selected local file is required');
  const existing = await store.read(checkpoint.ownerId);
  assertActive();
  if (existing) throw new Error('Resolve the existing private media checkpoint first');
  const exists = await files.exists(checkpoint.ownerId, checkpoint.fileId);
  assertActive();
  if (exists) throw new Error('Private media file identity already exists');
  await files.copy(checkpoint.ownerId, checkpoint.fileId, sourceUri);
  assertActive();
  const size = await files.size(checkpoint.ownerId, checkpoint.fileId);
  assertActive();
  if (size !== checkpoint.sizeBytes) throw new Error('Staged media size does not match selection');
  await store.write(checkpoint);
  assertActive();
  return checkpoint;
}

export async function verifyStagedMedia(
  input: MediaCheckpoint,
  ownerId: string,
  files: PrivateMediaFiles,
  active: () => boolean
): Promise<void> {
  const checkpoint = decodeMediaCheckpoint(input, ownerId);
  if (!active()) throw new Error('Private media session ended');
  if (checkpoint.stage === 'SAVED' || checkpoint.stage === 'COMPLETING') return;
  const size = await files.size(ownerId, checkpoint.fileId);
  if (!active()) throw new Error('Private media session ended');
  if (size !== checkpoint.sizeBytes) throw new Error('Staged media is unavailable or changed');
}

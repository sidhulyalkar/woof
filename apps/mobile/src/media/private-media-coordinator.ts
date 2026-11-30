import {
  prepareMediaCheckpoint,
  resumeMediaCheckpoint,
  type MediaCheckpoint,
  type MediaCheckpointTransport,
} from './durable-media-checkpoint';
import {
  discardLocalOrphan,
  finishLocalCapture,
  inspectLocalMedia,
  stageBoundedPrivateMedia,
  type LifecycleFiles,
  type LifecycleStore,
  type LocalEntry,
} from './private-media-lifecycle';
import { verifyStagedMedia } from './private-media-staging';

// The lock is module-wide, not screen-specific: two mounted screens cannot
// independently stage or remove the same owner's private media.
const activeOwners = new Set<string>();
export async function withPrivateMediaOwner<T>(
  ownerId: string,
  active: () => boolean,
  operation: () => Promise<T>
): Promise<T> {
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(ownerId)) throw new Error('Invalid private media owner');
  if (!active()) throw new Error('Private media session ended');
  if (activeOwners.has(ownerId)) throw new Error('Private media operation already in progress');
  activeOwners.add(ownerId);
  try {
    const result = await operation();
    if (!active()) throw new Error('Private media session ended');
    return result;
  } finally {
    activeOwners.delete(ownerId);
  }
}

type Dependencies = {
  store: LifecycleStore;
  files: LifecycleFiles;
  active: () => boolean;
  createTransport: (petId: string) => Promise<MediaCheckpointTransport>;
  // No insecure random fallback. Native binding must supply a qualified UUIDv4 source.
  newUuid: () => string;
};

type Selection = {
  petId: string;
  filename: string;
  mimeType: string;
  sizeBytes: number;
  uri: string;
};

export function createPrivateMediaCoordinator(ownerId: string, deps: Dependencies) {
  const { store, files, active } = deps;
  const run = <T>(operation: () => Promise<T>) => withPrivateMediaOwner(ownerId, active, operation);
  return {
    inspect: () => run(() => inspectLocalMedia(ownerId, store, files, active)),
    stage: (selection: Selection) => run(async () => {
      const { uri, ...metadata } = selection;
      const requestId = deps.newUuid();
      const fileId = deps.newUuid();
      if (requestId.toLowerCase() === fileId.toLowerCase()) {
        throw new Error('Private media identities must be distinct');
      }
      const checkpoint = prepareMediaCheckpoint({ ownerId, ...metadata, requestId, fileId });
      return stageBoundedPrivateMedia(checkpoint, uri, store, files, active);
    }),
    synchronize: (requestId: string) => run(async (): Promise<MediaCheckpoint> => {
      const { checkpoint } = await inspectLocalMedia(ownerId, store, files, active);
      if (!checkpoint || checkpoint.requestId !== requestId) {
        throw new Error('Private checkpoint identity changed');
      }
      if (checkpoint.stage === 'SAVED') return checkpoint;
      const transport = await deps.createTransport(checkpoint.petId);
      if (!active()) throw new Error('Private media session ended');
      // Verify local bytes only immediately before a PUT. A lost response can
      // be recovered by checking server status even when the local file is gone.
      const guarded: MediaCheckpointTransport = {
        ...transport,
        put: async (fileId, reservation) => {
          if (fileId !== checkpoint.fileId) throw new Error('Private file identity changed');
          await verifyStagedMedia(checkpoint, ownerId, files, active);
          return transport.put(fileId, reservation);
        },
      };
      return resumeMediaCheckpoint(checkpoint, store, guarded, active);
    }),
    finish: (requestId: string, mode: 'SAVED' | 'DISCARD_CONFIRMED') =>
      run(() => finishLocalCapture(ownerId, requestId, mode, store, files, active)),
    discardOrphan: (entry: Pick<LocalEntry, 'fileId' | 'partial'>, confirmed: boolean) =>
      run(() => discardLocalOrphan(ownerId, entry, confirmed, store, files, active)),
  };
}

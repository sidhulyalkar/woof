import * as SecureStore from 'expo-secure-store';
import { decodeMediaCheckpoint, type MediaCheckpointStore } from './durable-media-checkpoint';

// One pending checkpoint per account. Keep large selected bytes out of the keychain.
// The app-private file staging layer is deliberately separate.
function key(ownerId: string) {
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(ownerId)) throw new Error('Invalid checkpoint owner');
  return `woof.private-media.v1.${ownerId}`;
}

const options = { keychainAccessible: SecureStore.WHEN_UNLOCKED_THIS_DEVICE_ONLY };

export const secureMediaCheckpointStore: MediaCheckpointStore = {
  async read(ownerId) {
    const raw = await SecureStore.getItemAsync(key(ownerId), options);
    if (raw === null) return null;
    return decodeMediaCheckpoint(JSON.parse(raw), ownerId);
  },
  async write(checkpoint) {
    const validated = decodeMediaCheckpoint(checkpoint, checkpoint.ownerId);
    await SecureStore.setItemAsync(key(validated.ownerId), JSON.stringify(validated), options);
  },
};

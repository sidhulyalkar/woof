// In-memory upload checkpoint. Never mint a new intent after an ambiguous response.
export type UploadStage = 'NEW' | 'REQUESTING' | 'UPLOAD' | 'COMPLETE' | 'SAVED';

export type UploadEntry<Item, Intent> = {
  item: Item;
  stage: UploadStage;
  intent?: Intent;
};

export type UploadBatch<Item, Intent> = {
  petId: string;
  entries: UploadEntry<Item, Intent>[];
};

export function createUploadBatch<Item, Intent>(
  petId: string,
  items: readonly Item[]
): UploadBatch<Item, Intent> {
  return { petId, entries: items.map((item) => ({ item, stage: 'NEW' })) };
}

export function uploadProgress<Item, Intent>(batch: UploadBatch<Item, Intent>) {
  return {
    total: batch.entries.length,
    saved: batch.entries.filter((entry) => entry.stage === 'SAVED').length,
    blocked: batch.entries.some((entry) => entry.stage === 'REQUESTING'),
  };
}

export async function runPrivateUploadBatch<Item, Intent>(
  batch: UploadBatch<Item, Intent>,
  transport: {
    createIntent: (petId: string, item: Item) => Promise<Intent>;
    put: (intent: Intent, item: Item) => Promise<void>;
    complete: (intent: Intent) => Promise<void>;
  },
  active: () => boolean,
  onProgress: () => void
): Promise<void> {
  function assertActive() {
    if (!active()) throw new Error('Upload session ended');
  }

  for (const entry of batch.entries) {
    assertActive();
    if (entry.stage === 'SAVED') continue;
    if (entry.stage === 'REQUESTING') {
      throw new Error('Upload intent result unknown; do not create a duplicate');
    }
    if (entry.stage === 'NEW') {
      entry.stage = 'REQUESTING';
      onProgress();
      entry.intent = await transport.createIntent(batch.petId, entry.item);
      entry.stage = 'UPLOAD';
      onProgress();
    }

    assertActive();
    const intent = entry.intent;
    if (!intent) throw new Error('Missing upload intent');
    if (entry.stage === 'UPLOAD') {
      await transport.put(intent, entry.item);
      entry.stage = 'COMPLETE';
      onProgress();
    }

    assertActive();
    if (entry.stage === 'COMPLETE') {
      await transport.complete(intent);
      entry.stage = 'SAVED';
      onProgress();
    }
  }
}

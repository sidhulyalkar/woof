// A durable checkpoint contains no bearer token, signed URL, or absolute file path.
export type MediaCheckpoint = {
  version: 1;
  ownerId: string;
  requestId: string;
  petId: string;
  fileId: string;
  filename: string;
  mimeType: string;
  sizeBytes: number;
  stage: 'PREPARED' | 'RESERVED' | 'PUT_STARTED' | 'COMPLETING' | 'SAVED';
  assetId: string | null;
};

export type MediaCheckpointStore = {
  read: (ownerId: string) => Promise<MediaCheckpoint | null>;
  write: (checkpoint: MediaCheckpoint) => Promise<void>;
};

export type Reservation = {
  assetId: string;
  status: 'PENDING' | 'READY' | 'FAILED';
  uploadUrl: string | null;
  requiredHeaders: Record<string, string>;
};

export type MediaCheckpointTransport = {
  status: (assetId: string) => Promise<{ assetId: string; petId: string; status: string }>;
  reserve: (input: {
    requestId: string;
    petId: string;
    filename: string;
    mimeType: string;
    sizeBytes: number;
    source: 'apple-photos-picker';
    tags: string[];
  }) => Promise<Reservation>;
  put: (fileId: string, reservation: Reservation) => Promise<'STORED' | 'ALREADY_EXISTS'>;
  complete: (assetId: string) => Promise<{ id: string; petId: string }>;
};

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const ID = /^[A-Za-z0-9_-]{1,128}$/;
const STAGES = ['PREPARED', 'RESERVED', 'PUT_STARTED', 'COMPLETING', 'SAVED'] as const;

export function decodeMediaCheckpoint(raw: unknown, ownerId: string): MediaCheckpoint {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('Invalid private media checkpoint');
  }
  const row = raw as Record<string, unknown>;
  const valid =
    row.version === 1 &&
    row.ownerId === ownerId &&
    ID.test(ownerId) &&
    typeof row.requestId === 'string' && UUID.test(row.requestId) &&
    typeof row.petId === 'string' && ID.test(row.petId) &&
    typeof row.fileId === 'string' && UUID.test(row.fileId) &&
    typeof row.filename === 'string' && row.filename.length > 0 && row.filename.length <= 220 &&
    !/[\\/\x00-\x1f]/.test(row.filename) &&
    typeof row.mimeType === 'string' && /^(image|video)\/[a-z0-9.+-]{1,64}$/.test(row.mimeType) &&
    typeof row.sizeBytes === 'number' && Number.isSafeInteger(row.sizeBytes) && row.sizeBytes > 0 &&
    typeof row.stage === 'string' && STAGES.some((stage) => stage === row.stage) &&
    (row.stage === 'PREPARED' ? row.assetId === null : typeof row.assetId === 'string' && ID.test(row.assetId));
  if (!valid) throw new Error('Invalid or foreign private media checkpoint');

  // Whitelist fields rather than carrying arbitrary persisted properties forward.
  return {
    version: 1,
    ownerId,
    requestId: row.requestId as string,
    petId: row.petId as string,
    fileId: row.fileId as string,
    filename: row.filename as string,
    mimeType: row.mimeType as string,
    sizeBytes: row.sizeBytes as number,
    stage: row.stage as MediaCheckpoint['stage'],
    assetId: row.assetId as string | null,
  };
}

export function prepareMediaCheckpoint(
  input: Omit<MediaCheckpoint, 'version' | 'stage' | 'assetId'>
): MediaCheckpoint {
  return decodeMediaCheckpoint(
    { ...input, version: 1, stage: 'PREPARED', assetId: null },
    input.ownerId
  );
}

/**
 * One foreground worker per account. The caller must first durably copy the selected
 * file into private storage and save PREPARED. Never auto-renew or mint another
 * request identity after an ambiguous response. No background execution.
 */
export async function resumeMediaCheckpoint(
  checkpoint: MediaCheckpoint,
  store: MediaCheckpointStore,
  transport: MediaCheckpointTransport,
  active: () => boolean
): Promise<MediaCheckpoint> {
  let current = decodeMediaCheckpoint(checkpoint, checkpoint.ownerId);
  function assertActive() {
    if (!active()) throw new Error('Private media session ended');
  }
  async function persist(stage: MediaCheckpoint['stage'], assetId: string | null) {
    assertActive();
    const next = decodeMediaCheckpoint({ ...current, stage, assetId }, current.ownerId);
    await store.write(next);
    current = next;
    assertActive();
  }

  assertActive();
  if (current.stage === 'SAVED') return current;

  // The durable record, not an arbitrary caller object, is authoritative.
  const stored = await store.read(current.ownerId);
  assertActive();
  if (!stored || JSON.stringify(decodeMediaCheckpoint(stored, current.ownerId)) !== JSON.stringify(current)) {
    throw new Error('Private media checkpoint changed or was not persisted');
  }

  // A known asset must still exist under the selected pet before replaying
  // the reservation. A deleted asset must not be silently recreated.
  if (current.assetId) {
    const status = await transport.status(current.assetId);
    assertActive();
    if (status.assetId !== current.assetId || status.petId !== current.petId) {
      throw new Error('Private media status identity changed');
    }
    if (status.status === 'READY') {
      await persist('SAVED', current.assetId);
      return current;
    }
    if (status.status !== 'PENDING') throw new Error('Private media reservation is unavailable');
  }

  if (current.stage !== 'COMPLETING') {
    const reservation = await transport.reserve({
      requestId: current.requestId,
      petId: current.petId,
      filename: current.filename,
      mimeType: current.mimeType,
      sizeBytes: current.sizeBytes,
      source: 'apple-photos-picker',
      tags: ['apple photos'],
    });
    assertActive();
    if (!ID.test(reservation.assetId) || (current.assetId && current.assetId !== reservation.assetId)) {
      throw new Error('Private media reservation identity changed');
    }
    if (reservation.status === 'READY') {
      await persist('SAVED', reservation.assetId);
      return current;
    }
    if (reservation.status !== 'PENDING') throw new Error('Private media reservation is unavailable');

    const previouslyAttempted = current.stage === 'PUT_STARTED';
    if (!previouslyAttempted) await persist('RESERVED', reservation.assetId);
    if (reservation.uploadUrl) {
      // Refuse an unconditional PUT; a lost response must not allow overwriting
      // a potentially completed object.
      const conditional = Object.entries(reservation.requiredHeaders).some(
        ([key, value]) => key.toLowerCase() === 'if-none-match' && value === '*'
      );
      if (!conditional) throw new Error('Create-only private media upload is not available');
      await persist('PUT_STARTED', reservation.assetId);
      const outcome = await transport.put(current.fileId, reservation);
      assertActive();
      if (outcome !== 'STORED' && outcome !== 'ALREADY_EXISTS') {
        throw new Error('Private media upload not confirmed');
      }
      await persist('COMPLETING', reservation.assetId);
    } else if (!previouslyAttempted) {
      throw new Error('Private media upload window ended before transfer');
    } else {
      // An expired reservation might have a valid object after a lost PUT response.
      // Keep the checkpoint in PUT_STARTED if verification fails.
      const verified = await transport.complete(reservation.assetId);
      assertActive();
      if (verified.id !== reservation.assetId || verified.petId !== current.petId) {
        throw new Error('Private media completion identity changed');
      }
      await persist('SAVED', reservation.assetId);
      return current;
    }
  }

  assertActive();
  const assetId = current.assetId;
  if (!assetId) throw new Error('Private media reservation is missing');
  const verified = await transport.complete(assetId);
  assertActive();
  if (verified.id !== assetId || verified.petId !== current.petId) {
    throw new Error('Private media completion identity changed');
  }
  await persist('SAVED', assetId);
  return current;
}

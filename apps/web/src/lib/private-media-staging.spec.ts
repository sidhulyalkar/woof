import { describe, expect, it, vi } from 'vitest';
import { prepareMediaCheckpoint, type MediaCheckpoint } from '../../../mobile/src/media/durable-media-checkpoint';
import { stagePrivateMedia, verifyStagedMedia } from '../../../mobile/src/media/private-media-staging';

function harness() {
  const checkpoint = prepareMediaCheckpoint({
    ownerId: 'owner-1',
    petId: 'dog-1',
    requestId: '11111111-1111-4111-8111-111111111111',
    fileId: '22222222-2222-4222-8222-222222222222',
    filename: 'walk.jpg',
    mimeType: 'image/jpeg',
    sizeBytes: 100,
  });
  let active = true;
  let current: MediaCheckpoint | null = null;
  const store = {
    read: vi.fn(async () => current),
    write: vi.fn(async (value: MediaCheckpoint) => { current = value; }),
  };
  const files = {
    exists: vi.fn(async () => false),
    copy: vi.fn<(_owner: string, _file: string, _uri: string) => Promise<void>>(async () => {}),
    size: vi.fn(async () => 100),
  };
  return {
    checkpoint, store, files,
    end: () => { active = false; },
    run: (uri = 'file:///selected.jpg') => stagePrivateMedia(checkpoint, uri, store, files, () => active),
  };
}

describe('private media staging', () => {
  it('copies and verifies the selected file before committing metadata', async () => {
    const h = harness();
    await expect(h.run()).resolves.toEqual(h.checkpoint);
    expect(h.files.copy).toHaveBeenCalledWith('owner-1', h.checkpoint.fileId, 'file:///selected.jpg');
    expect(h.files.size.mock.invocationCallOrder[0]).toBeLessThan(h.store.write.mock.invocationCallOrder[0]);
    expect(h.store.write.mock.calls[0][0]).not.toHaveProperty('sourceUri');
  });

  it('does not replace an existing checkpoint or staged identity', async () => {
    const h = harness();
    h.store.read.mockResolvedValueOnce(h.checkpoint);
    await expect(h.run()).rejects.toThrow('existing private media checkpoint');
    h.files.exists.mockResolvedValueOnce(true);
    await expect(h.run()).rejects.toThrow('identity already exists');
    expect(h.files.copy).not.toHaveBeenCalled();
  });

  it('does not publish a checkpoint after a partial copy or size mismatch', async () => {
    const h = harness();
    h.files.copy.mockRejectedValueOnce(new Error('disk full'));
    await expect(h.run()).rejects.toThrow('disk full');
    h.files.size.mockResolvedValueOnce(99);
    await expect(h.run()).rejects.toThrow('size does not match');
    expect(h.store.write).not.toHaveBeenCalled();
  });

  it('stops on session invalidation during staging', async () => {
    const h = harness();
    h.files.copy.mockImplementationOnce(async () => { h.end(); });
    await expect(h.run()).rejects.toThrow('session ended');
    expect(h.store.write).not.toHaveBeenCalled();
  });

  it('rejects remote sources and foreign recovery records', async () => {
    const h = harness();
    await expect(h.run('https://example.com/private')).rejects.toThrow('selected local file');
    await expect(verifyStagedMedia(h.checkpoint, 'owner-2', h.files, () => true)).rejects.toThrow('foreign');
    expect(h.files.copy).not.toHaveBeenCalled();
  });

  it('checks staged bytes before transfer and skips local reads after transfer confirmation', async () => {
    const h = harness();
    h.files.size.mockResolvedValueOnce(0);
    await expect(verifyStagedMedia(h.checkpoint, 'owner-1', h.files, () => true)).rejects.toThrow('changed');
    await expect(verifyStagedMedia({ ...h.checkpoint, stage: 'COMPLETING', assetId: 'asset-1' }, 'owner-1', h.files, () => true)).resolves.toBeUndefined();
    expect(h.files.size).toHaveBeenCalledTimes(1);
  });
});

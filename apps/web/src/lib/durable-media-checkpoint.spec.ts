import { describe, expect, it, vi } from 'vitest';
import {
  decodeMediaCheckpoint,
  prepareMediaCheckpoint,
  resumeMediaCheckpoint,
  type MediaCheckpoint,
  type MediaCheckpointTransport,
} from '../../../mobile/src/media/durable-media-checkpoint';

function harness() {
  const initial = prepareMediaCheckpoint({
    ownerId: 'owner-1',
    petId: 'pet-1',
    requestId: '11111111-1111-4111-8111-111111111111',
    fileId: '22222222-2222-4222-8222-222222222222',
    filename: 'walk.jpg',
    mimeType: 'image/jpeg',
    sizeBytes: 1024,
  });
  let persisted: MediaCheckpoint = initial;
  let active = true;
  const store = {
    read: vi.fn(async () => persisted),
    write: vi.fn(async (next: MediaCheckpoint) => { persisted = next; }),
  };
  const pending = {
    assetId: 'asset-1',
    status: 'PENDING' as const,
    uploadUrl: 'https://storage.example/secret',
    requiredHeaders: { 'If-None-Match': '*' },
  };
  const transport = {
    status: vi.fn<MediaCheckpointTransport['status']>().mockResolvedValue({
      assetId: 'asset-1', petId: 'pet-1', status: 'PENDING',
    }),
    reserve: vi.fn<MediaCheckpointTransport['reserve']>().mockResolvedValue(pending),
    put: vi.fn<MediaCheckpointTransport['put']>().mockResolvedValue('STORED'),
    complete: vi.fn<MediaCheckpointTransport['complete']>().mockResolvedValue({
      id: 'asset-1', petId: 'pet-1',
    }),
  };
  return {
    initial, store, transport, pending,
    checkpoint: () => persisted,
    end: () => { active = false; },
    run: () => resumeMediaCheckpoint(persisted, store, transport, () => active),
  };
}

describe('durable private media checkpoint', () => {
  it('resumes a lost reservation using the same request identity', async () => {
    const h = harness();
    h.transport.reserve.mockRejectedValueOnce(new Error('offline'));
    await expect(h.run()).rejects.toThrow('offline');
    expect(h.checkpoint().stage).toBe('PREPARED');
    await expect(h.run()).resolves.toMatchObject({ stage: 'SAVED', assetId: 'asset-1' });
    expect(h.transport.reserve.mock.calls[0]).toEqual(h.transport.reserve.mock.calls[1]);
    expect(JSON.stringify(h.store.write.mock.calls)).not.toContain('storage.example');
  });

  it('recovers a lost PUT response without overwriting the object', async () => {
    const h = harness();
    h.transport.put.mockRejectedValueOnce(new Error('lost PUT response')).mockResolvedValueOnce('ALREADY_EXISTS');
    await expect(h.run()).rejects.toThrow('lost PUT response');
    expect(h.checkpoint().stage).toBe('PUT_STARTED');
    await expect(h.run()).resolves.toMatchObject({ stage: 'SAVED' });
    expect(h.transport.complete).toHaveBeenCalledTimes(1);
  });

  it('retries only completion after a confirmed PUT', async () => {
    const h = harness();
    h.transport.complete.mockRejectedValueOnce(new Error('offline'));
    await expect(h.run()).rejects.toThrow('offline');
    expect(h.checkpoint().stage).toBe('COMPLETING');
    await h.run();
    expect(h.transport.reserve).toHaveBeenCalledTimes(1);
    expect(h.transport.put).toHaveBeenCalledTimes(1);
    expect(h.transport.complete).toHaveBeenCalledTimes(2);
  });

  it('recovers an expired reservation only if transfer was attempted', async () => {
    const h = harness();
    h.transport.put.mockRejectedValueOnce(new Error('lost response'));
    await expect(h.run()).rejects.toThrow('lost response');
    h.transport.reserve.mockResolvedValue({ ...h.pending, uploadUrl: null });
    await expect(h.run()).resolves.toMatchObject({ stage: 'SAVED' });
    expect(h.transport.put).toHaveBeenCalledTimes(1);
    const fresh = harness();
    fresh.transport.reserve.mockResolvedValue({ ...fresh.pending, uploadUrl: null });
    await expect(fresh.run()).rejects.toThrow('window ended');
    expect(fresh.transport.complete).not.toHaveBeenCalled();
  });

  it('fails closed when the server does not authorize a conditional PUT', async () => {
    const h = harness();
    h.transport.reserve.mockResolvedValue({ ...h.pending, requiredHeaders: {} });
    await expect(h.run()).rejects.toThrow('Create-only');
    expect(h.transport.put).not.toHaveBeenCalled();
  });

  it('does not transfer bytes after a durable checkpoint write fails', async () => {
    const h = harness();
    h.store.write.mockRejectedValueOnce(new Error('storage unavailable'));
    await expect(h.run()).rejects.toThrow('storage unavailable');
    expect(h.transport.put).not.toHaveBeenCalled();
  });

  it('stops after the current account session ends', async () => {
    const h = harness();
    h.transport.reserve.mockImplementationOnce(async () => {
      h.end();
      return h.pending;
    });
    await expect(h.run()).rejects.toThrow('session ended');
    expect(h.transport.put).not.toHaveBeenCalled();
  });

  it('rejects foreign and malformed checkpoints and strips unexpected properties', () => {
    const h = harness();
    expect(() => decodeMediaCheckpoint(h.initial, 'owner-2')).toThrow('foreign');
    expect(() => decodeMediaCheckpoint({ ...h.initial, fileId: '../private' }, 'owner-1')).toThrow();
    expect(decodeMediaCheckpoint({ ...h.initial, uploadUrl: 'secret' }, 'owner-1')).not.toHaveProperty('uploadUrl');
  });

  it('does not reserve a new asset if a known asset was deleted', async () => {
    const h = harness();
    h.transport.put.mockRejectedValueOnce(new Error('offline'));
    await expect(h.run()).rejects.toThrow('offline');
    h.transport.status.mockRejectedValueOnce(new Error('not found'));
    await expect(h.run()).rejects.toThrow('not found');
    expect(h.transport.reserve).toHaveBeenCalledTimes(1);
    expect(h.transport.put).toHaveBeenCalledTimes(1);
  });

  it('recovers an already verified asset without another PUT or completion', async () => {
    const h = harness();
    h.transport.complete.mockRejectedValueOnce(new Error('lost response'));
    await expect(h.run()).rejects.toThrow('lost response');
    h.transport.status.mockResolvedValue({ assetId: 'asset-1', petId: 'pet-1', status: 'READY' });
    await expect(h.run()).resolves.toMatchObject({ stage: 'SAVED' });
    expect(h.transport.complete).toHaveBeenCalledTimes(1);
    expect(h.transport.put).toHaveBeenCalledTimes(1);
  });

  it('rejects changed reservation or completion identities', async () => {
    const h = harness();
    h.transport.put.mockRejectedValueOnce(new Error('offline'));
    await expect(h.run()).rejects.toThrow('offline');
    h.transport.reserve.mockResolvedValue({ ...h.pending, assetId: 'asset-2' });
    await expect(h.run()).rejects.toThrow('identity changed');
    const other = harness();
    other.transport.complete.mockResolvedValue({ id: 'asset-1', petId: 'pet-2' });
    await expect(other.run()).rejects.toThrow('identity changed');
    expect(other.checkpoint().stage).toBe('COMPLETING');
  });
});

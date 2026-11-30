import { describe, expect, it, vi } from 'vitest';
import { withPrivateMediaOwner, createPrivateMediaCoordinator } from '../../../mobile/src/media/private-media-coordinator';
import { prepareMediaCheckpoint, type MediaCheckpoint, type MediaCheckpointTransport } from '../../../mobile/src/media/durable-media-checkpoint';

function harness() {
  const cp = prepareMediaCheckpoint({
    ownerId: 'owner-a', petId: 'dog-a', requestId: '11111111-1111-4111-8111-111111111111',
    fileId: '22222222-2222-4222-8222-222222222222', filename: 'walk.jpg', mimeType: 'image/jpeg', sizeBytes: 100,
  });
  let current: MediaCheckpoint | null = null;
  let active = true;
  const store = {
    read: vi.fn(async () => current),
    write: vi.fn(async (value: MediaCheckpoint) => { current = value; }),
    clear: vi.fn(async () => { current = null; }),
  };
  const files = {
    list: vi.fn(async () => [{ fileId: cp.fileId, partial: false, sizeBytes: 100 }]),
    remove: vi.fn(async () => {}), exists: vi.fn(async () => false),
    copy: vi.fn(async () => {}), size: vi.fn(async () => 100),
  };
  const transport: MediaCheckpointTransport = {
    status: vi.fn(async () => ({ assetId: 'asset-1', petId: 'dog-a', status: 'PENDING' })),
    reserve: vi.fn<MediaCheckpointTransport['reserve']>(async () => ({ assetId: 'asset-1', status: 'PENDING', uploadUrl: 'https://example.com/upload', requiredHeaders: { 'If-None-Match': '*' } })),
    put: vi.fn<MediaCheckpointTransport['put']>(async () => 'STORED'),
    complete: vi.fn(async () => ({ id: 'asset-1', petId: 'dog-a' })),
  };
  const deps = {
    store, files, active: () => active, createTransport: vi.fn(async () => transport),
    newUuid: vi.fn().mockReturnValueOnce(cp.requestId).mockReturnValueOnce(cp.fileId),
  };
  return { cp, store, files, transport, deps, stop: () => { active = false; },
    coordinator: createPrivateMediaCoordinator('owner-a', deps) };
}

describe('private media coordinator', () => {
  it('serializes same-owner work, permits a different owner, and releases on failure', async () => {
    let release!: () => void;
    const first = withPrivateMediaOwner('owner-a', () => true, () => new Promise<void>((resolve) => { release = resolve; }));
    await expect(withPrivateMediaOwner('owner-a', () => true, async () => {})).rejects.toThrow('already in progress');
    await expect(withPrivateMediaOwner('owner-b', () => true, async () => 'ok')).resolves.toBe('ok');
    release();
    await first;
    await expect(withPrivateMediaOwner('owner-a', () => true, async () => { throw new Error('failure'); })).rejects.toThrow('failure');
    await expect(withPrivateMediaOwner('owner-a', () => true, async () => 'ok')).resolves.toBe('ok');
  });

  it('does not synchronize the wrong request', async () => {
    const h = harness();
    await h.store.write(h.cp);
    await expect(h.coordinator.synchronize('wrong-request')).rejects.toThrow('identity changed');
    expect(h.deps.createTransport).not.toHaveBeenCalled();
  });

  it('binds transport to the checkpoint pet, verifies bytes before PUT, and retains SAVED until explicit cleanup', async () => {
    const h = harness();
    await h.store.write(h.cp);
    await expect(h.coordinator.synchronize(h.cp.requestId)).resolves.toMatchObject({ stage: 'SAVED' });
    expect(h.deps.createTransport).toHaveBeenCalledWith('dog-a');
    expect(h.files.size.mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(h.transport.put).mock.invocationCallOrder[0]);
    expect(h.store.clear).not.toHaveBeenCalled();
    await h.coordinator.finish(h.cp.requestId, 'SAVED');
    expect(h.store.clear).toHaveBeenCalledTimes(1);
  });

  it('recovers a confirmed server asset without reading missing local bytes', async () => {
    const h = harness();
    await h.store.write({ ...h.cp, stage: 'PUT_STARTED', assetId: 'asset-1' });
    vi.mocked(h.transport.status).mockResolvedValue({ assetId: 'asset-1', petId: 'dog-a', status: 'READY' });
    h.files.list.mockResolvedValue([]);
    await expect(h.coordinator.synchronize(h.cp.requestId)).resolves.toMatchObject({ stage: 'SAVED' });
    expect(h.files.size).not.toHaveBeenCalled();
    expect(h.transport.put).not.toHaveBeenCalled();
  });

  it('rejects invalid session before opening transport', async () => {
    const h = harness();
    await h.store.write(h.cp);
    h.stop();
    await expect(h.coordinator.synchronize(h.cp.requestId)).rejects.toThrow('session ended');
    expect(h.deps.createTransport).not.toHaveBeenCalled();
  });

  it('rejects duplicate generated identities before staging', async () => {
    const h = harness();
    h.deps.newUuid.mockReset().mockReturnValue(h.cp.requestId);
    await expect(h.coordinator.stage({ petId: h.cp.petId, filename: h.cp.filename, mimeType: h.cp.mimeType, sizeBytes: 100, uri: 'file:///selected.jpg' })).rejects.toThrow('distinct');
    expect(h.files.copy).not.toHaveBeenCalled();
  });
});

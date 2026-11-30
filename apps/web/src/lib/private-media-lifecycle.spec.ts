import { describe, expect, it, vi } from 'vitest';
import { prepareMediaCheckpoint, type MediaCheckpoint } from '../../../mobile/src/media/durable-media-checkpoint';
import { discardLocalOrphan, finishLocalCapture, inspectLocalMedia, LOCAL_LIMIT, stageBoundedPrivateMedia, type LocalEntry } from '../../../mobile/src/media/private-media-lifecycle';

function harness() {
  const cp = prepareMediaCheckpoint({
    ownerId: 'owner-1', petId: 'dog-1', requestId: '11111111-1111-4111-8111-111111111111',
    fileId: '22222222-2222-4222-8222-222222222222', filename: 'walk.jpg', mimeType: 'image/jpeg', sizeBytes: 100,
  });
  const orphan = { fileId: '33333333-3333-4333-8333-333333333333', partial: true, sizeBytes: 50 };
  let current: MediaCheckpoint | null = null;
  const store = {
    read: vi.fn(async () => current),
    write: vi.fn(async (value: MediaCheckpoint) => { current = value; }),
    clear: vi.fn(async () => { current = null; }),
  };
  const files = {
    list: vi.fn<() => Promise<LocalEntry[]>>().mockResolvedValue([]),
    remove: vi.fn<(_owner: string, _entry: Pick<LocalEntry, 'fileId' | 'partial'>) => Promise<void>>(async () => {}),
    exists: vi.fn(async () => false), copy: vi.fn(async () => {}), size: vi.fn(async () => 100),
  };
  let active = true;
  return { cp, orphan, store, files, active: () => active, stop: () => { active = false; } };
}
describe('private media local lifecycle', () => {
  it('counts partial copies toward the local cap without deleting anything', async () => {
    const h = harness();
    h.files.list.mockResolvedValue([{ ...h.orphan, sizeBytes: LOCAL_LIMIT - 50 }]);
    await expect(stageBoundedPrivateMedia(h.cp, 'file:///selected.jpg', h.store, h.files, h.active)).rejects.toThrow('staging limit');
    expect(h.files.copy).not.toHaveBeenCalled();
    expect(h.files.remove).not.toHaveBeenCalled();
  });
  it('reports orphan and missing referenced file without deletion', async () => {
    const h = harness();
    await h.store.write(h.cp);
    h.files.list.mockResolvedValue([h.orphan]);
    expect(await inspectLocalMedia('owner-1', h.store, h.files, h.active)).toMatchObject({ orphans: [h.orphan], missingFile: true });
    expect(h.files.remove).not.toHaveBeenCalled();
  });
  it('requires confirmation and refuses referenced file removal', async () => {
    const h = harness();
    await h.store.write(h.cp);
    const referenced = { fileId: h.cp.fileId, partial: false, sizeBytes: 100 };
    h.files.list.mockResolvedValue([h.orphan, referenced]);
    await expect(discardLocalOrphan('owner-1', h.orphan, false, h.store, h.files, h.active)).rejects.toThrow('Explicit');
    await expect(discardLocalOrphan('owner-1', referenced, true, h.store, h.files, h.active)).rejects.toThrow('unreferenced');
    await discardLocalOrphan('owner-1', h.orphan, true, h.store, h.files, h.active);
    expect(h.files.remove).toHaveBeenCalledTimes(1);
  });
  it('does not clean an unfinished checkpoint as saved', async () => {
    const h = harness();
    await h.store.write(h.cp);
    await expect(finishLocalCapture('owner-1', h.cp.requestId, 'SAVED', h.store, h.files, h.active)).rejects.toThrow('not confirmed');
    expect(h.files.remove).not.toHaveBeenCalled();
    await finishLocalCapture('owner-1', h.cp.requestId, 'DISCARD_CONFIRMED', h.store, h.files, h.active);
    expect(h.store.clear).toHaveBeenCalledTimes(1);
  });
  it('retains checkpoint on deletion failure', async () => {
    const h = harness();
    await h.store.write({ ...h.cp, stage: 'SAVED', assetId: 'asset-1' });
    h.files.remove.mockRejectedValueOnce(new Error('disk failure'));
    await expect(finishLocalCapture('owner-1', h.cp.requestId, 'SAVED', h.store, h.files, h.active)).rejects.toThrow('disk failure');
    expect(h.store.clear).not.toHaveBeenCalled();
  });
  it('stops further cleanup after session invalidation', async () => {
    const h = harness();
    await h.store.write({ ...h.cp, stage: 'SAVED', assetId: 'asset-1' });
    h.files.remove.mockImplementationOnce(async () => { h.stop(); });
    await expect(finishLocalCapture('owner-1', h.cp.requestId, 'SAVED', h.store, h.files, h.active)).rejects.toThrow('session ended');
    expect(h.files.remove).toHaveBeenCalledTimes(1);
    expect(h.store.clear).not.toHaveBeenCalled();
  });
  it('rejects malformed inventory', async () => {
    const h = harness();
    h.files.list.mockResolvedValue([{ ...h.orphan, fileId: '../other' }]);
    await expect(inspectLocalMedia('owner-1', h.store, h.files, h.active)).rejects.toThrow('Invalid');
  });
});

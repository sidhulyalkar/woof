import { describe, expect, it, vi } from 'vitest';
import {
  createUploadBatch,
  runPrivateUploadBatch,
  uploadProgress,
} from '../../../mobile/src/media/private-upload-batch';

function harness() {
  const batch = createUploadBatch<string, string>('dog-1', ['a', 'b']);
  const transport = {
    createIntent: vi.fn(async (_pet: string, item: string) => 'intent-' + item),
    put: vi.fn<(_intent: string, _item: string) => Promise<void>>(async () => {}),
    complete: vi.fn<(_intent: string) => Promise<void>>(async () => {}),
  };
  return { batch, transport, run: () => runPrivateUploadBatch(batch, transport, () => true, () => {}) };
}

describe('private upload checkpoint', () => {
  it('retries completion on the same asset without uploading again', async () => {
    const { batch, transport, run } = harness();
    transport.complete.mockRejectedValueOnce(new Error('lost response'));
    await expect(run()).rejects.toThrow('lost response');
    expect(batch.entries[0].stage).toBe('COMPLETE');
    await run();
    expect(transport.createIntent.mock.calls).toEqual([['dog-1', 'a'], ['dog-1', 'b']]);
    expect(transport.put).toHaveBeenCalledTimes(2);
    expect(transport.complete.mock.calls).toEqual([['intent-a'], ['intent-a'], ['intent-b']]);
    expect(uploadProgress(batch)).toEqual({ total: 2, saved: 2, blocked: false });
  });

  it('retries interrupted PUT using the same intent and skips saved items', async () => {
    const { batch, transport, run } = harness();
    transport.put.mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error('offline'));
    await expect(run()).rejects.toThrow('offline');
    expect(uploadProgress(batch).saved).toBe(1);
    await run();
    expect(transport.createIntent).toHaveBeenCalledTimes(2);
    expect(transport.put.mock.calls).toEqual([
      ['intent-a', 'a'], ['intent-b', 'b'], ['intent-b', 'b'],
    ]);
    expect(transport.complete.mock.calls).toEqual([['intent-a'], ['intent-b']]);
  });

  it('stops on ambiguous intent creation without creating a duplicate', async () => {
    const { batch, transport, run } = harness();
    transport.createIntent.mockRejectedValueOnce(new Error('lost response'));
    await expect(run()).rejects.toThrow('lost response');
    expect(uploadProgress(batch).blocked).toBe(true);
    await expect(run()).rejects.toThrow('intent result unknown');
    expect(transport.createIntent).toHaveBeenCalledTimes(1);
    expect(transport.put).not.toHaveBeenCalled();
  });

  it('does not start another operation after the session ends', async () => {
    const { batch, transport } = harness();
    let active = true;
    transport.createIntent.mockImplementationOnce(async () => {
      active = false;
      return 'intent-a';
    });
    await expect(
      runPrivateUploadBatch(batch, transport, () => active, () => {})
    ).rejects.toThrow('session ended');
    expect(transport.put).not.toHaveBeenCalled();
    expect(transport.complete).not.toHaveBeenCalled();
  });
});

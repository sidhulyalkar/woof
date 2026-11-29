import { describe, expect, it, vi } from 'vitest';
import { bindPrivateSession } from '../../../mobile/src/media/bound-private-session';

function harness() {
  let token: string | null = 'session-a';
  let active = true;
  const deps = {
    readToken: vi.fn(async () => token),
    verifyOwner: vi.fn(async () => 'owner-a'),
    active: () => active,
  };
  return {
    deps,
    change: (value: string | null) => { token = value; },
    end: () => { active = false; },
    bind: () => bindPrivateSession('owner-a', deps),
  };
}

describe('bound private capture session', () => {
  it('passes only the verified captured credential to each operation', async () => {
    const h = harness();
    const session = await h.bind();
    const operation = vi.fn(async (token: string) => token);
    await expect(session.run(operation)).resolves.toBe('session-a');
    expect(operation).toHaveBeenCalledWith('session-a');
  });

  it('does not bind a different owner', async () => {
    const h = harness();
    h.deps.verifyOwner.mockResolvedValueOnce('owner-b');
    await expect(h.bind()).rejects.toThrow('owner mismatch');
  });

  it('does not start a request after the credential changes', async () => {
    const h = harness();
    const session = await h.bind();
    h.change('session-b');
    const operation = vi.fn(async () => 'unexpected');
    await expect(session.run(operation)).rejects.toThrow('session ended');
    expect(operation).not.toHaveBeenCalled();
  });

  it('does not accept a response after logout', async () => {
    const h = harness();
    const session = await h.bind();
    await expect(session.run(async () => {
      h.change(null);
      return 'old result';
    })).rejects.toThrow('session ended');
  });

  it('stops on unmount even when the credential is unchanged', async () => {
    const h = harness();
    const session = await h.bind();
    h.end();
    await expect(session.run(async () => 'unexpected')).rejects.toThrow('session ended');
  });

  it('does not expose transport error objects or sensitive metadata', async () => {
    const h = harness();
    const session = await h.bind();
    await expect(session.run(async () => {
      throw new Error('secret signed URL and token');
    })).rejects.toThrow(/^Private capture request failed$/);
  });
});

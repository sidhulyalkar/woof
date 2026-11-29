// Explicit credential transport. It must never use an interceptor that replaces
// a captured token with whichever account happens to be logged in later.
export type BoundSessionDependencies = {
  readToken: () => Promise<string | null>;
  verifyOwner: (token: string) => Promise<string>;
  active: () => boolean;
};

export async function bindPrivateSession(ownerId: string, deps: BoundSessionDependencies) {
  if (!deps.active()) throw new Error('Private capture session ended');
  const token = await deps.readToken();
  if (!token || !deps.active()) throw new Error('Private capture session ended');

  async function assertCurrent() {
    if (!deps.active() || (await deps.readToken()) !== token || !deps.active()) {
      throw new Error('Private capture session ended');
    }
  }

  await assertCurrent();
  const verified = await deps.verifyOwner(token);
  await assertCurrent();
  if (verified !== ownerId) throw new Error('Private capture owner mismatch');

  return {
    assertCurrent,
    async run<T>(operation: (credential: string) => Promise<T>): Promise<T> {
      await assertCurrent();
      try {
        const result = await operation(token);
        await assertCurrent();
        return result;
      } catch {
        // Native Axios errors can contain credentials, signed URLs, request
        // bodies, and provider responses. Do not propagate those objects.
        await assertCurrent();
        throw new Error('Private capture request failed');
      }
    },
  };
}

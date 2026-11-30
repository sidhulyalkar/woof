import test from 'node:test';
import assert from 'node:assert/strict';
import { validatePilotInput, verifyPilotBackend } from './ios-pilot-contract.mjs';

const sha = 'a'.repeat(40);
const base = 'https://api.example.com/api/v1';

test('requires exact release and explicit HTTPS API', () => {
  assert.equal(validatePilotInput(base + '/', sha), base);
  for (const url of ['http://api.example.com/api/v1', 'https://localhost/api/v1', base + '?token=secret', 'https://name:pass@api.example.com/api/v1', 'https://api.example.com/']) {
    assert.throws(() => validatePilotInput(url, sha));
  }
  assert.throws(() => validatePilotInput(base, 'main'));
});

test('requires both liveness and readiness with matching SHA and no redirects', async () => {
  const paths = [];
  const verified = await verifyPilotBackend(base, sha, async (url, options) => {
    paths.push(url);
    assert.equal(options.redirect, 'error');
    return { ok: true, json: async () => ({ release: sha }) };
  });
  assert.deepEqual(paths, [base + '/ops/health/live', base + '/ops/health/ready']);
  assert.deepEqual(verified, ['live', 'ready']);
});

test('rejects stale backend release', async () => {
  await assert.rejects(verifyPilotBackend(base, sha, async () => ({
    ok: true, json: async () => ({ release: 'b'.repeat(40) }),
  })), /release does not match/);
});

test('rejects failed readiness after matching liveness', async () => {
  await assert.rejects(verifyPilotBackend(base, sha, async (url) =>
    url.endsWith('/live') ? { ok: true, json: async () => ({ release: sha }) } :
      { ok: false, status: 503 }), /ready returned HTTP 503/);
});

test('rejects missing release identity and network errors', async () => {
  await assert.rejects(verifyPilotBackend(base, sha, async () => ({
    ok: true, json: async () => ({}),
  })), /release does not match/);
  await assert.rejects(verifyPilotBackend(base, sha, async () => { throw new Error('network failure'); }), /network failure/);
});

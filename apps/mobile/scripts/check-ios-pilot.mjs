import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const args = process.argv.slice(2);
if (args.length !== 2) {
  console.error('Usage: node apps/mobile/scripts/check-ios-pilot.mjs <https-api-url/api/v1> <exact-main-sha>');
  process.exit(2);
}
const [raw, expected] = args;
try {
  const url = new URL(raw);
  if (url.protocol !== 'https:' || url.username || url.password || url.search || url.hash ||
      url.pathname.replace(/\/$/, '') !== '/api/v1' ||
      ['localhost', '127.0.0.1', '0.0.0.0', '[::1]'].includes(url.hostname)) {
    throw new Error('An explicit remote HTTPS /api/v1 endpoint is required');
  }
  if (!/^[0-9a-f]{40}$/.test(expected)) throw new Error('An exact lowercase release SHA is required');
  const git = (...params) => execFileSync('git', ['-C', resolve(root), ...params], { encoding: 'utf8' }).trim();
  if (git('rev-parse', 'HEAD') !== expected) throw new Error('Local checkout does not match the intended release');
  if (git('status', '--porcelain', '--untracked-files=no')) throw new Error('Tracked checkout is dirty; commit or preserve edits before preparing');
  git('merge-base', '--is-ancestor', expected, 'origin/main');
  const base = url.toString().replace(/\/$/, '');
  for (const probe of ['live', 'ready']) {
    const response = await fetch(base + '/ops/health/' + probe, {
      redirect: 'error',
      signal: AbortSignal.timeout(10000),
      headers: { Accept: 'application/json', 'Cache-Control': 'no-cache' },
    });
    if (!response.ok) throw new Error('API ' + probe + ' returned HTTP ' + response.status);
    const body = await response.json();
    if (body.release !== expected) throw new Error('API ' + probe + ' release does not match checkout');
    console.log('Verified ' + probe + ' release: ' + expected);
  }
  console.log('Preflight passed. This does not establish authenticated feature availability or device acceptance.');
  console.log('Prepare Xcode using the same explicit API URL. Use a Release run for untethered daily use.');
} catch (error) {
  console.error('Pilot preflight failed: ' + (error instanceof Error ? error.message : 'unknown error'));
  process.exitCode = 1;
}

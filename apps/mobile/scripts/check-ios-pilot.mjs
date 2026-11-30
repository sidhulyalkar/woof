import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { validatePilotInput, verifyPilotBackend } from './ios-pilot-contract.mjs';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const args = process.argv.slice(2);
if (args.length !== 2) {
  console.error('Usage: node apps/mobile/scripts/check-ios-pilot.mjs <https-api-url/api/v1> <exact-main-sha>');
  process.exit(2);
}
const [raw, expected] = args;
try {
  const base = validatePilotInput(raw, expected);
  const git = (...params) => execFileSync('git', ['-C', resolve(root), ...params], { encoding: 'utf8' }).trim();
  if (git('rev-parse', 'HEAD') !== expected) throw new Error('Local checkout does not match the intended release');
  if (git('status', '--porcelain', '--untracked-files=no')) throw new Error('Tracked checkout is dirty; commit or preserve edits before preparing');
  git('merge-base', '--is-ancestor', expected, 'origin/main');
  for (const probe of await verifyPilotBackend(base, expected)) {
    console.log('Verified ' + probe + ' release: ' + expected);
  }
  console.log('Preflight passed. This does not establish authenticated feature availability or device acceptance.');
  console.log('Prepare Xcode using the same explicit API URL. Use a Release run for untethered daily use.');
} catch (error) {
  console.error('Pilot preflight failed: ' + (error instanceof Error ? error.message : 'unknown error'));
  process.exitCode = 1;
}

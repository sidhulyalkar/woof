export function validatePilotInput(raw, expected) {
  const url = new URL(raw);
  if (url.protocol !== 'https:' || url.username || url.password || url.search || url.hash ||
      url.pathname.replace(/\/$/, '') !== '/api/v1' ||
      ['localhost', '127.0.0.1', '0.0.0.0', '[::1]'].includes(url.hostname)) {
    throw new Error('An explicit remote HTTPS /api/v1 endpoint is required');
  }
  if (!/^[0-9a-f]{40}$/.test(expected)) throw new Error('An exact lowercase release SHA is required');
  return url.toString().replace(/\/$/, '');
}

export async function verifyPilotBackend(base, expected, request = fetch) {
  const verified = [];
  for (const probe of ['live', 'ready']) {
    const response = await request(base + '/ops/health/' + probe, {
      redirect: 'error',
      signal: AbortSignal.timeout(10000),
      headers: { Accept: 'application/json', 'Cache-Control': 'no-cache' },
    });
    if (!response.ok) throw new Error('API ' + probe + ' returned HTTP ' + response.status);
    const body = await response.json();
    if (!body || body.release !== expected) throw new Error('API ' + probe + ' release does not match checkout');
    verified.push(probe);
  }
  return verified;
}

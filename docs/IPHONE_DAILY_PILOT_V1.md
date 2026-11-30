# Woof personal daily-use iPhone pilot

## Release boundary

Use one exact canonical main SHA that passes main release checks and the
Deploy to Staging workflow. Do not assume a merged PR is deployed. Production
promotion is an explicit workflow requiring that same SHA's staging evidence.
Staging is for synthetic acceptance data; use a verified production backend
for irreplaceable personal data only after promotion and privacy checks.
Do not store real observations in a disposable test database.

## Mac setup (once per qualified candidate)

1. Fetch origin/main, preserve local changes, and check out the chosen SHA
   (detached HEAD is fine).
2. Run:
   ```sh
   node apps/mobile/scripts/check-ios-pilot.mjs https://woof-api-staging.fly.dev/api/v1 "$(git rev-parse HEAD)"
   pnpm --filter @woof/mobile ios:device:prepare -- --api-url https://woof-api-staging.fly.dev/api/v1 --pilot-release "$(git rev-parse HEAD)"
   ```
   Use the production URL instead only after exact-SHA production promotion.
   Preflight verifies both live/ready and checkout identity, not feature flags.
   The preparation helper rewrites apps/mobile/.env.local and runs clean Expo
   prebuild; preserve any custom local environment/native changes beforehand.
3. Connect/unlock iPhone, select Woof scheme and device in Xcode, choose your
   Apple Development signing team and enable Developer Mode if requested.
4. For first debug validation start
   `pnpm --filter @woof/mobile ios:device:metro` and run from Xcode.
5. For untethered use, edit scheme Run build configuration to Release, install
   from Xcode and test launching with Metro stopped and Mac disconnected.
   Physical signing, embedded bundle and expiry are device acceptance gates;
   no claim that a simulator pass validates them. EAS internal distribution
   is an alternative requiring real project/signing credentials.

## Synthetic acceptance before personal data

- Register/sign in, create a test dog, verify owned pet selection and Today.
- Story > Keep a moment: explicitly select a non-sensitive test photo and
  video; verify library, restart and reopen. A failed import must be visible.
- Story > Write a private note (only on a release containing native journal):
  save, reopen, refresh, delete, retry after interruption; verify no duplicate.
- Run one bounded Skillcraft session and inspect its canonical receipt.
- Verify no private capture appears in public Community.
- Disable connectivity: confirm no success claim on failed writes. Current
  journal draft and legacy media import recovery are in-session only.
- Switch accounts using synthetic fixtures: verify no cross-account data.
- Stop Metro and disconnect Mac; reopen over cellular and Wi-Fi.
- Verify backend storage quota and ability to export selected media before
  using for important memories. Voice feature availability is separately
  gated; native microphone and durable media activation are not included.

## Daily loop after acceptance

Today: care/activities; Story: selected moments and short observations;
Skillcraft: a few intentional training trials, not score chasing. Keep
original photos and videos in Apple Photos during the pilot. Do not use Woof
as the sole copy. Notes and media are not automatic behavioral evidence.

## Stop conditions

Stop personal data capture if backend identity differs, login is broken,
privacy scope is wrong, a save is ambiguous, originals are unavailable, or
storage verification fails. Record exact SHA, timestamp, device and a
redacted reproduction. Do not include bearer tokens, signed URLs or private
note text in issue reports.

The `--pilot-release` option repeats the exact-release preflight before any
native generation or environment file write. It cannot be combined with a
local API or skipped checks. Run `node --test apps/mobile/scripts/ios-pilot-contract.test.mjs`
for the network-free release contract tests.

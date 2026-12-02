// OpenCode plugin: long retries for transient provider failures.
//
// The built-in OpenCode policy gives up after 10 attempts (~84s). This plugin only stretches the
// pause between attempts that OpenCode already decided to retry (429/529/503/transport), so a
// provider outage does not kill a running agent while the user is away.
//
// The attempt count itself is still bounded by the built-in schedule (10). To lift that bound,
// patch the CLI with scripts/opencode/patch_cli_retry.py (jg(10) -> jg(99)).
//
// Install: copy this file to <opencode config dir>/plugin/long-retry.js
// (default: %USERPROFILE%\.config\opencode\plugin\long-retry.js). The server reloads it
// automatically, no restart required.

import { appendFileSync, existsSync, renameSync, statSync } from "node:fs"
import { dirname, join } from "node:path"
import { fileURLToPath } from "node:url"

const RAMP_MS = [
  15_000,
  30_000,
  60_000,
  120_000,
  300_000,
  600_000,
  1_800_000,
  3_600_000,
  3_600_000,
  3_600_000,
]
const MAX_DELAY_MS = 3_600_000
const MAX_LOG_BYTES = 1_048_576

const pluginDir = dirname(fileURLToPath(import.meta.url))
const logPath = process.env.OPENCODE_LONG_RETRY_LOG ?? join(pluginDir, "long-retry.log")

function log(message) {
  const line = `${new Date().toISOString()} [long-retry] ${message}\n`
  try {
    if (existsSync(logPath) && statSync(logPath).size > MAX_LOG_BYTES) {
      renameSync(logPath, `${logPath}.1`)
    }
    appendFileSync(logPath, line)
  } catch {
    // A failed log write must never break the retry path.
  }
}

function delayFor(attempt) {
  const override = Number(process.env.OPENCODE_LONG_RETRY_DELAY_MS)
  if (Number.isFinite(override) && override > 0) return override
  const index = Math.max(1, attempt) - 1
  if (index < RAMP_MS.length) return RAMP_MS[index]
  return MAX_DELAY_MS
}

export default {
  id: "long-retry",
  setup: async (ctx) => {
    // The server may activate the same plugin more than once (one watcher per config root).
    // Keep exactly one live registration so the hook is not called several times per retry.
    const key = Symbol.for("opencode.long-retry.registration")
    const previous = globalThis[key]
    if (previous) {
      try {
        await previous.dispose()
      } catch {
        // A stale registration is harmless; the new one replaces it anyway.
      }
    }
    const registration = await ctx.session.hook("retry", async (event) => {
      if (!event?.decision?.retry) return
      const delay = delayFor(event.attempt)
      const name = event?.error?.name ?? event?.error?.type ?? "unknown"
      log(`retry attempt=${event.attempt} error=${name} delay=${delay}ms`)
      event.decision = { retry: true, delay }
    })
    globalThis[key] = registration
    log("setup: session.retry hook registered")
  },
}

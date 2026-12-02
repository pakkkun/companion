// OpenCode plugin: long retries for transient provider failures.
//
// The built-in OpenCode policy gives up after 10 attempts (~84s). This plugin retries the HTTP
// request to the provider itself, inside the `session.http.response` hook, so a provider outage
// (429/503/529/5xx/transport) does not kill a running agent while the user is away.
//
// The retry happens below the built-in schedule: OpenCode sees one attempt that keeps waiting, so
// the built-in 10-attempt limit never applies. The ramp grows 15s -> 30s -> 1m -> 2m -> 5m ->
// 10m -> 30m -> 1h and stays at 1h, so a session can wait for days.
//
// Permanent failures (400/401/403/404) are never retried: they pass through untouched.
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
]
const MAX_DELAY_MS = 3_600_000
const MAX_LOG_BYTES = 1_048_576

const RETRYABLE_STATUS = new Set([408, 409, 425, 429, 500, 502, 503, 504, 529])
const RETRYABLE_MESSAGE =
  /ECONNRESET|ECONNREFUSED|ETIMEDOUT|EAI_AGAIN|ENOTFOUND|ENETUNREACH|EHOSTUNREACH|ENETDOWN|EPIPE|socket hang up|fetch failed|network error|terminated|overloaded|temporarily unavailable/i

const pluginDir = dirname(fileURLToPath(import.meta.url))
const logPath = process.env.OPENCODE_LONG_RETRY_LOG ?? join(pluginDir, "long-retry.log")

// Retry counters live outside the plugin instance: the server may load the plugin more than once
// while the same session keeps retrying.
const countersKey = Symbol.for("opencode.long-retry.counters")
const counters = globalThis[countersKey] ?? new Map()
globalThis[countersKey] = counters

// Hook registrations are per location (per working directory): OpenCode keeps a separate hook
// registry for every catalog it serves. A single shared slot would let the setup of one catalog
// dispose the registration of another, and that catalog would lose the retry path completely.
const registrationsKey = Symbol.for("opencode.long-retry.registrations")
const registrations = globalThis[registrationsKey] ?? new Map()
globalThis[registrationsKey] = registrations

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

/** Optional cap on retries per session+model; 0 (default) means retry until the request is aborted. */
function maxAttempts() {
  const value = Number(process.env.OPENCODE_LONG_RETRY_MAX_ATTEMPTS)
  if (!Number.isFinite(value) || value <= 0) return Infinity
  return Math.floor(value)
}

function isRetryableStatus(status) {
  return RETRYABLE_STATUS.has(status)
}

function statusOf(error) {
  const candidates = [
    error?.statusCode,
    error?.status,
    error?.response?.status,
    error?.cause?.statusCode,
    error?.cause?.status,
    error?.cause?.response?.status,
    error?.data?.statusCode,
    error?.data?.status,
  ]
  for (const value of candidates) {
    const numeric = Number(value)
    if (Number.isFinite(numeric) && numeric >= 100 && numeric <= 599) return numeric
  }
  return undefined
}

function isRetryableError(error) {
  const status = statusOf(error)
  if (status !== undefined) return isRetryableStatus(status)
  const message = String(error?.message ?? error ?? "")
  return RETRYABLE_MESSAGE.test(message)
}

function describeError(error) {
  const status = statusOf(error)
  const name = error?.name ?? error?.type ?? "unknown"
  const message = String(error?.message ?? "").slice(0, 120)
  return status === undefined ? `${name}: ${message}` : `${name} status=${status}: ${message}`
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason ?? new Error("aborted"))
      return
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener?.("abort", onAbort)
      resolve()
    }, ms)
    const onAbort = () => {
      clearTimeout(timer)
      reject(signal.reason ?? new Error("aborted"))
    }
    signal?.addEventListener?.("abort", onAbort, { once: true })
  })
}

function modelName(model) {
  if (!model) return "unknown"
  const provider = model.providerID ?? model.provider ?? "?"
  const id = model.id ?? model.modelID ?? "?"
  return `${provider}/${id}`
}

/** Copies a web Response so the body can be handed to OpenCode unchanged. */
function cloneResponse(response) {
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers: response.headers,
  })
}

async function discardBody(response) {
  try {
    await response?.body?.cancel()
  } catch {
    // The body may already be closed; nothing to release then.
  }
}

/** Delay from a Retry-After header, in milliseconds; 0 when the header is absent or unusable. */
function retryAfterMs(response) {
  const raw = response?.headers?.get?.("retry-after")
  if (!raw) return 0
  const seconds = Number(raw)
  if (Number.isFinite(seconds) && seconds >= 0) return Math.min(seconds * 1000, MAX_DELAY_MS)
  const date = Date.parse(raw)
  if (Number.isFinite(date)) return Math.min(Math.max(0, date - Date.now()), MAX_DELAY_MS)
  return 0
}

/**
 * Re-sends the provider request while the response status is retryable.
 *
 * The request body is captured up front, because a Request body can only be read once and the
 * original request has already been sent by the time the response hook runs.
 */
async function retryRequest(event, scope, body) {
  const limit = maxAttempts()
  const counterKey = `${scope.sessionID ?? "?"}:${scope.model}`
  let response = event.response
  let attempt = 0

  while (isRetryableStatus(response.status)) {
    if (attempt >= limit) {
      log(`giving up model=${scope.model} status=${response.status} attempts=${attempt}`)
      return response
    }
    attempt += 1
    const total = (counters.get(counterKey) ?? 0) + 1
    counters.set(counterKey, total)
    const delay = retryAfterMs(response) || delayFor(total)
    log(
      `http retry model=${scope.model} status=${response.status} attempt=${total} delay=${delay}ms url=${event.request.url}`,
    )
    await sleep(delay, event.request.signal)
    try {
      const attemptRequest = new Request(event.request.url, {
        method: event.request.method,
        headers: event.request.headers,
        body,
        signal: event.request.signal,
      })
      const next = await fetch(attemptRequest)
      if (isRetryableStatus(next.status)) {
        // The previous body is only released once a replacement exists, so the response that is
        // finally returned to OpenCode still carries its body.
        await discardBody(response)
        response = next
        continue
      }
      counters.delete(counterKey)
      return cloneResponse(next)
    } catch (error) {
      if (!isRetryableError(error)) throw error
      log(`http retry transport error model=${scope.model} attempt=${total} error=${describeError(error)}`)
    }
  }

  counters.delete(counterKey)
  return response
}

export default {
  id: "long-retry",
  setup: async (ctx) => {
    // The server may activate the same plugin more than once for the same location (one watcher per
    // config root). Keep exactly one live registration per location so the hook is not called
    // several times per retry, without touching the registrations of the other locations.
    const location = ctx.location
    const key = `${location?.directory ?? "?"}:${location?.workspaceID ?? "?"}`
    const previous = registrations.get(key)
    if (previous) {
      try {
        await previous.dispose()
      } catch {
        // A stale registration is harmless; the new one replaces it anyway.
      }
      registrations.delete(key)
    }

    const own = []

    // Layer 1: retry the provider request while the response status is retryable.
    own.push(
      await ctx.session.hook("http.response", async (event) => {
        try {
          const scope = {
            model: modelName(event?.model),
            agent: event?.agent,
            sessionID: event?.sessionID,
          }
          if (process.env.OPENCODE_LONG_RETRY_DEBUG) {
            log(`http.response model=${scope.model} status=${event.response?.status} kind=${event?.kind}`)
          }
          if (!isRetryableStatus(event.response?.status)) return
          const body = event.request?.body ? new Uint8Array(await event.request.clone().arrayBuffer()) : undefined
          const response = await retryRequest(event, scope, body)
          event.response = response
        } catch (error) {
          log(`http.response hook failed: ${describeError(error)}`)
        }
      }),
    )

    // Layer 2: stretch pauses for failures raised outside the HTTP path.
    own.push(
      await ctx.session.hook("retry", async (event) => {
        if (!event?.decision?.retry) return
        const delay = delayFor(event.attempt)
        const name = event?.error?.name ?? event?.error?.type ?? "unknown"
        log(`session retry attempt=${event.attempt} error=${name} delay=${delay}ms`)
        event.decision = { retry: true, delay }
      }),
    )

    registrations.set(key, {
      dispose: async () => {
        for (const registration of own) {
          try {
            await registration.dispose()
          } catch {
            // Disposal errors must not block the rest.
          }
        }
        registrations.delete(key)
      },
    })
    log(`setup: session.http.response + session.retry hooks registered location=${key}`)
  },
}

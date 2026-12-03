// OpenCode plugin: long retries for transient provider failures.
//
// The built-in OpenCode policy gives up after 10 attempts (~84s). This plugin retries the HTTP
// request to the provider itself, inside the `session.http.response` hook, so a provider outage
// (429/503/529/5xx/transport) does not kill a running agent while the user is away.
//
// The retry happens below the built-in schedule: OpenCode sees one attempt that keeps waiting, so
// the built-in 10-attempt limit never applies. The ramp grows 10s -> 20s -> 30s -> 1m -> 1.5m ->
// 2m -> 3m -> 5m and stays at 5m, so an outage that is fixed in the meantime is picked up within
// minutes instead of after an hour.
//
// Permanent failures (400/401/403/404) are never retried: they pass through untouched.
//
// Install: copy this file to <opencode config dir>/plugin/long-retry.js
// (default: %USERPROFILE%\.config\opencode\plugin\long-retry.js). The server reloads it
// automatically, no restart required.
//
// Tuning (environment variables, read on every call):
//   OPENCODE_LONG_RETRY_DELAY_MS          fixed pause for every HTTP retry
//   OPENCODE_LONG_RETRY_RAMP_MS           comma separated ramp, e.g. "10000,30000,60000"
//   OPENCODE_LONG_RETRY_MAX_DELAY_MS      cap of the ramp (default 5m)
//   OPENCODE_LONG_RETRY_MAX_ATTEMPTS      limit of HTTP retries per session+model (0 = no limit)
//   OPENCODE_LONG_RETRY_RESET_MS          pause after which the ramp starts over (default 10m)
//   OPENCODE_LONG_RETRY_SESSION_DELAY_MS  fixed pause for the transport-level retries
//   OPENCODE_LONG_RETRY_SESSION_RAMP_MS   comma separated ramp of the transport-level retries
//   OPENCODE_LONG_RETRY_MAX_SESSION_DELAY_MS  cap of the transport-level ramp (default 30s)
//   OPENCODE_LONG_RETRY_WINDOW_MS         the header timeout of the client (default: the config)

import { appendFileSync, existsSync, readFileSync, renameSync, statSync } from "node:fs"
import { dirname, join } from "node:path"
import { fileURLToPath } from "node:url"

// The HTTP layer retries without a limit, so the ramp is the only thing that grows. It stays short
// enough to notice that the provider recovered, and long enough not to hammer it.
const DEFAULT_RAMP_MS = [10_000, 20_000, 30_000, 60_000, 90_000, 120_000, 180_000, 300_000]
const DEFAULT_MAX_DELAY_MS = 300_000

// The transport layer is different: OpenCode allows only a few retries there (3 for timeouts), so a
// long pause only adds silence without buying more attempts. It stays short.
const DEFAULT_SESSION_RAMP_MS = [5_000, 10_000, 20_000, 30_000]
const DEFAULT_MAX_SESSION_DELAY_MS = 30_000

// A long outage leaves the ramp at its cap. When the last attempt is older than this, the ramp
// starts over, so a provider that recovers in the meantime is noticed within seconds.
const DEFAULT_RESET_MS = 600_000

// The window of the client: how long it waits for the response headers. The retry loop has to fit
// into it, because the HTTP hook runs inside that timeout.
const DEFAULT_WINDOW_MS = 300_000
// The margin between the end of the loop and the timeout of the client.
const SAFETY_MARGIN_MS = 15_000
// The least time a new attempt needs to be worth starting.
const MIN_RETRY_WINDOW_MS = 30_000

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

// The ramp state has its own map: a plugin instance of the previous version may still be running
// its retry loop and write the old counter format into the shared map.
const rampKey = Symbol.for("opencode.long-retry.ramps")
const ramps = globalThis[rampKey] ?? new Map()
globalThis[rampKey] = ramps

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

/** A positive number from the environment, or undefined when it is unset or unusable. */
function envNumber(name) {
  const value = Number(process.env[name])
  return Number.isFinite(value) && value > 0 ? value : undefined
}

/** A comma separated list of positive numbers from the environment, or undefined. */
function envList(name) {
  const raw = process.env[name]
  if (!raw) return undefined
  const values = raw
    .split(",")
    .map((item) => Number(item.trim()))
    .filter((value) => Number.isFinite(value) && value > 0)
  return values.length ? values : undefined
}

function delayFromRamp(attempt, ramp, maxDelay) {
  const index = Math.max(1, attempt) - 1
  const value = index < ramp.length ? ramp[index] : maxDelay
  return Math.min(value, maxDelay)
}

/** Pause before the next HTTP retry of a retryable status. */
function delayFor(attempt) {
  const ramp = envList("OPENCODE_LONG_RETRY_RAMP_MS") ?? DEFAULT_RAMP_MS
  const maxDelay = envNumber("OPENCODE_LONG_RETRY_MAX_DELAY_MS") ?? DEFAULT_MAX_DELAY_MS
  return delayFromRamp(attempt, ramp, maxDelay)
}

/**
 * The pause before the next HTTP retry.
 *
 * The hint of the provider is a minimum, not a replacement: a provider that asks for a longer wait
 * gets it, while a short hint does not collapse the whole ramp into a fixed few seconds.
 */
function httpDelay(attempt, response) {
  const fixed = envNumber("OPENCODE_LONG_RETRY_DELAY_MS")
  if (fixed !== undefined) return fixed
  const ramp = delayFor(attempt)
  const hint = retryAfterMs(response)
  if (!hint) return ramp
  const maxDelay = envNumber("OPENCODE_LONG_RETRY_MAX_DELAY_MS") ?? DEFAULT_MAX_DELAY_MS
  return Math.min(Math.max(hint, ramp), maxDelay)
}

/** Pause before the next transport-level retry, which OpenCode only allows a few times. */
function sessionDelayFor(attempt) {
  const fixed = envNumber("OPENCODE_LONG_RETRY_SESSION_DELAY_MS")
  if (fixed !== undefined) return fixed
  const ramp = envList("OPENCODE_LONG_RETRY_SESSION_RAMP_MS") ?? DEFAULT_SESSION_RAMP_MS
  const maxDelay = envNumber("OPENCODE_LONG_RETRY_MAX_SESSION_DELAY_MS") ?? DEFAULT_MAX_SESSION_DELAY_MS
  return delayFromRamp(attempt, ramp, maxDelay)
}

/** Optional cap on retries per session+model; 0 (default) means retry until the request is aborted. */
function maxAttempts() {
  const value = Number(process.env.OPENCODE_LONG_RETRY_MAX_ATTEMPTS)
  if (!Number.isFinite(value) || value <= 0) return Infinity
  return Math.floor(value)
}

/**
 * The retry state of a session+model: how many retries happened and when the last one was.
 */
function counterState(key) {
  const raw = ramps.get(key)
  if (!raw || typeof raw !== "object") return { count: 0, last: 0 }
  return { count: Number(raw.count) || 0, last: Number(raw.last) || 0 }
}

/**
 * The next attempt number of a session+model.
 *
 * The ramp starts over when the last attempt is old enough: an outage that lasted hours must not
 * leave every later retry waiting for the cap.
 */
function nextAttempt(key) {
  const state = counterState(key)
  const resetAfter = envNumber("OPENCODE_LONG_RETRY_RESET_MS") ?? DEFAULT_RESET_MS
  const stale = state.last > 0 && Date.now() - state.last > resetAfter
  const total = (stale ? 0 : state.count) + 1
  ramps.set(key, { count: total, last: Date.now() })
  return total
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
  const cap = envNumber("OPENCODE_LONG_RETRY_MAX_DELAY_MS") ?? DEFAULT_MAX_DELAY_MS
  const seconds = Number(raw)
  if (Number.isFinite(seconds) && seconds >= 0) return Math.min(seconds * 1000, cap)
  const date = Date.parse(raw)
  if (Number.isFinite(date)) return Math.min(Math.max(0, date - Date.now()), cap)
  return 0
}

/** The moment every request of this plugin instance started. */
const requestStarts = new WeakMap()

/** A signal that fires at the given moment, so an attempt cannot outlive the window. */
function abortAt(deadline) {
  const controller = new AbortController()
  const delay = Math.max(0, deadline - Date.now())
  const timer = setTimeout(() => controller.abort(new Error("retry window exhausted")), delay)
  timer.unref?.()
  return controller.signal
}

let configCache = { mtime: 0, providers: undefined }

/**
 * The header timeout of a provider, taken from the OpenCode config.
 *
 * The plugin has to know the window of the client: a retry loop that outlives it is reported as a
 * timeout, and the session dies instead of waiting.
 */
function configHeaderTimeoutMs(providerID) {
  if (!providerID) return undefined
  const path = join(pluginDir, "..", "opencode.json")
  let mtime = 0
  try {
    mtime = statSync(path).mtimeMs
  } catch {
    return undefined
  }
  if (mtime !== configCache.mtime) {
    let providers
    try {
      providers = JSON.parse(readFileSync(path, "utf8"))?.provider
    } catch {
      providers = undefined
    }
    configCache = { mtime, providers }
  }
  const options = configCache.providers?.[providerID]?.options
  const value = Number(options?.headerTimeout)
  return Number.isFinite(value) && value > 0 ? value : undefined
}

/** The window the client gives to the request, in milliseconds. */
function windowMs(providerID) {
  const override = envNumber("OPENCODE_LONG_RETRY_WINDOW_MS")
  if (override !== undefined) return override
  return configHeaderTimeoutMs(providerID) ?? DEFAULT_WINDOW_MS
}

/**
 * Re-sends the provider request while the response status is retryable.
 *
 * The request body is captured up front, because a Request body can only be read once and the
 * original request has already been sent by the time the response hook runs.
 *
 * The whole loop runs inside the header timeout of the client: the HTTP hook is a middleware of the
 * request, so the timeout of the executor covers it. A loop that outlives that window turns a
 * retryable answer into "Timed out waiting for response headers" and kills the session. The loop
 * therefore stops before the window ends and hands the last answer back, so the built-in policy of
 * OpenCode starts a fresh window.
 */
async function retryRequest(event, scope, body) {
  const limit = maxAttempts()
  const counterKey = `${scope.sessionID ?? "?"}:${scope.model}`
  let response = event.response
  let attempt = 0

  const window = windowMs(scope.providerID)
  const started = requestStarts.get(event.request)
  // Without the start of the request the rest of the window is unknown, so the loop keeps to the
  // default window instead of the configured one.
  const deadline =
    started === undefined
      ? Date.now() + DEFAULT_WINDOW_MS - SAFETY_MARGIN_MS
      : started + window - SAFETY_MARGIN_MS

  while (isRetryableStatus(response.status)) {
    if (attempt >= limit) {
      log(`giving up model=${scope.model} status=${response.status} attempts=${attempt}`)
      return response
    }
    const remaining = deadline - Date.now()
    if (remaining !== undefined && remaining < MIN_RETRY_WINDOW_MS) {
      log(
        `http retry window exhausted model=${scope.model} status=${response.status} remaining=${remaining}ms window=${window}ms`,
      )
      break
    }
    attempt += 1
    const total = nextAttempt(counterKey)
    const delay = httpDelay(total, response)
    log(
      `http retry model=${scope.model} status=${response.status} attempt=${total} delay=${delay}ms remaining=${remaining}ms window=${window}ms url=${event.request.url}`,
    )
    await sleep(delay, event.request.signal)
    try {
      const attemptRequest = new Request(event.request.url, {
        method: event.request.method,
        headers: event.request.headers,
        body,
        signal: AbortSignal.any([event.request.signal, abortAt(deadline)]),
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
      ramps.delete(counterKey)
      return cloneResponse(next)
    } catch (error) {
      // The window ran out while the attempt was in flight: the answer of the last attempt is
      // handed back, so the built-in policy of OpenCode opens a fresh window.
      if (Date.now() >= deadline) {
        log(`http retry window exhausted model=${scope.model} attempt=${total} error=${describeError(error)}`)
        break
      }
      if (!isRetryableError(error)) throw error
      log(`http retry transport error model=${scope.model} attempt=${total} error=${describeError(error)}`)
    }
  }

  counters.delete(counterKey)
  ramps.delete(counterKey)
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

    // Layer 0: remember when the request left. The retry loop has to fit into the header timeout
    // of the client, and only the start of the request says how much of it is left.
    own.push(
      await ctx.session.hook("http.request", async (event) => {
        try {
          if (event?.request) requestStarts.set(event.request, Date.now())
        } catch {
          // The start time is an optimisation: without it the loop keeps to the default window.
        }
      }),
    )

    // Layer 1: retry the provider request while the response status is retryable.
    own.push(
      await ctx.session.hook("http.response", async (event) => {
        try {
          const scope = {
            model: modelName(event?.model),
            agent: event?.agent,
            sessionID: event?.sessionID,
            providerID: event?.model?.providerID ?? event?.model?.provider,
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

    // Layer 2: keep the pauses of the failures raised outside the HTTP path short. OpenCode allows
    // only a few of them, so a long pause would only add silence.
    own.push(
      await ctx.session.hook("retry", async (event) => {
        if (!event?.decision?.retry) return
        const delay = sessionDelayFor(event.attempt)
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
    const effectiveRamp = envList("OPENCODE_LONG_RETRY_RAMP_MS") ?? DEFAULT_RAMP_MS
    const effectiveSessionRamp = envList("OPENCODE_LONG_RETRY_SESSION_RAMP_MS") ?? DEFAULT_SESSION_RAMP_MS
    log(
      `setup: session.http.response + session.retry hooks registered location=${key} ramp=${effectiveRamp.join(",")} max=${envNumber("OPENCODE_LONG_RETRY_MAX_DELAY_MS") ?? DEFAULT_MAX_DELAY_MS}ms session_ramp=${effectiveSessionRamp.join(",")} session_max=${envNumber("OPENCODE_LONG_RETRY_MAX_SESSION_DELAY_MS") ?? DEFAULT_MAX_SESSION_DELAY_MS}ms window=${windowMs("llmflare")}ms`,
    )
  },
}

#!/usr/bin/env bun
/**
 * localhostctl — the standalone control surface for the local model servers
 * this plugin supervises.
 *
 * The panel is for people inside opencode; this is for people in a terminal
 * and for programs. It drives the same backend modules against the same
 * config and state files, so a server started here is the one the panel sees
 * and vice versa. Nothing in here knows about opencode.
 *
 * Output contract:
 *   default    human-readable lines on stdout
 *   --json     one JSON object on stdout: {"ok", "command", "backend", "data" | "error"}
 *   logs       stderr, always
 *
 * Exit codes:
 *   0  what you asked for is true (or a report was produced)
 *   1  not true, and could not be made so
 *   2  misused or misconfigured
 */
import fs from "fs"
import fsp from "fs/promises"
import path from "path"
import { create as llamacpp } from "../server/llamacpp/index.ts"
import { create as openvino } from "../server/openvino/index.ts"
import { create as exl3 } from "../server/exl3/index.ts"
import { create as vllm } from "../server/vllm/index.ts"
import { create as comfyui } from "../server/comfyui/index.ts"
import { create as mlx } from "../server/mlx/index.ts"
import { create as strata } from "../server/strata/index.ts"
import { stateDir } from "../shared/paths.ts"
import type { Backend } from "../server/backend.ts"
import type { LoadedModel, ProviderStatus } from "../shared/types.ts"

// the same list as the plugin's (src/server/index.ts)
const BACKENDS: Backend[] = [llamacpp(), mlx(), openvino(), exl3(), vllm(), strata(), comfyui()]

const USAGE = `localhostctl — control the local model servers

usage: localhostctl <command> [backend] [model] [--json]

commands:
  status  [backend]          state of one or every backend
  models  [backend]          models the backend can serve (ids for ensure)
  loaded  [backend]          what the backend is serving right now
  start   [backend]          start the server; no model: resume the last one
  ensure  [backend] <model>  make <model> the served model; no-op if already
  stop    [backend]          stop the server

backends:
  llamacpp  mlx  openvino  exl3  vllm  strata  comfyui
  omit [backend] when exactly one is configured

output:
  human-readable lines by default; --json prints one JSON object on stdout
  ({"ok", "command", "backend", "data" | "error"}), logs on stderr

exit codes:
  0  what you asked for is true
  1  not true, and could not be made so
  2  misused or misconfigured
`

let jsonMode = false
let commandName = ""
let backendName = ""

function fail(code: number, error: string, hint?: string): never {
  if (jsonMode) {
    console.log(
      JSON.stringify({
        ok: false,
        command: commandName,
        ...(backendName ? { backend: backendName } : {}),
        error,
        ...(hint ? { hint } : {}),
      }),
    )
  } else {
    console.error(`localhostctl: ${error}`)
    if (hint) console.error(`localhostctl: ${hint}`)
  }
  process.exit(code)
}

function ok(data: unknown): void {
  if (jsonMode) {
    console.log(
      JSON.stringify({
        ok: true,
        command: commandName,
        ...(backendName ? { backend: backendName } : {}),
        data,
      }),
    )
  }
}

/**
 * Human-readable line. In --json mode stdout is reserved for the single JSON
 * object, so these are suppressed rather than mixed in.
 */
function line(text: string): void {
  if (!jsonMode) console.log(text)
}

/**
 * One mutating operation per backend at a time. Invocations are separate
 * processes, so the in-process single-flight inside the backends does not
 * cover a CLI racing another CLI — a harness and a human, say.
 *
 * O_EXCL lockfile with a staleness backstop: a killed holder leaves the file
 * behind, and the next caller takes it over once the mtime ages out rather
 * than waiting forever.
 */
const LOCK_STALE_MS = 15 * 60_000
const LOCK_WAIT_MS = 10 * 60_000

async function withLock<T>(backend: string, fn: () => Promise<T>): Promise<T> {
  const dir = stateDir(backend)
  await fsp.mkdir(dir, { recursive: true })
  const lock = path.join(dir, "cli.lock")
  const deadline = Date.now() + LOCK_WAIT_MS
  for (;;) {
    try {
      const fd = fs.openSync(lock, fs.constants.O_CREAT | fs.constants.O_EXCL | fs.constants.O_WRONLY)
      fs.writeSync(fd, `${process.pid}\n`)
      fs.closeSync(fd)
      break
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error
      const stat = await fsp.stat(lock).catch(() => undefined)
      if (stat && Date.now() - stat.mtimeMs > LOCK_STALE_MS) {
        await fsp.rm(lock, { force: true })
        continue
      }
      if (Date.now() > deadline) fail(1, `another localhostctl holds the ${backend} lock`)
      await new Promise((resolve) => setTimeout(resolve, 500))
    }
  }
  try {
    return await fn()
  } finally {
    await fsp.rm(lock, { force: true })
  }
}

type Parsed = {
  command?: string
  backend?: string
  model?: string
  json: boolean
}

function parseArgs(argv: string[]): Parsed {
  const out: Parsed = { json: false }
  const positional: string[] = []
  for (const arg of argv) {
    if (arg === "--json") out.json = true
    else if (arg === "-h" || arg === "--help") out.command = "help"
    else positional.push(arg)
  }
  out.command = out.command ?? positional[0]
  out.backend = positional[1]
  out.model = positional[2]
  return out
}

async function resolveBackend(name: string | undefined): Promise<Backend> {
  if (name) {
    const backend = BACKENDS.find((candidate) => candidate.id === name)
    if (!backend) fail(2, `unknown backend "${name}"`, `known: ${BACKENDS.map((b) => b.id).join(", ")}`)
    return backend
  }
  const configured: Backend[] = []
  for (const backend of BACKENDS) {
    const status = await backend.status()
    if (status.state !== "unconfigured") configured.push(backend)
  }
  if (configured.length === 1) return configured[0]
  if (configured.length === 0) fail(2, "no backend configured", "set one up with /localhost in opencode, or name a backend")
  fail(2, "several backends configured — name one", configured.map((b) => b.id).join(", "))
}

function statusLine(backend: string, status: ProviderStatus, loaded?: LoadedModel): string {
  if (status.state === "running") {
    return `${backend.padEnd(10)} running   ${status.endpoint}${loaded ? `  ${loaded.id}` : ""}`
  }
  if (status.state === "unconfigured") return `${backend.padEnd(10)} unconfigured  ${status.message}`
  if (status.state === "failed") return `${backend.padEnd(10)} failed      ${status.message}`
  return `${backend.padEnd(10)} ${status.state}`
}

async function cmdStatus(backend: Backend | undefined): Promise<void> {
  const targets = backend ? [backend] : BACKENDS
  const rows: { backend: string; status: ProviderStatus; loaded?: LoadedModel }[] = []
  for (const target of targets) {
    const status = await target.status()
    const loaded = status.state === "running" ? await target.loaded() : undefined
    rows.push({ backend: target.id, status, loaded })
    line(statusLine(target.id, status, loaded))
  }
  ok(rows)
}

async function cmdModels(backend: Backend): Promise<void> {
  if (backend.id === "comfyui") fail(2, "comfyui serves no chat models", "status/stop only")
  const models = await backend.models()
  if (models.length === 0) {
    const status = await backend.status()
    if (status.state === "unconfigured") fail(2, `${backend.id} is unconfigured: ${status.message}`, status.hint)
    fail(1, `${backend.id} has no models to serve`)
  }
  for (const model of models) {
    line(`${model.id.padEnd(40)} ${model.context} ctx${model.vision ? "  vision" : ""}${model.video ? "  video" : ""}`)
  }
  ok(models)
}

async function cmdLoaded(backend: Backend): Promise<void> {
  if (backend.id === "comfyui") fail(2, "comfyui serves no chat models", "status/stop only")
  const loaded = await backend.loaded()
  if (!loaded) {
    line(`${backend.id}: nothing loaded`)
  } else {
    const args = Object.entries(loaded.args)
      .map(([key, value]) => `${key} ${value}`)
      .join(", ")
    const loading = loaded.loading ? `  (loading: ${loaded.stage ?? "weights"})` : ""
    line(`${backend.id}: ${loaded.id}${loading}${args ? `  ${args}` : ""}`)
  }
  ok(loaded)
}

function reportStarted(backend: Backend, status: ProviderStatus): void {
  if (status.state === "running") {
    line(`ok: ${backend.id} running at ${status.endpoint}`)
    ok(status)
    return
  }
  if (status.state === "unconfigured") fail(2, `${backend.id} is unconfigured: ${status.message}`, status.hint)
  fail(
    1,
    status.state === "failed" ? status.message : `could not start ${backend.id}`,
    status.state === "failed" ? status.hint : undefined,
  )
}

/**
 * Strata and llama.cpp each need both GPUs. Strata's launch unloads the
 * llama.cpp router itself; the other direction is the caller's job, as the
 * plugin's chat.params does it: stop Strata before llama.cpp takes the cards.
 */
async function freeGPUsFor(backend: Backend): Promise<void> {
  if (backend.id !== "llamacpp") return
  const other = BACKENDS.find((item) => item.id === "strata")
  const state = await other?.status().catch(() => undefined)
  if (state && (state.state === "running" || state.state === "starting")) await other!.stop().catch(() => {})
}

async function cmdStart(backend: Backend): Promise<void> {
  await freeGPUsFor(backend)
  const status = await withLock(backend.id, () => backend.start())
  reportStarted(backend, status)
}

async function cmdEnsure(backend: Backend, model: string | undefined): Promise<void> {
  if (!model) fail(2, "ensure needs a model", `see: localhostctl models ${backend.id}`)
  if (backend.id === "comfyui") fail(2, "comfyui serves no chat models", "status/stop only")
  if (!backend.ensure) {
    const why =
      backend.id === "llamacpp"
        ? "llamacpp holds every model at once — name the model in the request; there is nothing to switch"
        : `${backend.id} does not expose model switching`
    fail(2, why)
  }
  // Resolve the id against the declared models first: ensure() on an unknown
  // id comes back "running" with whatever was already loaded, which would read
  // as success for the wrong brain.
  const candidates = await backend.models()
  const wanted = candidates.find((candidate) => candidate.id === model)
  if (!wanted) fail(1, `unknown model "${model}" for ${backend.id}`, `available: ${candidates.map((c) => c.id).join(", ")}`)
  const expected = wanted.served ?? wanted.id

  const before = await backend.loaded()
  const status =
    before?.id === expected ? { state: "running" as const, endpoint: backend.baseURL() } : await withLock(backend.id, () => backend.ensure!(model))
  if (status.state !== "running") {
    if (status.state === "unconfigured") fail(2, `${backend.id} is unconfigured: ${status.message}`, status.hint)
    fail(1, status.state === "failed" ? status.message : `could not bring ${backend.id} up`, status.state === "failed" ? status.hint : undefined)
  }
  // Verify the switch landed: the server's own answer is the truth, and an
  // ensure that only half-happened must not exit 0.
  const after = await backend.loaded()
  if (after?.id !== expected) {
    fail(1, `switch did not land: ${backend.id} is serving ${after?.id ?? "nothing"}`, `log: ~/.local/state/opencode/providers/${backend.id}/server.log`)
  }
  line(`ok: ${backend.id} serving ${model}${before && before.id !== expected ? ` (was ${before.id})` : ""}`)
  ok({ model, served: expected, status })
}

async function cmdStop(backend: Backend): Promise<void> {
  const stopped = await withLock(backend.id, () => backend.stop())
  if (stopped) {
    line(`ok: ${backend.id} stopped`)
    ok({ stopped: true })
    return
  }
  const status = await backend.status()
  if (status.state === "stopped" || status.state === "unconfigured") {
    line(`ok: ${backend.id} not running`)
    ok({ stopped: false })
    return
  }
  fail(1, `could not stop ${backend.id}`)
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2))
  commandName = args.command ?? ""
  jsonMode = args.json
  if (!args.command || args.command === "help") {
    console.log(USAGE)
    process.exit(args.command ? 0 : 2)
  }
  const known = ["status", "models", "loaded", "start", "ensure", "stop"]
  if (!known.includes(args.command)) fail(2, `unknown command "${args.command}"`, "see: localhostctl help")

  // status without a backend reports every one; the rest auto-resolve.
  if (args.command === "status" && !args.backend) {
    await cmdStatus(undefined)
    return
  }
  const backend = await resolveBackend(args.backend)
  backendName = backend.id
  switch (args.command) {
    case "status":
      await cmdStatus(backend)
      break
    case "models":
      await cmdModels(backend)
      break
    case "loaded":
      await cmdLoaded(backend)
      break
    case "start":
      await cmdStart(backend)
      break
    case "ensure":
      await cmdEnsure(backend, args.model)
      break
    case "stop":
      await cmdStop(backend)
      break
  }
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error)
  console.error(`localhostctl: ${message}`)
  if (jsonMode) console.log(JSON.stringify({ ok: false, command: commandName, backend: backendName, error: "internal error" }))
  process.exit(1)
})
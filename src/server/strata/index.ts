import fs from "fs/promises"
import path from "path"
import { spawn } from "child_process"
import { stateDir, collapseHome } from "../../shared/paths.ts"
import type { LoadEvent, LoadedModel, ProviderStatus } from "../../shared/types.ts"
import type { Backend, DiscoveredModel } from "../backend.ts"
import * as Server from "./server-ini.ts"
import * as Lease from "../../shared/gpu-lease.ts"
import * as Llama from "../llamacpp/server-ini.ts"

/**
 * The Strata backend: Qwen4-35B-A3B (and other packs Strata runs) through
 * Strata's own OpenAI server, terminal/serve/server.py.
 *
 * Shaped like exl3: one model per process, chosen by a config file in
 * models/, so switching models is a restart. server.py spawns the engine and
 * forwards SIGTERM to it as QUIT, so stopping the python process is enough.
 *
 * Why it exists: on 2x RTX 5060 Ti at 256K context, Strata's layer split
 * decodes Qwen4-35B-A3B at ~170/139 t/s (code/prose) against llama.cpp's
 * 123/95 on the same UD-Q4_K_XL weights, and holds ~128 t/s at 240K depth
 * where llama.cpp drops to ~36 (measured 2026-12-04).
 *
 * It needs both GPUs to itself, so launch() first unloads whatever the
 * llama.cpp router holds; the plugin stops Strata before a llama.cpp request.
 */

const STATE = stateDir(Server.BACKEND)
const PID_FILE = path.join(STATE, "server.pid")
/** Which model config the running server was launched with (survives panel restarts). */
const CONFIG_FILE = path.join(STATE, "server.config-path")
const LOG_FILE = path.join(STATE, "server.log")

/** Held (O_EXCL, our pid inside) for the whole of a launch, across processes. */
const LOCK_FILE = path.join(STATE, "launch.lock")
/**
 * Refuse to launch below this much MemAvailable. One engine with
 * --mmap-experts peaks at ~7 GB used while loading; without it, ~15 GB.
 */
const MIN_AVAILABLE_MIB = 12 * 1024

const PROBE_TIMEOUT = 1_500
/** 24 GB of experts into two cards plus graph capture: ~1-2 minutes warm. */
const START_TIMEOUT = 420_000
const POLL_INTERVAL = 2_000

async function alive(pid: number): Promise<boolean> {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

async function readPid(): Promise<number | undefined> {
  const raw = await fs.readFile(PID_FILE, "utf8").catch(() => "")
  const pid = Number.parseInt(raw.trim(), 10)
  return Number.isFinite(pid) && pid > 0 && (await alive(pid)) ? pid : undefined
}

/** server.py of this checkout, found in /proc: covers servers we did not launch. */
async function findPid(strataDir: string): Promise<number | undefined> {
  const needle = path.join(strataDir, "terminal", "serve", "server.py")
  for (const entry of await fs.readdir("/proc").catch(() => [] as string[])) {
    const pid = Number.parseInt(entry, 10)
    if (!Number.isFinite(pid) || pid <= 0) continue
    const raw = await fs.readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "")
    if (raw.split("\0").includes(needle)) return pid
  }
  return undefined
}

/** Engine processes (the exe of any model config), left behind if server.py died hard. */
async function enginePids(exes: string[]): Promise<number[]> {
  const out: number[] = []
  for (const entry of await fs.readdir("/proc").catch(() => [] as string[])) {
    const pid = Number.parseInt(entry, 10)
    if (!Number.isFinite(pid) || pid <= 0) continue
    const argv0 = (await fs.readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "")).split("\0")[0]
    if (argv0 && exes.includes(argv0)) out.push(pid)
  }
  return out
}

async function terminate(pid: number, timeout = 30_000): Promise<void> {
  try {
    process.kill(pid, "SIGTERM")
  } catch {
    return
  }
  const deadline = Date.now() + timeout
  while (Date.now() < deadline) {
    if (!(await alive(pid))) return
    await new Promise((resolve) => setTimeout(resolve, 500))
  }
  try {
    process.kill(pid, "SIGKILL")
  } catch {}
}

/** The pid holding the launch lock, if it is still alive; clears a stale lock. */
async function lockHolder(): Promise<number | undefined> {
  const pid = Number.parseInt((await fs.readFile(LOCK_FILE, "utf8").catch(() => "")).trim(), 10)
  if (Number.isFinite(pid) && pid > 0 && (await alive(pid))) return pid
  await fs.rm(LOCK_FILE, { force: true }).catch(() => {})
  return undefined
}

/** True when this process now holds the launch lock. */
async function takeLock(): Promise<boolean> {
  await fs.mkdir(STATE, { recursive: true }).catch(() => {})
  // Written to a private file first and linked into place: link() fails if the
  // lock exists, and the lock is never visible without its pid. An open("wx")
  // then write left a window where another process read it empty, took it for
  // stale and deleted it (seen in a 3-process race test, 2026-12-04).
  const tmp = `${LOCK_FILE}.${process.pid}`
  await fs.writeFile(tmp, `${process.pid}\n`)
  try {
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        await fs.link(tmp, LOCK_FILE)
        return true
      } catch {
        if (await lockHolder()) return false
        // stale lock removed by lockHolder(); try once more
      }
    }
    return false
  } finally {
    await fs.rm(tmp, { force: true }).catch(() => {})
  }
}

async function availableMiB(): Promise<number | undefined> {
  const info = await fs.readFile("/proc/meminfo", "utf8").catch(() => "")
  const kb = Number.parseInt(/MemAvailable:\s+(\d+)/.exec(info)?.[1] ?? "", 10)
  return Number.isFinite(kb) ? kb / 1024 : undefined
}

/** Unload every model the local llama.cpp router holds, so Strata gets the VRAM. */
async function freeLlama(): Promise<void> {
  const cfg = await Llama.load().catch(() => undefined)
  if (!cfg || cfg.remote) return
  const origin = `http://127.0.0.1:${cfg.port}`
  const res = await fetch(`${origin}/models`, { signal: AbortSignal.timeout(PROBE_TIMEOUT) }).catch(() => undefined)
  if (!res?.ok) return
  const body: any = await res.json().catch(() => undefined)
  for (const entry of Array.isArray(body?.data) ? body.data : []) {
    const state = entry?.status?.value
    if (state !== "loaded" && state !== "loading") continue
    await fetch(`${origin}/models/unload`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: entry.id }),
      signal: AbortSignal.timeout(30_000),
    }).catch(() => {})
  }
  // the router answers before the child has returned its VRAM
  await new Promise((resolve) => setTimeout(resolve, 5_000))
}

export function create(): Backend {
  let settings: Server.ServerSettings | undefined
  let starting: Promise<ProviderStatus> | undefined

  const config = async () => (settings = await Server.load())
  // server.ini's host is where server.py binds; a wildcard bind (0.0.0.0 for
  // the LAN) is not an address to connect to, so this machine uses loopback
  const origin = () => {
    const host = settings?.host ?? "127.0.0.1"
    const reach = host === "0.0.0.0" || host === "::" || host === "[::]" || host === "" ? "127.0.0.1" : host
    return `http://${reach.includes(":") && !reach.startsWith("[") ? `[${reach}]` : reach}:${settings?.port ?? 8095}`
  }

  async function answering(): Promise<boolean> {
    const res = await fetch(`${origin()}/v1/models`, { signal: AbortSignal.timeout(PROBE_TIMEOUT) }).catch(() => undefined)
    return !!res?.ok
  }

  async function currentConfig(): Promise<string | undefined> {
    const raw = (await fs.readFile(CONFIG_FILE, "utf8").catch(() => "")).trim()
    return raw || undefined
  }

  async function unconfigured(cfg: Server.ServerSettings): Promise<ProviderStatus | undefined> {
    const server = Server.argv(cfg, "")[0]
    if (!cfg.strataDir || !(await fs.stat(server).catch(() => undefined))) {
      return {
        state: "unconfigured",
        missing: "binary",
        message: "strata-dir is not a Strata checkout",
        hint: collapseHome(Server.FILE),
      }
    }
    if ((await Server.models()).length === 0) {
      return {
        state: "unconfigured",
        missing: "models-dir",
        message: "no model configs in models/",
        hint: collapseHome(Server.MODELS_DIR),
      }
    }
    return undefined
  }

  async function loaded(): Promise<LoadedModel | undefined> {
    await config()
    if (!(await answering())) return undefined
    const file = await currentConfig()
    const model = (await Server.models()).find((item) => item.file === file)
    return {
      id: model?.id ?? (file ? path.basename(file, ".json") : "strata"),
      args: model ? { "ctx-size": String(model.context) } : {},
    }
  }

  async function status(): Promise<ProviderStatus> {
    const cfg = await config()
    const missing = await unconfigured(cfg)
    if (missing) return missing
    if (await answering()) return { state: "running", endpoint: origin(), loaded: await loaded() }
    if (starting || (await lockHolder()) || (await readPid()) || (await findPid(cfg.strataDir))) return { state: "starting" }
    return { state: "stopped" }
  }

  async function stop(): Promise<boolean> {
    // stopped on purpose: the other GPU engine may have the cards now
    await Lease.clear(Server.BACKEND)
    const cfg = await config()
    const pid = (await readPid()) ?? (await findPid(cfg.strataDir))
    if (pid) await terminate(pid)
    const exes = [...new Set((await Server.models()).map((item) => item.exe))]
    for (const orphan of await enginePids(exes)) await terminate(orphan, 15_000)
    await fs.rm(PID_FILE, { force: true }).catch(() => {})
    await fs.rm(CONFIG_FILE, { force: true }).catch(() => {})
    return !!pid
  }

  async function launch(file: string): Promise<ProviderStatus> {
    const cfg = await config()
    await stop()
    await freeLlama()
    await fs.mkdir(STATE, { recursive: true }).catch(() => {})
    const log = await fs.open(LOG_FILE, "a").catch(() => undefined)
    try {
      const child = spawn(cfg.python, Server.argv(cfg, file), {
        cwd: path.join(cfg.strataDir, "terminal"),
        detached: true,
        stdio: ["ignore", log?.fd ?? "ignore", log?.fd ?? "ignore"],
      })
      child.on("error", () => {})
      child.unref()
      if (child.pid) await fs.writeFile(PID_FILE, `${child.pid}\n`).catch(() => {})
      await fs.writeFile(CONFIG_FILE, `${file}\n`).catch(() => {})
    } finally {
      await log?.close().catch(() => {})
    }
    const deadline = Date.now() + START_TIMEOUT
    while (Date.now() < deadline) {
      if (await answering()) return { state: "running", endpoint: origin(), loaded: await loaded() }
      if (!(await readPid())) {
        return { state: "failed", message: "Strata exited while loading", hint: collapseHome(LOG_FILE) }
      }
      await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL))
    }
    return { state: "failed", message: "Strata did not answer in time", hint: collapseHome(LOG_FILE) }
  }

  /** Waits for a launch another process holds the lock for. */
  async function awaitOther(): Promise<ProviderStatus> {
    const deadline = Date.now() + START_TIMEOUT
    while (Date.now() < deadline) {
      if (await answering()) return { state: "running", endpoint: origin(), loaded: await loaded() }
      if (!(await lockHolder()) && !(await readPid())) break
      await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL))
    }
    return (await answering()) ? { state: "running", endpoint: origin(), loaded: await loaded() } : { state: "stopped" }
  }

  /** Serve `id` (a models/ filename without .json); a restart when another one is up. */
  async function ensure(id?: string): Promise<ProviderStatus> {
    if (starting) return starting
    const cfg = await config()
    const missing = await unconfigured(cfg)
    if (missing) return missing
    const all = await Server.models()
    const want = all.find((item) => item.id === id) ?? all[0]!
    if ((await answering()) && (await currentConfig()) === want.file) {
      return { state: "running", endpoint: origin(), loaded: await loaded() }
    }
    // opencode runs this plugin in more than one process (server half and TUI
    // panel), and each has its own `starting`. Without a lock on disk two of them
    // launched Strata at once on 2026-12-04: two engines, ~30 GB of RAM on a
    // 31 GB box, global OOM. The lock makes every other process wait instead.
    if (!(await takeLock())) return awaitOther()
    starting = (async () => {
      try {
        const avail = await availableMiB()
        if (avail !== undefined && avail < MIN_AVAILABLE_MIB) {
          return {
            state: "failed" as const,
            message: `only ${Math.round(avail / 1024)} GiB RAM available, Strata needs ${MIN_AVAILABLE_MIB / 1024}`,
            hint: "close something, or check for a stray strata process",
          }
        }
        return await launch(want.file)
      } finally {
        await fs.rm(LOCK_FILE, { force: true }).catch(() => {})
      }
    })().finally(() => (starting = undefined))
    return starting
  }

  return {
    id: Server.BACKEND,
    name: "Strata",
    providerName: "Strata (local)",
    status,
    async models(): Promise<DiscoveredModel[]> {
      const cfg = await config()
      return (await Server.models()).map((model) => ({
        id: model.id,
        name: model.id,
        context: model.context,
        // thinking spends from the output allowance; same rule as llama.cpp
        output: Math.min(32_768, Math.max(4_096, Math.floor(model.context / 2))),
        sampling: cfg.sampling,
        vision: model.vision,
      }))
    },
    async start() {
      return ensure((await loaded())?.id)
    },
    ensure,
    stop,
    loaded,
    watch(_onEvent: (event: LoadEvent) => void) {
      return () => {}
    },
    baseURL: () => `${origin()}/v1`,
    apiKey: () => undefined,
  }
}

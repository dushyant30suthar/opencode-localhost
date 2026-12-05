import fs from "fs/promises"
import path from "path"
import { STATE_ROOT } from "./paths.ts"

/**
 * llama.cpp and Strata each need both GPUs, so serving one stops the other.
 * Done on every request, two sessions on the two engines took turns killing
 * each other mid-load and mid-answer, and both failed (2026-12-05). The lease
 * says an engine is in use: requests to it, and their streamed answers, keep it
 * fresh; while it is fresh a request for the other engine is refused instead of
 * stopping it. An explicit stop clears it.
 *
 * A file, not memory: opencode can run the plugin in more than one process.
 */
export const EXCLUSIVE = ["llamacpp", "strata"] as const
export const LEASE_MS = 120_000

const FILE = path.join(STATE_ROOT, "gpu-lease.json")

async function read(): Promise<Record<string, number>> {
  const text = await fs.readFile(FILE, "utf8").catch(() => "")
  try {
    const data = JSON.parse(text)
    return data && typeof data === "object" ? data : {}
  } catch {
    return {}
  }
}

async function write(data: Record<string, number>) {
  await fs.mkdir(STATE_ROOT, { recursive: true }).catch(() => {})
  const tmp = `${FILE}.${process.pid}.tmp`
  await fs.writeFile(tmp, JSON.stringify(data)).catch(() => {})
  await fs.rename(tmp, FILE).catch(() => {})
}

export function exclusive(backend: string): boolean {
  return (EXCLUSIVE as readonly string[]).includes(backend)
}

/** The engine that cannot run beside this one, if any. */
export function rival(backend: string): string | undefined {
  return exclusive(backend) ? EXCLUSIVE.find((item) => item !== backend) : undefined
}

export async function touch(backend: string) {
  if (!exclusive(backend)) return
  const data = await read()
  data[backend] = Date.now()
  await write(data)
}

export async function clear(backend: string) {
  const data = await read()
  if (!(backend in data)) return
  delete data[backend]
  await write(data)
}

/** Milliseconds since the engine was last used, while that is inside the lease. */
export async function inUse(backend: string): Promise<number | undefined> {
  const at = (await read())[backend]
  if (typeof at !== "number") return undefined
  const age = Date.now() - at
  return age >= 0 && age < LEASE_MS ? age : undefined
}

import fs from "fs/promises"
import path from "path"
import * as Ini from "../../shared/ini.ts"
import { configDir, expandHome, collapseHome } from "../../shared/paths.ts"

/**
 * server.ini — how to launch Strata's OpenAI server (terminal/serve/server.py)
 * and how to reach it. The model itself lives in models/: one Strata engine
 * config (JSON: exe, args, cwd, tokenizer, model_name) per file, the same
 * file server.py takes with --config. Like exl3, one model per process, so
 * picking another file in opencode is a restart.
 */

export const BACKEND = "strata"
export const FILE = path.join(configDir(BACKEND), "server.ini")
export const MODELS_DIR = path.join(configDir(BACKEND), "models")

const TEMPLATE = `# Strata settings for opencode-localhost.
#
#   python      interpreter for terminal/serve/server.py (needs numpy). REQUIRED
#   strata-dir  the Strata checkout (contains terminal/serve/server.py). REQUIRED
#   host/port   where server.py listens; used both to bind and to reach it
#
# MODEL SELECTION lives in models/: one Strata engine config (JSON) per model,
# the file server.py takes with --config. The filename (without .json) is the
# id opencode shows. Context is read from the config's --max-context.
# A config with a "vision" section (the official Strata picture reader) is
# offered to opencode as taking images.
#
# Strata needs both GPUs to itself: starting it unloads llama.cpp's model, and
# sending a message to a llama.cpp model stops Strata first.
#
# Sampling is per-request.

[server]
python = python3
strata-dir =
host = 127.0.0.1
port = 8095

[sampling]
temperature = 1.0
top_p = 0.95
top_k = 20
min_p = 0.0
presence_penalty = 0.0
repetition_penalty = 1.0
`

export type ServerSettings = {
  /** The setup screen's shape: bin is the python, models-dir is models/, no remote. */
  bin: string
  modelsDir: string
  remote: string
  python: string
  strataDir: string
  host: string
  port: number
  sampling: Record<string, number>
}

/** Creates the file on first call so there is always something to point at. */
export async function load(): Promise<ServerSettings> {
  let text = await fs.readFile(FILE, "utf8").catch(() => undefined)
  if (text === undefined) {
    await fs.mkdir(path.dirname(FILE), { recursive: true }).catch(() => {})
    await fs.writeFile(FILE, TEMPLATE).catch(() => {})
    text = TEMPLATE
  }
  const doc = Ini.parse(text)
  const sampling: Record<string, number> = {}
  const samplingSection = Ini.find(doc, "sampling")
  if (samplingSection) {
    for (const [key, raw] of Object.entries(Ini.entries(samplingSection))) {
      const parsed = Number.parseFloat(raw)
      if (Number.isFinite(parsed)) sampling[key] = parsed
    }
  }
  const section = Ini.find(doc, "server")
  const raw = section ? Ini.entries(section) : {}
  const port = Number.parseInt((raw["port"] ?? "").trim(), 10)
  const python = expandHome((raw["python"] || "python3").trim())
  return {
    bin: python,
    modelsDir: MODELS_DIR,
    remote: "",
    python,
    strataDir: expandHome((raw["strata-dir"] ?? "").trim()),
    host: (raw["host"] || "127.0.0.1").trim(),
    port: Number.isFinite(port) && port > 0 ? port : 8095,
    sampling,
  }
}

export { looksRemote } from "../../shared/backends.ts"

/** The setup screen's writer. Only `bin` (the python) means anything here. */
export async function update(key: "bin" | "models-dir" | "remote", value: string): Promise<void> {
  if (key !== "bin") return
  const text = await fs.readFile(FILE, "utf8").catch(() => TEMPLATE)
  const doc = Ini.parse(text)
  const section = Ini.find(doc, "server")
  if (!section) return
  Ini.set(section, "python", collapseHome(value))
  await fs.mkdir(path.dirname(FILE), { recursive: true }).catch(() => {})
  await fs.writeFile(FILE, Ini.serialize(doc)).catch(() => {})
}

export type ModelConfig = { id: string; file: string; context: number; exe: string; vision: boolean }

/** models/*.json, sorted by name. A file that does not parse is skipped. */
export async function models(): Promise<ModelConfig[]> {
  const names = await fs.readdir(MODELS_DIR).catch(() => [] as string[])
  const out: ModelConfig[] = []
  for (const name of names.filter((item) => item.endsWith(".json")).sort()) {
    const file = path.join(MODELS_DIR, name)
    const cfg: any = await fs
      .readFile(file, "utf8")
      .then((text) => JSON.parse(text))
      .catch(() => undefined)
    if (!cfg || typeof cfg.exe !== "string" || !Array.isArray(cfg.args)) continue
    const args: string[] = cfg.args.map(String)
    const at = args.indexOf("--max-context")
    const context = at >= 0 ? Number.parseInt(args[at + 1] ?? "", 10) : 4096
    out.push({
      id: name.replace(/\.json$/, ""),
      file,
      context: Number.isFinite(context) && context > 0 ? context : 4096,
      exe: expandHome(cfg.exe),
      // Official Strata reads pictures when the config has a "vision" section
      // (server.py then adds --vision itself); older configs pass the flag.
      vision: args.includes("--vision") || (!!cfg.vision && typeof cfg.vision === "object"),
    })
  }
  return out
}

/** server.py's command line: everything else comes from the model config. */
export function argv(settings: ServerSettings, config: string): string[] {
  return [
    path.join(settings.strataDir, "terminal", "serve", "server.py"),
    "--engine",
    "strata",
    "--config",
    config,
    "--host",
    settings.host,
    "--port",
    String(settings.port),
  ]
}

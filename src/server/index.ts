import type { Backend, DiscoveredModel } from "./backend.ts"
import { create as llamacpp } from "./llamacpp/index.ts"
import { create as mlx } from "./mlx/index.ts"
import { create as openvino } from "./openvino/index.ts"
import { create as exl3 } from "./exl3/index.ts"
import { create as vllm } from "./vllm/index.ts"
import { create as comfyui } from "./comfyui/index.ts"
import { create as strata } from "./strata/index.ts"

/**
 * The server half.
 *
 * opencode loads plugins before it reads `cfg.provider`, specifically so a
 * plugin's config() hook can add to it. That is the whole integration: we
 * discover models on disk, start the backend, and write a provider into the
 * config opencode is about to read. From there it is an ordinary provider.
 *
 * Sampling is handled in chat.params rather than baked into the server launch,
 * so changing `temp` in models.ini takes effect on the next message instead of
 * requiring a model reload — and so opencode's own per-model heuristics, which
 * know nothing about local models, never override it.
 */

// comfyui is here for supervision only: it contributes no models, so register()
// below skips it and it never reaches opencode's picker. It still belongs in
// this list — status() is what lets the panel start and stop it.
const BACKENDS: Backend[] = [llamacpp(), mlx(), openvino(), exl3(), vllm(), strata(), comfyui()]

/** Cached per process: discovery walks the filesystem and starts a server. */
const sampling = new Map<string, Record<string, number>>()

function providerEntry(backend: Backend, models: DiscoveredModel[]) {
  return {
    name: backend.providerName,
    api: backend.baseURL(),
    npm: "@ai-sdk/openai-compatible",
    options: {
      baseURL: backend.baseURL(),
      // the SDK requires some value; an unauthenticated server ignores it
      apiKey: backend.apiKey() ?? "local",
      // Local models can legitimately take longer than opencode's default
      // 5-minute total request timeout (a long single generation with a
      // reasoning model can exceed it and get aborted mid-stream). Disable it.
      timeout: false,
    },
    models: Object.fromEntries(
      models.map((model) => [
        model.id,
        {
          name: model.name,
          limit: { context: model.context, output: model.output },
          cost: { input: 0, output: 0 },
          options: {},
          // opencode defaults custom models to text-only and strips images
          // before they reach the server. Advertise image input only for models
          // the backend knows are vision-capable; the rest stay as opencode
          // sees them (text-only) rather than claiming support they lack.
          ...(model.vision
            ? { modalities: { input: ["text", "image"], output: ["text"] } }
            : {}),
        },
      ]),
    ),
  }
}

async function register(input: any) {
  for (const backend of BACKENDS) {
    const status = await backend.status().catch(() => undefined)
    // unconfigured or missing binary: contribute nothing. The panel explains why.
    if (!status || status.state === "unconfigured" || status.state === "failed") continue

    // Configured is enough. The models exist on disk whether or not a server
    // happens to be up, and a picker that stays empty until you find and press
    // [start] is indistinguishable from the plugin not working at all.
    //
    // Nothing is spawned here: the server comes up on the first request, in
    // chat.params below.

    const models = await backend.models().catch(() => [])
    if (models.length === 0) continue

    for (const model of models) {
      if (Object.keys(model.sampling).length > 0) {
        sampling.set(`${backend.id}/${model.id}`, model.sampling)
      }
    }

    input.provider = input.provider ?? {}
    input.provider[backend.id] = providerEntry(backend, models)
  }
}

const server = async () => ({
  config: async (input: any) => {
    await register(input).catch(() => {})
  },

  "chat.params": async (input: any, output: any) => {
    const providerID = input?.model?.providerID
    const backend = BACKENDS.find((item) => item.id === providerID)
    if (!backend) return

    // Strata and llama.cpp each need both GPUs. Strata's launch unloads the
    // llama.cpp router; this is the other direction: a llama.cpp request while
    // Strata holds the cards would OOM in the router, so stop Strata first.
    if (backend.id === "llamacpp") {
      const other = BACKENDS.find((item) => item.id === "strata")
      const state = await other?.status().catch(() => undefined)
      if (state && (state.state === "running" || state.state === "starting")) await other!.stop().catch(() => {})
    }

    // Bring the engine up if this is the first request against it. Sending a
    // message is a clear enough signal of intent — the objection was to
    // spawning a server at launch, not to starting one you are about to use.
    const status = await backend.status().catch(() => undefined)
    // A backend that serves one model at a time needs to know WHICH before it
    // starts, and needs to switch when the picker moves. ensure() covers both,
    // so calling start() as well would race it into launching the wrong model.
    if (backend.ensure) {
      await backend.ensure(input?.model?.id).catch(() => {})
    } else if (status && status.state === "stopped") {
      await backend.start().catch(() => {})
    }
    const modelID = String(input?.model?.id ?? "")
    // Qwen3.5 chat templates default enable_thinking to ON, and that is the
    // mode the model is trained in. Forcing it off appends an empty think
    // block to the prompt, and the 4B leaks bare closing think tags out of
    // that state (seen live in opencode, 2026-09-14). The orchestrator
    // therefore runs with the template default — thinking on, no kwargs at
    // all. The developer models get it explicitly, so an upstream template
    // default change can never silently flip them.
    if (/qwen3/i.test(modelID) && !/qwen3\.5-4b/i.test(modelID)) {
      // Qwen3.6 hybrid thinking (Qwen/Qwen3.6-35B-A3B model card):
      // preserve_thinking keeps earlier reasoning turns, which "greatly
      // increases agentic capabilities". Adapters that do not know the key
      // drop it — in which case the local Qwen chat template, which defaults
      // preserve_thinking to true, covers us anyway.
      output.options = {
        ...(output.options ?? {}),
        chat_template_kwargs: {
          ...((output.options as any)?.chat_template_kwargs ?? {}),
          enable_thinking: true,
          preserve_thinking: true,
        },
      }
    }
    const values = sampling.get(`${providerID}/${input?.model?.id}`)
    if (!values) return
    // opencode names three of these directly and passes the rest through options
    if ("temperature" in values) output.temperature = values["temperature"]
    if ("top_p" in values) output.topP = values["top_p"]
    if ("top_k" in values) output.topK = values["top_k"]
    const extra = { ...values }
    delete extra["temperature"]
    delete extra["top_p"]
    delete extra["top_k"]
    if (Object.keys(extra).length > 0) {
      output.options = { ...(output.options ?? {}), ...extra }
    }
  },
})

export default { id: "opencode-localhost", server }

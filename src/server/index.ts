import type { Backend, DiscoveredModel } from "./backend.ts"
import { card } from "./cards.ts"
import * as Lease from "../shared/gpu-lease.ts"
import fs from "fs/promises"
import { fileURLToPath } from "url"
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

/**
 * Output allowance per model, for models whose card allows more than opencode's
 * own per-request cap (32,000 unless OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX).
 * chat.params sends it as the request's max tokens. A global env var would do
 * the same for every provider, cloud ones included, and shrink their
 * compaction threshold with it.
 */
const outputs = new Map<string, number>()

/** The output limit: the card's, inside the window, else the backend's. */
function outputOf(model: DiscoveredModel): number {
  const known = card(model.id)
  return known ? Math.min(known.output, model.context) : model.output
}

/**
 * Video. opencode's OpenAI-compatible SDK throws on a video file part ("file
 * part media type video/mp4") before any request is made, though llama.cpp
 * reads `video_url` parts. So experimental.chat.messages.transform turns a
 * video part into a text part holding this marker and the video's URL, which
 * the SDK passes through, and the provider's fetch turns it back into a
 * `video_url` part. Only for a request to a model that takes video.
 */
const VIDEO = "\u0000opencode-localhost:video\u0000"
const videoModels = new Set<string>()

async function videoURL(part: any): Promise<string | undefined> {
  const url = typeof part?.url === "string" ? part.url : undefined
  if (!url) return undefined
  if (!url.startsWith("file:")) return url // data: and http(s): go as they are
  // a path means nothing to a server on another machine: send the bytes
  const bytes = await fs.readFile(fileURLToPath(url)).catch(() => undefined)
  return bytes ? `data:${part.mime};base64,${bytes.toString("base64")}` : undefined
}

function videoPart(text: unknown) {
  return typeof text === "string" && text.startsWith(VIDEO)
    ? { type: "video_url", video_url: { url: text.slice(VIDEO.length) } }
    : undefined
}

async function videoFetch(input: any, init?: any) {
  if (typeof init?.body === "string" && init.body.includes("opencode-localhost:video")) {
    try {
      const body = JSON.parse(init.body)
      for (const message of Array.isArray(body.messages) ? body.messages : []) {
        if (typeof message.content === "string") {
          const video = videoPart(message.content)
          if (video) message.content = [video]
        } else if (Array.isArray(message.content)) {
          message.content = message.content.map((item: any) => (item?.type === "text" && videoPart(item.text)) || item)
        }
      }
      init = { ...init, body: JSON.stringify(body) }
    } catch {}
  }
  return fetch(input, init)
}

/**
 * The provider's fetch: carries video (videoFetch) and keeps a GPU-exclusive
 * engine's lease fresh (shared/gpu-lease.ts) while a request runs, including
 * through a long streamed answer, so the other engine does not take the GPUs
 * from under it.
 */
function engineFetch(backend: string) {
  if (!Lease.exclusive(backend)) return videoFetch
  return async (input: any, init?: any) => {
    await Lease.touch(backend)
    const res = await videoFetch(input, init)
    if (!res.body) return res
    let last = Date.now()
    const keep = new TransformStream({
      transform(chunk, controller) {
        if (Date.now() - last > 10_000) {
          last = Date.now()
          void Lease.touch(backend)
        }
        controller.enqueue(chunk)
      },
      flush() {
        void Lease.touch(backend)
      },
    })
    return new Response(res.body.pipeThrough(keep), { status: res.status, statusText: res.statusText, headers: res.headers })
  }
}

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
      // carries video to the server (see VIDEO below)
      fetch: engineFetch(backend.id),
    },
    models: Object.fromEntries(
      models.map((model) => [
        model.id,
        {
          name: model.name,
          limit: {
            context: model.context,
            output: outputOf(model),
            // With an output limit from the card, opencode would otherwise
            // compact at context - output (131K of a 256K window). With input
            // set it compacts at input - min(20,000, output) instead; the
            // server shortens a max_tokens that no longer fits what is left
            // (Strata's fit_max_tokens, llama.cpp stops at the window).
            ...(card(model.id) ? { input: model.context } : {}),
          },
          cost: { input: 0, output: 0 },
          options: {},
          // a thinking model: opencode shows its reasoning and keeps it
          reasoning: model.reasoning ?? card(model.id)?.reasoning ?? false,
          // opencode accepts attached and pasted pictures only with this set
          attachment: !!model.vision || !!model.video,
          // opencode defaults custom models to text-only and strips images
          // before they reach the server. Advertise image input only for models
          // the backend knows are vision-capable; the rest stay as opencode
          // sees them (text-only) rather than claiming support they lack.
          ...(model.vision || model.video
            ? {
                modalities: {
                  input: ["text", ...(model.vision ? ["image"] : []), ...(model.video ? ["video"] : [])],
                  output: ["text"],
                },
              }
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
      if (model.video) videoModels.add(`${backend.id}/${model.id}`)
      const output = outputOf(model)
      if (output > 32_000) outputs.set(`${backend.id}/${model.id}`, output)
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

  "experimental.chat.messages.transform": async (_input: any, output: any) => {
    const messages: any[] = Array.isArray(output?.messages) ? output.messages : []
    // the request's model is the one its last user message was sent with
    const model = messages.findLast((item) => item?.info?.role === "user")?.info?.model
    if (!model || !videoModels.has(`${model.providerID}/${model.modelID}`)) return
    for (const message of messages) {
      if (!Array.isArray(message?.parts)) continue
      message.parts = await Promise.all(
        message.parts.map(async (part: any) => {
          if (part?.type !== "file" || typeof part.mime !== "string" || !part.mime.startsWith("video/")) return part
          const url = await videoURL(part)
          if (!url) return part
          return { ...part, type: "text", text: VIDEO + url, synthetic: true }
        }),
      )
    }
  },

  "chat.params": async (input: any, output: any) => {
    const providerID = input?.model?.providerID
    const backend = BACKENDS.find((item) => item.id === providerID)
    if (!backend) return

    // Strata and llama.cpp each need both GPUs. One in use (a request within
    // the lease, shared/gpu-lease.ts) keeps them: a request for the other is
    // refused, not allowed to stop it mid-answer. Stopping it from the panel or
    // localhostctl clears the lease.
    const rival = Lease.rival(backend.id)
    if (rival) {
      const other = BACKENDS.find((item) => item.id === rival)
      const age = await Lease.inUse(rival)
      const serving = age !== undefined ? await other?.loaded().catch(() => undefined) : undefined
      if (age !== undefined && serving) {
        throw new Error(
          `${other!.name} is in use by another session (last request ${Math.round(age / 1000)}s ago, ` +
            `serving ${serving.id}) and ${backend.name} needs the same GPUs. ` +
            `Stop ${other!.name} from the panel (or: localhostctl stop ${rival}), or wait until it has been idle ` +
            `for ${Lease.LEASE_MS / 1000}s.`,
        )
      }
      await Lease.touch(backend.id)
    }

    // Strata's launch unloads the llama.cpp router; this is the other
    // direction: a llama.cpp request while Strata holds the cards would OOM in
    // the router, so stop Strata first (it is idle: checked above).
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
    // opencode caps a request at 32,000 output tokens whatever the model's limit
    const allowance = outputs.get(`${providerID}/${input?.model?.id}`)
    if (allowance) output.maxOutputTokens = Math.max(output.maxOutputTokens ?? 0, allowance)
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

/**
 * What a model's official card says, for the facts a backend cannot read from
 * its own config: whether the model thinks, and how long an answer may run.
 * Matched on the model id, which every backend here builds from the model's
 * name (a GGUF file, a Strata config, a section of models.ini).
 *
 * Only a model whose card was read belongs here; the rest keep the backend's
 * values.
 */
export type Card = {
  /** A thinking model: opencode shows and keeps its reasoning. */
  reasoning: boolean
  /** The card's output length (the final answer's, where it gives two). */
  output: number
}

const CARDS: Array<[RegExp, Card]> = [
  // huggingface.co/Qwen/Qwen4-35B-A3B, Best Practices: thinking by default
  // (reasoning_effort "high"); "Final Response: Set the maximum output length
  // to 131,072 tokens" (reasoning content: 262,144).
  [/qwen4/i, { reasoning: true, output: 131_072 }],
]

export function card(id: string): Card | undefined {
  return CARDS.find(([pattern]) => pattern.test(id))?.[1]
}

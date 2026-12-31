/** Image generation (FLUX.3, Qwen-Image 2.1, custom local GGUF/safetensors) is enabled. */
export const IMAGE_GENERATION_VISIBLE = true;
/**
 * #7184: whether a tool call that failed is hidden from the conversation until the person says otherwise (Settings > General > "Hide failed steps").
 * The owner decides this default; flipping this one line is the whole change. Until then a failed step is shown, as it always was.
 */
export const HIDE_FAILED_TOOLS_BY_DEFAULT = false;

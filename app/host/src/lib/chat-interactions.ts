/**
 * Helpers for locating and removing a single user-AI interaction anywhere
 * in a chat transcript (start, middle, or end).
 */

export interface InteractionMessage {
  id: string;
  role: 'user' | 'assistant' | string;
}

/**
 * Find the inclusive `[start, end]` message slice for the user-AI interaction
 * containing `messageId`. Clicking either the user prompt or its assistant
 * reply resolves to the exact same exchange.
 */
export function findInteractionRange<T extends InteractionMessage>(
  messages: readonly T[],
  messageId: string,
): [number, number] | null {
  const at = messages.findIndex(m => m.id === messageId);
  if (at < 0) return null;

  let start = at;
  if (messages[at].role !== 'user') {
    while (start > 0 && messages[start - 1].role !== 'user') start--;
    if (start > 0 && messages[start - 1].role === 'user') start--;
  }

  let end = at;
  while (end + 1 < messages.length && messages[end + 1].role !== 'user') end++;
  return [start, end];
}

/** Remove the user-AI interaction containing `messageId` without touching surrounding turns. */
export function removeInteraction<T extends InteractionMessage>(
  messages: readonly T[],
  messageId: string,
): { messages: T[]; removed: T[]; range: [number, number] } | null {
  const range = findInteractionRange(messages, messageId);
  if (!range) return null;
  const [start, end] = range;
  return {
    messages: [...messages.slice(0, start), ...messages.slice(end + 1)],
    removed: messages.slice(start, end + 1),
    range,
  };
}

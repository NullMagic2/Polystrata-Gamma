import type { ChatMessage } from './types';

/** What Enter does when the person sends a message while the assistant is still answering (#4783). The web chat page has the same three. */
export type WhileBusy = 'wait' | 'queue' | 'interject';
export const WHILE_BUSY: readonly WhileBusy[] = ['wait', 'queue', 'interject'];
export const validWhileBusy = (value: unknown): value is WhileBusy => WHILE_BUSY.includes(value as WhileBusy);

/**
 * What to do with the message, as one word:
 *  - 'refuse'    Wait: nothing is sent until the answer is done (the message stays in the box, as always);
 *  - 'goal'      Send after, while a goal runs: the host's own queue delivers it between steps (it asks the host first, so this is only a try);
 *  - 'steer'     Send a live message at the assistant's next step, or when the answer is done if there is no live agent.
 */
export type BusyPlan = 'refuse' | 'goal' | 'steer';
export function busyPlan(mode: WhileBusy): BusyPlan {
  return mode === 'queue' ? 'goal' : mode === 'interject' ? 'steer' : 'refuse';
}

/**
 * #5806: may the chat on screen send its parked message now? Only when it is also the store's active chat, which is where sendMessage sends:
 * a click in the side bar makes the other chat active before the page shows it, and in that moment the message went to the other chat.
 */
export function parkedReady(viewed: string | null | undefined, active: string | null | undefined, streaming: boolean, parked: number): boolean {
  return !!viewed && viewed === active && !streaming && parked > 0;
}

export function isLiveFollowUp(message: Pick<ChatMessage, 'id' | 'role'>): boolean {
  return message.role === 'user' && message.id.startsWith('steer-');
}

/** A correction can arrive midway through one NemoChonk thinking block.
 * Keep the user's messages and every visible answer, joining only unfinished
 * thinking fragments for display. Never rewrite the transcript sent to the engine. */
export function groupLiveThinking(messages: readonly ChatMessage[]): ChatMessage[] {
  const rows: ChatMessage[] = [];
  for (const m of messages) {
    const prior = rows.at(-2), follow = rows.at(-1);
    if (m.role === 'assistant' && follow && isLiveFollowUp(follow) &&
        prior?.role === 'assistant' && /nemochonk/i.test(prior.model ?? '') &&
        (!m.model || m.model === prior.model) && !prior.remoteModel &&
        prior.reasoning && prior.reasoningMs == null && !prior.content && !prior.error &&
        !prior.tools?.length && !prior.blocks?.length && !prior.deliverables?.length &&
        !prior.artifacts?.length && !prior.media?.length && !prior.planId &&
        (m.reasoning || m.content || m.streaming)) {
      const start = prior.reasoningStartedAt;
      const end = m.reasoningStartedAt != null && m.reasoningMs != null
        ? m.reasoningStartedAt + m.reasoningMs : m.content ? Date.parse(m.at) : undefined;
      rows.splice(-2, 1);
      rows.push({ ...m, model: prior.model, reasoning: prior.reasoning + (m.reasoning ?? ''),
        activity: [...(prior.activity ?? []), ...(m.activity ?? [])],
        reasoningStartedAt: start, reasoningMs: start != null && end != null && Number.isFinite(end)
          ? Math.max(0, end - start) : m.reasoningMs });
    } else rows.push(m);
  }
  return rows;
}

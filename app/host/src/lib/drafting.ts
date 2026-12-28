/** Auto uses the default Flash-Next drafter only for these families. */
export const DRAFTING_FAMILIES = ['qwen', 'gyro', 'unsloth'];
/** The families DFlash2 runs on only when chosen by name (strata_control/drafting.py NAMED_ONLY_FAMILIES, #5240). */
export const DFLASH2_NAMED_FAMILIES = ['coder'];

/** The drafter a choice means for a family (one per run; strata_control/drafting.py choice_of): Auto is DFlash2 where the engine has it (`served`) and the family is one it was made for, else the MTP. */
export function resolveDrafter(choice: string | null | undefined, family: string | null | undefined, served: boolean | null | undefined, split?: boolean | null): 'dflash2' | 'mtp' | 'off' {
  const c = String(choice ?? 'auto').toLowerCase();
  if (c === 'off' || c === 'mtp') return c;
  // #5240: the Coder runs DFlash2 when it is chosen by name (strata_control/drafting.py NAMED_ONLY_FAMILIES); Auto keeps MTP
  if (!(served === true && (DRAFTING_FAMILIES.includes(String(family)) || (c === 'dflash2' && DFLASH2_NAMED_FAMILIES.includes(String(family)))))) return 'mtp';
  // `split`: Control's plan says the all-cards split engine takes this start; it runs the MTP, so Auto is the MTP there (a DFlash2 the person chose stays)
  return split === true && c !== 'dflash2' ? 'mtp' : 'dflash2';
}

/** What was measured on this kind of card (Control's words): tested = faster on some text and slower on others, slower = slower on every prompt. */
export interface Dflash2Support { level: 'tested' | 'slower' | 'untested'; line: string }

export const draftingWords: Record<string, string> = {
  auto: 'Auto (recommended)', mtp: 'MTP', dflash2: 'DFlash2', dfly2: 'DFly2', off: 'Off'
};

/** Both model screens use the installation family, including versions grouped under another name. */
export function draftingChoices(family: string | null | undefined, served: boolean | null | undefined,
                                format?: string, polyDraft?: string, externalDflash2?: boolean): string[] | null {
  const name = family ?? '';
  if (polyDraft === 'none') return null;
  if (externalDflash2 && polyDraft === 'mtp') return ['auto','mtp','dflash2','off'];
  if (polyDraft) return ['auto', polyDraft, 'off'];
  if (name === 'muse-glimmer' || name === 'muse_glimmer') return ['auto', 'dflash2', 'off'];
  if (name === 'nemochonk' || name === 'nemochonk-uncensored' || name === 'nemochonk-maya') return ['auto', 'mtp', 'off'];
  if (name === 'inkling-2-mini') return ['auto', 'dflash2', 'off'];
  if (name === 'hy4-flash') return ['auto', format === 'gguf' ? 'mtp' : 'dfly2', 'off'];
  if (DRAFTING_FAMILIES.includes(name) || DFLASH2_NAMED_FAMILIES.includes(name)) {
    return served ? ['auto', 'mtp', 'dflash2', 'off'] : ['auto', 'mtp', 'off'];
  }
  if (['qwen36', 'ornith', 'swift', 'nvfp4'].includes(name)) return ['auto', 'mtp', 'off'];
  return null;
}

export function visibleDrafting(choice: string | null | undefined, choices: string[]): string {
  const mode = choice === 'dspark' || choice === 'on' ? 'dflash2' : choice;
  return mode && choices.includes(mode) ? mode : choices[0];
}

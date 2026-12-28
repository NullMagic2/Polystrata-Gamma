export interface PickableSize {
  id: string;
  model?: string;
  files_on_disk?: boolean;
  sourceFamily?: string;
}

export interface PickableFamily<S extends PickableSize = PickableSize> {
  family: string;
  sizes: S[];
}

const LAST_MODEL_KEY = 'strata.models.lastSelection.v1';
const UI_PREFS_KEY = 'strata.models.uiPrefs.v1';
const PER_MODEL_KEY = 'strata.models.perModel.v1';

export interface RememberedModelSelection {
  modelId: string;
  family?: string;
}

export interface ModelsUiPrefs {
  expert?: boolean;
  multiple?: boolean;
  split?: string;
  profile?: 'work' | 'performance';
}

export interface PerModelChoices {
  context?: number;
  kv?: string;
  lowRam?: string;
  vision?: string;
  drafting?: string;
  attention?: string;
  subquadClsaGroup?: string;
  resourceProfile?: 'work' | 'performance';
  loraAdapter?: string;
  loraScale?: number;
  q4Loop?: string;
  flashLoop?: string;
  lingMtp?: string;
  lingSkip?: string;
}

function readJson<T>(key: string): T | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) as T : null;
  } catch {
    return null;
  }
}

function writeJson(key: string, value: unknown): void {
  try {
    if (typeof localStorage === 'undefined') return;
    localStorage.setItem(key, JSON.stringify(value));
  } catch { /* quota or disabled storage */ }
}

export function readRememberedModel(): RememberedModelSelection | null {
  const data = readJson<RememberedModelSelection>(LAST_MODEL_KEY);
  return data && typeof data.modelId === 'string' && data.modelId ? data : null;
}

export function rememberSelectedModel(modelId: string, family?: string): void {
  const clean = String(modelId ?? '').trim();
  if (!clean) return;
  writeJson(LAST_MODEL_KEY, { modelId: clean, ...(family ? { family } : {}) });
}

export function readModelsUiPrefs(): ModelsUiPrefs {
  const data = readJson<ModelsUiPrefs>(UI_PREFS_KEY);
  return data && typeof data === 'object' ? data : {};
}

export function rememberModelsUiPrefs(patch: ModelsUiPrefs): void {
  const prev = readModelsUiPrefs();
  writeJson(UI_PREFS_KEY, { ...prev, ...patch });
}

export function readPerModelChoices(modelId: string | undefined | null): PerModelChoices | null {
  if (!modelId) return null;
  const all = readJson<Record<string, PerModelChoices>>(PER_MODEL_KEY);
  const hit = all && typeof all === 'object' ? all[modelId] : null;
  return hit && typeof hit === 'object' ? hit : null;
}

export function rememberPerModelChoices(modelId: string | undefined | null, patch: PerModelChoices): void {
  if (!modelId) return;
  const all = readJson<Record<string, PerModelChoices>>(PER_MODEL_KEY) ?? {};
  const prev = all[modelId] && typeof all[modelId] === 'object' ? all[modelId] : {};
  const next: Record<string, PerModelChoices> = { ...all, [modelId]: { ...prev, ...patch } };
  // Keep storage bounded to the 32 most recently touched models.
  const keys = Object.keys(next);
  if (keys.length > 32) {
    for (const old of keys.slice(0, keys.length - 32)) delete next[old];
  }
  writeJson(PER_MODEL_KEY, next);
}

/**
 * Pick the initial (family, size) on the Models screen without defaulting back to families[0] (Qwen3.8)
 * when the user previously loaded or selected another model.
 */
export function pickInitialModel<S extends PickableSize, F extends PickableFamily<S>>(
  families: F[],
  opts: {
    loadedModelId?: string | null;
    lastLoadedModelId?: string | null;
    rememberedModelId?: string | null;
    readyIds: Set<string>;
    recommendation?: { family?: string | null; model?: string | null } | null;
  },
): { family: F; size: S | undefined; matchedRemembered: boolean } | null {
  if (!families.length) return null;
  const findById = (id: string | null | undefined) => {
    if (!id) return null;
    const fam = families.find(f => f.sizes.some(s => s.id === id));
    if (!fam) return null;
    return { family: fam, size: fam.sizes.find(s => s.id === id) };
  };

  const loaded = findById(opts.loadedModelId);
  if (loaded) return { ...loaded, matchedRemembered: true };

  const lastLoaded = findById(opts.lastLoadedModelId);
  if (lastLoaded) return { ...lastLoaded, matchedRemembered: true };

  const remembered = findById(opts.rememberedModelId);
  if (remembered) return { ...remembered, matchedRemembered: true };

  const rec = opts.recommendation ?? { family: null, model: null };
  const installedFamily = families.find(f => f.sizes.some(s => opts.readyIds.has(s.id)));
  const diskFamily = families.find(f => f.sizes.some(s => s.files_on_disk));
  const fam =
    installedFamily ??
    diskFamily ??
    families.find(f => f.family === rec.family || f.sizes.some(s => s.sourceFamily === rec.family)) ??
    families[0];

  const size =
    fam.sizes.find(s => opts.readyIds.has(s.id)) ??
    fam.sizes.find(s => s.files_on_disk) ??
    fam.sizes.find(s => s.model === rec.model) ??
    fam.sizes[0];
  return { family: fam, size, matchedRemembered: false };
}

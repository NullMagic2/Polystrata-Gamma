import { contextSizes, offloadOptions } from '../lib/offload-options';
import { driverManagesMemory } from '../lib/driver-reserve';
import { ModelManager } from './ModelManager';
import { useLocation } from '../lib/router';
import { OffloadBudgetPicker } from "./OffloadBudgetPicker";
import { GlobalSampling } from "./GlobalSampling";
import { LoopPicker } from "./LoopPicker";
import { LoraPicker, DEFAULT_LORA_SCALE } from "./LoraPicker";
import { qwen4WorkReserve } from '../lib/model-efforts';
import { productText, tr } from '../lib/i18n';
import { useEffect, useMemo, useRef, useState } from 'react';
import { StudioSection } from './Studio';
import { StudioWave } from './StudioWave';
import { VersionPicker, versionName, installedModelTitle } from './VersionPicker';
import { FamilySwitch } from './FamilySwitch';
import { PcComputer, LiveMemory } from './PcComputer';
import { cardRoomGb, contextCacheGb, fitOn, memoryNeeded, versionFit } from '../lib/native-fit';
import { contextIsTight, defaultContext, DEFAULT_CONTEXT, openingContext } from '../lib/default-context';
import { GpuRoles } from './GpuRoles';
import { fromLegacy, normalize as normalizeRoles, order as roleOrder, recommend as recommendRoles, rows as roleRows, sameRoles, savedRoles as savedRolesOf, vramOn, type RoleCard, type Roles } from '../lib/gpu-roles';
import { Btn, ErrorNotice, Icon, Select } from './ui';
import { installProgress, installStage, stageText, useDownloadEta } from '../lib/download-eta';
import { useKept } from '../lib/kept-state';
import { pickInitialModel, readModelsUiPrefs, readPerModelChoices, readRememberedModel, rememberModelsUiPrefs, rememberPerModelChoices, rememberSelectedModel } from '../lib/model-prefs';
import { DownloadParts } from './DownloadParts';
import { EngineWarning } from './EngineWarning';
import { EngineUpdateDialog } from './EngineUpdateDialog';
import { sizeGb } from '../lib/format';
import { NativeDeleteDialog } from './NativeDelete';
import { plainFailureText } from '../lib/plain-errors';
import { api } from '../lib/client';
import { go, setSettingsSection, selectRemoteModel, pushToast } from '../lib/store';
import { installedListPending, nativeAction, refreshNative, useNative, type NativeJob, type NativeState } from '../lib/native';
import { tuneEffective } from '../lib/native-tune';
import { tunedFields } from '../lib/tune-values';
import { shownVision, steadyNoReader } from '../lib/pictures-choice';
import { draftingChoices as draftingOptions, resolveDrafter, draftingWords, visibleDrafting } from '../lib/drafting';
import { attentionChoices as attentionOptions, attentionWords, clsaGroupChoices, clsaGroupWords, visibleAttention, visibleClsaGroup } from '../lib/attention-mode';
import { NativeSettings } from './NativeSettings';
import { NativeSettingsFile } from './NativeSettingsFile';
import { RunImageModel } from './RunImageModel';
import { IMAGE_GENERATION_VISIBLE } from '../lib/features';
import { useStore } from '../lib/store';
import { NativePresets } from './NativePresets';
import { NativeTune } from './NativeTune';
import { NativeTuneBadge } from './NativeTuneBadge';
import { commitWarning } from '../lib/commit-warning';
import { installedCatalog, nativeCatalogModels, catalogVersionLabel, type CatalogVersion, fetchesPictures, hasKvChoice, HY4_FAMILY, LING_FAMILY, isNativeStrataFamily } from '../lib/native-catalog';
import { QWEN4_FAMILY, qwen4Contexts, qwen4LoopReady, qwen4MtpReady, qwen4KvPick, isQwen4GgufBuild, qwen4RamReserveHint } from '../lib/qwen4';
export function NativeModels({ onOtherModels, onReady, onImport, onConnectEngine }: {
    onOtherModels: () => void;
    onImport?: () => void;
    onConnectEngine?: () => void;
    onReady?: () => void;
}) {
    const native = useNative(), imageLibrary = useStore(s => s.imageModels), hardware = useStore(s => s.hardware);
    // The choices are kept while the page is closed (Models -> Monitor -> Models used to start them over and a person lost track of what was downloading).
    const savedUi = useMemo(() => readModelsUiPrefs(), []);
    const [family, setFamily] = useKept('models.family', ''), [size, setSize] = useKept('models.size', ''), [context, setContext] = useKept('models.context', DEFAULT_CONTEXT), [contextPicked, setContextPicked] = useKept('models.contextPicked', false), [vision, setVision] = useKept('models.vision', 'yes');
    const manual = useStore(s => s.setup?.choices?.onboarding?.manual ?? false);
    const [expert, setExpert] = useKept('models.expert', savedUi.expert ?? manual), [multiple, setMultiple] = useKept('models.multiple', savedUi.multiple ?? false), [roles, setRoles] = useKept<Roles | null>('models.roles', null), [kv, setKv] = useKept('models.kv', 'int8'), [lowRam, setLowRam] = useKept('models.lowRam', 'auto'), [split, setSplit] = useKept('models.split', savedUi.split ?? 'auto');
    const [resourceProfile, setResourceProfile] = useKept<'work' | 'performance'>('models.profile', savedUi.profile ?? 'work');
    const userPickedRef = useRef(false);
    const matchedRememberedRef = useRef(false);
    const hydratingModelRef = useRef(false);
    useEffect(() => {
        rememberModelsUiPrefs({ expert, multiple, split, profile: resourceProfile });
    }, [expert, multiple, split, resourceProfile]);
    const [drafting, setDrafting] = useState('auto'), [attention, setAttention] = useState('auto'), [clsaGroup, setClsaGroup] = useState('2'), [lingMtp, setLingMtp] = useState('auto'), [lingSkip, setLingSkip] = useState('off'), [q4Loop, setQ4Loop] = useState('off'), [flashLoop, setFlashLoop] = useState('off'), [loraAdapter, setLoraAdapter] = useState('off'), [loraScale, setLoraScale] = useState(DEFAULT_LORA_SCALE);        // Ling-3.2-Air's draft layer: auto (the family default), on, off; its expert skip: off (the default) or medium (--skip-tau 0.05)
    const [pending, setPending] = useState(false), [error, setError] = useState(''), [plan, setPlan] = useState<Record<string, any> | null>(null), [drafterGb, setDrafterGb] = useState<number | null>(null), [loadedError, setLoadedError] = useState(''), [tuneOpen, setTuneOpen] = useState(false), [jobId, setJobId] = useKept('models.job', '');
    const manage = useLocation().param === 'manage';
    const [toastedJob, setToastedJob] = useKept('models.toasted', ''), [appliedSig, setAppliedSig] = useState('');
    const presetPending = useRef(false), visionPicks = useRef(new Map<string, string>());   // Read pictures per version: what the person set, or what the version opened with; later reports of the host never overwrite it
    const [deleting, setDeleting] = useState<string | null>(null);
    type LibraryRow = NonNullable<NativeState['installed']>['models'][number] & {studioId?: string};
    const [studio, setStudio] = useState<LibraryRow[]>([]);
    useEffect(() => {
        if (!native?.packaged || !native.available) return;
        let active = true;
        api.get<{models: LibraryRow[]}>('/api/native/studio').then(({models}) => {
            if (active) setStudio(models);
        }).catch(() => {}); // Optional local caches must never block the regular library.
        return () => { active = false; };
    }, [native?.packaged, native?.available, manage]);
    const downloaded = useMemo<LibraryRow[]>(() => {
        const existing = native?.installed?.models ?? [];
        return [...existing, ...studio.filter(s => !existing.some(m =>
            m.model === s.model || (m.ready && m.custom && m.display_name === s.display_name)))];
    }, [native?.installed?.models, studio]);
    const catalog = nativeCatalogModels(native?.catalog?.families ?? [], downloaded);
    const readyIds = useMemo(() => new Set(downloaded.filter(m => m.ready && !m.retired).map(m => m.model)), [downloaded]);
    const families = installedCatalog(catalog, readyIds);
    const selectedFamily = families.find(f => f.family === family || f.sizes.some(size => size.sourceFamily === family)) ?? families[0], selectedSize = selectedFamily?.sizes.find(s => s.id === size) ?? selectedFamily?.sizes[0];
    const isHy4Selected = isNativeStrataFamily(selectedFamily?.family);        // Hy4-Flash, Inkling-2-Mini or Ling-3.2-Air: a native program, none of the Flash-Next options
    const isLingSelected = selectedFamily?.family === LING_FAMILY, ling = isLingSelected ? selectedSize?.ling32 ?? null : null;
    const isQ4Selected = selectedFamily?.family === QWEN4_FAMILY, q4 = isQ4Selected ? selectedSize?.qwen4 ?? null : null, q4Own = isQ4Selected && !selectedSize?.custom, q4BundledLoop = q4Own && q4?.backend === 'hip' && isQwen4GgufBuild(selectedSize?.model) && native?.capabilities?.qwen4Dflash2Loop === true, q4LoopReady = q4Own && (q4BundledLoop || qwen4LoopReady(selectedSize?.model, q4?.backend)), q4Kv = isQ4Selected ? qwen4KvPick(selectedSize?.model, q4?.backend, kv, q4?.kv_choices, q4?.kv) : kv;        // Qwen4-35B-A3B: Loop (2 steps) is for PolyStrata's own quantization only
    const q4NoEngine = !!q4 && q4.engine_exists === false;
    // Drafting for Qwen4 and Ling: their draft layer (MTP). Qwen4: off while the engine has none for this build, or while Loop (2 steps) is on (qwen4_family.loop_drops_mtp: a Mac tier keeps it)
    const flashLoopReady = selectedSize?.sourceFamily === 'qwen' && !selectedSize?.custom && native?.capabilities?.flashNextLoop === true;
    const q4MtpReady = !!q4 && qwen4MtpReady(selectedSize?.model, undefined, q4.backend), q4MtpPaused = q4MtpReady && q4Own && q4LoopReady && q4Loop !== 'off' && (isQwen4GgufBuild(selectedSize?.model) || q4?.backend !== 'metal');
    const draftLayerShown = (!!q4 && q4.engine_exists !== false) || (!!ling && ling.engine_exists !== false && !ling.mac), draftLayerLocked = !!q4 && (!q4MtpReady || q4MtpPaused);
    const draftLayerValue = !!q4 && draftLayerLocked ? 'off' : lingMtp, draftLayerWords: Record<string, string> = { auto: 'Auto (recommended)', on: 'MTP', off: 'Off' };
    const lingNoEngine = !!ling && ling.engine_exists === false;        // this make of card has no Ling engine yet (Intel until SYCL exists): the download would be for nothing
    const isGgufSelected = selectedFamily?.family === HY4_FAMILY && selectedSize?.format === 'gguf';        // AngelSlim's Hy4-Flash GGUF build (NVIDIA): its own Context-memory choice (INT8 or FP16)
    const installed = downloaded.find(m => m.model === selectedSize?.id), listPending = installedListPending(native);
    // The sizes this model offers for the conversation context; it opens at 128K (or its largest size when that is smaller).
    const listedContexts = (isQ4Selected ? (q4?.contexts?.length ? q4.contexts : qwen4Contexts(selectedSize?.model)) : null) ?? native?.catalog?.contexts ?? [8192, 32768, 65536, 131072, 262144];        // Qwen4: its own menu, one maximum per source (qwen4_fit.contexts_for: UD GGUF up to 1M, .strata up to 512K)
    const contextList = contextSizes(listedContexts,installed?.modelLimit);
    const maxContext = installed?.modelLimit ?? (isQ4Selected && contextList.length ? Math.max(...contextList) : undefined);
    useEffect(() => { if (maxContext && context > maxContext) setContext(maxContext); }, [maxContext,context]);
    // The model that is running is shown as running, with Unload: not offered for loading again.
    const allSizes = catalog.flatMap(f => f.sizes);
    // A DeepSeek model of an earlier PolyStrata (Control: no longer run): one line with where its files are, nothing to load or delete here.
    const retiredModels = downloaded.filter(m => m.retired);
    const library = downloaded.filter(m => !m.retired && (m.ready || m.diskGb || m.custom));
    // This computer for the fit figures: the biggest usable graphics card, or the ones chosen under Expert settings.
    const engineVendor = native?.hardware?.engine_vendor ?? null, roleCards: RoleCard[] = roleRows(native?.hardware?.gpus as RoleCard[] | undefined, engineVendor);
    const pcGpus = (native?.hardware?.gpus ?? []).filter(g => g.usable !== false), pcGpu = [...pcGpus].sort((x, y) => y.vram_gb - x.vram_gb)[0] ?? null;
    const pcRam = native?.hardware?.ram_gb || hardware?.memory.totalGb || null, pcVram = pcGpu?.vram_gb ?? 0;
    // What the models that stay loaded (Run multiple models) already take: the fit figures are for what is left.
    const sizeOf = (id: string) => allSizes.find(s => s.id === id);
    const keptModels = expert && multiple ? (native?.instances ?? []).filter(i => i.status !== 'error' && i.model !== selectedSize?.id) : [];
    const keptUse = keptModels.map(i => { const s = sizeOf(i.model); const card = pcGpus.find(g => g.index === i.gpus[0]); const f = s && pcRam ? fitOn(s, { ram_gb: pcRam, vram_gb: card?.vram_gb ?? pcVram }) : null; return { gpus: i.gpus, ram: f?.ramUseGb ?? 0, vram: f?.vramUseGb ?? 0 }; });
    const keptRam = keptUse.reduce((n, u) => n + u.ram, 0);
    const keptVramOn = (cards: number[]) => keptUse.filter(u => u.gpus.some(g => cards.includes(g))).reduce((n, u) => n + u.vram, 0);
    // The models that are loaded now, with what each takes of graphics memory, RAM and SSD (the app's estimate from the same rule the fit uses: the engine does not report this split).
    const loadedModels = (native?.instances ?? []).filter(i => i.status === 'ready' || i.status === 'loading').flatMap(i => { const s = sizeOf(i.model); if (!s || !pcRam) return []; const card = pcGpus.find(g => g.index === i.gpus[0]); const label = i.label.toLowerCase().includes(s.model.toLowerCase()) ? i.label : `${i.label} · ${s.model}`; return [{ id: i.model, label, fit: fitOn(s, { ram_gb: pcRam, vram_gb: cardRoomGb([card ?? pcGpu].filter(c => !!c)) }, true, { context: i.context ?? context, kv }) }]; });
    // The versions that are really on this computer: a config whose files are all there (every part of a model in parts).

    // What a running job works on, by its name in the list: "Qwen3.8-Flash-Next · Gyro · Smallest".
    const jobLabel = (j: NativeJob) => { const v = allSizes.find(s => s.id === j.model || (s.model === j.model && (!j.family || s.sourceFamily === j.family))); const f = v && families.find(x => x.sizes.includes(v)); return v ? [f?.title, catalogVersionLabel(v)].filter(Boolean).join(' · ') : ''; };
    const loadedSelected = native?.instances.find(i => i.model === selectedSize?.id && i.status === 'ready');
    const loadedCommit = commitWarning(loadedSelected?.metrics?.engine);   // #1607: the engine says the Windows commit limit is close
    // What the running model was really started with is what the page shows: after Load the highlight must still be the profile that was applied.
    useEffect(() => { if (loadedSelected?.resourceProfile)
        setResourceProfile(loadedSelected.resourceProfile); }, [loadedSelected?.id, loadedSelected?.resourceProfile]);
    // After a tuning, Expert mode shows the values the tuning set (the active preset's), not the ones the model was prepared with.
    const [tunedNow, setTunedNow] = useState<{ name: string; fields: ReturnType<typeof tunedFields> } | null>(null);
    useEffect(() => {
        if (!selectedSize || !installed?.ready || installed.studioId || isHy4Selected) { setTunedNow(null); return; }
        let alive = true;
        tuneEffective(selectedSize.id, resourceProfile, selectedSize.images ? vision : 'no').then(t => { if (alive) setTunedNow(t.applied && t.preset ? { name: t.preset.name, fields: tunedFields(t.changed) } : null); }).catch(() => { if (alive) setTunedNow(null); });
        return () => { alive = false; };
    }, [selectedSize?.id, installed?.ready, installed?.studioId, resourceProfile, vision, native?.jobs.filter(j => j.state === 'done').length]);
    useEffect(() => { if (tunedNow?.fields.kv) setKv(tunedNow.fields.kv as typeof kv); if (tunedNow?.fields.lowRam) setLowRam(tunedNow.fields.lowRam as typeof lowRam); }, [tunedNow]);
    const active = native?.jobs.find(j => j.state === 'running');
    // Catalog groups share quantization names. A remembered job must still belong
    // to the selected version; another family's failure stays in diagnostics.
    const selectedJob = (j: NativeJob) => !j.library && !!selectedSize && (j.model === selectedSize.id ||
        (j.model === selectedSize.model && j.family === selectedSize.sourceFamily));
    const job = native?.jobs.find(j => j.id === jobId && selectedJob(j)) ??
        native?.jobs.filter(j => ['load', 'install'].includes(j.kind) && selectedJob(j)).at(-1);
    // This model can read pictures but the installed engine has no picture reader: pictures run off for now, nothing is saved, and the row says nothing wordy.
    // While a job runs the host is busy and its picture-reader probe can drop out for a moment: the checkbox then keeps what it showed, so the person's choice never flickers.
    const noReaderNow = !!selectedSize?.imagesCapable && !selectedSize.images, noReaderSeen = useRef({ id: '', value: false });
    noReaderSeen.current = steadyNoReader(noReaderNow, !!active, noReaderSeen.current, selectedSize?.id ?? '');
    const noReader = noReaderSeen.current.value;
    // Graphics cards (strata_control/gpu_fit.py: the one rule of the app, the Terminal and setup): the recommended option is pre-selected, the person may pick another
    // A card a loaded model already uses (a second model on it usually does not fit): said on its row, and not the pre-selected one while another is free.
    const usedBy = (cards: number[]) => (native?.instances ?? []).filter(i => i.status !== 'error' && i.model !== selectedSize?.id && i.gpus.some(g => cards.includes(g))).map(i => i.label);
    // Main / Helper / Off per card (src/lib/gpu-roles.ts, strata_control/gpu_roles.py): the recommendation until the person changes a role; a loaded model shows what it was started with.
    // With Run multiple models, a card another loaded model already uses starts Off for this one (while a free card exists).
    const busy = (i: number) => expert && multiple && usedBy([i]).length > 0, freeCards = roleCards.filter(c => !busy(c.index));
    const selectedMemoryGb = selectedSize ? memoryNeeded(selectedSize) || null : null;
    const recOpts = { modelMemoryGb: selectedMemoryGb };
    const recommended = freeCards.length && freeCards.length < roleCards.length ? { ...recommendRoles(freeCards, engineVendor, recOpts), roles: { ...Object.fromEntries(roleCards.map(c => [c.index, 'off'])), ...recommendRoles(freeCards, engineVendor, recOpts).roles } as Roles } : recommendRoles(roleCards, engineVendor, recOpts);
    const loadedRoles = loadedSelected && roleCards.length > 1 ? fromLegacy(loadedSelected.gpus, roleCards, 'as_given') : null;
    // #6117: the cards the model was last started with (its run config's gpu_roles) are what a Load keeps while the page asks for the recommendation, so the box shows
    // them: it said "Recommended" and the Load ran on one card. Back to recommended, and a pick equal to the recommendation, are then sent as a choice that replaces them.
    const savedRoles = savedRolesOf(installed?.gpuRoles, roleCards);
    const savedDiffers = !!savedRoles && !sameRoles(savedRoles, recommended.roles);
    const effectiveRoles: Roles = roleCards.length > 1 ? (roles ? normalizeRoles(roles, roleCards) : loadedRoles ?? savedRoles ?? recommended.roles) : recommended.roles;
    const driverReserve = driverManagesMemory(native?.hardware, effectiveRoles);
    const customRoles = !sameRoles(effectiveRoles, recommended.roles);
    const changeRoles = (next: Roles) => setRoles(sameRoles(next, recommended.roles) && !savedDiffers ? null : next);
    const backToRecommended = () => setRoles(savedDiffers ? recommended.roles : null);
    const cardsGpus: number[] = roleCards.length > 1 ? roleOrder(effectiveRoles, roleCards) : [];
    const chosenCards = cardsGpus;
    const fitHardware = { ram_gb: pcRam ? Math.max(0, pcRam - keptRam) : pcRam, vram_gb: Math.max(0, (roleCards.length > 1 ? vramOn(effectiveRoles, roleCards) : pcVram) - keptVramOn(chosenCards)) };
    // The fit label's own figures (strata_control/fit_label.py): a unified-memory chip counts only its carve-out beside the RAM (lib/native-fit.ts cardRoomGb).
    const labelHardware = { ram_gb: fitHardware.ram_gb, vram_gb: roleCards.length > 1 ? fitHardware.vram_gb : Math.max(0, cardRoomGb(pcGpu ? [pcGpu] : []) - keptVramOn(chosenCards)) };
    // How the chosen version sits on this computer (the same rule as the version list): the page says a word only for "may run slower".
    const fitState = selectedSize ? versionFit(selectedSize, labelHardware, { context, kv }) : 'unknown';
    // A layer split written for another number of cards no longer fits: back to automatic.
    useEffect(() => { if (cardsGpus.length <= 1 && split !== 'auto') setSplit('auto'); }, [cardsGpus.length]);
    const q4Dflash = isQ4Selected && isQwen4GgufBuild(selectedSize?.model) && native?.capabilities?.qwen4Dflash2 === true;
    const autoAdapter = (installed ? installed.autoFlashNextLora : selectedFamily?.family === 'qwen3.8')
        ? native?.lora?.flashNextDefault : null;
    const initialAdapter = installed?.loraAdapter || autoAdapter || 'off';
    const useDefault = loraAdapter === autoAdapter && loraScale === DEFAULT_LORA_SCALE;
    const hasLoraChoice = loraAdapter !== 'off' || initialAdapter !== 'off' ||
        (selectedFamily?.family === 'qwen3.8' && !!native?.lora?.flashNextDefault);
    const loraValues = hasLoraChoice && !useDefault
        ? { lora_adapter: loraAdapter === 'off' ? null : loraAdapter, lora_scale: loraScale }
        : {};
    useEffect(() => { if(((q4BundledLoop && q4Loop !== 'off') || (flashLoopReady && flashLoop !== 'off')) && drafting !== 'off' && drafting !== 'dflash2')setDrafting('dflash2'); }, [q4BundledLoop,q4Loop,flashLoopReady,flashLoop,drafting]);
    const draftingChoices = flashLoopReady && flashLoop !== 'off' ? ['dflash2','off'] : q4Dflash ? (q4BundledLoop && q4Loop !== 'off' ? ['dflash2', 'off'] : ['auto', 'mtp', 'dflash2', 'off']) : selectedSize ? draftingOptions(selectedSize.sourceFamily ?? selectedFamily?.family, native?.capabilities?.dflash2, selectedSize.format, selectedSize.polyDraft, selectedSize.polyDflash2) : null;
    // Control's plan says the all-cards split engine takes an Auto start on this computer (it runs the MTP draft layer); it needs two or more cards, so one card chosen in the roles is not it.
    const splitCards = native?.capabilities?.dflash2Split === true && cardsGpus.length !== 1;
    // The drafter this run loads (one per run): the fit and the plan use its graphics memory (DFlash2 0.89 GB, MTP 1.08 GB).
    const [contextChoice,setContextChoice]=useState<{model:string,mode:string} | null>(null);
    useEffect(() => { setContextChoice(null); }, [installed?.model, installed?.contextMode]);
    const savedMode = installed?.contextMode && contextChoice?.model === installed.model
        ? contextChoice.mode : installed?.contextMode;
    const canOffload = !!installed?.contextWindow && context > installed.contextWindow;
    const [engramChoice,setEngramChoice]=useState<{model:string,mode:string} | null>(null);
    useEffect(() => { setEngramChoice(null); }, [installed?.model, installed?.engramMode]);
    const engramMode=installed?.engramMode && engramChoice && engramChoice.model===installed.model ? engramChoice.mode : installed?.engramMode;
    const contextOptions = offloadOptions('context_io',undefined,installed,context);
    const contextMode = contextOptions.some(o=>o.value===savedMode) ? savedMode : 'auto';
    const offloadValues = {
        ...(canOffload ? {context_io:contextMode} : {}),
        ...(engramMode ? {engram_io:engramMode} : {}),
    };
    const nowDrafter = q4Dflash || selectedSize?.polyDflash2 ? (drafting === 'auto' ? 'mtp' : drafting as 'mtp'|'dflash2'|'off') : draftingChoices ? resolveDrafter(drafting, selectedSize?.sourceFamily ?? selectedFamily?.family, native?.capabilities?.dflash2, splitCards) : 'mtp';
    // DFlash2 with the converted pack (the selector as Q4_0 rows) takes 175 MiB less graphics memory: the fit says the true number (Control's `selq4`, strata_control/drafting.py vram_gb).
    const fitDrafter = !q4Dflash && nowDrafter === 'dflash2' && native?.capabilities?.dflash2Selq4 === true ? 'dflash2_selq4' : nowDrafter;
    const selectedDraft = draftingChoices ? visibleDrafting(drafting, draftingChoices) : undefined;
    const attentionChoices = selectedSize ? attentionOptions(selectedSize.sourceFamily ?? selectedFamily?.family, selectedSize.polyEngine) : null;
    const selectedAttention = attentionChoices ? visibleAttention(attention, attentionChoices) : undefined;
    const selectedClsaGroup = selectedAttention === 'subquadratic' ? visibleClsaGroup(clsaGroup) : undefined;
    const values = useMemo(() => ({ family: selectedSize?.sourceFamily, model: selectedSize?.model, context, vision: selectedSize?.images ? vision : 'no', kv, low_ram: lowRam, resourceProfile, ...(cardsGpus.length > 1 ? { gpus: cardsGpus.join(',') } : cardsGpus.length === 1 ? { gpu: cardsGpus[0] } : {}), ...(roleCards.length > 1 && roles && (customRoles || savedDiffers) ? { gpuRoles: effectiveRoles } : {}), loadAfter: true, multiple: expert && multiple, ...(q4Own ? { kv: q4Kv } : {}) }), [selectedSize?.sourceFamily, selectedSize?.model, context, vision, kv, q4Own, q4Kv, lowRam, resourceProfile, cardsGpus.join(','), roles, customRoles, savedDiffers, expert, multiple]);
    const downloadValues = { ...values, ...offloadValues, ...(installed?.hubManaged ? {hubModel:installed.model} : {}), ...(flashLoopReady ? {flash_loop:flashLoop} : {}), ...(q4LoopReady ? {q4_loop:q4Loop} : {}), ...loraValues, ...(selectedDraft ? { drafting: selectedDraft } : {}), ...(selectedAttention ? { attention_mode: selectedAttention } : {}), ...(selectedClsaGroup ? { subquad_clsa_group: selectedClsaGroup } : {}), ...((isLingSelected || (isQ4Selected && !q4Dflash && qwen4MtpReady(selectedSize?.model, undefined, selectedSize?.qwen4?.backend))) && lingMtp !== 'auto' ? { mtp: lingMtp } : {}), ...(q4LoopReady && q4Loop !== 'off' ? { loop: 'on' } : {}), ...(isLingSelected && lingSkip === 'medium' ? { ling_skip: lingSkip } : {}), vision: selectedSize?.images && vision !== 'no' ? 'yes' : 'no', loadVision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked ? { contextChosen: true } : {}) };
    useEffect(() => {
        if (!native?.catalog || listPending || !families.length) return;
        const current = native.instances.find(i => i.id === native.defaultId);
        const remembered = readRememberedModel();
        const wantId = current?.model ?? native.lastLoadedModel ?? remembered?.modelId ?? null;
        if (family && (userPickedRef.current || matchedRememberedRef.current || !wantId || size === wantId)) return;
        const picked = pickInitialModel(families, {
            loadedModelId: current?.model,
            lastLoadedModelId: native.lastLoadedModel,
            rememberedModelId: remembered?.modelId,
            readyIds,
            recommendation: native.catalog.recommendation,
        });
        if (picked) {
            matchedRememberedRef.current = picked.matchedRemembered;
            setFamily(picked.family.family);
            setSize(picked.size?.id ?? '');
            if (!family) setContext(defaultContext(native.catalog.contexts));
        }
    }, [native?.catalog, listPending, native?.lastLoadedModel, native?.defaultId, families]);
    // The version that is selected: a model already on this PC shows the settings it was prepared with (so loading it never asks to download);
    // a model that is not yet downloaded starts with Read pictures ON (owner rule: pictures on by default). This runs when the SELECTION or the
    // installed settings change, not when the page opens again: coming back from another tab keeps what was chosen.
    useEffect(() => {
        if (presetPending.current) {
            presetPending.current = false;
            return;
        }
        if (!selectedSize)
            return;
        const sig = installed ? ['have', installed.model, installed.ready, installed.context, installed.contextChosen, installed.kv, installed.lowRamMode, installed.drafting, installed.attentionMode, installed.subquadClsaGroup, installed.lingMtp, installed.lingSkip, installed.resourceProfile, installed.q4Loop, installed.flashLoop, initialAdapter, installed.loraScale ?? DEFAULT_LORA_SCALE].join('|') : `new|${selectedSize.id}|${initialAdapter}`;
        if (sig === appliedSig)
            return;
        setAppliedSig(sig);
        hydratingModelRef.current = true;
        const saved = readPerModelChoices(selectedSize.id);
        setLoraAdapter(installed?.loraAdapter || saved?.loraAdapter || initialAdapter);
        if (installed) {
            // The context it was prepared with when someone chose it; a model that holds the old default (32K) without the marker opens at the new default.
            if (installed.context)
                setContext(openingContext(installed.context, contextList, installed.contextChosen === true));
            else if (saved?.context)
                setContext(saved.context);
            // Off only when the person turned it off (a saved choice on a model that has the picture files); a model prepared without them (images 'off', or an old "off" saved while the engine had no reader) starts with it ON.
            // The first time this version is seen as installed it opens from its saved settings; from then on that value is the person's (a host report that changes while a job runs never changes it).
            const known = visionPicks.current.get(selectedSize.id), value = shownVision(known, installed);
            if (known === undefined)
                visionPicks.current.set(selectedSize.id, value);
            setVision(value);
            setKv(installed.kv ?? saved?.kv ?? 'int8');
            setLowRam(installed.lowRamMode ?? saved?.lowRam ?? 'auto');
            setDrafting(installed.drafting ?? 'auto');
            if (!installed.drafting && saved?.drafting)
                setDrafting(saved.drafting);
            setAttention(installed.attentionMode ?? saved?.attention ?? 'auto');
            setClsaGroup(installed.subquadClsaGroup ?? saved?.subquadClsaGroup ?? '2');
            setLingMtp(installed.lingMtp ?? saved?.lingMtp ?? 'auto');
            setLingSkip(installed.lingSkip ?? saved?.lingSkip ?? 'off');
            setQ4Loop(installed.q4Loop ?? saved?.q4Loop ?? 'off'); setFlashLoop(installed.flashLoop ?? saved?.flashLoop ?? 'off');    // the saved Loop shows as saved (a saved On was shown as Off after a restart, and a re-prepare then left it out of setup, which turns it Off)
            setLoraScale(Number.isFinite(Number(installed.loraScale)) ? Number(installed.loraScale) : (saved?.loraScale ?? DEFAULT_LORA_SCALE));
            // A model never tuned has no saved choice: keep the page's own (Leave room for my work) rather than flipping to Full performance.
            if (installed.resourceProfile && !loadedSelected?.resourceProfile)
                setResourceProfile(installed.resourceProfile);
            else if (saved?.resourceProfile && !loadedSelected?.resourceProfile)
                setResourceProfile(saved.resourceProfile);
        }
        else {
            setLingMtp(saved?.lingMtp ?? 'auto');
            setLingSkip(saved?.lingSkip ?? 'off');
            setQ4Loop(saved?.q4Loop ?? 'off'); setFlashLoop(saved?.flashLoop ?? 'off');    // a model that is not installed has no saved Loop: Off, never the last model's
            setLoraScale(saved?.loraScale ?? DEFAULT_LORA_SCALE);
            setDrafting(saved?.drafting ?? 'auto');    // a model that is not installed has no saved choice: Auto (the page never carries the last model's Drafting over to another one)
            setAttention(saved?.attention ?? 'auto');
            setClsaGroup(saved?.subquadClsaGroup ?? '2');
            setKv(saved?.kv ?? 'int8');
            setLowRam(saved?.lowRam ?? 'auto');
            setVision(saved?.vision ?? shownVision(visionPicks.current.get(selectedSize.id), undefined));
            if (saved?.context) setContext(saved.context);
            else if (!contextPicked)    // a context the person picked stays; otherwise 128K
                setContext(defaultContext(contextList));
        }
        queueMicrotask(() => { hydratingModelRef.current = false; });
    }, [selectedSize?.id, installed?.model, installed?.ready, installed?.context, installed?.contextChosen, installed?.kv, installed?.lowRamMode, installed?.drafting, installed?.attentionMode, installed?.subquadClsaGroup, installed?.lingMtp, installed?.lingSkip, installed?.q4Loop, installed?.flashLoop, initialAdapter, installed?.loraScale, installed?.resourceProfile]);    // drafting too: the saved choice that arrives after the page opened (an app restart) is the one shown, not Auto (0.2.15 release test)
    useEffect(() => {
        if (!selectedSize?.id || hydratingModelRef.current) return;
        rememberPerModelChoices(selectedSize.id, {
            context, kv, lowRam, vision, drafting, attention, subquadClsaGroup: clsaGroup, resourceProfile, loraAdapter, loraScale, q4Loop, flashLoop, lingMtp, lingSkip,
        });
    }, [selectedSize?.id, context, kv, lowRam, vision, drafting, attention, clsaGroup, resourceProfile, loraAdapter, loraScale, q4Loop, flashLoop, lingMtp, lingSkip]);
    const visionDevices = useRef(new Map<string, string>());
    const pickVision = (next: string) => {
        if (selectedSize) {
            if (next === 'no' && vision !== 'no') visionDevices.current.set(selectedSize.id, vision);
            visionPicks.current.set(selectedSize.id, next);
        }
        setVision(next);
    };
    const changeLowRam = (next: string) => {
        setLowRam(next);
        if (installed?.model && !active) {
            void api.patch(`/api/native/models/${encodeURIComponent(installed.model)}/settings`, {
                values: { low_ram_mode: next },
            }).then(() => refreshNative(true)).catch(() => {});
        }
    };
    const changeKv = (next: string) => {
        setKv(next);
        if (installed?.model && !active) {
            void api.patch(`/api/native/models/${encodeURIComponent(installed.model)}/settings`, {
                values: { kv_format: next },
            }).then(() => refreshNative(true)).catch(() => {});
        }
    };
    const changeDrafting = (next: string) => {
        setDrafting(next);
        if (installed?.model && !active) {
            void api.patch(`/api/native/models/${encodeURIComponent(installed.model)}/settings`, {
                values: { drafting: next },
            }).then(() => refreshNative(true)).catch(() => {});
        }
    };
    const changeAttention = (next: string) => {
        setAttention(next);
        if (installed?.model && !active) {
            void api.patch(`/api/native/models/${encodeURIComponent(installed.model)}/settings`, {
                values: { attention_mode: next, ...(next === 'subquadratic' ? { subquad_clsa_group: visibleClsaGroup(clsaGroup) } : {}) },
            }).then(() => refreshNative(true)).catch(() => {});
        }
    };
    const changeClsaGroup = (next: string) => {
        const clean = visibleClsaGroup(next);
        setClsaGroup(clean);
        if (installed?.model && !active) {
            void api.patch(`/api/native/models/${encodeURIComponent(installed.model)}/settings`, {
                values: { subquad_clsa_group: clean },
            }).then(() => refreshNative(true)).catch(() => {});
        }
    };
    const readingPictures = !noReader && vision !== 'no';
    const visionChanged = loadedSelected && !noReader && !!loadedSelected.vision !== readingPictures;
    useEffect(() => { if (jobId && job?.state === 'done' && job.id !== toastedJob && (job.kind === 'load' || job.kind === 'install')) {
        setToastedJob(job.id);
        selectRemoteModel(null);
        pushToast('success', 'Model ready', 'Start a new chat when you’re ready.');
    } }, [job?.state]);
    // The picture files came without a load: a model that is loaded right now still runs without pictures until it is loaded again.
    useEffect(() => { if (jobId && job?.state === 'done' && job.id !== toastedJob && job.kind === 'pictures') {
        setToastedJob(job.id);
        pushToast('success', 'Picture files ready', loadedSelected && !loadedSelected.vision ? 'Load the model again to read pictures.' : 'Picture reading is ready.');
    } }, [job?.state]);
    async function perform(action: () => Promise<unknown>) { setPending(true); setError(''); try {
        await action();
    }
    catch (e) {
        setError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setPending(false);
    } }
    /* Load model: no pop-up. The press itself is the yes. The plan is read first (Control checks the free disk space); a disk that is too small is said
       here, in the page, and nothing starts. Otherwise the download or the apply-and-load starts at once, with its size and notes in the page. */
    // The model is on this computer and only its picture files are missing: the Load fetches those files itself (about 0.9 GB, once) and goes on; it does not run the installer again.
    // A previous Off install may have skipped the separate draft file. Reuse setup's
    // existing plan and disk checks when the user enables it again.
    const needsDraftFile = !installed?.polyDraftReady && (selectedSize?.polyDraftExternal && selectedDraft !== 'off' || selectedSize?.polyDflash2 && selectedDraft === 'dflash2');
    const picturesByLoad = fetchesPictures(selectedSize, native?.packaged);
    async function load() { if (!selectedSize || !installed?.ready)
        return; rememberSelectedModel(selectedSize.id, selectedFamily?.family); userPickedRef.current = true; setPlan(null); setDrafterGb(null); await perform(async () => {
        const studioMatch = context !== installed.context ? /-studio-([0-9a-f]{16})$/.exec(installed.model) : null;
        const studioId = installed.studioId ?? studioMatch?.[1];
        if (studioId) {
            const result = await nativeAction<NativeJob>('operations', { kind: 'studio-import',
                args: { id: studioId, model: installed.model, context, resourceProfile, drafting: selectedDraft, attention_mode: selectedAttention, ...(selectedClsaGroup ? { subquad_clsa_group: selectedClsaGroup } : {}), vision: selectedSize.images ? vision : 'no' } });
            setJobId(result.id);
            return;
        }
        if (installed?.ready && !needsDraftFile && context === installed.context && (!selectedSize?.images || vision === 'no' || picturesByLoad || installed.images && installed.images !== 'off') && (!installed.kv || kv === installed.kv || kv === tunedNow?.fields.kv) && (selectedSize.polyEngine || installed.custom || lowRam === (installed.lowRamMode ?? 'auto') || lowRam === tunedNow?.fields.lowRam) && !((isLingSelected || isQ4Selected) && lingMtp === 'on' && installed.draftLayer === false) && !(q4Own && !q4BundledLoop && q4Loop !== 'off' && installed.q4Loop === 'off')) {
        const loadValues: Record<string, any> = {
            ...offloadValues,
            ...(selectedDraft ? { drafting: selectedDraft, ...(flashLoopReady ? {flash_loop:flashLoop} : {}), ...(isQ4Selected && q4LoopReady && q4Loop !== (installed?.q4Loop ?? 'off') ? {q4_loop:q4Loop} : {}) } : isLingSelected && (lingMtp !== (installed?.lingMtp ?? 'auto') || lingSkip !== (installed?.lingSkip ?? 'off')) ? { ...(lingMtp !== (installed?.lingMtp ?? 'auto') ? { ling_mtp: lingMtp } : {}), ...(lingSkip !== (installed?.lingSkip ?? 'off') ? { ling_skip: lingSkip } : {}) } : isQ4Selected && (lingMtp !== (installed?.lingMtp ?? 'auto') || (q4Own && q4Loop !== (installed?.q4Loop ?? 'off'))) ? { ...(lingMtp !== (installed?.lingMtp ?? 'auto') ? { q4_mtp: lingMtp } : {}), ...(q4LoopReady && q4Loop !== (installed?.q4Loop ?? 'off') ? { q4_loop: q4Loop } : {}) } : {}),
            ...(selectedAttention ? { attention_mode: selectedAttention } : {}),
            ...(selectedClsaGroup ? { subquad_clsa_group: selectedClsaGroup } : {}),
            ...loraValues,
            ...(lowRam !== (installed.lowRamMode ?? 'auto') || installed.lowRamMode !== undefined ? { low_ram_mode: lowRam } : {}),
        };
        const result = await nativeAction<NativeJob>('operations', { kind: 'load', args: { model: selectedSize.id, resourceProfile, vision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked && !installed.contextChosen ? { contextChosen: true } : {}), multiple: expert && multiple, ...(Object.keys(loadValues).length ? { values: loadValues } : {}), ...(flashLoopReady && flashLoop !== 'off' && roleCards.length === 1 ? { gpus: [roleCards[0].index] } :
                roleCards.length > 1 ? (flashLoopReady && flashLoop !== 'off' || roles && (customRoles || savedDiffers) ? { gpuRoles: effectiveRoles, ...(!isHy4Selected ? { layerSplit: expert && cardsGpus.length > 1 ? split : 'auto' } : {}) } : cardsGpus.length ? { gpus: cardsGpus, gpusFromRecommendation: true, ...(!isHy4Selected ? { layerSplit: expert && cardsGpus.length > 1 ? split : 'auto' } : {}) } : {}) : {}) } });
        setJobId(result.id);
    }
    else {
        const planned = await api.post<Record<string, any>>('/api/native/plan', downloadValues);
        if (planned?.plan?.disk_short) {
            setPlan(planned);
            return;
        }
        setDrafterGb(planned?.drafting?.needed ? Number(planned.drafting.gb) || null : null);
        const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: downloadValues });
        setJobId(result.id);
    } }); }
    /* Unload / Use in chat: a refusal (a chat is still using the model) is said here, beside the button, not far below the page. */
    async function loadedAction(path: string) { setLoadedError(''); setPending(true); try {
        await nativeAction(path);
    }
    catch (e) {
        setLoadedError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setPending(false);
    } }
    // The drafter note belongs to the download that is running; the not-enough-disk message belongs to the version it was said for.
    useEffect(() => { if (!active) setDrafterGb(null); }, [!!active]);
    useEffect(() => { setPlan(null); }, [selectedSize?.id]);
    const mainCard = pcGpus.find(card => effectiveRoles[card.index] === 'main') ?? pcGpu;
    const memory = { ramGb: pcRam, vramGb: pcVram, vramAllGb: pcGpus.reduce((n, g) => n + g.vram_gb, 0) || undefined };
    const progress = active ? <NativeProgress job={active} label={jobLabel(active)}/> : null;
    if (manage) return <ModelManager memory={{...memory,vramGb:labelHardware.vram_gb}} profile={resourceProfile} driverReserve={driverReserve} ready={readyIds} catalog={catalog} onImport={onImport ?? onOtherModels} progress={progress}>
      <div className="native-manage-dialog">
      <div className="native-manage">
   {tr(library.length ? <div className="native-manage-list" role="list">{tr(library.map(m => {
     const v = allSizes.find(x => x.id === m.model);
     const fam = v ? catalog.find(x => x.sizes.includes(v)) : undefined;
     const loaded = native?.instances.some(i => i.model === m.model && i.status === 'ready');
     const rowTitle = installedModelTitle(m, fam?.title, v);
     const subParts = m.custom
       ? [tr('Custom'), fam?.title ?? m.base_model ?? '', m.diskGb ? sizeGb(m.diskGb) : '']
       : [v ? catalogVersionLabel(v) : '', m.diskGb ? sizeGb(m.diskGb) : ''];
     const rowSub = subParts.filter(part => part && (!v || part !== versionName(v))).join(' · ');
     const isCurrent = selectedSize?.id === m.model;
     return <div className="native-manage-row" role="listitem" key={m.model} data-selected={isCurrent || undefined}>
     <span className="native-manage-name">
       <span className="native-manage-title"><strong>{rowTitle}</strong><span className={loaded ? 'version-tag version-tag--have' : m.custom ? 'version-tag version-tag--custom' : 'version-tag'}>{tr(loaded ? 'Loaded' : !m.ready ? 'On disk' : m.custom && !m.hubManaged ? 'Local' : 'Downloaded')}</span></span>
       {rowSub ? <small>{rowSub}</small> : null}
     </span>
     <span className="native-manage-actions"><Btn size="sm" variant="ghost" icon="folder" title={tr('Show in folder')} aria-label={tr('Show in folder')} onClick={() => { void api.post(`/api/native/models/${encodeURIComponent(m.model)}/reveal`).catch(e => pushToast('error', tr('Show in folder'), e instanceof Error ? e.message : String(e))); }}/><Btn size="sm" variant="secondary" disabled={!!active || !v || !m.ready} onClick={() => { if (v) { userPickedRef.current = true; rememberSelectedModel(v.id, fam?.family); if (fam) setFamily(fam.family); setSize(v.id); } go('models'); }}>{tr(isCurrent ? 'Selected' : 'Use version')}</Btn>{!m.studioId && !/-studio-[0-9a-f]{16}$/.test(m.model) && <Btn size="sm" variant="danger" disabled={!!active} onClick={() => setDeleting(m.model)}>{tr('Delete')}</Btn>}</span>
    </div>; }))}</div> : <p className="small muted native-manage-empty">{tr("No downloaded models")}</p>)}
    <div className="studio-files">
        <section className="st-card"><h2 className="h4">{tr("Model files")}</h2><code className="native-path">{native?.downloadDirectory ?? installed?.dataFolder ?? native?.installed?.data_folder ?? tr('Choose an installation')}</code><div className="model-files__actions"><Btn size="sm" variant="secondary" onClick={() => { setSettingsSection('Storage'); go('settings'); }}>{tr("Storage settings")}</Btn><Btn size="sm" variant="secondary" onClick={() => { onOtherModels(); }} className="other-models">{tr("Other local models\u2026")}</Btn></div></section><div className="native-api-link"><Btn size="sm" variant="ghost" icon="link" onClick={() => { setSettingsSection('Models'); go('settings'); }}>{tr("Connect an API model")}</Btn></div>
    </div>
  </div>
  <NativeDeleteDialog id={deleting} onClose={() => setDeleting(null)}/>
      </div>
    </ModelManager>;
    if (!selectedSize) return <div className="main__body studio-body"><div className="studio-wrap">
      {listPending ? <p role="status">{tr('Checking…')}</p> : <div className="library-empty">
        <Icon name="models" size={32}/>
        <h2>{tr('No downloaded models')}</h2>
        {native?.error && <ErrorNotice message={native.error}/>}
        <Btn variant="primary" icon="plus" onClick={()=>go('models','manage')}>{tr('Manage models')}</Btn>
      </div>}
      {progress}
    </div></div>;
    return <>
    <div className="main__body studio-body">
      <div className="studio-wrap">
    {tr(retiredModels.length ? <section className="st-card native-retired" role="status">{retiredModels.map(m => <p key={m.model} className="small"><strong>{m.model_name ?? m.model}</strong> <span className="muted">{tr(m.retired?.line)}</span></p>)}</section> : null)}
    {tr(native?.instances.length && expert ? <section className="st-card native-running"><h2 className="h4">{tr(native.instances.length === 1 ? 'Loaded model' : 'Loaded models')}</h2>{tr(native.instances.map(i => <div key={i.id}><span><strong>{tr(i.label)}</strong><small>{tr(i.gpus.length ? i.gpus.map((g, n) => `GPU ${g + 1}${i.gpus.length > 1 && n === i.gpus.length - 1 ? ' (Main)' : ''}`).join(' + ') : 'Automatic GPU')} · {tr(i.status === 'ready' ? i.phase : i.status)}{tr(native.defaultId === i.id ? ' · Chat default' : '')}</small>{tr(i.error ? <small className="inline-error">{tr(plainFailureText(i.error).message)}</small> : null)}</span>{tr(expert && multiple && native.defaultId !== i.id ? <Btn size="sm" variant="ghost" onClick={() => void loadedAction(`instances/${i.id}/default`)}>{tr("Use in chat")}</Btn> : null)}<Btn size="sm" disabled={pending || !!active} onClick={() => void loadedAction(`instances/${i.id}/unload`)}>{tr("Unload")}</Btn></div>))}{tr(loadedError ? <ErrorNotice message={loadedError} next={tr("Stop or answer the chat that is still using this model, then try again.")} onDismiss={() => setLoadedError('')}/> : null)}</section> : null)}
        <section className="native-choice" aria-label={tr('Models')}>
          {families.length > 0 && <div className="studio-hero">
            <StudioWave/>
            <div className="studio-status">
              {loadedSelected || installed?.ready || selectedSize?.files_on_disk ? <Icon name="check" size={14}/> : <Icon name="models" size={15}/>}
              {tr(loadedSelected ? 'Loaded' : installed?.ready ? 'Downloaded' : selectedSize?.files_on_disk ? 'On disk' : 'Model')}
            </div>
            {tr(families.length ? <div className="native-family-block"><div className="native-choice__head"><span className="native-choice__label">{tr("Model")}</span></div><FamilySwitch onManage={() => go('models','manage')} families={families} selected={selectedFamily?.family} onPick={f => { userPickedRef.current = true; const nextId = (f.sizes.find(s => native?.installed?.models.some(m => m.model === s.id && m.ready)) ?? f.sizes.find(s => s.files_on_disk) ?? f.sizes[0])?.id ?? ''; rememberSelectedModel(nextId, f.family); setFamily(f.family); setSize(nextId); setVision('yes'); setError(''); setLoadedError(''); }}/></div> : null)}
            {selectedSize && <div className="native-version"><VersionPicker pick={native?.catalog?.recommendation} versions={selectedFamily?.sizes ?? []} details={expert} selectedId={selectedSize.id} hardware={labelHardware} cache={{ context, kv, drafter: fitDrafter }} downloaded={readyIds} onSelect={id => { const f = families.find(f => f.sizes.some(s => s.id === id)); if (f) { userPickedRef.current = true; rememberSelectedModel(id, f.family); setFamily(f.family); setSize(id); setError(''); setLoadedError(''); } }}/></div>}
            <LiveMemory {...memory}/>
          </div>}
          <div className="studio-tools">
            <div className="studio-library">
              <Btn icon="models" size="sm" variant="ghost" className="studio-manage" onClick={() => go('models','manage')}>{tr("Manage models")}</Btn>
            </div>
            {selectedSize && expert ? <NativePresets values={values} onApply={v => { const f = families.find(f => f.family === v.family || f.sizes.some(s => s.sourceFamily === v.family)); if (!f)
        return; presetPending.current = true; setFamily(f.family); setSize(f.sizes.find(s => s.model === v.model && (s.sourceFamily === v.family || f.family === v.family))?.id ?? ''); setContext(v.context ?? 32768); setVision(v.vision ?? 'no'); setKv(v.kv ?? 'int8'); setLowRam(v.low_ram ?? 'auto'); }}/> : null}
            <Btn icon="sliders" size="sm" variant="ghost" className="studio-expert" aria-pressed={expert} aria-expanded={expert} aria-controls="native-expert-settings" onClick={() => { setExpert(v => !v); setMultiple(false); }}>{tr(expert ? 'Close expert mode' : 'Expert mode')}</Btn>
          </div>
          {tr(selectedFamily && (!selectedSize || selectedSize.needsNewerEngine) ? <><h2 className="h3">{tr("This model needs a newer engine.")}</h2><p className="small muted">{tr("Update your engine or import a local GGUF for this model.")}</p><Btn onClick={() => { setSettingsSection('About'); go('settings'); }}>{tr("Update engine")}</Btn><Btn variant="ghost" onClick={onImport ?? onOtherModels}>{tr("Use a local GGUF\u2026")}</Btn></> : null)}{tr(!selectedFamily && !listPending ? <><h2 className="h3">{productText("Set up PolyStrata")}</h2><p className="small muted">{tr("Connect your local installation to choose an optimized model.")}</p><Btn variant="primary" onClick={onConnectEngine ?? (() => { setSettingsSection('About'); go('settings'); })}>{tr("Connect engine")}</Btn>{tr(native?.error ? <p className="small inline-error">{tr(native.error)}</p> : null)}<Btn variant="ghost" onClick={onOtherModels}>{tr("Other local models")}</Btn></> : null)}
          {selectedSize ? <>
      {tr(fitState === 'ssd' && !isQ4Selected && !isLingSelected ? <p className="small muted native-spill-note"><Icon name="disk" size={16}/>{tr("may run slower")}</p> : null)}
      {tr(isGgufSelected && selectedSize?.hy4?.fit?.level === 'tight' ? <p className="small muted native-spill-note"><Icon name="warning" size={16}/>{tr("This build wants about {0} GB of RAM and this PC has {1} GB: the experts that do not fit are read from the SSD, which is much slower.", [selectedSize.hy4.ram_need_gb, Math.round(pcRam ?? 0)])}{tr(selectedSize.hy4.fit.suggest ? <> {tr("The less-RAM build needs about {0} GB.", [selectedFamily?.sizes.find(s => s.model === selectedSize.hy4!.fit!.suggest)?.ram_needed_gb])}</> : null)}</p> : null)}
            <div className="studio-fields">
       <div className="native-choice__col"><span className="native-choice__label">{tr("Context")}</span><Select ariaLabel={tr("Conversation context")} value={String(context)} options={contextChoices(contextList, Math.min(context,maxContext ?? context)).map(n => ({ value: String(n), label: n >= 1048576 && n % 1048576 === 0 ? `${n / 1048576}M` : n % 1024 === 0 ? `${n / 1024}K` : `${n.toLocaleString()} tokens` }))} onChange={n => { setContextPicked(true); setContext(Number(n)); }}/></div>
       {tr(!draftingChoices && draftLayerShown ? <div className="native-choice__col"><span className="native-choice__label">{tr("Drafting")}</span><Select ariaLabel={tr("Drafting")} value={draftLayerValue} disabled={!!active || draftLayerLocked} options={['auto', 'on', 'off'].map(v => ({ value: v, label: tr(draftLayerWords[v]) }))} onChange={v => setLingMtp(String(v))}/></div> : null)}
       {tr(draftingChoices ? <div className="native-choice__col"><span className="native-choice__label">{tr("Drafting")}</span><Select ariaLabel={tr("Drafting")} value={selectedDraft ?? 'auto'} disabled={!!active} options={draftingChoices.map(v => ({ value: v, label: v === 'mtp' && installed?.nemoK && !installed.polyDraftReady ? tr("{0} (download {1} GB)", ['MTP', (1.88).toLocaleString()]) : v === 'dflash2' && installed?.museDflash && !installed.polyDraftReady ? tr("{0} (download {1} GB)", ['DFlash2', (5.54).toLocaleString()]) : loadedSelected?.drafterMissing?.kind === v && (v === 'mtp' || v === 'dflash2') ? tr("{0} (download {1} GB)", [tr(draftingWords[v]), String(loadedSelected.drafterMissing.gb ?? '')]) : tr(draftingWords[v]) }))} onChange={v => changeDrafting(String(v))}/></div> : null)}
       {tr(attentionChoices ? <div className="native-choice__col"><span className="native-choice__label">{tr("Attention mechanism")}</span><Select ariaLabel={tr("Attention mechanism")} value={selectedAttention ?? 'auto'} disabled={!!active} options={attentionChoices.map(v => ({ value: v, label: tr(attentionWords[v]) }))} onChange={v => changeAttention(String(v))}/></div> : null)}
       {tr(attentionChoices && selectedAttention === 'subquadratic' ? <div className="native-choice__col"><span className="native-choice__label">{tr("Layer sharing (CLSA)")}</span><Select ariaLabel={tr("Layer sharing (CLSA)")} value={selectedClsaGroup ?? '2'} disabled={!!active} options={clsaGroupChoices.map(v => ({ value: v, label: tr(clsaGroupWords[v]) }))} onChange={v => changeClsaGroup(String(v))}/></div> : null)}
      {flashLoopReady ? <LoopPicker value={flashLoop} onChange={setFlashLoop} disabled={!!active}/> : null}
      {tr(q4 ? <Qwen4Plan selectedModel={selectedSize?.model} q4={q4} loop={q4Loop} onLoop={setQ4Loop} loopOffered={q4Own} bundledLoop={q4BundledLoop} disabled={!!active}/> : null)}
            </div>
            {installed && (canOffload || engramMode) && (
                <div className="studio-fields studio-offload">
                    {native?.offloadBudget && (canOffload || installed.engramChoices?.includes('ssd0')) &&
                        <OffloadBudgetPicker budget={native.offloadBudget} disabled={!!active}/>}
                    {canOffload && <div className="native-choice__col">
                        <span className="native-choice__label">{tr("Offload context to RAM")}</span>
                        <Select ariaLabel={tr("Offload context to RAM")} value={contextMode ?? 'auto'} disabled={!!active}
                            options={contextOptions} onChange={v=>setContextChoice({model:installed.model,mode:String(v)})}/>
                        {contextMode && !['gpu','auto'].includes(contextMode) &&
                            <small>{tr("RAM holds the full context. The GPU keeps the most recent tokens.")}</small>}
                    </div>}
                    {engramMode && <div className="native-choice__col">
                        <span className="native-choice__label">{tr("Offload Engram to SSD")}</span>
                        <Select ariaLabel={tr("Offload Engram to SSD")} value={engramMode} disabled={!!active}
                            options={offloadOptions('engram_io',installed.engramChoices,installed)}
                            onChange={v=>setEngramChoice({model:installed.model,mode:String(v)})}/>
                    </div>}
                </div>
            )}
       {tr(!driverReserve && (!isHy4Selected || isLingSelected || isQ4Selected) ? <div className="native-choice__col studio-resource"><span className="native-choice__label"><Icon name="gauge" size={17}/>{tr("Computer use")}</span><div className="native-resource-choice"><button aria-pressed={resourceProfile === 'work'} data-selected={resourceProfile === 'work'} onClick={() => setResourceProfile('work')}><Icon name="computer" size={20}/><span><strong>{tr("Leave room for my work")}</strong><small>{tr(isQ4Selected ? qwen4RamReserveHint("work") : "Keeps 5-8 GB of memory free for other programs.")}</small></span>{tr(resourceProfile === 'work' ? <Icon name="check" size={15}/> : null)}</button><button aria-pressed={resourceProfile === 'performance'} data-selected={resourceProfile === 'performance'} onClick={() => setResourceProfile('performance')}><Icon name="bolt" size={20}/><span><strong>{tr("Full performance")}</strong><small>{tr(isQ4Selected ? qwen4RamReserveHint("performance") : "Give PolyStrata priority")}</small></span>{tr(resourceProfile === 'performance' ? <Icon name="check" size={15}/> : null)}</button></div></div> : null)}
            {selectedSize?.images || noReader ? <>
                <div className="studio-vision">
                    <span id="studio-vision-label"><Icon name="image" size={17}/><strong>{tr("Read pictures")}</strong></span>
                    {expert && !isHy4Selected && selectedSize?.images_reader !== 'cpu' && readingPictures ?
                        <Select ariaLabel={tr("Image encoder device")} value={vision} disabled={!!active || pending}
                            options={[{ value: 'yes', label: 'Automatic' }, { value: 'gpu', label: 'GPU' }, { value: 'cpu', label: 'CPU' }]} onChange={pickVision}/> : null}
                    {visionChanged && <Btn size="sm" icon="refresh" disabled={pending || listPending || !installed?.ready || !native?.available || !!active}
                        onClick={() => void load()}>{tr("Reload to apply")}</Btn>}
                    <button type="button" className="studio-vision-switch" role="switch" aria-labelledby="studio-vision-label"
                        aria-checked={readingPictures} disabled={noReader || !!active || pending}
                        title={noReader ? tr("Needs an engine update") : undefined}
                        onClick={() => pickVision(readingPictures ? 'no' : visionDevices.current.get(selectedSize?.id ?? '') ?? installed?.visionDevice ?? 'yes')}>
                        {tr(readingPictures ? "On" : "Off")}
                    </button>
                </div>
                {vision !== 'no' && !noReader && !active && loadedSelected?.picturesNote ? <p className="small muted native-vision-note" role="status">{tr(loadedSelected.picturesNote)}</p> : null}
            </> : null}
            <StudioSection icon="layers" label={tr('LoRA adapter')}
                value={loraAdapter === 'off' ? tr('Off') : native?.lora?.adapters.find(a => a.path === loraAdapter)?.name ?? loraAdapter.split(/[\\/]/).pop()}>
      {selectedSize ? <LoraPicker adapter={loraAdapter} scale={loraScale} lora={native?.lora} disabled={!!active} onAdapterChange={setLoraAdapter} onScaleChange={setLoraScale}/> : null}
            </StudioSection>
            <GlobalSampling inline/>
          </> : null}
          <StudioSection icon="cpu" label={tr('This computer')} value={mainCard?.name}>
            <PcComputer memoryReserve={driverReserve ? {ramGiB: 0, gpuMiB: 0} : isQ4Selected ? qwen4WorkReserve(resourceProfile,pcRam,pcVram,native?.ramReserveGiB??installed?.ramReserveGiB,installed?.vramReserveMiB,q4?.backend === 'metal' || pcGpu?.uma === true) : undefined} gpuName={pcGpu?.name} {...memory} loaded={loadedModels} selectedLoaded={!!selectedSize && loadedModels.some(m => m.id === selectedSize.id)} inUse={keptModels.length ? { ramGb: Math.round(keptRam), vramGb: Math.round(keptVramOn(chosenCards)) } : null} fit={selectedSize ? fitOn(selectedSize, labelHardware, true, { context, kv }) : null}/>
            {native?.hardware?.displayOnly?.map(card => <p key={card.render} className="small muted native-cards__note">
              <strong>{card.name}</strong> · {card.driver} · {tr('Display only · unavailable for inference')}
            </p>)}
            {selectedSize && <>
      {roleCards.length > 1 ? <GpuRoles cards={roleCards} roles={effectiveRoles} custom={customRoles} recommendedRoles={recommended.roles} vendor={engineVendor} disabled={!!active} onChange={changeRoles} onBack={backToRecommended} memoryGb={selectedSize ? memoryNeeded(selectedSize) || null : null} ramGb={pcRam} spillGb={selectedSize ? fitOn(selectedSize, fitHardware).spillGb : 0} usedBy={i => usedBy([i])}/> : null}
      {tr(roleCards.length > 1 && (native?.hardware?.gpus ?? []).length > roleCards.length ? <p className="small muted native-cards__note">{tr('Not used: {0} (another make of graphics card than this engine drives).', [(native?.hardware?.gpus ?? []).filter(g => !roleCards.some(r => r.index === g.index && r.vendor === g.vendor)).map(g => g.name).join(', ')])}</p> : null)}
            </>}
          </StudioSection>
          {selectedSize && <>
      {tr(loadedSelected?.drafterOffer ? <div className="native-drafter-offer" role="status"><span>{tr("Download the draft layer ({0} GB) for faster replies", [String(loadedSelected.drafterOffer.gb ?? '')])}</span><Btn variant="primary" disabled={pending || !!active} onClick={() => perform(async () => { const r = await nativeAction<NativeJob>('operations', { kind: 'drafter', args: { model: selectedSize!.id } }); setJobId(r.id); })}>{tr("Download")}</Btn><Btn disabled={pending} onClick={() => perform(async () => { await nativeAction('operations', { kind: 'drafter-decline', args: { model: selectedSize!.id } }); })}>{tr("Not now")}</Btn></div> : null)}
      {tr(!isLingSelected && !isQ4Selected && contextIsTight(fitHardware.vram_gb, context, kv, selectedSize?.context_fit) ? <p className="small muted native-spill-note"><Icon name="warning" size={16}/>{tr("This much context takes about {0} GB of graphics memory and leaves little room for the model on this card. PolyStrata will try it; if it does not start, choose a shorter context.", [contextCacheGb(context, kv, selectedSize?.context_fit).toFixed(1)])}</p> : null)}
      {tr(!isQ4Selected && loadedSelected?.metrics?.engine?.drafting_note ? <p className="small muted native-spill-note">{tr(String(loadedSelected.metrics.engine.drafting_note))}</p> : null)}
      {tr(loadedCommit ? <div className="native-commit-note" role="status"><p className="small"><Icon name="warning" size={16}/>{productText("Windows is close to its memory limit (memory plus page file). PolyStrata may stop without a message. Make the Windows page file larger, or choose a shorter context.")}</p><p className="small muted">{tr("{0} GB of {1} GB are left.", [loadedCommit.left, loadedCommit.limit])}</p></div> : null)}
          </>}
     <EngineWarning native={native} family={selectedFamily?.family} onSetup={() => go('setup')}/>
     <EngineUpdateDialog open={false} onClose={() => {}}/>
     {selectedSize && installed?.ready && !installed.studioId && !isHy4Selected ? <NativeTuneBadge model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'}/> : null}
        </section>
    {IMAGE_GENERATION_VISIBLE ? <details className="native-generation"><summary>{tr("Image generation ")}<span className="muted">FLUX.3 · Qwen-Image 2.1</span></summary><RunImageModel library={imageLibrary} disabled={pending || !!active} onChange={() => { }}/></details> : null}
    {tr(expert ? <section id="native-expert-settings" className="st-card native-execution"><h2 className="h4">{tr("Expert settings")}</h2>{tr(tunedNow ? <p className="small muted native-tuned-note">{tr("Showing the values of your tuning '{0}'.", [tunedNow.name])}</p> : null)}<label className="native-toggle"><span><strong>{tr("Run multiple models")}</strong><small>{tr("Loading another model keeps the others loaded.")}</small></span><button className="st-toggle" role="switch" aria-label={tr("Run multiple models")} aria-checked={multiple} onClick={() => setMultiple(v => !v)}/></label>{tr(cardsGpus.length > 1 && !isHy4Selected ? <label className="native-setting-row"><span><strong>{tr("Layer split")}</strong></span><input className="st-input" value={split} placeholder={tr("auto or 16,32")} onChange={e => setSplit(e.target.value)}/></label> : null)}{tr(isGgufSelected ? <div className="native-field-grid" data-single><label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Context memory")} value={kv === 'fp16' ? 'fp16' : 'int8'} options={KV_GGUF_CHOICES.map(c => ({ value: c.value, label: c.label, title: c.hint }))} onChange={changeKv}/><small className="muted native-kv-hint">{tr(KV_GGUF_CHOICES.find(c => c.value === (kv === 'fp16' ? 'fp16' : 'int8'))!.hint)}</small></label></div> : null)}{tr(hasKvChoice(selectedFamily?.family) || !isHy4Selected ? <div className="native-field-grid" data-single={!hasKvChoice(selectedFamily?.family) || isHy4Selected || undefined}>{tr(hasKvChoice(selectedFamily?.family) ? <label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Native KV format")} value={kv} options={KV_CHOICES.map(c => ({ value: c.value, label: c.label, title: c.hint }))} onChange={changeKv}/>{tr(KV_CHOICES.find(c => c.value === kv)?.hint ? <small className="muted native-kv-hint">{tr(KV_CHOICES.find(c => c.value === kv)!.hint)}</small> : null)}</label> : null)}{tr(!isHy4Selected ? <label className="input-field"><span>{tr("Low-RAM mode")}</span><Select ariaLabel={tr("Native low RAM mode")} value={lowRam} options={['auto', 'resident', 'mmap'].map(v => ({ value: v, label: v === 'auto' ? 'Automatic' : v === 'resident' ? 'Keep experts in RAM' : 'Read experts from disk' }))} onChange={changeLowRam}/></label> : null)}</div> : null)}{tr(installed ? <><NativeSettingsFile model={installed.model}/><NativeSettings model={installed.model} driverReserve={driverReserve}/></> : <p className="small muted native-unprepared-note">{tr("More engine parameters become available after preparing this version.")}</p>)}</section> : null)}
      </div>
    </div>
    <footer className="studio-footer">
           {progress}
     {tr(!isQ4Selected && active && drafterGb ? <p className="small muted native-spill-note"><Icon name="info" size={16}/>{tr(nowDrafter === 'mtp' ? (splitCards && drafting === 'auto' ? "Auto uses the all-cards split engine with the MTP draft layer: about {0} GB to download, once." : "Choosing MTP downloads its drafter: about {0} GB, once.") : "Choosing DFlash2 downloads its drafter: about {0} GB, once.", [drafterGb])}</p> : null)}
     {tr(job?.state === 'error' ? <ErrorNotice message={job.error ?? job.summary} action={tr("Retry")} onRetry={() => void load()}/> : null)}
     {tr(plan?.plan?.disk_short ? <ErrorNotice message={plan.plan.disk_short}/> : null)}
     {tr(error ? <ErrorNotice message={error} onDismiss={() => setError('')}/> : null)}
      <div className="studio-dock">
     <div className="native-model-actions">{tr(loadedSelected ? <>{tr(!expert ? <Btn disabled={pending || !!active} onClick={() => void perform(() => nativeAction(`instances/${loadedSelected.id}/unload`))}>{tr("Unload")}</Btn> : null)}{tr(onReady ? <Btn variant="primary" onClick={onReady}>{tr("Start chatting")}</Btn> : <span className="native-ready">{tr("Ready")}</span>)}</> : onReady && native?.instances.some(i => i.status === 'ready') ? <Btn variant="primary" onClick={onReady}>{tr("Start chatting")}</Btn> : <>{tr(!installed?.studioId && !isHy4Selected ? <Btn icon="gauge" disabled={listPending || !installed?.ready || !native?.available || !!active || !selectedSize || selectedSize.needsNewerEngine} onClick={() => setTuneOpen(true)}>{tr("Tune model")}</Btn> : null)}<Btn variant="primary" icon="play" disabled={pending || listPending || !native?.available || !!active || !selectedSize || !!selectedSize.needsNewerEngine || lingNoEngine || q4NoEngine} onClick={() => void load()}>{tr(pending || listPending ? 'Checking…' : 'Load model')}</Btn></>)}</div>
      </div>
    </footer>
 {selectedSize && !isHy4Selected && !installed?.studioId ? <NativeTune open={tuneOpen} onClose={() => setTuneOpen(false)} model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'} visionUnavailable={noReader}/> : null}
 </>;
}
/** setup's "5/7: downloading …" as a sentence a person can read. */
/** The listed context sizes, plus the model's own when it is a size set by hand in its run config (the select would show nothing, and a load would silently pick another). */
export function contextChoices(listed: number[], current: number): number[] {
    return current > 0 && !listed.includes(current) ? [...listed, current].sort((a, b) => a - b) : listed;
}
function installStepLabel(step?: string): string {
    const n = Number(step?.match(/^(\d+)\//)?.[1]);
    if (!n)
        return step ? 'Getting things ready…' : 'Downloading and preparing model files…';
    return n <= 2 ? 'Checking your computer…' : n <= 4 ? 'Getting things ready…' : n === 5 ? 'Downloading your model…' : n === 6 ? 'Preparing your model for PolyStrata…' : 'Finishing up…';
}
/** The formats of the conversation cache and what each costs, in one line (the memory figures are from docs/DETAILS.md: Q4 half of 8-bit, K8/V4 23% less). */
/** A Hy4-Flash GGUF build keeps its latent cache as Q8_0 (INT8, the default) or FP16 (the engine's two formats; the others are Flash-Next's). */
const KV_GGUF_CHOICES = [
    { value: 'int8', label: 'INT8', hint: 'INT8 is the standard: good quality and a medium amount of memory.' },
    { value: 'fp16', label: 'FP16', hint: 'FP16 is exact and uses more memory for the conversation cache than INT8.' },
];
const KV_CHOICES = [
    { value: 'int8', label: 'INT8', hint: 'INT8 is the standard: good quality and a medium amount of memory.' },
    { value: 'q4_0', label: 'Q4', hint: 'Q4 uses about half the memory of INT8, but is less precise on very long documents.' },
    { value: 'k8v4', label: 'K8 / V4', hint: 'K8 / V4 uses about a quarter less memory than INT8 and is more precise than Q4. Prompts are 2 to 5% slower.' },
];
/**
 * What a running job is doing, and nothing else: one line with the step, one small line with the numbers when there are any, a thin bar, and Stop as a
 * plain word. A soft ring breathes beside the step (transform and opacity only; still under reduced motion). The bar fills with the real percent, or
 * glides while no percent is known.
 */
export function NativeProgress({ job, label }: {
    job: NativeJob;
    label?: string;
}) {
    const download = installProgress(job.result?.install), detailsText = [job.details, job.result?.install?.engine?.details].filter(Boolean).join('\n');
    const eta = useDownloadEta(job.kind === 'install' ? download : undefined, job.id);
    const [stopping, setStopping] = useState(false), [error, setError] = useState('');
    async function stop() { setStopping(true); setError(''); try {
        await nativeAction(`operations/${job.id}/cancel`);
    }
    catch (e) {
        setError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setStopping(false);
    } }
    const running = job.state === 'running', stoppable = ['install', 'load', 'pictures', 'autotune', 'recheck'].includes(job.kind);
    const kindTitle = job.kind === 'install' ? (label ? tr('Preparing {0}', [label]) : 'Preparing your model') : job.kind === 'load' ? 'Loading model' : job.kind === 'pictures' ? 'Downloading the picture files' : job.kind === 'autotune' || job.kind === 'recheck' ? 'Tuning your model' : 'Engine operation';
    const step = job.kind === 'install' ? (job.result?.install?.label ?? (download && /^5\//.test(job.result?.install?.step ?? '') ? stageText(installStage(job.result?.install)) : installStepLabel(job.result?.install?.step))) : job.summary;
    const percent = download && Number.isFinite(download.percent) ? Math.max(0, Math.min(100, Number(download.percent))) : null;
    const numbers = [percent !== null ? `${Math.round(percent)}%` : '', download && Number.isFinite(download.done_gb) && Number.isFinite(download.total_gb) ? `${download.done_gb!.toFixed(1)} / ${download.total_gb!.toFixed(1)} GB` : '', eta].filter(Boolean).join(' · ');
    const words = tr(step || kindTitle);
    return <section className="st-card native-progress" aria-live="polite" data-state={job.state}>
        <div className="native-progress__row">
            <span className="native-progress__ring" aria-hidden="true"/>
            <div className="native-progress__text"><p className="native-progress__step">{words}</p>{numbers ? <p className="native-progress__numbers">{numbers}</p> : null}</div>
            {stoppable && running ? <button type="button" className="native-progress__stop" disabled={stopping} onClick={() => void stop()}>{tr(stopping ? 'Stopping…' : 'Stop')}</button> : null}
        </div>
        {running ? <div className="native-progress__bar" role="progressbar" aria-label={words} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent ?? undefined} data-indeterminate={percent === null || undefined}><i style={percent !== null ? { transform: `scaleX(${percent / 100})` } : undefined}/></div> : null}
        <DownloadParts parts={job.result?.install?.parts}/>
        {detailsText ? <details><summary className="small">{tr("Details")}</summary><pre className="small muted error-detail-text">{detailsText}</pre></details> : null}
        {error ? <ErrorNotice message={error}/> : null}
    </section>;
}
/** Qwen Qwen4-35B-A3B on the Models page: the one choice no other model has, Loop (2 steps), with an info icon after its label.  Nothing else is written under the model (no memory plan, fit or format notes);
 *  the draft layer is the Drafting dropdown above.  Loop is offered for PolyStrata's own quantization only and is off unless chosen. */
function Qwen4Plan({ selectedModel, q4, loop, onLoop, loopOffered, bundledLoop = false, disabled }: { bundledLoop?: boolean; q4: NonNullable<CatalogVersion['qwen4']>; loop: string; onLoop: (v: string) => void; loopOffered: boolean; selectedModel?: string; disabled: boolean }) {
    const loopReady = bundledLoop || qwen4LoopReady(selectedModel, q4.backend);        // Loop (2 steps) per build and backend: qwen4_family.LOOP_READY, mirrored in lib/qwen4.ts
    return loopOffered && q4.engine_exists !== false ? <LoopPicker value={loopReady ? loop : 'off'} onChange={onLoop} disabled={disabled || !loopReady} twoExtra={bundledLoop}/> : null;
}

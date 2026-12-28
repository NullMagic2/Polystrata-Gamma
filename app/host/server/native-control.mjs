/**
 * Native PolyStrata control plane for the desktop and web host.
 * Coordinates model discovery, settings validation, installation, auto-tuning,
 * and local engine lifecycles across source checkouts and packaged Control builds.
 * Opening the UI only reads state; all downloads, loads, and updates are explicit.
 */

import { spawn } from 'node:child_process';
import { createHash, randomBytes, randomUUID } from 'node:crypto';
import {
  accessSync, chmodSync, constants, copyFileSync, existsSync, mkdirSync, readdirSync,
  readFileSync, realpathSync, renameSync, rmSync, statfsSync, statSync, unlinkSync, writeFileSync,
} from 'node:fs';
import { createServer } from 'node:net';
import os from 'node:os';
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import { announcedContext, announcedContextNote, effectiveContext } from './announced-context.mjs';
import {
  componentsDirectory, controlEnvironment, installerEnvironment, sourceServerEnvironment, UPDATE_LOCK_HELD,
} from './control-runtime.mjs';
import { displayOnlyRadeons } from './display-gpus.mjs';
import { metricsPowerW, noteEnginePower } from './energy-meter.mjs';
import { createEngineStep } from './engine-step.mjs';
import { engineRefusal, markEngine } from './engine-version.mjs';
import { FLASH_LOOP_CHOICES, flashNextLoopReady, isFlashNext, withFlashNextLoop } from './flash-next-loop.mjs';
import { readGGUF } from './gguf.mjs';
import { mirror as mirrorRoles, parseSaved as parseRoles } from './gpu-roles.mjs';
import { hipMemoryGuard, hipStagedEnv, usesSlateDriver } from './hip-memory-guard.mjs';
import { createHubTransfer } from './hub-transfer.mjs';
import { hubReceipts } from './hugging-face.mjs';
import { hy4VisionShard, isHy4, isHy4Family, isHy4Gguf, isHy4GgufModel, withoutHy4GgufDrafting } from './hy4.mjs';
import { applyInferencePower, validPowerMode } from './inference-power.mjs';
import { inklingVisionShard, isInkling, isInklingFamily } from './inkling.mjs';
import {
  isLing32, isLing32Family, LING32_ARCH, LING32_DRAIN_S, LING32_MTP_FILE, LING32_MTP_KEY,
  LING32_READY_S, LING32_SKIP_CHOICES, LING32_SKIP_FLAG, LING32_SKIP_MEDIUM, ling32MtpChoice,
  ling32MtpPatch, ling32ReserveArgs, ling32SkipChoice, ling32VisionShard, ling32WithSkip, withoutLing32Skip,
} from './ling32.mjs';
import { browseLocalModels, customLabel, inspectLocalModel } from './local-models.mjs';
import {
  applyLoraLaunch, autoFlashNextLora, defaultLoraFolder, flashNextDefault, loraConfigOf,
  routeLoraEngine, scanLoraFolder, validateLoraFolder, withLoraConfig,
} from './lora-adapters.mjs';
import { missingFilesError, missingNames } from './missing-files.mjs';
import {
  dataFolderFromPick, isDriveRoot, makeFolder, rememberDataFolder, syncDataFolder, terminalSettingsFile,
} from './model-folder.mjs';
import { friendlyModelName } from './model-names.mjs';
import {
  configureMuseDflash, configureNemoK, isUnmigratedNemoK, museDflashReady, nemoHeadReady,
  nemoK, polyReaderKind, prepareModelResources, preparePolyReader, relocateModelResources,
} from './model-resources.mjs';
import { createAutoTune, withTuneConfig } from './native-autotune.mjs';
import { createJobStore } from './native-job-store.mjs';
import { applyParallel, chooseParallel, FALLBACK_NOTE, withoutParallel } from './native-parallel.mjs';
import {
  launchBudgetArgs, reserveChoice, resourceSettings, saferStart, validRamReserve, withRamReserve,
} from './native-resources.mjs';
import {
  APP_OWNED_FIELDS, draftingHint, mergeEnvChanges, NATIVE_FIELDS, publicMcpServers, publicNativeEnv,
  resolveDrafter, restoreNativeEnv, speedSwitchRows, validateMcpServers, validateNativeSettings,
  withoutDraftLayer, withoutPromptCacheSpread, withPromptCacheSpread,
} from './native-settings.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from './native-strata.mjs';
import {
  capture as captureUserArgs, merge as mergeUserArgs, setFlag as setUserFlag,
  stamped as stampedUserArgs, USER_KEY,
} from './native-user-args.mjs';
import { markPictures, qwen4ReadsWithASection, runtimeVision } from './native-vision.mjs';
import { openTextFile } from './open-text-file.mjs';
import {
  contextMode, contextWindow, engramBytes, engramChoices, engramMode,
  modelLimit, offloadLaunch, offloadPatch, polyResources,
} from './poly-resources.mjs';
import { createPolyBridge, isPolyConfig, POLY_FAMILIES } from './polystrata-bridge.mjs';
import { validModelPort } from './ports.mjs';
import { resolvePython, venvPython } from './python-resolver.mjs';
import {
  isQwen4, isQwen4Family, QWEN4_ARCH, QWEN4_DRAIN_S, QWEN4_LOOP_CHOICES, QWEN4_LOOP_MISSING,
  QWEN4_MTP_FILE, QWEN4_MTP_KEY, QWEN4_MTP_MODE_KEY, QWEN4_READY_S, qwen4Dflash2Ready,
  qwen4EffortChoice, qwen4GgufResources, qwen4LoopChoice, qwen4LoopPackageReady, qwen4LoopPath,
  qwen4LoopReadyFor, qwen4MtpChoice, qwen4MtpPatch, qwen4MtpReadyFor, qwen4ParallelFor,
  qwen4RamReserveArgs, qwen4VisionReadyFor, qwen4VramReserveArgs, qwen4WithLoop,
  qwen4WithoutStaleLoop, withoutQwen4Vision, withQwen4Dflash2,
} from './qwen4.mjs';
import { qwen4ConfigRamReserve } from './qwen4-work-policy.mjs';
import { checkAndParseRunConfig, checkRunConfig, describeIssues } from './run-config-check.mjs';
import { slotCacheMib } from './slot-cache-policy.mjs';
import { studioSelection } from './studio-models.mjs';
import { CONTROL_UPDATED, PHASE_TEXT, plainError, UPDATE_WAITING_FOR_LOCK } from './update-messages.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

export const MTP_OFFLINE_NOTE =
  "There is no internet connection, so the draft layer can't be downloaded now. The model starts without it.";

export const DRAFTER_DOWNLOAD_SUMMARY =
  'Downloading a small helper that makes answers faster. This happens once.';

export const ENGINE_NOT_RECOGNISED =
  'PolyStrata didn’t recognise an engine for this computer. The model is downloaded, but it can’t run until the right engine is installed. Open Settings → About.';

const SPLIT_FELL_BACK =
  'The all-cards split engine could not start, so the normal layer split runs.';

const NO_INSTALL =
  'Installing, updating, tuning with calibration or rolling back model files and engines happens from the Terminal (strata install), never while the app runs.';

const COMPONENT_KINDS = ['update-engine', 'update-strata', 'rollback', 'install-engine-file'];
const SUPPORTED_OPERATIONS = new Set([
  'install',
  'load',
  'pictures',
  'benchmark',
  'tune',
  'autotune',
  'recheck',
  'calibrate',
  'update-engine',
  'rollback',
  'install-engine-file',
  'remove',
  'drafter',
  'drafter-decline',
  'restart-models',
]);

const PICTURE_WORDS = new Set(['on', 'off', 'yes', 'no', 'gpu', 'cpu', 'none']);
const KV_FORMATS = ['fp16', 'int8', 'q4_0', 'k8v4'];
const ORDINARY_KV_FAMILIES = ['qwen', 'swift', 'coder', 'unsloth', 'gyro'];
const LOW_RAM_MODES = ['auto', 'resident', 'mmap'];
const ATTENTION_MODES = ['auto', 'standard', 'subquadratic'];
const SUBQUAD_CLSA_GROUPS = ['2', '4'];

const PICTURES_WORDS = {
  download: 'Downloading the picture files (0.9 GB, once)…',
  check: 'Checking the picture files…',
  loading: 'Loading the model…',
  offline: 'No internet connection: the model is loaded without picture reading. Load it again when you are online.',
  disk: 'There is not enough free disk space for the picture files, so the model is loaded without picture reading.',
  failed: 'The picture files could not be downloaded, so the model is loaded without picture reading. Try again later.',
  gone: 'The picture files are missing, so the model is loaded without picture reading.',
};
const PLAIN_PICTURE_CODES = ['offline', 'disk', 'failed', 'checksum', 'unsupported', 'no_reader'];

const INKLING_FAMILY = 'inkling-2-mini';
const INKLING_DISK_PINS = {
  'SQ-20': [
    ['Inkling-2-Mini-SQv2-20.strata', 19374768128],
    ['Inkling-2-Mini-SQ-20.strata', 19346685952],
  ],
  'SQ-15': [['Inkling-2-Mini-SQ-15.strata', 14348316672]],
  'SQ-10': [['Inkling-2-Mini-SQ-10.strata', 10471526400]],
  'GSQ-RCO-IQ3_S': [['Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf', 11425259648]],
  'UD-Q4_K_XL': [
    ['Inkling-2-Mini-UD-Q4_K_XL.gguf', 17629760736],
    ['Inkling-2-Mini-UD-Q4_K_XL.gguf', 17629759456],
  ],
};
const INKLING_VISION_PINS = [
  ['Inkling-2-Mini-Vision-v2.strata', 636551168],
  ['Inkling-2-Mini-Vision.strata', 636526592],
];
const INKLING_DFLASH2_PINS = [551600700, 989975616];

/** Direct GGUF architectures served by strata-poly / maya-nemochonk for local preview fallback. */
const POLY_GGUF_ARCHITECTURES = Object.freeze({
  nemochonk: { family: 'nemochonk', title: 'NemoChonk Nano 95B A7B Preview' },
  'muse-glimmer': { family: 'muse-glimmer', title: 'Muse Glimmer 1.5' },
  muse_glimmer: { family: 'muse-glimmer', title: 'Muse Glimmer 1.5' },
  gemma4: { family: 'gemma4', title: 'Gemma 4' },
  inkling2: { family: 'inkling-2-mini', title: 'Inkling-2-Mini' },
  inkling2_loop: { family: 'inkling-2-mini', title: 'Inkling-2-Mini' },
  qwen35moe: { family: 'ornith122', title: 'Qwen3.6 / Ornith MoE' },
  clover_moe: { family: 'clover', title: 'Clover MoE' },
  'glm5-next': { family: 'glm', title: 'GLM-5 Next' },
  glm5next: { family: 'glm', title: 'GLM-5 Next' },
  glm_moe_dsa: { family: 'glm', title: 'GLM-5 Next' },
  deepseek4: { family: 'deepseek', title: 'DeepSeek v4' },
  deepseek_v2: { family: 'deepseek', title: 'DeepSeek v4' },
  lfm2moe: { family: 'lfm25', title: 'LFM 2.5 MoE' },
  flint: { family: 'flint', title: 'Flint' },
  kolibri1: { family: 'kolibri', title: 'Kolibri' },
  laguna: { family: 'groot', title: 'Laguna' },
  qwen4exp: { family: 'thinkingcap-qwen4', title: 'Qwen4 MoE' },
});

const RESUME_MAX_AGE_MS = 2 * 60 * 60 * 1000;
const READ_TRIES = 4;
const RETRY_MS = 3000;
const DISK_SPACE_TTL_MS = 30000;
const START_WAIT_CEILING = 600;
const MAX_METRICS_REQUESTS = 200;

export function drafterDownloadStart(job, drafts) {
  job.summary = DRAFTER_DOWNLOAD_SUMMARY;
  const gb = Number(drafts?.gb);
  job.details = Number.isFinite(gb) && gb > 0 ? `${gb.toFixed(1)} GB` : undefined;
}

export function drafterProgress(job, emit) {
  return event => {
    if (event.event !== 'progress' || job.state !== 'running') return;
    job.summary = /^downloading/i.test(String(event.step ?? ''))
      ? DRAFTER_DOWNLOAD_SUMMARY
      : event.step;
    job.details = event.total > 1 && event.done < event.total
      ? `${(event.done / 1e9).toFixed(2)} of ${(event.total / 1e9).toFixed(2)} GB`
      : undefined;
    emit();
  };
}

function withoutVisionFlag(args) {
  const list = (Array.isArray(args) ? args : []).map(String);
  const out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--vision') {
      if (i + 1 < list.length && PICTURE_WORDS.has(list[i + 1].toLowerCase())) i++;
      continue;
    }
    out.push(list[i]);
  }
  return out;
}

function safeId(value) {
  return typeof value === 'string' && /^[a-z0-9](?:[a-z0-9_-]|\.(?!\.)){0,254}$/i.test(value);
}

function busy(requestList) {
  return requestList.some(r => ['queued', 'generating'].includes(r.state));
}

function readJson(path, fallback = {}) {
  try {
    return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''));
  } catch {
    return fallback;
  }
}

function writeJsonAtomic(filePath, value, { trailingNewline = false } = {}) {
  const temp = `${filePath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
  const text = JSON.stringify(value, null, 2) + (trailingNewline ? '\n' : '');
  try {
    writeFileSync(temp, text, { mode: 0o600 });
    renameSync(temp, filePath);
  } catch (error) {
    try {
      rmSync(temp, { force: true });
    } catch {
      // Best-effort cleanup of unrenamed temp file.
    }
    throw error;
  }
}

function argString(args, flag) {
  if (!Array.isArray(args)) return undefined;
  const idx = args.indexOf(flag);
  return idx >= 0 && typeof args[idx + 1] === 'string' ? args[idx + 1] : undefined;
}

function hasValidStringArgs(config) {
  for (const list of [config?.args, config?.[USER_KEY]]) {
    if (list !== undefined && (!Array.isArray(list) || list.some(a => typeof a !== 'string'))) {
      return false;
    }
  }
  return true;
}

function raceAbort(signal, promise) {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason ?? new Error('Operation aborted.'));
  return new Promise((resolvePromise, rejectPromise) => {
    const onAbort = () => rejectPromise(signal.reason ?? new Error('Operation aborted.'));
    signal.addEventListener('abort', onAbort, { once: true });
    Promise.resolve(promise).then(
      value => {
        signal.removeEventListener('abort', onAbort);
        resolvePromise(value);
      },
      error => {
        signal.removeEventListener('abort', onAbort);
        rejectPromise(error);
      }
    );
  });
}

function sleep(ms, signal = null) {
  return raceAbort(signal, new Promise(resolvePromise => setTimeout(resolvePromise, ms)));
}

function savedKv(config, model, catalog) {
  const family = catalog?.families?.find(f => (f.sizes ?? []).some(s => s.id === model))?.family;
  if (!ORDINARY_KV_FAMILIES.includes(family) || (config.arch && config.arch !== 'qwen4exp')) {
    return undefined;
  }
  if (!hasValidStringArgs(config)) return undefined;
  const args = mergeUserArgs(config.args, captureUserArgs(config));
  const at = args.lastIndexOf('--kv');
  const value = at < 0 ? undefined : args[at + 1];
  return KV_FORMATS.includes(value) ? value : undefined;
}

export function savedLowRamMode(config) {
  const fallback = LOW_RAM_MODES.includes(config?.ui_low_ram_mode) ? config.ui_low_ram_mode : undefined;
  if (!hasValidStringArgs(config)) return fallback;
  const args = mergeUserArgs(config?.args, captureUserArgs(config ?? {}));
  if (args.includes('--resident-experts')) return 'resident';
  if (args.includes('--mmap-experts')) return 'mmap';
  return fallback;
}

export function applyKvFormat(config, kv) {
  if (!KV_FORMATS.includes(kv)) return config;
  if (isPolyConfig(config) || isNativeStrata(config) || (config?.arch && config.arch !== 'qwen4exp')) {
    return config;
  }
  const next = { ...config };
  next.args = setUserFlag(next.args ?? [], '--kv', kv);
  if (Array.isArray(next.args_written)) {
    next.args_written = setUserFlag(next.args_written, '--kv', kv);
  }
  if (Array.isArray(next[USER_KEY])) {
    const mine = setUserFlag(next[USER_KEY], '--kv', null);
    if (mine.length) next[USER_KEY] = mine;
    else delete next[USER_KEY];
  }
  return next;
}

export function applyLowRamMode(config, mode) {
  const next = { ...config };
  if (mode === null || mode === undefined) {
    delete next.ui_low_ram_mode;
  } else if (LOW_RAM_MODES.includes(mode)) {
    next.ui_low_ram_mode = mode;
  } else {
    return next;
  }

  const strip = list =>
    Array.isArray(list) ? list.filter(a => a !== '--resident-experts' && a !== '--mmap-experts') : list;

  if (Array.isArray(next.args)) next.args = strip(next.args);
  if (Array.isArray(next.args_written)) next.args_written = strip(next.args_written);
  if (Array.isArray(next[USER_KEY])) {
    next[USER_KEY] = strip(next[USER_KEY]);
    if (!next[USER_KEY].length) delete next[USER_KEY];
  }
  if (!isPolyConfig(next) && !isNativeStrata(next) && (mode === 'resident' || mode === 'mmap')) {
    const flag = mode === 'resident' ? '--resident-experts' : '--mmap-experts';
    next.args = [...(next.args ?? []), flag];
    if (Array.isArray(next.args_written)) next.args_written = [...next.args_written, flag];
  }
  return next;
}

function stripAttentionFlags(list) {
  if (!Array.isArray(list)) return list;
  const out = [];
  for (let i = 0; i < list.length; i++) {
    const item = String(list[i]);
    if (item === '--attention') {
      if (i + 1 < list.length && !String(list[i + 1]).startsWith('--')) i++;
      continue;
    }
    if (item.startsWith('--attention=') || item === '--subquad' || item === '--full-attention') {
      continue;
    }
    out.push(list[i]);
  }
  return out;
}

export function savedAttentionMode(config) {
  const fallback = ATTENTION_MODES.includes(config?.attention_mode) ? config.attention_mode : undefined;
  if (!hasValidStringArgs(config)) return fallback;
  const args = mergeUserArgs(config?.args, captureUserArgs(config ?? {}));
  for (let i = args.length - 1; i >= 0; i--) {
    const arg = args[i];
    if (arg === '--attention') {
      const value = args[i + 1];
      if (ATTENTION_MODES.includes(value)) return value;
    } else if (arg.startsWith('--attention=')) {
      const value = arg.slice('--attention='.length);
      if (ATTENTION_MODES.includes(value)) return value;
    } else if (arg === '--subquad') {
      return 'subquadratic';
    } else if (arg === '--full-attention') {
      return 'standard';
    }
  }
  return fallback;
}

export function savedSubquadClsaGroup(config) {
  const direct = config?.subquad_clsa_group != null ? String(config.subquad_clsa_group) : '';
  if (SUBQUAD_CLSA_GROUPS.includes(direct)) return direct;
  const raw = typeof config?.env?.STRATA_SUBQUAD_CLSA === 'string' ? config.env.STRATA_SUBQUAD_CLSA : '';
  if (/\bgroup\s*=\s*4\b/i.test(raw)) return '4';
  return undefined;
}

function syncSubquadClsaEnv(next) {
  const mode = savedAttentionMode(next);
  const group = savedSubquadClsaGroup(next) ?? '2';
  const env = next.env && typeof next.env === 'object' ? { ...next.env } : {};
  if (mode === 'subquadratic' && group === '4') {
    env.STRATA_SUBQUAD_CLSA = 'group=4';
    next.env = env;
  } else if (typeof env.STRATA_SUBQUAD_CLSA === 'string' && /^group\s*=\s*4$/i.test(env.STRATA_SUBQUAD_CLSA.trim())) {
    delete env.STRATA_SUBQUAD_CLSA;
    next.env = env;
  }
}

export function applySubquadClsaGroup(config, group) {
  const next = { ...config };
  const norm = group === null || group === undefined || group === '' ? null : String(group);
  if (norm === null || norm === '2') {
    if (norm === '2') next.subquad_clsa_group = '2';
    else delete next.subquad_clsa_group;
  } else if (SUBQUAD_CLSA_GROUPS.includes(norm)) {
    next.subquad_clsa_group = norm;
  } else {
    return next;
  }
  syncSubquadClsaEnv(next);
  return next;
}

export function applyAttentionMode(config, mode) {
  const next = { ...config };
  if (mode === null || mode === undefined || mode === '') {
    delete next.attention_mode;
  } else if (ATTENTION_MODES.includes(mode)) {
    next.attention_mode = mode;
  } else {
    return next;
  }

  // serve/server.py forwards attention_mode as --attention when --attention is absent from args.
  if (isPolyConfig(next)) {
    if (Array.isArray(next.args)) next.args = stripAttentionFlags(next.args);
    if (Array.isArray(next.args_written)) next.args_written = stripAttentionFlags(next.args_written);
    if (Array.isArray(next[USER_KEY])) {
      next[USER_KEY] = stripAttentionFlags(next[USER_KEY]);
      if (!next[USER_KEY].length) delete next[USER_KEY];
    }
  } else if (isFlashNext(next)) {
    if (mode === 'subquadratic') {
      next.env = { ...(next.env ?? {}), STRATA_KVA: '1' };
    } else if (mode === 'standard' && next.env && typeof next.env === 'object') {
      const env = { ...next.env };
      delete env.STRATA_KVA;
      next.env = env;
    }
  }
  syncSubquadClsaEnv(next);
  return next;
}

function hasExactFile(dir, name, size) {
  try {
    const st = statSync(join(dir, name));
    return st.isFile() && st.size === size && !existsSync(join(dir, `${name}.part`));
  } catch {
    return false;
  }
}

export function markLocalFilesOnDisk(catalog, folder) {
  if (!catalog?.families || !folder) return catalog;
  const candidateDirs = [
    join(folder, INKLING_FAMILY),
    join(folder, 'models', INKLING_FAMILY),
    join(folder, 'Models', INKLING_FAMILY),
  ];
  const inkDir = candidateDirs.find(d => {
    try {
      return statSync(d).isDirectory();
    } catch {
      return false;
    }
  });
  if (!inkDir) return catalog;

  const hasVision = INKLING_VISION_PINS.some(([name, size]) => hasExactFile(inkDir, name, size));
  const hasDflash2 = INKLING_DFLASH2_PINS.some(size => hasExactFile(inkDir, 'dflash2.safetensors', size));

  return {
    ...catalog,
    families: catalog.families.map(family => {
      if (family.family !== INKLING_FAMILY) return family;
      return {
        ...family,
        sizes: (family.sizes ?? []).map(size => {
          if (size.installed || size.files_on_disk !== undefined) return size;
          const pins = INKLING_DISK_PINS[size.model];
          const hit = pins?.find(([name, bytes]) => hasExactFile(inkDir, name, bytes));
          if (!hit) return size;
          const remainingBytes = (hasVision ? 0 : 636551168) + (hasDflash2 ? 0 : 551600700);
          return {
            ...size,
            files_on_disk: true,
            local_files_path: join(inkDir, hit[0]),
            remaining_download_gb: Math.round((remainingBytes / 1e9) * 10) / 10,
          };
        }),
      };
    }),
  };
}

function inspectDirectPolyGguf(targetPath) {
  try {
    const inspected = inspectLocalModel(targetPath);
    return {
      architecture: inspected?.variant?.local?.architecture,
      layerCount: inspected?.variant?.layerCount,
      contextLength: inspected?.variant?.local?.contextLength,
      path: inspected?.variant?.local?.path,
      fileCount: inspected?.variant?.local?.files?.length ?? 1,
      totalBytes: inspected?.variant?.source?.bytes ?? 0,
      name: inspected?.variant?.name,
    };
  } catch {
    // Fall back to direct GGUF header inspection for strata-poly architectures
    // that local-models.mjs has not whitelisted yet.
  }

  const resolved = realpathSync(targetPath);
  if (extname(resolved).toLowerCase() !== '.gguf' || !statSync(resolved).isFile()) {
    throw new Error('Select a valid .gguf model file.');
  }
  accessSync(resolved, constants.R_OK);

  let headFile = resolved;
  let head = readGGUF(headFile);
  const splitMatch = basename(headFile).match(/^(.*)-(\d{5})-of-(\d{5})\.gguf$/i);
  const declaredCount = head.metadata['split.count'] ?? 1;
  if (declaredCount > 1 || splitMatch) {
    if (!splitMatch || Number(splitMatch[3]) !== declaredCount) {
      throw new Error('Split GGUF filenames must match split.count metadata.');
    }
    headFile = join(dirname(headFile), `${splitMatch[1]}-00001-of-${splitMatch[3]}.gguf`);
    head = readGGUF(headFile);
  }

  const meta = head.metadata;
  const arch = meta['general.architecture'];
  if (!arch || !Object.hasOwn(POLY_GGUF_ARCHITECTURES, arch)) {
    throw new Error('Unsupported GGUF architecture.');
  }
  if (meta['general.type'] && meta['general.type'] !== 'model') {
    throw new Error('Auxiliary or adapter GGUF cannot be imported as a model.');
  }
  if (!meta['tokenizer.ggml.model'] || !meta['tokenizer.ggml.tokens']?.count) {
    throw new Error('GGUF is missing tokenizer metadata.');
  }
  if (!Number.isInteger(declaredCount) || declaredCount < 1 || declaredCount > 256) {
    throw new Error('Invalid GGUF shard count.');
  }

  let totalBytes = 0;
  let totalTensors = 0;
  for (let i = 0; i < declaredCount; i++) {
    const shardPath = declaredCount === 1
      ? headFile
      : join(dirname(headFile), `${splitMatch[1]}-${String(i + 1).padStart(5, '0')}-of-${splitMatch[3]}.gguf`);
    const info = i === 0 ? head : readGGUF(shardPath);
    if (
      declaredCount > 1 &&
      (info.metadata['split.no'] !== i ||
        info.metadata['split.count'] !== declaredCount ||
        info.metadata['split.tensors.count'] !== meta['split.tensors.count'])
    ) {
      throw new Error('Mismatched GGUF shard set.');
    }
    if (info.metadata['general.architecture'] && info.metadata['general.architecture'] !== arch) {
      throw new Error('Inconsistent GGUF shard architectures.');
    }
    totalBytes += info.size;
    totalTensors += info.tensorCount;
  }
  if (totalTensors < 1 || (declaredCount > 1 && totalTensors !== meta['split.tensors.count'])) {
    throw new Error('Incomplete GGUF tensors.');
  }

  const cleanName = String(meta['general.name'] ?? '')
    .replace(/[\x00-\x1f\x7f]/g, ' ')
    .trim()
    .slice(0, 160);
  const fallbackName = basename(headFile)
    .replace(/-00001-of-\d{5}/, '')
    .replace(/\.gguf$/i, '');

  return {
    architecture: arch,
    layerCount: Number.isInteger(meta[`${arch}.block_count`]) ? meta[`${arch}.block_count`] : 1,
    contextLength: Number.isInteger(meta[`${arch}.context_length`]) ? meta[`${arch}.context_length`] : 32768,
    path: realpathSync(headFile),
    fileCount: declaredCount,
    totalBytes,
    name: cleanName || fallbackName,
  };
}

function appProgramNewerThan(startedAt) {
  try {
    const startedMs = Date.parse(startedAt);
    if (!Number.isFinite(startedMs)) return false;
    const installDir = dirname(ROOT);
    const exe = join(installDir, process.platform === 'win32' ? 'strata-desktop.exe' : 'strata-desktop');
    const times = [];
    for (const file of [exe, join(installDir, 'uninstall.exe')]) {
      if (existsSync(file)) {
        const st = statSync(file);
        times.push(st.mtimeMs, st.ctimeMs);
      }
    }
    return times.some(ms => ms > startedMs);
  } catch {
    return false;
  }
}

function restoreSavedJob(job, currentAppVersion) {
  const closedDuringAppUpdate =
    job.state === 'running' || (job.state === 'cancelled' && typeof job.appUpdateFrom === 'string');

  if (closedDuringAppUpdate && job.kind === 'update-strata') {
    const updatedVersion =
      typeof job.appUpdateFrom === 'string'
        ? Boolean(currentAppVersion) && currentAppVersion !== job.appUpdateFrom
        : appProgramNewerThan(job.startedAt);

    if (updatedVersion) {
      return {
        ...job,
        state: 'done',
        error: null,
        summary: `PolyStrata is updated to ${currentAppVersion}.`,
        finishedAt: new Date().toISOString(),
      };
    }

    if (typeof job.appUpdateFrom === 'string' && currentAppVersion && currentAppVersion === job.appUpdateFrom) {
      return {
        ...job,
        state: 'error',
        error: `The update to ${job.appUpdateTo ?? 'the new version'} did not finish: the app closed for the installer, but the old version ${job.appUpdateFrom} started again. Try Update again, or download the installer from the PolyStrata release page (https://github.com/Niko1221/Strata/releases/latest).`,
        summary: 'The app update did not finish',
        finishedAt: new Date().toISOString(),
      };
    }
  }

  if (job.state === 'running') {
    return {
      ...job,
      state: 'error',
      error: 'The host restarted before completion. Check diagnostics, then retry; completed files are kept.',
      summary: 'Interrupted operation',
    };
  }

  return { ...job };
}

export function createNativeControl({
  directory,
  requests = () => [],
  changed = () => {},
  spawnProcess = spawn,
  fetcher = fetch,
  modelsDirectory,
  nativeDataDirectory = value => value,
  beforeLoad = async () => {},
  hardwareProbe = () => [],
  control = null,
  ready = null,
  lockWaitMs = 60000,
  lockPollMs = 2000,
  mcpIdleMs = Number(process.env.STRATA_MCP_IDLE_MS ?? 60000),
  statfsImpl = statfsSync,
  defaultRepo = process.env.STRATA_NATIVE_REPO ?? resolve(ROOT, '../../Strata'),
} = {}) {
  mkdirSync(directory, { recursive: true });
  const settingsPath = join(directory, 'native-host.json');
  const resumePath = join(directory, 'update-resume.json');
  const packaged = Boolean(control);

  const polyBridge = createPolyBridge(() => installRoot(), { log: text => console.warn(text) });
  let polyInstall = false;
  let preferences = readJson(settingsPath, { repo: defaultRepo });

  function savePreferences(patch = {}, { remove = [] } = {}) {
    const next = { ...preferences, ...patch };
    for (const key of remove) delete next[key];
    writeJsonAtomic(settingsPath, next);
    preferences = next;
    return preferences;
  }

  function offloadBudget() {
    const totalMiB = os.totalmem() / 2 ** 20;
    const maxMiB = Math.floor(totalMiB * 0.9);
    const saved = preferences.offloadBudgetMiB;
    return {
      maxMiB,
      defaultMiB: Math.floor(totalMiB * 0.4),
      mib: Number.isSafeInteger(saved) && saved > 0 ? Math.min(saved, maxMiB) : null,
    };
  }

  function saveOffloadBudget(mib) {
    if (mib !== null && (!Number.isSafeInteger(mib) || mib < 1 || mib > offloadBudget().maxMiB)) {
      throw new Error('Offload RAM limit reached.');
    }
    savePreferences({ offloadBudgetMiB: mib });
    emit();
    return offloadBudget();
  }

  function inferencePower() {
    const mode = preferences.inferencePower;
    return { mode: validPowerMode(mode) ? mode : 'maximum' };
  }

  function saveInferencePower(mode) {
    if (!validPowerMode(mode)) throw new Error('Invalid inference power mode.');
    savePreferences({ inferencePower: mode });
    return inferencePower();
  }

  function ramReserve() {
    const value = preferences.ramReserveGiB;
    return { gib: validRamReserve(value) ? value : null };
  }

  function saveRamReserve(gib) {
    if (gib !== null && !validRamReserve(gib)) {
      throw new Error('Enter a whole number of GiB above zero, or choose Automatic.');
    }
    savePreferences({ ramReserveGiB: gib });
    return ramReserve();
  }

  function loraState() {
    const dataDir =
      preferences.downloadDirectory ?? (modelsDirectory ? modelsDirectory() : snapshot.installed?.data_folder);
    const defaultFolder = defaultLoraFolder(dataDir);
    const custom =
      typeof preferences.loraFolder === 'string' && preferences.loraFolder.trim()
        ? preferences.loraFolder.trim()
        : null;
    const scanned = scanLoraFolder(custom ?? defaultFolder);
    return {
      ...scanned,
      flashNextDefault: flashNextDefault(scanned.adapters, snapshot.hardware),
      defaultFolder,
      customized: Boolean(custom),
    };
  }

  function effectiveLora(config) {
    const saved = loraConfigOf(config);
    if (autoFlashNextLora(config, snapshot.hardware)) {
      saved.adapter = loraState().flashNextDefault;
    }
    return saved;
  }

  function saveLoraFolder(folder) {
    if (folder === null || folder === undefined || String(folder).trim() === '') {
      savePreferences({}, { remove: ['loraFolder'] });
    } else {
      savePreferences({ loraFolder: validateLoraFolder(String(folder)) });
    }
    emit();
    return loraState();
  }

  // Defaults to 18500+ and avoids probing 8080 so local dev servers do not collide.
  function modelPort() {
    const value = preferences.modelPort;
    return {
      port: validModelPort(value) ? value : null,
      defaultPort: 18500,
      activePorts: [...instances.values()].map(i => i.port).filter(Number.isInteger),
    };
  }

  function saveModelPort(port) {
    if (port !== null && !validModelPort(port)) {
      throw new Error('Choose a port between 1024 and 65535, or leave it empty for automatic.');
    }
    savePreferences({ modelPort: port });
    disconnect();
    return modelPort();
  }

  function promptCacheSpread() {
    const custom = typeof preferences.promptCacheSpread === 'boolean';
    return {
      enabled: custom ? preferences.promptCacheSpread : packaged,
      customized: custom,
    };
  }

  function savePromptCacheSpread(enabled) {
    if (enabled !== null && typeof enabled !== 'boolean') {
      throw new Error('Choose on, off, or default.');
    }
    if (enabled === null) {
      savePreferences({}, { remove: ['promptCacheSpread'] });
    } else {
      savePreferences({ promptCacheSpread: enabled });
    }
    return promptCacheSpread();
  }

  let autoLoadTriggered = false;
  let updateResumeTriggered = false;

  function normalizeLoadArgs(args, port) {
    if (!args?.model) return null;
    return {
      model: String(args.model),
      ...(args.context !== undefined ? { context: args.context } : {}),
      ...(args.kv !== undefined ? { kv: args.kv } : {}),
      ...(args.lowRam !== undefined ? { lowRam: args.lowRam } : {}),
      ...(Array.isArray(args.gpus) ? { gpus: [...args.gpus] } : {}),
      ...(args.gpusFromRecommendation !== undefined
        ? { gpusFromRecommendation: args.gpusFromRecommendation }
        : {}),
      ...(args.gpuRoles && typeof args.gpuRoles === 'object'
        ? { gpuRoles: structuredClone(args.gpuRoles) }
        : {}),
      ...(Array.isArray(args.layerSplit) ? { layerSplit: [...args.layerSplit] } : {}),
      ...(args.vision !== undefined ? { vision: args.vision } : {}),
      ...(args.resourceProfile !== undefined ? { resourceProfile: args.resourceProfile } : {}),
      ...(args.values && typeof args.values === 'object'
        ? { values: structuredClone(args.values) }
        : {}),
      ...(Number.isInteger(port) ? { port } : {}),
    };
  }

  function captureResumeSnapshot() {
    const live = [...instances.values()].filter(i => i.status === 'ready' || i.status === 'loading');
    if (!live.length) return null;
    const list = live
      .map(
        i =>
          i.loadArgs ??
          normalizeLoadArgs(
            {
              model: i.model,
              resourceProfile: i.resourceProfile ?? undefined,
              vision: i.vision ? 'yes' : 'no',
              gpus: i.gpus?.length ? i.gpus : undefined,
            },
            i.port
          )
      )
      .filter(Boolean);
    if (!list.length) return null;
    return {
      version: 1,
      createdAt: new Date().toISOString(),
      defaultModel: instances.get(defaultId)?.model ?? list[0].model,
      instances: list,
    };
  }

  function writeUpdateResume() {
    const snap = captureResumeSnapshot();
    if (!snap) {
      try {
        rmSync(resumePath, { force: true });
      } catch {
        // Ignore missing resume file.
      }
      return null;
    }
    try {
      writeJsonAtomic(resumePath, snap);
    } catch {
      // Return snapshot in memory even if disk write failed.
    }
    return snap;
  }

  function consumeUpdateResume() {
    if (!existsSync(resumePath)) return null;
    const snap = readJson(resumePath, null);
    try {
      rmSync(resumePath, { force: true });
    } catch {
      // Best-effort removal.
    }
    if (!snap || !Array.isArray(snap.instances) || !snap.instances.length) return null;
    const age = Date.now() - Date.parse(String(snap.createdAt ?? ''));
    if (!Number.isFinite(age) || age < 0 || age > RESUME_MAX_AGE_MS) return null;
    return snap;
  }

  async function reloadFromResumeSnapshot(snap) {
    if (!snap?.instances?.length) return;
    for (let idx = 0; idx < snap.instances.length; idx++) {
      const entry = snap.instances[idx];
      if (!entry?.model || closing) break;
      const installed = snapshot.installed?.models?.find(m => m.model === entry.model && m.ready);
      if (!installed || engineRefusal(snapshot.catalog, entry.model, snapshot.engineInfo)) continue;
      try {
        const job = operation('load', { ...entry, multiple: idx > 0 });
        const deadline = Date.now() + 600000;
        while (Date.now() < deadline && !closing) {
          const cur = jobs.get(job.id);
          if (!cur || cur.state !== 'running') break;
          await sleep(400);
        }
      } catch (error) {
        updateLog(`post-update model resume skipped ${entry.model}: ${String(error?.message ?? error).slice(0, 200)}`);
      }
    }
    if (snap.defaultModel) {
      const match = [...instances.values()].find(i => i.model === snap.defaultModel && i.status === 'ready');
      if (match) {
        defaultId = match.id;
        emit();
      }
    }
  }

  function autoLoad() {
    return {
      enabled: preferences.autoLoadLastModel === true,
      lastLoaded: preferences.lastLoaded ?? null,
    };
  }

  function saveAutoLoad(enabled) {
    if (typeof enabled !== 'boolean') throw new Error('Choose on or off.');
    savePreferences({ autoLoadLastModel: enabled });
    return autoLoad();
  }

  function noteLastLoaded(args) {
    if (!args?.model) return;
    const lastLoaded = {
      model: String(args.model),
      ...(args.resourceProfile ? { resourceProfile: String(args.resourceProfile) } : {}),
      ...(args.vision ? { vision: String(args.vision) } : {}),
    };
    try {
      savePreferences({ lastLoaded });
    } catch {
      // Non-fatal persistence failure.
    }
  }

  let child = null;
  let seq = 0;
  let buffer = '';
  let definitions = [];
  let refreshing = null;
  let lastRead = 0;
  let connecting = null;
  let installStart = null;
  let everRead = false;
  let failedReads = 0;
  let packagedInstall = null;
  let defaultId = null;
  let timer = null;
  let closing = false;
  let polling = false;
  let stoppedForUpdate = null;
  let hubTransfer = null;
  let mcpIdleTimer = null;

  const pending = new Map();
  const instances = new Map();
  const processes = new Map();
  const jobs = new Map();
  const loading = new Map();
  const logs = [];

  let snapshot = {
    available: false,
    repo: preferences.repo,
    summary: 'Connect a local PolyStrata installation.',
    catalog: null,
    installed: null,
    hardware: null,
    error: null,
  };

  const thisAppVersion = () => process.env.STRATA_APP_VERSION || null;
  const savedJobs = readJson(join(directory, 'native-jobs.json'), []);
  for (const saved of (Array.isArray(savedJobs) ? savedJobs : []).slice(-12)) {
    jobs.set(saved.id, restoreSavedJob(saved, thisAppVersion()));
  }

  const autotuner = createAutoTune({
    spawnProcess,
    workDir: join(directory, 'native-tune'),
    launcher: () => {
      if (packaged) {
        return {
          command: control.control.python,
          prefix: [control.control.cli],
          cwd: control.control.dir,
          env: controlEnvironment(control.control),
        };
      }
      const py = python();
      return {
        command: py.command,
        prefix: [...py.args, join(repo(), 'strata.py')],
        cwd: repo(),
        env: {
          ...process.env,
          PYTHONUNBUFFERED: '1',
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
        },
      };
    },
  });

  const defaultInstall = () =>
    process.env.STRATA_INSTALL_DIR
      ? resolve(process.env.STRATA_INSTALL_DIR)
      : join(dirname(componentsDirectory()), 'install');

  const updateLog = line => {
    try {
      console.log(`update · ${line}`);
    } catch {
      // Ignore console write errors.
    }
  };

  const jobStore = createJobStore(join(directory, 'native-jobs.json'));
  const hubLibrary = hubReceipts(directory);

  function emit() {
    const value = state();
    jobStore.save(value.jobs);
    changed(value);
  }

  function append(instanceId, line) {
    logs.push({
      at: new Date().toISOString(),
      instanceId,
      line: String(line).slice(0, 2000),
    });
    if (logs.length > 400) logs.shift();
  }

  const diskSpaceCache = new Map();

  function invalidateDiskSpace() {
    diskSpaceCache.clear();
  }

  function diskSpace(path) {
    if (!path) return null;
    const now = Date.now();
    const hit = diskSpaceCache.get(path);
    if (hit && now - hit.at < DISK_SPACE_TTL_MS) return hit.value;
    try {
      const st = statfsImpl(path);
      const value = {
        free: Number(st.bavail) * Number(st.bsize),
        total: Number(st.blocks) * Number(st.bsize),
      };
      diskSpaceCache.set(path, { at: now, value });
      if (diskSpaceCache.size > 16) {
        diskSpaceCache.delete(diskSpaceCache.keys().next().value);
      }
      return value;
    } catch {
      return null;
    }
  }

  let dflash2Served = null;
  let dflash2Support = null;
  let dflash2Selq4 = false;
  let dflash2Split = false;

  function probeDrafting() {
    if (!packaged || dflash2Served !== null || typeof control.draftingPlan !== 'function') return;
    dflash2Served = false;
    control
      .draftingPlan({ mode: 'auto' })
      .then(planResult => {
        dflash2Served = planResult.serves === true;
        dflash2Support =
          planResult.serves === true && planResult.support && planResult.support_line
            ? { level: planResult.support, line: planResult.support_line }
            : null;
        dflash2Selq4 = planResult.serves === true && planResult.selq4 === true;
        dflash2Split = planResult.split === true;
        emit();
      })
      .catch(() => {});
  }

  let sourceCache = { path: '', time: -1, fields: null, responses: false };

  function computeFields(source) {
    return NATIVE_FIELDS.map(field => ({
      ...field,
      supported:
        APP_OWNED_FIELDS.includes(field.id) ||
        field.id.startsWith('vision_') ||
        field.id.startsWith('mcp_') ||
        field.id === 'vram_reserve_mib' ||
        field.id === 'prompt_cache_spread' ||
        source.includes(field.id),
    }));
  }

  function sourceMeta() {
    try {
      const path = join(packaged ? control.control.dir : repo(), 'serve/server.py');
      const time = statSync(path).mtimeMs;
      if (sourceCache.path === path && sourceCache.time === time && sourceCache.fields) {
        return sourceCache;
      }
      const text = readFileSync(path, 'utf8');
      sourceCache = {
        path,
        time,
        fields: computeFields(text),
        responses: text.includes('/v1/responses'),
      };
      return sourceCache;
    } catch {
      return { path: '', time: -1, fields: computeFields(''), responses: false };
    }
  }

  function nativeFields() {
    return sourceMeta().fields.map(field => ({ ...field }));
  }

  function state() {
    const checking = !everRead && failedReads < READ_TRIES;
    const folder =
      preferences.downloadDirectory ?? (modelsDirectory ? modelsDirectory() : snapshot.installed?.data_folder);
    const space = folder ? diskSpace(folder) : null;
    const meta = sourceMeta();

    const publicInstances = [...instances.values()].map(
      ({
        key,
        configPath,
        fingerprint,
        mcpServers,
        loadArgs,
        lastFullRequestsTotal,
        lastMcp,
        pollTicks,
        ...instance
      }) => structuredClone(instance)
    );

    const recentJobs = [...jobs.values()]
      .slice(-12)
      .map(({ process: _proc, abort: _abort, engineAbort: _eAbort, rawResult: _raw, ...job }) =>
        job.state === 'cancelling' ? { ...job, state: 'running', summary: 'Stopping…' } : job
      );

    return {
      ...snapshot,
      checking,
      lastLoadedModel: preferences.lastLoaded?.model ?? null,
      hubTransfer: hubTransfer?.state(),
      offloadBudget: offloadBudget(),
      ramReserveGiB: ramReserve().gib,
      lora: loraState(),
      downloadDirectory: folder,
      downloadFreeBytes: space?.free ?? null,
      downloadTotalBytes: space?.total ?? null,
      fields: meta.fields.map(f => ({ ...f })),
      instances: publicInstances,
      defaultId,
      stoppedForUpdate: stoppedForUpdate
        ? {
            updated: stoppedForUpdate.updated,
            at: stoppedForUpdate.at,
            models: stoppedForUpdate.instances.map(i => ({ id: i.id, label: i.label })),
          }
        : null,
      jobs: recentJobs,
      capabilities: {
        responses: meta.responses,
        updates: Boolean(snapshot.available),
        rollback: previousEngine(),
        componentUpdates: packaged && typeof control.update === 'function',
        calibration: packaged
          ? false
          : (snapshot.hardware?.gpus?.some(g => /nvidia/i.test(g.name ?? '')) ?? false),
        flashNextLoop: flashNextLoopReady(snapshot.hardware),
        qwen4Dflash2: qwen4Dflash2Ready(snapshot.hardware),
        qwen4Dflash2Loop: qwen4Dflash2Ready(snapshot.hardware) && qwen4LoopPackageReady(),
        ggufLora: true,
        dflash2: dflash2Served === true,
        dflash2Support,
        dflash2Selq4,
        dflash2Split,
      },
    };
  }

  function modelArena(id) {
    const size = (snapshot.catalog?.families ?? [])
      .flatMap(f => f.sizes ?? [])
      .find(s => s.id === id);
    return {
      arenaGb: size?.experts_gb,
      engineVersion: snapshot.engine?.version ?? snapshot.installed?.engine?.version ?? null,
    };
  }

  function exitCodeText(code) {
    const num = Number(code);
    if (!Number.isFinite(num) || num === 0) return '';
    const unsigned = num < 0 ? num + 2 ** 32 : num;
    return unsigned >= 0x80000000
      ? `exit code 0x${unsigned.toString(16).toUpperCase().padStart(8, '0')}`
      : `exit code ${unsigned}`;
  }

  function humanStartError(error) {
    const text = String(error?.message ?? error);
    const tail = error?.output?.log_tail;
    const code = exitCodeText(error?.output?.engine_exit_code);
    const head = code && !text.includes(code) ? `${text} (${code})` : text;
    return tail && !head.includes(tail) ? `${head}: ${tail}` : head;
  }

  // Re-point run-config paths that referenced a previous AppImage / moved Control directory.
  function repairControlPaths(dir) {
    if (!packaged || !dir || !existsSync(dir)) return;
    let names = [];
    try {
      names = readdirSync(dir).filter(n => /^strata-[a-z0-9_.-]+\.json$/i.test(n));
    } catch {
      return;
    }
    const currentControlDir = control.control.dir;
    const insideControlPattern = /^(.+?[\/\\]control)(?=[\/\\]|$)(.*)$/i;
    const fixPath = value => {
      if (typeof value !== 'string') return value;
      const match = value.match(insideControlPattern);
      if (
        !match ||
        existsSync(value) ||
        resolve(match[1]).toLowerCase() === resolve(currentControlDir).toLowerCase()
      ) {
        return value;
      }
      const candidate = join(currentControlDir, match[2]);
      return existsSync(candidate) ? candidate : value;
    };

    for (const name of names) {
      const configPath = join(dir, name);
      const config = readJson(configPath, null);
      if (!config || typeof config !== 'object') continue;
      const next = {
        ...config,
        ...(config.cwd !== undefined ? { cwd: fixPath(config.cwd) } : {}),
        ...(Array.isArray(config.args) ? { args: config.args.map(fixPath) } : {}),
      };
      if (JSON.stringify(next) !== JSON.stringify(config)) {
        try {
          writeModelConfig(configPath, next);
        } catch {
          // Read-only directory: load surfaces any error later.
        }
      }
    }
  }

  function repairAllControlPaths() {
    try {
      for (const dir of [preferences.installDir, packagedInstall, installRoot()]) {
        repairControlPaths(dir);
      }
    } catch {
      // Subsequent read reports invalid directory state.
    }
  }

  function hubReferenced(dir) {
    const root = repo();
    const marker = JSON.stringify(dir).slice(1, -1);
    return readdirSync(root).some(
      name =>
        /^strata-.*\.json$/i.test(name) &&
        JSON.stringify(readJson(join(root, name)) ?? {}).includes(marker)
    );
  }

  function holderDirectory(path, childFolder, expectedBasename) {
    if (!path) return undefined;
    if (basename(dirname(path)).toLowerCase() !== childFolder) return undefined;
    if (expectedBasename && basename(path).toLowerCase() !== expectedBasename) return undefined;
    return dirname(dirname(path));
  }

  function buildInstalledEntry(entry, info, catalog, hardware) {
    const cfg = /^strata-[a-z0-9_.-]+\.json$/i.test(entry.config ?? '')
      ? readJson(entry.configPath ?? join(repo(), entry.config))
      : {};
    const nativeFile = argString(cfg.args, '--native') ?? null;
    const dataFolder =
      typeof nativeFile === 'string' && basename(dirname(dirname(nativeFile))) === 'models'
        ? dirname(dirname(dirname(nativeFile)))
        : info.data_folder;

    const runDataFolder =
      holderDirectory(argString(cfg.args, '--pack'), 'packs') ??
      holderDirectory(argString(cfg.args, '--mtp'), 'mtp', 'rt');

    let ownGgufDir;
    if (typeof cfg.own_gguf_dir === 'string' && cfg.own_gguf_dir && existsSync(cfg.own_gguf_dir)) {
      ownGgufDir = cfg.own_gguf_dir;
    } else if (
      typeof nativeFile === 'string' &&
      basename(dirname(dirname(nativeFile))) !== 'models' &&
      basename(dirname(dirname(nativeFile))) !== 'prepared' &&
      existsSync(nativeFile)
    ) {
      ownGgufDir = dirname(nativeFile);
    }

    const ownGgufFiles =
      cfg.own_gguf_files && typeof cfg.own_gguf_files === 'object' && !Array.isArray(cfg.own_gguf_files)
        ? cfg.own_gguf_files
        : undefined;

    const hasNativeVisionShard = Boolean(
      hy4VisionShard(cfg) || inklingVisionShard(cfg) || ling32VisionShard(cfg)
    );
    const visionPrepared = (Boolean(cfg.vision) || hasNativeVisionShard) && entry.picturesMissing !== true;
    const loraCfg = loraConfigOf(cfg);
    const isMuse = cfg.arch === 'muse-glimmer' || cfg.arch === 'muse_glimmer';
    const isNemo = nemoK(cfg);

    let polyDraftStatus;
    if (isMuse) polyDraftStatus = museDflashReady();
    else if (isNemo) polyDraftStatus = nemoHeadReady(cfg);
    else if (isPolyConfig(cfg)) polyDraftStatus = polyDraftReady(cfg);

    let draftLayerEnabled;
    if (isLing32(cfg)) {
      draftLayerEnabled = cfg.mtp === true || (cfg.mtp !== false && Boolean(cfg[LING32_MTP_KEY]));
    } else if (isQwen4(cfg)) {
      draftLayerEnabled = cfg.mtp === true || (cfg.mtp !== false && Boolean(cfg[QWEN4_MTP_KEY]));
    } else {
      draftLayerEnabled = cfg.mtp !== false;
    }

    let lingMtpValue;
    if (isLing32(cfg)) lingMtpValue = ling32MtpChoice(cfg);
    else if (isQwen4(cfg)) lingMtpValue = qwen4MtpChoice(cfg);

    const runningInstance = [...instances.values()].find(
      i => i.model === entry.model && i.status === 'ready'
    );
    const visionEnabled =
      cfg.ui_vision_enabled ?? (runningInstance ? Boolean(runningInstance.vision) : undefined);

    const customBytes =
      entry.custom === true && Number.isFinite(entry.custom_bytes) ? entry.custom_bytes : undefined;
    const unmigratedNemo =
      isUnmigratedNemoK(cfg) && cfg.drafting === 'off' && cfg.mtp === false;

    return {
      ...entry,
      modelLimit: modelLimit(cfg),
      contextWindow: contextWindow(cfg),
      engramBytes: engramBytes(cfg),
      contextMode: contextMode(cfg),
      engramMode: engramMode(cfg, hardware),
      engramChoices: engramChoices(cfg, hardware),
      hubManaged: Boolean(entry.model) && hubLibrary.has(entry.model),
      flashLoop: cfg.flash_loop ?? 'off',
      loraAdapter: loraCfg.adapter,
      loraScale: loraCfg.scale,
      autoFlashNextLora: autoFlashNextLora(cfg, hardware),
      ramReserveGiB: isQwen4(cfg) ? qwen4ConfigRamReserve(cfg) : null,
      vramReserveMiB: reserveChoice({ ...cfg, [USER_KEY]: captureUserArgs(cfg) }, hardware).asked,
      ...(packaged ? { kv: savedKv(cfg, entry.model, catalog) } : {}),
      ownGgufDir,
      ownGgufFiles,
      runDataFolder,
      diskGb: entry.diskGb ?? entry.disk_gb ?? (customBytes !== undefined ? customBytes / 1024 ** 3 : undefined),
      diskBytes: entry.diskBytes ?? entry.disk_bytes ?? customBytes,
      sharedBytes: entry.sharedBytes ?? entry.shared_bytes,
      removableGb: entry.removableGb ?? entry.removable_gb,
      dataFolder,
      contextChosen: cfg.ui_context_chosen === true,
      visionPrepared,
      images: visionPrepared ? 'yes' : 'off',
      nemoK: isNemo,
      museDflash: isMuse,
      polyDraftReady: polyDraftStatus,
      draftLayer: unmigratedNemo ? true : draftLayerEnabled,
      lingMtp: lingMtpValue,
      lingSkip: isLing32(cfg) ? ling32SkipChoice(cfg) : undefined,
      q4Loop: isQwen4(cfg) ? qwen4LoopChoice(cfg) : undefined,
      drafting: unmigratedNemo ? 'auto' : (cfg.drafting ?? (cfg.mtp === false ? 'off' : 'auto')),
      gpuRoles:
        cfg.gpu_roles && typeof cfg.gpu_roles === 'object' && !Array.isArray(cfg.gpu_roles)
          ? { ...cfg.gpu_roles }
          : undefined,
      visionChosen: cfg.ui_vision_chosen === true,
      visionEnabled,
      visionDevice: cfg.ui_vision_device,
      resourceProfile: cfg.ui_resource_profile,
      lowRamMode: savedLowRamMode(cfg),
      attentionMode: savedAttentionMode(cfg),
      subquadClsaGroup: savedSubquadClsaGroup(cfg),
    };
  }

  function installedInfo(info, catalog, hardware) {
    if (!info) return info;
    return {
      ...info,
      models: (info.models ?? []).map(entry => buildInstalledEntry(entry, info, catalog, hardware)),
    };
  }

  function installRoot() {
    if (preferences.installDir && existsSync(preferences.installDir)) {
      return realpathSync(preferences.installDir);
    }
    const target = defaultInstall();
    mkdirSync(target, { recursive: true });
    return realpathSync(target);
  }

  function controlSettingsFile() {
    return process.env.STRATA_SETTINGS_FILE || join(dirname(componentsDirectory()), 'app-settings.json');
  }

  function shareDataFolder() {
    if (!packaged) return;
    try {
      let at = 0;
      if (preferences.downloadDirectory) {
        try {
          at = statSync(settingsPath).mtimeMs / 1000;
        } catch {
          // Settings file not written yet.
        }
      }
      const found = syncDataFolder({
        appFile: controlSettingsFile(),
        terminalFile: terminalSettingsFile(),
        app: preferences.downloadDirectory ? { folder: preferences.downloadDirectory, at } : null,
      });
      if (found.from === 'terminal' && found.folder && found.folder !== preferences.downloadDirectory) {
        savePreferences({ downloadDirectory: found.folder });
      }
    } catch {
      // Convenience sync between CLI and app; never block startup.
    }
  }

  function repo() {
    if (packaged) return installRoot();
    let path = realpathSync(preferences.repo);
    if (existsSync(join(path, 'terminal', 'setup.py'))) {
      path = join(path, 'terminal');
    }
    if (
      !existsSync(join(path, 'setup.py')) ||
      !existsSync(join(path, 'tools/strata_mcp.py')) ||
      !existsSync(join(path, 'serve/server.py'))
    ) {
      throw new Error('Choose the PolyStrata repository folder containing setup.py and tools/strata_mcp.py.');
    }
    return path;
  }

  function python() {
    return resolvePython({ repo: preferences.repo });
  }

  function clearMcpIdle() {
    if (mcpIdleTimer) {
      clearTimeout(mcpIdleTimer);
      mcpIdleTimer = null;
    }
  }

  function touchMcpIdle() {
    clearMcpIdle();
    if (!child || closing || !(mcpIdleMs > 0)) return;
    mcpIdleTimer = setTimeout(() => {
      mcpIdleTimer = null;
      const installRunning =
        Boolean(installStart) || [...jobs.values()].some(j => j.kind === 'install' && j.state === 'running');
      if (pending.size === 0 && !connecting && !installRunning) {
        disconnect();
      } else if (child && !closing) {
        touchMcpIdle();
      }
    }, mcpIdleMs);
    mcpIdleTimer.unref?.();
  }

  function send(method, params, timeout = 30000) {
    clearMcpIdle();
    return new Promise((resolvePromise, rejectPromise) => {
      const id = ++seq;
      const alarm = setTimeout(() => {
        pending.delete(id);
        touchMcpIdle();
        rejectPromise(new Error('The native engine did not respond in time. Check engine logs.'));
      }, timeout);
      alarm.unref?.();
      pending.set(id, { resolve: resolvePromise, reject: rejectPromise, alarm });
      child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
    });
  }

  function disconnect() {
    clearMcpIdle();
    child?.kill();
    child = null;
    definitions = [];
    for (const req of pending.values()) {
      clearTimeout(req.alarm);
      req.reject(new Error('Native control connection closed.'));
    }
    pending.clear();
  }

  async function connect() {
    if (closing) throw new Error('The host is shutting down.');
    if (child && definitions.length) {
      touchMcpIdle();
      return;
    }
    if (!connecting) {
      connecting = startClient().finally(() => {
        connecting = null;
      });
    }
    return connecting;
  }

  async function startClient() {
    const folder = repo();
    buffer = '';
    const py0 = packaged ? { command: control.control.python, args: [] } : python();
    const script = packaged ? join(control.control.dir, 'tools/strata_mcp.py') : join(folder, 'tools/strata_mcp.py');
    const configuredPort = modelPort().port;
    const portEnv = {
      ...(configuredPort ? { STRATA_MODEL_PORT: String(configuredPort) } : {}),
      ...(configuredPort !== 8080 ? { STRATA_NO_DEFAULT_PORT: '1' } : {}),
    };
    const modelsDir = currentModelsFolder();
    const modelsEnv = modelsDir ? { STRATA_MODELS_DIR: modelsDir } : {};
    const baseEnv = packaged
      ? installerEnvironment(control.control, { installDir: folder, modelPort: configuredPort })
      : {
          ...process.env,
          PYTHONUNBUFFERED: '1',
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          ...portEnv,
        };

    const client = spawnProcess(
      py0.command,
      [...py0.args, script, ...(packaged ? ['--root', folder, '--src', control.control.dir] : [])],
      {
        cwd: packaged ? control.control.dir : folder,
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe'],
        env: { ...baseEnv, ...modelsEnv },
      }
    );
    child = client;

    client.stdout.on('data', chunk => {
      if (child !== client) return;
      buffer += chunk.toString();
      let end;
      while ((end = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, end);
        buffer = buffer.slice(end + 1);
        let message;
        try {
          message = JSON.parse(line);
        } catch {
          continue;
        }
        const req = pending.get(message.id);
        if (req) {
          clearTimeout(req.alarm);
          pending.delete(message.id);
          if (pending.size === 0) touchMcpIdle();
          if (message.error) req.reject(new Error(message.error.message));
          else req.resolve(message.result);
        }
      }
    });

    child.stderr.on('data', chunk => append('control', chunk.toString()));
    client.on('error', error => {
      if (child === client) {
        snapshot.error = error.message;
        disconnect();
      }
    });
    client.on('exit', () => {
      if (child === client) {
        clearMcpIdle();
        child = null;
        for (const req of pending.values()) {
          clearTimeout(req.alarm);
          req.reject(new Error('PolyStrata control stopped. Python 3.10 or newer is required.'));
        }
        pending.clear();
      }
    });

    await send('initialize', {
      protocolVersion: '2024-11-05',
      capabilities: {},
      clientInfo: { name: 'PolyStrata UI', version: '0.1.0' },
    });
    child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' })}\n`);
    definitions = (await send('tools/list', {})).tools ?? [];
    touchMcpIdle();
  }

  async function controlTool(name) {
    if (name !== 'strata_status') {
      throw new Error(`PolyStrata Control has no ${name}.`);
    }
    repairAllControlPaths();
    const list = await control.installedModels({ installDir: installRoot() });
    packagedInstall = list.install_dir;
    const engine = await control.engine();
    const installer = await mcpCall('strata_status', { hardware: true }).catch(error => ({
      error: error.message,
    }));

    const disk = Object.fromEntries(
      (installer.installed?.models ?? []).map(m => [
        m.model,
        {
          diskGb: m.disk_gb,
          diskBytes: m.disk_bytes,
          sharedBytes: m.shared_bytes,
          removableGb: m.removable_gb,
          partsMissing: m.parts_missing ?? 0,
          missingFiles: m.missing_files,
        },
      ])
    );

    const onlyPicturesMissing = m =>
      m.component_status === 'missing_or_invalid' &&
      Array.isArray(m.missing) &&
      m.missing.length > 0 &&
      m.missing.every(p => p?.part === 'vision/mmproj') &&
      Array.isArray(m.issue_codes) &&
      m.issue_codes.length === m.missing.length &&
      m.issue_codes.every(c => /^COMPONENT_(MISSING|INVALID)$/.test(c));

    const models = (list.models ?? [])
      .filter(m => m.component_status !== 'invalid' && m.source_config)
      .map(m => {
        const diskEntry = disk[m.id] ?? {};
        const picturesOnly = onlyPicturesMissing(m);
        return {
          ...diskEntry,
          ...(m.custom === true
            ? {
                custom: true,
                base_family: m.base_family,
                base_model: m.base_model,
                display_name: m.display_name,
                custom_bytes: m.custom_bytes,
              }
            : {}),
          model: m.id,
          config: basename(m.source_config),
          configPath: m.source_config,
          model_name: m.name,
          context: m.context_tokens ?? 0,
          backend: m.backend,
          ready: (m.component_status === 'present' || picturesOnly) && !diskEntry.partsMissing,
          picturesMissing: m.component_status !== 'present' && picturesOnly,
          missing: missingNames(m.missing, diskEntry.missingFiles),
          images: 'off',
          port: undefined,
          last_used: null,
          ...(m.component_status === 'retired'
            ? { retired: { line: m.retired_line, refusal: m.refusal } }
            : {}),
        };
      });

    const cores = os.cpus().length;
    const summary = engine.usable
      ? `PolyStrata Control is ready; engine ${engine.engine.version} (${engine.engine.platform}-${engine.engine.backend}).`
      : (engine.notice ?? 'No engine for this PC was found.');

    return {
      summary,
      installDir: list.install_dir,
      engine: {
        usable: engine.usable,
        notice: engine.notice,
        wrongMake: engine.wrongMake === true,
        version: engine.engine?.version ?? null,
        backend: engine.backend,
        componentsDir: engine.components_dir,
        previous: engine.previous ?? null,
        pinned: engine.pinned ?? null,
        updateNotice: engine.update_notice ?? null,
        updateAvailable: engine.update_available ?? null,
        shapes: Array.isArray(engine.shapes)
          ? engine.shapes.map(s => ({
              shape: s.shape,
              component: s.component,
              usable: s.usable === true,
              version: s.engine?.version ?? null,
              backend: s.engine?.backend ?? null,
              notice: s.notice ?? null,
            }))
          : [],
      },
      installed: {
        strata_folder: list.install_dir,
        data_folder: null,
        engine: engine.engine
          ? {
              version: engine.engine.version,
              backend: engine.engine.backend,
              folder: engine.engine.root,
            }
          : { folder: null, version: null },
        models,
        usage: installer.installed?.usage ?? null,
      },
      hardware: installer.hardware
        ? {
            ...installer.hardware,
            cpu: { ...(installer.hardware.cpu ?? {}), cores: installer.hardware.cpu?.cores ?? cores },
            gpus: installer.hardware.gpus ?? [],
          }
        : {
            cpu: { cores },
            ram_gb: Math.round(os.totalmem() / 1024 ** 3),
            gpus: [],
          },
      recommendation: installer.recommendation ?? null,
      installerError: installer.error ?? null,
      install: installer.install ?? null,
      running: null,
    };
  }

  async function tool(name, args = {}) {
    if (packaged && name === 'strata_status') {
      const value = await controlTool(name, args);
      if (polyInstall) {
        const own = await polyBridge.call(name, args);
        value.install = own.install;
        if (own.install && !own.install.running) polyInstall = false;
      }
      return value;
    }
    if (name === 'strata_models') {
      return polyBridge.catalog(await mcpCall(name, args));
    }
    if (name === 'strata_install' && polyBridge.available && (POLY_FAMILIES.has(args.family) || polyInstall)) {
      if (args.confirm) polyInstall = true;
      try {
        return await polyBridge.call(name, args);
      } catch (error) {
        if (args.confirm) polyInstall = false;
        throw error;
      }
    }
    return mcpCall(name, args);
  }

  async function mcpCall(name, args = {}) {
    await connect();
    if (!definitions.some(d => d.name === name)) {
      throw new Error(`This PolyStrata installation does not support ${name}. Update the installation first.`);
    }
    const result = await send('tools/call', { name, arguments: args }, 120000);
    let value = result.structuredContent;
    if (!value) {
      const text = result.content?.find(c => c.type === 'text')?.text;
      try {
        value = JSON.parse(text);
      } catch {
        value = { summary: text };
      }
    }
    if (result.isError) {
      throw new Error(value?.error ?? value?.summary ?? 'Native operation failed.');
    }
    return value;
  }

  function hasRunningJob() {
    return [...jobs.values()].some(j => j.state === 'running');
  }

  function maybeResumeAfterUpdate() {
    if (updateResumeTriggered || !existsSync(resumePath)) return false;
    if (!snapshot.available || instances.size || externalRunning().length || hasRunningJob()) {
      return false;
    }
    updateResumeTriggered = true;
    const snap = consumeUpdateResume();
    if (!snap) return false;
    updateLog(`resuming ${snap.instances.length} model(s) after update`);
    void reloadFromResumeSnapshot(snap);
    return true;
  }

  function maybeAutoLoadLastModel() {
    if (maybeResumeAfterUpdate()) return true;
    if (autoLoadTriggered || preferences.autoLoadLastModel !== true) return false;
    const last = preferences.lastLoaded;
    if (!last?.model || !snapshot.available || instances.size || externalRunning().length || hasRunningJob()) {
      return false;
    }
    const installed = snapshot.installed?.models?.find(m => m.model === last.model && m.ready);
    if (!installed || engineRefusal(snapshot.catalog, last.model, snapshot.engineInfo)) {
      return false;
    }
    autoLoadTriggered = true;
    try {
      operation('load', {
        model: last.model,
        ...(last.resourceProfile ? { resourceProfile: last.resourceProfile } : {}),
        ...(last.vision ? { vision: last.vision } : {}),
      });
      return true;
    } catch {
      return false;
    }
  }

  async function fetchCatalogAndStatus() {
    if (packaged) {
      const status = await tool('strata_status', { hardware: true });
      const catalog = await tool('strata_models').catch(error => ({
        families: [],
        contexts: [],
        recommendation: { family: null, model: null },
        context_note: '',
        error: error.message,
      }));
      return [catalog, status];
    }
    return Promise.all([tool('strata_models'), tool('strata_status', { hardware: true })]);
  }

  async function refresh(force = false) {
    if (ready) await ready.catch(() => {});
    if (closing) return state();
    if (refreshing) {
      if (!force && snapshot.available) return state();
      return force ? refreshing.then(() => refresh(true)) : refreshing;
    }
    if (!force && Date.now() - lastRead < 45000) return state();

    probeDrafting();
    refreshing = (async () => {
      try {
        const [catalog, status] = await fetchCatalogAndStatus();
        let visionReader = false;
        if (packaged) {
          try {
            const eng = await control.engine();
            const root = eng?.engine?.root ?? (eng?.engine?.exe ? dirname(eng.engine.exe) : '');
            visionReader =
              Boolean(root) && ['strata-vision', 'strata-vision.exe'].some(n => existsSync(join(root, n)));
          } catch {
            visionReader = snapshot.visionReader === true;
          }
        }
        const catalogWithImages = packaged ? markPictures(catalog, visionReader) : catalog;
        const enrichedCatalog = markLocalFilesOnDisk(
          markEngine(catalogWithImages, status.engine),
          currentModelsFolder()
        );
        const version = packaged
          ? (control.version ?? null)
          : await execute('git', ['describe', '--tags', '--always'], repo())
              .then(s => s.trim())
              .catch(() => null);

        snapshot = {
          available: true,
          repo: packaged ? status.installDir : repo(),
          version,
          summary: status.summary,
          catalog: enrichedCatalog,
          engineInfo: {
            version: status.engine?.version ?? null,
            source: status.engine?.source ?? null,
          },
          visionReader: packaged ? visionReader : true,
          installed: installedInfo(status.installed, catalog, status.hardware),
          hardware:
            status.hardware && process.platform === 'linux'
              ? { ...status.hardware, displayOnly: displayOnlyRadeons() }
              : status.hardware,
          error: null,
          install: status.install,
          external: status.running ?? null,
          ...(packaged
            ? {
                packaged: true,
                installDir: status.installDir,
                engine: status.engine,
                installerError: status.installerError,
              }
            : {}),
        };
        lastRead = Date.now();
        everRead = true;
        failedReads = 0;
        if (status.install?.running && !hasRunningJob()) {
          begin('install', j => watchInstall(j, status.install));
        }
        maybeAutoLoadLastModel();
      } catch (error) {
        failedReads++;
        snapshot = { ...snapshot, available: false, error: error.message };
        lastRead = !everRead && failedReads < READ_TRIES ? Date.now() - 45000 + RETRY_MS : Date.now();
      }
      emit();
      return state();
    })().finally(() => {
      refreshing = null;
    });

    const currentRun = refreshing;
    if (!force && snapshot.available) {
      currentRun.catch(() => {});
      return state();
    }
    return currentRun;
  }

  function configure({ repository }) {
    if (instances.size || hasRunningJob()) {
      throw new Error('Unload models and finish operations before changing the installation.');
    }
    const next = realpathSync(String(repository));
    if (packaged) {
      if (!statSync(next).isDirectory()) {
        throw new Error('Choose the folder that holds your PolyStrata model configurations.');
      }
      savePreferences({ installDir: next });
      packagedInstall = null;
    } else {
      const previous = preferences;
      preferences = { ...preferences, repo: next };
      try {
        repo();
      } catch (error) {
        preferences = previous;
        throw error;
      }
      savePreferences({ repo: next });
    }
    invalidateDiskSpace();
    disconnect();
    lastRead = 0;
    return refresh(true);
  }

  function setDownloadDirectory(input, { insideJob = false } = {}) {
    if (hubTransfer?.state()) {
      throw new Error('Finish or discard the current download first.');
    }
    if (!insideJob && hasRunningJob()) {
      throw new Error('Finish the current operation before changing the folder.');
    }
    if (typeof input !== 'string' || !input.trim() || /[\r\n\0]/.test(input)) {
      throw new Error('Choose a model folder.');
    }
    let path;
    try {
      path = realpathSync(input.trim());
    } catch {
      throw new Error('That folder does not exist. Check the path, or that the drive is connected.');
    }
    if (!statSync(path).isDirectory()) {
      throw new Error('Choose a folder, not a file.');
    }
    if (isDriveRoot(path)) {
      const own = dataFolderFromPick(path).path;
      makeFolder(own);
      path = realpathSync(own);
    }
    try {
      accessSync(path, constants.R_OK | constants.W_OK);
    } catch {
      throw new Error('PolyStrata cannot write in that folder. Choose a folder you can save files in.');
    }

    if (packaged) {
      rememberDataFolder(controlSettingsFile(), path, Date.now() / 1000, true);
    }
    savePreferences({ downloadDirectory: path });
    shareDataFolder();
    invalidateDiskSpace();
    disconnect();
    lastRead = 0;
    emit();
    void refresh(true);
    return state();
  }

  function recordFile(model) {
    if (!safeId(model)) throw new Error('Choose an installed model.');
    const entry = snapshot.installed?.models?.find(i => i.model === model);
    if (!entry) {
      throw new Error('This model is not installed. Download and prepare it first.');
    }
    const path = realpathSync(entry.configPath ?? join(repo(), entry.config));
    if (dirname(path) !== repo() || !/^strata-[a-z0-9_.-]+\.json$/i.test(basename(path))) {
      throw new Error('The model configuration is outside the PolyStrata installation.');
    }
    return { entry, path };
  }

  function record(model) {
    const { entry, path } = recordFile(model);
    return { entry, path, config: readJson(path) };
  }

  function settingsFile(model) {
    const { path } = recordFile(model);
    return {
      model,
      path,
      name: basename(path),
      ...checkRunConfig(readFileSync(path, 'utf8')),
      note: 'Changes you make in the file apply the next time the model starts.',
    };
  }

  async function openSettingsFile(model, options = {}) {
    const info = settingsFile(model);
    await openTextFile(info.path, options);
    return info;
  }

  function checkedSettingsConfig(text) {
    const check = checkAndParseRunConfig(text);
    if (!check.ok) {
      throw new Error(
        `The settings file for this model has a mistake, so the model was not started. ${describeIssues(check.issues, 'error').join(' ')}`
      );
    }
    return check.config;
  }

  function settings(model) {
    const { entry, config } = record(model);
    const values = Object.fromEntries(NATIVE_FIELDS.map(f => [f.id, config[f.id] ?? null]));
    if (typeof values.aliases === 'string') {
      values.aliases = values.aliases.split(',').map(v => v.trim()).filter(Boolean);
    }
    if (isLing32(config)) {
      values.ling_mtp = ling32MtpChoice(config);
      values.ling_skip = ling32SkipChoice(config);
      values.mtp = null;
      values.thinking = config.thinking ?? 'off';
    }
    if (isQwen4(config)) {
      values.q4_mtp = qwen4MtpChoice(config);
      values.mtp = null;
      values.effort = qwen4EffortChoice(config);
      values.q4_loop = qwen4LoopChoice(config);
    }
    if (!values.drafting && config.mtp === false) {
      values.drafting = 'off';
    }
    values.attention_mode = savedAttentionMode(config) ?? null;
    values.subquad_clsa_group = savedSubquadClsaGroup(config) ?? '2';

    const lora = effectiveLora(config);
    values.lora_adapter = lora.adapter ?? null;
    values.lora_scale = lora.scale;
    values.sampling = config.sampling ?? {};
    values.args = config.args ?? [];
    values.env = publicNativeEnv(config.env ?? {});

    return {
      model,
      values,
      mcp: publicMcpServers(config.mcp_servers ?? config.mcpServers ?? {}),
      restartNeeded: true,
      speedSwitches: speedSwitchRows(config.env ?? {}, {
        deepseek: retiredDeepSeek(config),
        arch: config.arch ?? null,
        vision: Boolean(config.vision),
        backend: config.backend ?? entry?.backend ?? snapshot.installed?.engine?.backend ?? null,
        gpus: snapshot.hardware?.gpus ?? [],
      }),
    };
  }

  async function settingsHints(model) {
    try {
      const { path, config } = record(model);
      if (
        isHy4Gguf(config) ||
        isPolyConfig(config) ||
        config.arch === 'qwen35moe' ||
        /^(qwen3\.6-|ornith-|swift-)/i.test(config.model_name ?? '')
      ) {
        return { drafting: 'Use the model’s MTP draft layer or choose Off.' };
      }
      if (isHy4(config)) {
        return {
          drafting: 'DFly2 is Hy4-Flash’s built-in speculative drafter (on by default). Off disables speculative drafting.',
        };
      }
      if (isInkling(config)) {
        return {
          drafting:
            'DFlash 2 is Inkling-2-Mini’s drafter: a 0.55 GB file (dflash2.safetensors) that setup downloads beside the model. Without the file the model runs with no drafter. Off disables speculative drafting.',
        };
      }
      if (!packaged || typeof control.draftingPlan !== 'function') return {};
      const planResult = await control.draftingPlan({ configPath: path, mode: 'dflash2' });
      return Number(planResult?.drafter_gb) > 0 ? { drafting: draftingHint(planResult.drafter_gb) } : {};
    } catch {
      return {};
    }
  }

  function save(model, { values, mcp, base }) {
    if (hasRunningJob()) {
      throw new Error('Finish the current operation before saving native settings.');
    }
    const { path, config } = record(model);
    if (busy(requests().filter(r => instances.get(r.instanceId)?.model === model))) {
      throw new Error('Finish this model’s requests before saving its settings.');
    }

    const patch = validateNativeSettings(values ?? {});
    let baseValues = null;
    try {
      if (base && typeof base === 'object' && !Array.isArray(base)) {
        baseValues = validateNativeSettings(base);
      }
    } catch {
      baseValues = null;
    }

    const fieldChanged = key =>
      !baseValues || !(key in baseValues) || JSON.stringify(patch[key]) !== JSON.stringify(baseValues[key]);

    for (const field of nativeFields()) {
      if (
        field.supported === false &&
        patch[field.id] != null &&
        JSON.stringify(patch[field.id]) !== JSON.stringify(config[field.id])
      ) {
        throw new Error(
          `${field.label} needs a newer native PolyStrata installation. Update it in Settings → About.`
        );
      }
    }

    let next = { ...config };
    let lingSkip;
    let q4Loop;
    let lowRamMode;
    let attentionMode;
    let subquadClsaGroup;
    let kvFormat;
    let loraTouched = false;
    let loraAdapterWant;
    let loraScaleWant;

    for (const [key, value] of Object.entries(patch)) {
      if (!fieldChanged(key)) continue;
      if (key === 'env') {
        const publicPatch = baseValues
          ? mergeEnvChanges(value, baseValues.env ?? {}, config.env ?? {})
          : value;
        next.env = restoreNativeEnv(publicPatch, config.env ?? {});
      } else if (key === 'low_ram_mode') {
        lowRamMode = value;
      } else if (key === 'attention_mode') {
        attentionMode = value;
      } else if (key === 'subquad_clsa_group') {
        subquadClsaGroup = value;
      } else if (key === 'kv_format') {
        kvFormat = value;
      } else if (key === 'ling_skip') {
        lingSkip = value ?? 'off';
      } else if (key === 'q4_loop') {
        q4Loop = value ?? 'off';
      } else if (key === 'lora_adapter') {
        loraTouched = true;
        loraAdapterWant = value ?? null;
      } else if (key === 'lora_scale') {
        loraTouched = true;
        loraScaleWant = value;
      } else if (key === 'ling_mtp') {
        for (const [k, v] of Object.entries(ling32MtpPatch(value))) {
          if (v === null) delete next[k];
          else next[k] = v;
        }
      } else if (key === 'q4_mtp') {
        if (isQwen4(next)) {
          for (const [k, v] of Object.entries(qwen4MtpPatch(value ?? 'auto'))) {
            if (v === null) delete next[k];
            else next[k] = v;
          }
        }
      } else if (value === null) {
        delete next[key];
      } else {
        next[key] = value;
      }
    }

    if ('drafting' in patch && fieldChanged('drafting')) {
      const wantDraft = patch.drafting ?? 'auto';
      reconcileDrafting(next, wantDraft);
      if (nemoK(next)) next.mtp = wantDraft !== 'off';
      else if (wantDraft === 'off' && isPolyConfig(next)) next.mtp = false;
    }

    if (lowRamMode !== undefined) next = applyLowRamMode(next, lowRamMode);
    if (attentionMode !== undefined) next = applyAttentionMode(next, attentionMode);
    if (subquadClsaGroup !== undefined) next = applySubquadClsaGroup(next, subquadClsaGroup);
    if (kvFormat !== undefined) next = applyKvFormat(next, kvFormat);

    if ('vram_reserve_mib' in patch && fieldChanged('vram_reserve_mib')) {
      const captured = captureUserArgs(next);
      const mine = setUserFlag(captured, '--vram-reserve-mib', patch.vram_reserve_mib);
      if (mine.length) next[USER_KEY] = mine;
      else delete next[USER_KEY];
      next.args =
        mine.length && patch.vram_reserve_mib !== null
          ? mergeUserArgs(next.args ?? [], mine)
          : setUserFlag(next.args ?? [], '--vram-reserve-mib', null);
      delete next.ui_reserve_applied;
      if (Array.isArray(next.args_written)) next.args_written = [...next.args];
    }

    if (q4Loop !== undefined && isQwen4(next) && QWEN4_LOOP_CHOICES.includes(q4Loop)) {
      const loopPath = qwen4LoopPath(next, repo());
      if (q4Loop !== 'off' && !loopPath) throw new Error(QWEN4_LOOP_MISSING);
      next = qwen4WithLoop(next, q4Loop, loopPath);
    }

    if (loraTouched) {
      const curLora = effectiveLora(next);
      next = withLoraConfig(
        next,
        loraAdapterWant !== undefined ? loraAdapterWant : curLora.adapter,
        loraScaleWant !== undefined ? loraScaleWant : curLora.scale
      );
    }

    if (lingSkip !== undefined && isLing32(next)) {
      next = ling32WithSkip(next, lingSkip);
    }

    if (mcp !== undefined) {
      next.mcp_servers = validateMcpServers(mcp, config.mcp_servers ?? config.mcpServers ?? {});
      delete next.mcpServers;
    }

    writeConfigExact(path, next);
    return settings(model);
  }

  function previousEngine() {
    if (packaged) return Boolean(snapshot.engine?.previous);
    try {
      const data = snapshot.installed?.data_dir ?? snapshot.installed?.data_folder;
      const hasBackup = [join(repo(), 'engine/.previous'), data && join(data, 'engine/.previous')]
        .filter(Boolean)
        .some(existsSync);
      return hasBackup && readFileSync(join(repo(), 'setup.py'), 'utf8').includes('--rollback-engine');
    } catch {
      return false;
    }
  }

  async function plan(args) {
    await refresh();
    args = hubLibrary.restore(args);
    if (!snapshot.available) throw new Error(snapshot.error);
    args = await controlDrafter(args);
    const result = await tool('strata_install', installArgs(args, false));

    const choice = args.drafting ?? (dflash2Served === true ? 'auto' : undefined);
    if (
      packaged &&
      !isNativeStrataFamily(args.family) &&
      !POLY_FAMILIES.has(args.family) &&
      typeof choice === 'string' &&
      typeof control.draftingPlan === 'function'
    ) {
      try {
        const size = snapshot.catalog?.families
          ?.find(f => f.family === args.family)
          ?.sizes.find(s => s.model === args.model);
        const here = snapshot.installed?.models?.find(m => m.model === size?.id);
        const draftInfo = await control.draftingPlan({
          mode: choice,
          family: args.family ?? null,
          model: args.model ?? null,
          dataDir: here?.runDataFolder ?? snapshot.installed?.data_folder ?? null,
          ...(unloadsRunning(args) ? { unloading: true } : {}),
        });
        if (draftInfo.needed || draftInfo.mtp_needed) {
          return {
            ...result,
            drafting: {
              needed: true,
              drafter: draftInfo.needed ? 'dflash2' : 'mtp',
              gb: draftInfo.needed ? draftInfo.gb : draftInfo.mtp_gb,
              line: draftInfo.line,
              ...(draftInfo.needed && draftInfo.tuned === true ? { tuned: true } : {}),
            },
          };
        }
      } catch {
        // Keep base install plan if drafting probe fails.
      }
    }
    return result;
  }

  async function controlDrafter(args) {
    if (isNativeStrataFamily(args.family) || POLY_FAMILIES.has(args.family)) return args;
    if (!packaged || args.drafter !== undefined || typeof control.draftingPlan !== 'function') {
      return args;
    }
    const choice = args.drafting ?? (dflash2Served === true ? 'auto' : undefined);
    if (typeof choice !== 'string') return args;
    try {
      const size = snapshot.catalog?.families
        ?.find(f => f.family === args.family)
        ?.sizes.find(s => s.model === args.model);
      const here = snapshot.installed?.models?.find(m => m.model === size?.id);
      const draftInfo = await control.draftingPlan({
        mode: choice,
        family: args.family ?? null,
        model: args.model ?? null,
        dataDir: here?.runDataFolder ?? snapshot.installed?.data_folder ?? null,
      });
      if (draftInfo?.choice === 'mtp' || draftInfo?.choice === 'dflash2') {
        return { ...args, drafter: draftInfo.choice };
      }
    } catch {
      // Fall back to local drafter resolution in installArgs.
    }
    return args;
  }

  // Never place prepared packs directly inside the user's own GGUF directory.
  function ownFilesDataFolder(candidate, args) {
    if (!candidate || args.data_dir !== undefined || !args.gguf_dir) return candidate;
    const samePath = (a, b) => {
      const x = resolve(a);
      const y = resolve(b);
      return process.platform === 'win32' ? x.toLowerCase() === y.toLowerCase() : x === y;
    };
    const isInside = (a, b) => {
      const rel = relative(resolve(b), resolve(a));
      return rel === '' || (Boolean(rel) && !rel.startsWith('..') && !isAbsolute(rel));
    };
    if (!samePath(candidate, args.gguf_dir) && !isInside(candidate, args.gguf_dir)) {
      return candidate;
    }
    const models = dirname(resolve(args.gguf_dir));
    const top = dirname(models);
    return basename(models).toLowerCase() === 'models' && /strata/i.test(basename(top))
      ? top
      : undefined;
  }

  function installArgs(rawArgs, confirm) {
    const allowed = [
      'family',
      'model',
      'context',
      'vision',
      'kv',
      'gpu',
      'gpus',
      'backend',
      'low_ram',
      'port',
      'gguf_dir',
      'gguf_files',
      'prepared_beside',
      'drafter',
      'mtp',
      'tier',
    ];

    const custom = customLabel(rawArgs.custom_label);
    let args = { ...rawArgs, custom_label: custom };
    if (custom) allowed.push('custom_label');
    if (isQwen4Family(args.family) && args.loop === 'on' && !custom) {
      allowed.push('loop');
    }

    const hy4Gguf = args.family === 'hy4-flash' && isHy4GgufModel(args.model);
    if (hy4Gguf) {
      const off = [args.drafting, args.drafter, args.mtp].some(
        v => String(v ?? '').toLowerCase() === 'off'
      );
      args = {
        ...args,
        drafting: undefined,
        drafter: off ? 'off' : undefined,
        mtp: off ? 'off' : undefined,
        ...(args.contextChosen === true ? {} : { context: undefined }),
      };
    }

    const lingOrQwen4 = isLing32Family(args.family) || isQwen4Family(args.family);
    if (lingOrQwen4) {
      const word = [args.mtp, args.drafting, args.drafter]
        .map(v => String(v ?? '').toLowerCase())
        .find(v => v === 'on' || v === 'off' || v === 'mtp');
      args = {
        ...args,
        drafting: undefined,
        drafter: undefined,
        mtp: word === 'off' ? 'off' : word ? 'on' : undefined,
      };
    }

    if (POLY_FAMILIES.has(args.family) || isInklingFamily(args.family) || isHy4Family(args.family)) {
      if (POLY_FAMILIES.has(args.family) && args.drafting === 'dflash2') {
        args = { ...args, drafter: 'dflash2' };
      }
      const deferredPolyDraft =
        args.loadAfter === false &&
        ['nemochonk', 'nemochonk-uncensored', 'nemochonk-maya', 'muse-glimmer'].includes(args.family);
      if (args.drafting === 'off' && !deferredPolyDraft) {
        args = { ...args, mtp: 'off' };
      } else if (['auto', 'mtp', 'dflash2', 'dfly2'].includes(args.drafting)) {
        args = { ...args, mtp: 'on' };
      }
    } else if (
      !hy4Gguf &&
      !lingOrQwen4 &&
      ((args.drafter === undefined && args.drafting !== undefined) ||
        (args.drafter === undefined && dflash2Served === true))
    ) {
      const resolvedDrafter = resolveDrafter(args.drafting, args.family, dflash2Served, dflash2Split);
      if (resolvedDrafter === 'dflash2') {
        args = { ...args, drafter: 'dflash2' };
      } else if (resolvedDrafter === 'off' && args.mtp === undefined) {
        args = { ...args, mtp: 'off' };
      }
    }

    const size = snapshot.catalog?.families
      ?.find(f => f.family === args.family)
      ?.sizes.find(s => s.model === args.model);
    const existing = custom ? undefined : snapshot.installed?.models?.find(m => m.model === size?.id);

    if (args.gguf_dir === undefined && existing?.ownGgufDir) {
      args = {
        ...args,
        gguf_dir: existing.ownGgufDir,
        ...(args.gguf_files === undefined && existing.ownGgufFiles
          ? { gguf_files: existing.ownGgufFiles }
          : {}),
      };
    }
    if (args.gguf_dir === undefined && !existing?.ready && size?.local_files_path && existsSync(size.local_files_path)) {
      args = { ...args, gguf_dir: size.local_files_path };
    }

    const own = args.data_dir === undefined ? existing?.runDataFolder : undefined;
    const candidateDataDir =
      args.data_dir ??
      (args.gguf_dir ? undefined : existing?.dataFolder) ??
      preferences.downloadDirectory ??
      modelsDirectory?.();
    const data = own ?? nativeDataDirectory(ownFilesDataFolder(candidateDataDir, args));

    if (data && packaged && !args.data_dir && !own) {
      rememberDataFolder(controlSettingsFile(), data);
    }

    const singleGpu = /^\d{1,2}$/.test(String(args.gpus ?? ''));
    const defaultNoVision = packaged && args.vision === undefined && !isNativeStrataFamily(args.family);

    return {
      ...(data ? { data_dir: data } : {}),
      ...Object.fromEntries(allowed.filter(k => args[k] !== undefined).map(k => [k, args[k]])),
      ...(singleGpu ? { gpu: Number(args.gpus), gpus: undefined } : {}),
      ...(defaultNoVision ? { vision: 'no' } : {}),
      confirm,
    };
  }

  function begin(kind, run, metadata = {}) {
    if (loading.size || hasRunningJob()) {
      throw new Error('Finish or cancel the current engine operation first.');
    }
    const job = {
      id: randomUUID(),
      kind,
      state: 'running',
      startedAt: new Date().toISOString(),
      summary: 'Starting…',
      result: null,
      error: null,
      ...metadata,
    };
    for (const [id, old] of jobs) {
      if (jobs.size >= 12 && old.state !== 'running') jobs.delete(id);
    }
    jobs.set(job.id, job);
    emit();

    const diskMutatingKinds = [
      'install',
      'remove',
      'models-move',
      'pictures',
      'update-engine',
      'update-strata',
      'rollback',
      'install-engine-file',
    ];

    void run(job)
      .then(result => {
        if (job.state === 'running') {
          Object.assign(job, {
            state: 'done',
            summary: result?.summary ?? 'Complete',
            result,
            finishedAt: new Date().toISOString(),
          });
        }
      })
      .catch(error => {
        if (job.state === 'running') {
          Object.assign(job, {
            state: 'error',
            error: error.message,
            summary: error.message,
            ...(error.details ? { details: error.details } : {}),
            finishedAt: new Date().toISOString(),
          });
        }
      })
      .finally(() => {
        if (diskMutatingKinds.includes(job.kind)) invalidateDiskSpace();
        if (job.kind.startsWith('update') || job.kind === 'rollback') disconnect();
        lastRead = 0;
        emit();
        void refresh(true);
      });

    return state().jobs.find(j => j.id === job.id);
  }

  async function watchInstall(job, current) {
    job.summary = current.step ?? 'Resuming preparation status…';
    job.result = { install: current };
    while (job.state === 'running') {
      await sleep(1500);
      const result = await tool('strata_install');
      job.summary = result.summary;
      job.result = result;
      emit();
      if (!result.install?.running) {
        if (result.install?.exit_code !== 0) {
          throw new Error(
            result.install?.error ?? 'Preparation did not finish. Retry to reuse completed files.'
          );
        }
        return { summary: 'Model preparation complete. Load it from Models.' };
      }
    }
  }

  function externalRunning() {
    if (!Array.isArray(snapshot.external)) return [];
    return snapshot.external.filter(s => ![...instances.values()].some(i => i.port === s.port));
  }

  function resolveInstalledModelId(args, installResult, customId) {
    if (customId) return customId;
    const catalogId = snapshot.catalog?.families
      ?.find(f => f.family === args.family)
      ?.sizes?.find(v => v.model === args.model)?.id;
    if (catalogId) return catalogId;
    const family = installResult?.family ?? args.family ?? 'qwen';
    const model = String(args.model).toLowerCase();
    return family === 'qwen' ? model : `${args.family}-${model}`;
  }

  function buildPostInstallLoadValues(args) {
    return {
      ...offloadPatch(args),
      ...(ATTENTION_MODES.includes(args.attention_mode) ? { attention_mode: args.attention_mode } : {}),
      ...(SUBQUAD_CLSA_GROUPS.includes(String(args.subquad_clsa_group ?? ''))
        ? { subquad_clsa_group: String(args.subquad_clsa_group) }
        : {}),
      ...(QWEN4_LOOP_CHOICES.includes(args.q4_loop) ? { q4_loop: args.q4_loop } : {}),
      ...(FLASH_LOOP_CHOICES.includes(args.flash_loop) ? { flash_loop: args.flash_loop } : {}),
      ...(args.lora_adapter !== undefined ? { lora_adapter: args.lora_adapter } : {}),
      ...(args.lora_scale !== undefined ? { lora_scale: args.lora_scale } : {}),
      ...(typeof args.drafting === 'string' ? { drafting: args.drafting } : {}),
      ...(isLing32Family(args.family) && LING32_SKIP_CHOICES.includes(args.ling_skip)
        ? { ling_skip: args.ling_skip }
        : {}),
    };
  }

  async function install(job, args) {
    if (ready) await ready.catch(() => {});
    if (job.state !== 'running') return;
    if (externalRunning().length) {
      throw new Error('Stop the native server running outside this UI before preparing files.');
    }
    if (busy(requests().filter(r => instances.has(r.instanceId)))) {
      throw new Error('Finish or cancel requests before preparing model files.');
    }
    if (job.library && instances.size) {
      throw new Error('Unload running models before installing.');
    }
    if (!job.library && args.drafterOnly !== true) {
      for (const id of [...instances.keys()]) await unload(id);
    }
    if (job.state !== 'running') return;

    args = await controlDrafter(args);
    if (job.state !== 'running') return;

    job.engineAbort = new AbortController();
    const needsQwenEngineStep =
      !POLY_FAMILIES.has(args.family) &&
      args.drafterOnly !== true &&
      (!isHy4Family(args.family) || isHy4GgufModel(args.model)) &&
      !isInklingFamily(args.family) &&
      !isLing32Family(args.family) &&
      !isQwen4Family(args.family) &&
      packaged &&
      typeof control.update === 'function';

    const engineStep = needsQwenEngineStep
      ? createEngineStep({
          control,
          signal: job.engineAbort.signal,
          onChange: () => {
            if (job.rawResult) publish(job.rawResult);
            else emit();
          },
        })
      : null;

    const publish = res => {
      job.rawResult = res;
      job.summary = res.summary;
      job.result = engineStep && res.install ? { ...res, install: engineStep.merge(res.install) } : res;
      emit();
    };

    let engineTask = null;
    const hasUsableEngine = engineStep
      ? await control.engine().then(e => Boolean(e?.usable)).catch(() => false)
      : true;

    if (engineStep && !hasUsableEngine) {
      publish({
        summary: job.summary,
        install: {
          running: true,
          parts: [{ kind: 'model', name: 'Model files', state: 'waiting', done_gb: 0, total_gb: 0 }],
        },
      });
      engineTask = engineStep.run();
      await engineTask;
      if (job.state !== 'running') return;
    }

    let result;
    installStart = tool('strata_install', installArgs(args, true));
    try {
      result = await installStart;
    } finally {
      installStart = null;
    }
    publish(result);
    if (engineStep && !engineTask) engineTask = engineStep.run();

    try {
      for (;;) {
        if (job.state !== 'running') return;
        await sleep(1500);
        result =
          polyBridge.available && POLY_FAMILIES.has(args.family)
            ? await polyBridge.call('strata_install')
            : await tool('strata_install');
        publish(result);

        if (result.install && !result.install.running) {
          if (result.install.exit_code !== 0) {
            throw new Error(result.install.error ?? result.summary);
          }
          if (engineTask) {
            job.summary = 'Model files are ready. Finishing the engine for this PC…';
            emit();
            await engineTask;
            publish(result);
          }
          await refresh(true);

          const customName = customLabel(args.custom_label);
          const customRow = customName
            ? (snapshot.installed?.models ?? []).find(
                m => m.custom && (m.model === result.install.run_id || m.display_name === customName)
              )
            : undefined;
          const customId = customName
            ? (typeof result.install.run_id === 'string' && result.install.run_id
                ? result.install.run_id
                : customRow?.model)
            : undefined;

          const note = engineStep?.summaryNote();
          const finalResult = engineStep ? job.result : result;
          if (note) return { ...finalResult, summary: note };

          const installedModelId = resolveInstalledModelId(args, result.install, customId);
          if (args.contextChosen === true) {
            try {
              rememberSetting(record(installedModelId).path, 'ui_context_chosen', true);
            } catch {
              // Install succeeded even if context marker could not be saved.
            }
          }

          if (args.loadAfter) {
            let gpusArr;
            if (Array.isArray(args.gpus)) {
              gpusArr = args.gpus;
            } else if (typeof args.gpus === 'string') {
              gpusArr = args.gpus.split(',').map(Number).filter(Number.isInteger);
            } else if (args.gpu !== undefined && Number.isInteger(Number(args.gpu))) {
              gpusArr = [Number(args.gpu)];
            }

            const loadValues = buildPostInstallLoadValues(args);
            return loadEngine(job, {
              model: installedModelId,
              firstLoad: true,
              multiple: Boolean(args.multiple),
              resourceProfile: args.resourceProfile,
              vision: args.loadVision,
              ...(args.visionUnavailable === true ? { visionUnavailable: true } : {}),
              ...(args.gpuRoles !== undefined
                ? { gpuRoles: args.gpuRoles }
                : gpusArr?.length
                  ? { gpus: gpusArr }
                  : {}),
              ...(Object.keys(loadValues).length ? { values: loadValues } : {}),
            });
          }

          return finalResult;
        }
      }
    } catch (error) {
      if (engineTask && job.state === 'running') await engineTask;
      else job.engineAbort?.abort();
      throw error;
    }
  }

  function terminate(proc, signal = 'SIGTERM') {
    if (!proc) return;
    if (process.platform !== 'win32' && proc.pid) {
      try {
        process.kill(-proc.pid, signal);
        return;
      } catch {
        // Fall back to direct child signal.
      }
    }
    proc.kill(signal);
  }

  async function stopProcess(proc) {
    if (!proc || proc.exitCode != null) return;
    await new Promise(resolvePromise => {
      const timeout = setTimeout(() => {
        terminate(proc, 'SIGKILL');
      }, 8000);
      proc.once('exit', () => {
        clearTimeout(timeout);
        resolvePromise();
      });
      terminate(proc);
    });
  }

  async function unload(id, force = false) {
    const instance = instances.get(id);
    if (!instance) throw new Error('This model is no longer loaded.');
    if (
      !force &&
      [...jobs.values()].some(j => j.kind === 'benchmark' && j.state === 'running' && j.instanceId === id)
    ) {
      throw new Error('Stop the benchmark before unloading this model.');
    }
    if (!force && busy(requests().filter(r => r.instanceId === id))) {
      throw new Error('Finish or cancel this model’s requests first.');
    }

    instance.status = 'unloading';
    if (instance.profile) {
      try {
        await control.stop(instance.profile);
      } catch (error) {
        if (!force) {
          instance.status = 'error';
          instance.error = error.message;
          emit();
          throw error;
        }
      }
    } else {
      await stopProcess(processes.get(id));
    }

    processes.delete(id);
    instances.delete(id);
    if (![...instances.values()].some(i => i.status === 'ready') && timer) {
      clearInterval(timer);
      timer = null;
    }
    try {
      unlinkSync(instance.configPath);
    } catch {
      // Temp launch config may already be removed.
    }
    if (defaultId === id) {
      defaultId = instances.keys().next().value ?? null;
    }
    emit();
    return state();
  }

  async function removeModel(job, args) {
    if (!safeId(args.model)) throw new Error('Choose an installed model.');
    if (externalRunning().length) {
      throw new Error('Stop the native server running outside this UI before deleting a model.');
    }
    for (const instance of [...instances.values()].filter(i => i.model === args.model)) {
      if (busy(requests().filter(r => r.instanceId === instance.id))) {
        throw new Error('Finish or cancel requests before deleting this model.');
      }
      await unload(instance.id);
    }

    const customRow = (snapshot.installed?.models ?? []).find(
      m => m.model === args.model && m.custom === true
    );
    job.summary = customRow ? 'Removing from PolyStrata…' : 'Deleting downloaded files…';
    emit();

    const result = await tool('strata_remove', { model: args.model, confirm: true });
    if (result.failed?.length) {
      throw new Error(`Some files could not be removed: ${result.failed.slice(0, 3).join('; ')}`);
    }
    await refresh(true);

    const remaining = (result.plan?.remove ?? [])
      .map(item => item.path)
      .filter(p => {
        try {
          return existsSync(p);
        } catch {
          return false;
        }
      });
    if (remaining.length) {
      throw new Error(
        `Some files could not be removed: ${remaining.slice(0, 3).map(p => basename(p)).join('; ')}`
      );
    }

    if (hubLibrary.has(args.model)) {
      hubLibrary.remove(args.model, hubReferenced);
      return { summary: 'Deleted', removed: result.plan?.gb ?? null };
    }

    return {
      summary:
        result.summary ??
        (customRow ? 'Removed from PolyStrata. Your model files were left in place.' : 'Deleted'),
      removed: result.plan?.gb ?? null,
    };
  }

  const retiredDeepSeek = config =>
    !isPolyConfig(config) &&
    (/^deepseek/i.test(String(config?.arch ?? '')) || /strata-dsv41/i.test(String(config?.exe ?? '')));

  let ceilingCache = { dir: '', time: 0, value: START_WAIT_CEILING };

  function followsRuntimeCeiling(text, marker) {
    const line = String(text).split(/\r?\n/).find(l => l.includes(marker)) ?? '';
    return /runtime\.MAX_START_WAIT|start_wait_max/.test(line) && !/\b600\b/.test(line);
  }

  function startWaitCeiling() {
    const dir = control?.control?.dir ?? '';
    if (!dir) return START_WAIT_CEILING;
    const files = ['management.py', 'journal.py', 'runtime.py'].map(name =>
      join(dir, 'strata_control', name)
    );
    let time = 0;
    try {
      time = Math.max(...files.map(f => statSync(f).mtimeMs));
    } catch {
      return START_WAIT_CEILING;
    }
    if (ceilingCache.dir === dir && ceilingCache.time === time) return ceilingCache.value;

    let value = START_WAIT_CEILING;
    try {
      const [management, journal] = files.slice(0, 2).map(f => readFileSync(f, 'utf8'));
      if (
        followsRuntimeCeiling(management, '"start wait"') &&
        followsRuntimeCeiling(journal, '"wait_s": (')
      ) {
        const declared = Number(
          readFileSync(files[2], 'utf8').match(/^MAX_START_WAIT\s*=\s*(\d+)/m)?.[1]
        );
        if (Number.isFinite(declared) && declared > value) value = declared;
      }
    } catch {
      value = START_WAIT_CEILING;
    }
    ceilingCache = { dir, time, value };
    return value;
  }

  function startWaitFor(config, entry, model) {
    const ceiling = startWaitCeiling();
    const readySeconds = Number(config?.engine_ready_s) || 0;
    const knownDiskGb = Number(entry?.diskGb);
    const fromDisk = Number.isFinite(knownDiskGb) && knownDiskGb > 0 ? knownDiskGb : 0;
    const catalogGb =
      Number(
        (snapshot.catalog?.families ?? [])
          .flatMap(f => f.sizes ?? [])
          .find(s => s.id === model)?.download_gb
      ) || 0;
    const gb = fromDisk || catalogGb;
    const sized = gb > 40 ? Math.max(300, 600 + (gb - 40) * 8) : 300;
    const floor = isLing32(config) ? LING32_READY_S : isQwen4(config) ? QWEN4_READY_S : 300;
    return Math.trunc(Math.max(300, Math.min(ceiling, Math.max(readySeconds, sized, floor))));
  }

  function polyDraftReady(cfg) {
    const file = argString(cfg.args, '--draft-model');
    if (!file || !existsSync(file)) return false;
    return (
      cfg.arch !== 'qwen4exp' ||
      (file.endsWith('.safetensors') && existsSync(join(dirname(file), 'config.json')))
    );
  }

  function reconcileDrafting(cfg, choice) {
    if (choice !== 'off' && cfg.mtp === false) delete cfg.mtp;
    if (choice !== 'off' && isPolyConfig(cfg)) {
      for (const key of ['args', 'args_written', 'user_args']) {
        if (Array.isArray(cfg[key])) {
          cfg[key] = cfg[key].filter(flag => flag !== '--no-draft');
        }
      }
    }
  }

  function buildPolyConfig(args, config) {
    let run = structuredClone(config);
    const hasVisionSupport = Boolean(config.vision || polyReaderKind(config));
    const visionPreferences =
      !args.visionUnavailable && args.vision !== undefined && hasVisionSupport
        ? {
            ui_vision_enabled: args.vision !== 'no',
            ui_vision_device: args.vision === 'no' ? (config.ui_vision_device ?? 'yes') : args.vision,
            ui_vision_chosen: true,
          }
        : {};

    if (
      args.visionUnavailable ||
      args.vision === 'no' ||
      (args.vision === undefined && config.ui_vision_enabled === false)
    ) {
      delete run.vision;
    } else if (run.vision && args.vision === 'cpu') {
      run.vision.gpu = false;
    } else if (run.vision && args.vision === 'gpu') {
      run.vision.gpu = true;
    }

    const values = validateNativeSettings(args.values ?? {});
    if (values.low_ram_mode !== undefined) {
      run = applyLowRamMode(run, values.low_ram_mode);
    }
    if (values.attention_mode !== undefined) {
      run = applyAttentionMode(run, values.attention_mode);
    } else if (run.attention_mode !== undefined) {
      run = applyAttentionMode(run, run.attention_mode);
    }
    if (values.subquad_clsa_group !== undefined) {
      run = applySubquadClsaGroup(run, values.subquad_clsa_group);
    } else if (run.subquad_clsa_group !== undefined) {
      run = applySubquadClsaGroup(run, run.subquad_clsa_group);
    }
    if (values.drafting != null) run.drafting = values.drafting;
    if (run.drafting) reconcileDrafting(run, run.drafting);

    const currentLora = loraConfigOf(run);
    const cfg =
      values.lora_adapter !== undefined || values.lora_scale !== undefined
        ? withLoraConfig(
            run,
            values.lora_adapter === undefined ? currentLora.adapter : values.lora_adapter,
            values.lora_scale ?? currentLora.scale
          )
        : run;

    if (cfg.arch === 'nemochonk') {
      if (cfg.gpu_none) throw new Error('NemoChonk requires one AMD gfx1100 GPU.');
      if (loraConfigOf(cfg).adapter) throw new Error('NemoChonk does not support LoRA adapters.');
      configureNemoK(cfg);
      cfg.effort_position = 'start';
    }
    if (cfg.arch === 'muse-glimmer' || cfg.arch === 'muse_glimmer') {
      configureMuseDflash(cfg);
    }
    if (cfg.effort_position === undefined) cfg.effort_position = 'end';

    if (
      cfg.drafting === 'dflash2' &&
      (cfg.arch === 'qwen4exp' || cfg.arch === 'muse-glimmer' || cfg.arch === 'muse_glimmer')
    ) {
      if (!polyDraftReady(cfg)) {
        throw new Error('Select DFlash2 in Models to prepare its drafter first.');
      }
      const batchIdx = cfg.args.indexOf('--batch');
      const batchVal = batchIdx >= 0 ? Number(cfg.args[batchIdx + 1]) : 0;
      if (cfg.args.includes('--layer-split') || batchVal > 0) {
        throw new Error('DFlash2 requires a single GPU and a single sequence.');
      }
    }

    const launch = polyResources(
      applyLoraLaunch(cfg, snapshot.hardware),
      args,
      snapshot.hardware,
      ramReserve().gib
    );
    return {
      cfg: offloadLaunch(launch, values, snapshot.hardware, cfg, ramReserve().gib, offloadBudget().mib),
      resources: null,
      visionPreferences,
      parallelChoice: null,
      parallelNote: null,
    };
  }

  function applyGpuSelection(cfg, args, config) {
    const namedInFile =
      (Array.isArray(config.gpu)
        ? config.gpu.length > 0
        : config.gpu !== undefined && config.gpu !== null && config.gpu !== '') ||
      Boolean(config.gpu_roles);
    const nativeEp = isNativeStrata(cfg);

    if (args.gpuRoles !== undefined) {
      const make = snapshot.hardware?.engine_vendor;
      const cards = (snapshot.hardware?.gpus ?? []).filter(g => !make || !g.vendor || g.vendor === make);
      const named = parseRoles(args.gpuRoles);
      if (!named) {
        throw new Error('Choose Main, Helper or Off for each graphics card, with one Main.');
      }
      const known = new Set(cards.map(g => g.index));
      if (Object.keys(named).some(k => !known.has(Number(k)))) {
        throw new Error('Choose detected graphics cards.');
      }
      const roles = Object.fromEntries(cards.map(g => [g.index, named[g.index] ?? 'off']));
      const mirrored = mirrorRoles(roles, cards);
      for (const k of ['gpu', 'gpu_order', 'gpu_none', 'gpu_roles', 'gpu_cards', 'hip_ordinal']) {
        delete cfg[k];
      }
      Object.assign(cfg, mirrored);
      const count = Array.isArray(mirrored.gpu) ? mirrored.gpu.length : mirrored.gpu_none ? 0 : 1;
      if (nativeEp) {
        delete cfg.layer_split;
      } else {
        cfg.layer_split =
          count > 1 ? validateNativeSettings({ layer_split: args.layerSplit ?? 'auto' }).layer_split : 'auto';
        if (cfg.layer_split !== 'auto' && cfg.layer_split.split(',').length !== count - 1) {
          throw new Error('Choose one layer split point between each pair of GPUs.');
        }
      }
    } else if (args.gpus !== undefined && !(args.gpusFromRecommendation && namedInFile)) {
      const detected = new Set((snapshot.hardware?.gpus ?? []).map(g => g.index));
      if (
        !Array.isArray(args.gpus) ||
        !args.gpus.length ||
        new Set(args.gpus).size !== args.gpus.length ||
        args.gpus.some(g => !Number.isInteger(g) || !detected.has(g))
      ) {
        throw new Error(
          'Choose distinct detected GPUs. CPU-only text inference is not supported by this native adapter.'
        );
      }
      cfg.gpu = args.gpus.length === 1 ? args.gpus[0] : args.gpus;
      for (const k of ['gpu_roles', 'gpu_cards', 'gpu_none', 'hip_ordinal']) {
        delete cfg[k];
      }
      if (nativeEp) {
        delete cfg.layer_split;
      } else {
        cfg.layer_split =
          args.gpus.length > 1
            ? validateNativeSettings({ layer_split: args.layerSplit ?? 'auto' }).layer_split
            : 'auto';
        if (cfg.layer_split !== 'auto' && cfg.layer_split.split(',').length !== args.gpus.length - 1) {
          throw new Error('Choose one layer split point between each pair of GPUs.');
        }
      }
    }
  }

  function replaceConfigInPlace(target, updated) {
    for (const key of Object.keys(target)) {
      if (!(key in updated)) delete target[key];
    }
    Object.assign(target, updated);
  }

  function buildConfig(args, config, drafter = null) {
    if (isPolyConfig(config)) {
      return buildPolyConfig(args, config);
    }

    const noReader = args.visionUnavailable === true;
    const vision = runtimeVision(config, noReader ? 'no' : args.vision);
    const visionPreferences =
      args.vision !== undefined && !noReader
        ? {
            ui_vision_enabled: args.vision !== 'no',
            ui_vision_device: args.vision === 'no' ? (config.ui_vision_device ?? 'yes') : args.vision,
            ui_vision_chosen: true,
          }
        : {};

    const rawValues = args.values ?? {};
    const clearedReserve =
      'vram_reserve_mib' in rawValues &&
      (rawValues.vram_reserve_mib === null || rawValues.vram_reserve_mib === '');
    const reserveBase = clearedReserve
      ? {
          ...config,
          vram_reserve_mib: undefined,
          [USER_KEY]: setUserFlag(config[USER_KEY], '--vram-reserve-mib', null),
        }
      : config;

    let mine = captureUserArgs(reserveBase);
    const askedReserve = clearedReserve
      ? null
      : reserveChoice({ ...reserveBase, [USER_KEY]: mine }, snapshot.hardware, rawValues).asked;
    if (askedReserve !== null) {
      mine = setUserFlag(mine, '--vram-reserve-mib', askedReserve);
    }

    const resources = args.resourceProfile
      ? resourceSettings(
          { ...reserveBase, [USER_KEY]: mine, vision },
          snapshot.hardware,
          args.resourceProfile,
          modelArena(args.model),
          rawValues
        )
      : null;

    const validatedValues = validateNativeSettings(rawValues);
    const {
      low_ram_mode: wantLowRam,
      attention_mode: wantAttention,
      subquad_clsa_group: wantClsaGroup,
      ...restValidated
    } = validatedValues;

    let cfg = {
      ...config,
      ...visionPreferences,
      ...(args.contextChosen === true ? { ui_context_chosen: true } : {}),
      ...(resources ? { ...resources, ui_resource_profile: args.resourceProfile } : {}),
      host: '127.0.0.1',
      open_browser: false,
      ...restValidated,
      vision,
    };

    if (wantLowRam !== undefined) cfg = applyLowRamMode(cfg, wantLowRam);
    if (wantAttention !== undefined) cfg = applyAttentionMode(cfg, wantAttention);
    if (wantClsaGroup !== undefined) cfg = applySubquadClsaGroup(cfg, wantClsaGroup);

    applyGpuSelection(cfg, args, config);

    if (!isNativeStrata(cfg) && cfg.vram_reserve_mib !== undefined && cfg.vram_reserve_mib !== null) {
      cfg.args = [...(cfg.args ?? [])];
      const at = cfg.args.indexOf('--vram-reserve-mib');
      if (at >= 0) cfg.args.splice(at, 2);
      cfg.args.push('--vram-reserve-mib', String(cfg.vram_reserve_mib));
    }

    if (isLing32(cfg) && cfg.ling_skip !== undefined) {
      if (LING32_SKIP_CHOICES.includes(cfg.ling_skip)) {
        mine = setUserFlag(
          mine,
          LING32_SKIP_FLAG,
          cfg.ling_skip === 'medium' ? LING32_SKIP_MEDIUM : null
        );
        cfg.args = withoutLing32Skip(cfg.args);
      }
      delete cfg.ling_skip;
    } else if (!isLing32(cfg)) {
      delete cfg.ling_skip;
    }

    if (mine.length) {
      cfg.args = mergeUserArgs(cfg.args ?? [], mine);
      cfg[USER_KEY] = mine;
    } else {
      delete cfg[USER_KEY];
    }

    if (cfg.vision) {
      if (cfg.vision_tokens != null) cfg.vision = { ...cfg.vision, max_tokens: cfg.vision_tokens };
      if (cfg.vision_min_tokens != null) cfg.vision = { ...cfg.vision, min_tokens: cfg.vision_min_tokens };
    }

    cfg.mcp = {
      ...(cfg.mcp ?? {}),
      ...(cfg.mcp_timeout_s != null ? { timeout_s: cfg.mcp_timeout_s } : {}),
      ...(cfg.mcp_max_rounds != null ? { max_rounds: cfg.mcp_max_rounds } : {}),
      ...(cfg.mcp_max_result_chars != null ? { max_result_chars: cfg.mcp_max_result_chars } : {}),
    };

    if (cfg.drafting) reconcileDrafting(cfg, cfg.drafting);
    if ((cfg.mtp === false || cfg.drafting === 'off') && isHy4Gguf(cfg)) {
      cfg.args = withoutHy4GgufDrafting(cfg.args);
    } else if ((cfg.mtp === false || cfg.drafting === 'off') && Array.isArray(cfg.args)) {
      cfg.args = withoutDraftLayer(cfg.args);
    }

    if (cfg.drafting === 'mtp' && isHy4Gguf(cfg) && !cfg.args.includes('--mtp')) {
      cfg.args = [...withoutHy4GgufDrafting(cfg.args), '--mtp', '--draft-tokens', '3'];
    }
    if (
      cfg.drafting === 'mtp' &&
      (cfg.arch === 'qwen35moe' || /^(qwen3\.6-|ornith-1\.5-35b)/i.test(cfg.model_name ?? '')) &&
      !cfg.args.includes('--mtp')
    ) {
      cfg.args = [...cfg.args, '--mtp', '2'];
    }

    if (isNativeStrata(cfg)) {
      const disableVision =
        noReader || args.vision === 'no' || (args.vision === undefined && config.ui_vision_enabled === false);
      if (disableVision && Array.isArray(cfg.args)) {
        cfg.args = withoutNativeStrataVision(cfg, cfg.args);
      }
    } else if (!cfg.vision && Array.isArray(cfg.args)) {
      cfg.args = withoutVisionFlag(cfg.args);
    }

    if (isQwen4(cfg) && cfg.q4_loop !== undefined) {
      const choice = cfg.q4_loop;
      delete cfg.q4_loop;
      if (QWEN4_LOOP_CHOICES.includes(choice)) {
        const loopPath = qwen4LoopPath(cfg, repo());
        if (choice !== 'off' && qwen4LoopReadyFor(cfg) && !loopPath) {
          throw new Error(QWEN4_LOOP_MISSING);
        }
        replaceConfigInPlace(cfg, qwen4WithLoop(cfg, choice, loopPath));
      }
    } else if (!isQwen4(cfg)) {
      delete cfg.q4_loop;
    }

    if (isQwen4(cfg)) {
      const clean = qwen4WithoutStaleLoop(cfg);
      if (clean !== cfg) replaceConfigInPlace(cfg, clean);
    }

    if (isQwen4(cfg) && !qwen4MtpReadyFor(cfg)) {
      delete cfg.q4_mtp;
      delete cfg[QWEN4_MTP_KEY];
      delete cfg[QWEN4_MTP_MODE_KEY];
    } else if (isQwen4(cfg) && cfg.q4_mtp !== undefined) {
      if (cfg.q4_mtp !== null) {
        for (const [k, v] of Object.entries(qwen4MtpPatch(cfg.q4_mtp))) {
          if (v === null) delete cfg[k];
          else cfg[k] = v;
        }
      }
      delete cfg.q4_mtp;
    } else if (!isQwen4(cfg)) {
      delete cfg.q4_mtp;
    }

    if (isQwen4(cfg) && !qwen4VisionReadyFor(cfg) && Array.isArray(cfg.args)) {
      cfg.args = withoutQwen4Vision(cfg.args);
    }

    if (args.values?.lora_adapter !== undefined || args.values?.lora_scale !== undefined) {
      const curLora = loraConfigOf(cfg);
      const wantAdapter =
        args.values?.lora_adapter !== undefined ? args.values.lora_adapter : curLora.adapter;
      const wantScale = args.values?.lora_scale !== undefined ? args.values.lora_scale : curLora.scale;
      replaceConfigInPlace(cfg, withLoraConfig(cfg, wantAdapter, wantScale));
    } else if (autoFlashNextLora(cfg, snapshot.hardware)) {
      const adapter = loraState().flashNextDefault;
      if (adapter) cfg.lora_adapter = adapter;
    }

    if (isLing32(cfg) && cfg.ling_mtp !== undefined) {
      if (cfg.ling_mtp !== null) {
        for (const [k, v] of Object.entries(ling32MtpPatch(cfg.ling_mtp))) {
          if (v === null) delete cfg[k];
          else cfg[k] = v;
        }
      }
      delete cfg.ling_mtp;
    }

    if (isQwen4(cfg)) {
      if (cfg.mtp === false) {
        delete cfg[QWEN4_MTP_KEY];
      } else if (cfg.mtp === true && !cfg[QWEN4_MTP_KEY]) {
        const at = (cfg.args ?? []).findIndex(a => a === '--native' || a === '--model');
        const modelArg = at >= 0 ? cfg.args[at + 1] : null;
        const sidecar = modelArg ? join(dirname(resolve(repo(), modelArg)), QWEN4_MTP_FILE) : null;
        if (sidecar && existsSync(sidecar)) cfg[QWEN4_MTP_KEY] = sidecar;
      }
    }

    if (isLing32(cfg)) {
      if (cfg.mtp === false) {
        delete cfg[LING32_MTP_KEY];
      } else if (cfg.mtp === true && !cfg[LING32_MTP_KEY]) {
        const modelArg = argString(cfg.args, '--model');
        const sidecar = modelArg ? join(dirname(resolve(repo(), modelArg)), LING32_MTP_FILE) : null;
        if (sidecar && existsSync(sidecar)) cfg[LING32_MTP_KEY] = sidecar;
      }
    }

    for (const arg of cfg.args ?? []) {
      if (arg.endsWith('.gguf') && !existsSync(resolve(repo(), arg))) {
        throw new Error(
          'An engine argument names a missing GGUF. Restore the saved arguments or repair the files.'
        );
      }
    }
    for (const arg of cfg.args ?? []) {
      if (isNativeStrata(cfg) && arg.endsWith('.strata') && !existsSync(resolve(repo(), arg))) {
        const familyLabel = isInkling(cfg)
          ? 'An Inkling-2-Mini'
          : isLing32(cfg)
            ? 'A Ling-3.2-Air'
            : isQwen4(cfg)
              ? 'A Qwen4-35B-A3B'
              : 'A Hy4-Flash';
        throw new Error(
          `${familyLabel} file is missing. Restore the saved arguments or download the model again.`
        );
      }
    }

    if (isFlashNext(cfg) && args.values?.flash_loop !== undefined) {
      cfg.flash_loop = args.values.flash_loop;
    }
    const flashLaunch = withFlashNextLoop(cfg, snapshot.hardware);
    Object.assign(cfg, routeLoraEngine(flashLaunch, snapshot.hardware));

    const canChooseParallel =
      packaged &&
      !cfg.polystrata_flash_loop_engine &&
      !isHy4(cfg) &&
      !isLing32(cfg) &&
      !isQwen4(cfg);
    const parallelChoice = canChooseParallel
      ? chooseParallel({
          config: cfg,
          values: rawValues,
          drafter,
          hardware: snapshot.hardware?.gpus?.length
            ? snapshot.hardware
            : { gpus: hardwareProbe() ?? [] },
        })
      : null;

    let parallelNote = null;
    if (packaged && cfg.fit_max_tokens === undefined) cfg.fit_max_tokens = true;
    if (cfg.effort_position === undefined) cfg.effort_position = 'end';
    if (isInkling(cfg) && cfg.env?.STRATA_INKLING_SHARED_PREFIX === undefined) {
      cfg.env = { ...(cfg.env ?? {}), STRATA_INKLING_SHARED_PREFIX: '1' };
    }
    if (isQwen4(cfg) && cfg.parallel !== undefined) {
      const slots = qwen4ParallelFor(cfg);
      if (slots === undefined) delete cfg.parallel;
      else cfg.parallel = slots;
    }
    if (parallelChoice) {
      const applied = applyParallel(cfg, parallelChoice);
      replaceConfigInPlace(cfg, applied.cfg);
      parallelNote = applied.note;
    }
    if (isInkling(cfg)) {
      const mib = slotCacheMib({
        parallel: cfg.parallel,
        ramGb: snapshot.hardware?.ram_gb,
        configured: cfg.slot_cache_mib,
      });
      if (mib > 0) cfg.slot_cache_mib = mib;
    }

    const driverReserve = usesSlateDriver(cfg, snapshot.hardware);
    const baseLaunch = hipMemoryGuard(
      hipStagedEnv(withRamReserve(cfg, ramReserve().gib), snapshot.hardware),
      snapshot.hardware
    );
    const launch = isQwen4(baseLaunch)
      ? qwen4GgufResources(baseLaunch, args.resourceProfile, snapshot.hardware, ramReserve().gib)
      : baseLaunch;

    if (isQwen4(launch) && Array.isArray(launch.args)) {
      const strataRamReserveReady =
        snapshot.catalog?.families
          ?.find(f => f.family === 'qwen4-35b-a3b')
          ?.sizes?.some(s => s.qwen4?.ram_reserve_ready === true) === true;
      launch.args = qwen4RamReserveArgs(
        launch,
        args.resourceProfile ?? launch.ui_resource_profile ?? 'work',
        snapshot.hardware?.ram_gb,
        qwen4ConfigRamReserve(launch, ramReserve().gib),
        { strata: strataRamReserveReady }
      );
      launch.args = qwen4VramReserveArgs(
        launch,
        args.resourceProfile ?? launch.ui_resource_profile ?? 'work',
        askedReserve,
        snapshot.hardware
      );
    }
    if (!driverReserve && isLing32(launch) && Array.isArray(launch.args)) {
      launch.args = ling32ReserveArgs(launch, args.resourceProfile, snapshot.hardware);
    }
    if (args.resourceProfile && Array.isArray(launch.args)) {
      launch.args = launchBudgetArgs(launch, args.resourceProfile);
    }

    if (!isNativeStrata(launch) && !isPolyConfig(launch) && Array.isArray(launch.args)) {
      let spread;
      if (launch.prompt_cache_spread === false) spread = false;
      else if (launch.prompt_cache_spread === true) spread = true;
      else if (mine.includes('--prompt-cache-spread')) spread = true;
      else spread = promptCacheSpread().enabled;

      if (spread) launch.args = withPromptCacheSpread(launch.args);
      else if (launch.prompt_cache_spread === false) {
        launch.args = withoutPromptCacheSpread(launch.args);
      }
    } else if (isPolyConfig(launch) && Array.isArray(launch.args)) {
      launch.args = withoutPromptCacheSpread(launch.args);
    }

    const finalCfg = offloadLaunch(
      applyLoraLaunch(withQwen4Dflash2(launch, snapshot.hardware), snapshot.hardware),
      args.values,
      snapshot.hardware,
      cfg,
      ramReserve().gib,
      offloadBudget().mib
    );

    return {
      cfg: finalCfg,
      resources,
      visionPreferences,
      parallelChoice,
      parallelNote,
    };
  }

  function unloadsRunning(args) {
    return instances.size > 0 && args?.multiple !== true;
  }

  async function draftPlan(args, configFile, { noSplit = false } = {}) {
    const saved = readJson(configFile);
    if (isFlashNext(saved) && (args.values?.flash_loop ?? saved.flash_loop ?? 'off') !== 'off') {
      return null;
    }
    if (
      isPolyConfig(saved) ||
      isInkling(saved) ||
      isHy4(saved) ||
      isLing32(saved) ||
      isQwen4(saved) ||
      isHy4Gguf(saved)
    ) {
      return null;
    }
    if (!packaged || typeof control.draftingPlan !== 'function') return null;

    const asked = args.values?.drafting;
    try {
      return await withPlanFile(args, configFile, planFile =>
        control.draftingPlan({
          configPath: planFile,
          ...(asked === undefined ? {} : { mode: asked === null ? 'auto' : asked }),
          ...(noSplit ? { noSplit: true } : {}),
          ...(unloadsRunning(args) ? { unloading: true } : {}),
        })
      );
    } catch {
      return null;
    }
  }

  async function withPlanFile(args, configFile, use) {
    let planFile = configFile;
    let temporary = null;
    if (Array.isArray(args.gpus) && args.gpus.length && args.gpus.every(Number.isInteger)) {
      try {
        const work = join(directory, 'native-instances');
        mkdirSync(work, { recursive: true });
        temporary = join(work, `drafting-plan-${randomUUID()}.json`);
        writeJsonAtomic(temporary, {
          ...readJson(configFile),
          gpu: args.gpus.length === 1 ? args.gpus[0] : args.gpus,
        });
        planFile = temporary;
      } catch {
        temporary = null;
        planFile = configFile;
      }
    }
    try {
      return await use(planFile);
    } finally {
      if (temporary) {
        try {
          rmSync(temporary, { force: true });
        } catch {
          // Best-effort temp cleanup.
        }
      }
    }
  }

  function autoChoice(value) {
    return value == null || String(value).toLowerCase() === 'auto';
  }

  async function fetchAutoDrafter(job, args, configFile, drafts, { noSplit = false, after } = {}) {
    if (
      !packaged ||
      typeof control.draftingFetch !== 'function' ||
      drafts?.needed !== true ||
      !autoChoice(readJson(configFile).drafting)
    ) {
      return false;
    }
    job.engineAbort ??= new AbortController();
    try {
      if (job.state === 'running') {
        drafterDownloadStart(job, drafts);
        emit();
      }
      const got = await withPlanFile(args, configFile, planFile =>
        control.draftingFetch({
          configPath: planFile,
          mode: 'auto',
          throttle: true,
          ...(noSplit ? { noSplit: true } : {}),
          ...(unloadsRunning(args) ? { unloading: true } : {}),
          signal: job.engineAbort.signal,
          onEvent: drafterProgress(job, emit),
        })
      );
      if (job.state === 'running' && after) {
        job.summary = after;
        job.details = undefined;
        emit();
      }
      return got?.pack != null && got?.skipped !== true;
    } catch (error) {
      if (job.state === 'running') {
        job.drafterNote = error.message;
        if (after) {
          job.summary = after;
          job.details = undefined;
        }
        emit();
      }
      return false;
    }
  }

  async function installMtpLayer(job, args, config, { keepRunning = false } = {}) {
    const fam = snapshot.catalog?.families?.find(f => f.sizes.some(s => s.id === args.model));
    const size = fam?.sizes.find(s => s.id === args.model);
    if (!fam || !size) return;

    job.summary = 'Downloading the MTP drafter…';
    emit();

    const nativeArg = argString((config.args ?? []).map(String), '--native') ?? '';
    try {
      await install(job, {
        family: fam.family,
        model: size.model,
        drafter: 'mtp',
        vision: args.vision ?? (config.vision ? 'yes' : 'no'),
        ...(nativeArg ? { gguf_dir: dirname(nativeArg) } : {}),
        ...(keepRunning ? { drafterOnly: true } : {}),
      });
      const layer = argString((config.args ?? []).map(String), '--mtp') ?? '';
      if (
        layer &&
        !existsSync(join(layer, 'experts.bin')) &&
        !existsSync(join(dirname(layer), 'mtp-q2_0.gguf'))
      ) {
        if (job.state === 'running') {
          job.drafterNote = MTP_OFFLINE_NOTE;
          emit();
        }
        return false;
      }
      return true;
    } catch {
      if (job.state === 'running') {
        job.drafterNote = 'The MTP drafter could not be downloaded.';
        emit();
      }
      return false;
    }
  }

  async function prepareDrafter(job, args, cfg, configFile, drafts, { noSplit = false } = {}) {
    const asked = args.values?.drafting;
    if (asked !== undefined) {
      rememberSetting(configFile, 'drafting', asked === null || asked === 'auto' ? null : asked);
    }
    if (
      !packaged ||
      typeof control.draftingFetch !== 'function' ||
      asked === undefined ||
      drafts?.needed !== true ||
      args.downloadDrafter !== true
    ) {
      return;
    }

    const work = join(directory, 'native-instances');
    mkdirSync(work, { recursive: true });
    const probe = join(work, `drafting-${randomUUID()}.json`);
    try {
      writeFileSync(probe, JSON.stringify(cfg), { mode: 0o600 });
      job.engineAbort ??= new AbortController();
      if (job.state === 'running') {
        drafterDownloadStart(job, drafts);
        emit();
      }
      await control.draftingFetch({
        configPath: probe,
        mode: cfg.drafting ?? 'auto',
        ...(noSplit ? { noSplit: true } : {}),
        ...(unloadsRunning(args) ? { unloading: true } : {}),
        signal: job.engineAbort.signal,
        onEvent: drafterProgress(job, emit),
      });
      if (job.state === 'running') {
        job.summary = 'Loading the model…';
        job.details = undefined;
        emit();
      }
    } catch (error) {
      if (job.state === 'running') {
        job.drafterNote = error.message;
        job.summary =
          drafts.mtp_here === false
            ? 'The DFlash2 drafter could not be downloaded, so the model starts without a drafter. Loading the model…'
            : 'The DFlash2 drafter could not be downloaded. The model starts with the draft layer instead. Loading the model…';
        emit();
      }
    } finally {
      try {
        rmSync(probe, { force: true });
      } catch {
        // Best-effort cleanup.
      }
    }
  }

  function drafterOfferOf(drafts, config, args, ignoreDeclined = false) {
    if (!drafts) return null;
    const asked = args?.values?.drafting;
    const mode = String((asked !== undefined ? asked : config?.drafting) ?? 'auto').toLowerCase();
    if (mode === 'off' || config?.mtp === false) return null;
    if (!ignoreDeclined && config?.ui_drafter_offer === 'declined' && !(asked === 'mtp' || asked === 'dflash2')) {
      return null;
    }
    if (drafts.needed === true) return { kind: 'dflash2', gb: Number(drafts.gb) || null };
    if (drafts.mtp_needed === true) return { kind: 'mtp', gb: Number(drafts.mtp_gb) || 5.2 };
    return null;
  }

  async function drafterDownload(job, args) {
    if (!safeId(args.model)) throw new Error('Choose an installed model.');
    const { path: configFile } = recordFile(args.model);
    let config = readJson(configFile);
    rememberSetting(configFile, 'ui_drafter_offer', null);

    const own = {
      model: args.model,
      multiple: true,
      ...(args.vision !== undefined ? { vision: args.vision } : {}),
    };
    const drafts = await draftPlan(own, configFile);
    if (!drafts || (drafts.needed !== true && drafts.mtp_needed !== true)) {
      return { summary: 'The draft layer is already on this computer.' };
    }

    if (drafts.mtp_needed === true) {
      await installMtpLayer(job, own, config, { keepRunning: true });
    } else {
      config = readJson(configFile);
      const fetchedAuto = await fetchAutoDrafter(
        job,
        own,
        configFile,
        { ...drafts, needed: true },
        { after: 'Downloading the drafter…' }
      );
      if (!fetchedAuto) {
        try {
          await prepareDrafter(
            job,
            { ...own, values: { drafting: config.drafting ?? null }, downloadDrafter: true },
            config,
            configFile,
            drafts
          );
        } catch {
          // Verified via draftPlan below.
        }
      }
    }

    const after = await draftPlan(own, configFile);
    const isReady = Boolean(after) && after.needed !== true && after.mtp_needed !== true;
    for (const instance of instances.values()) {
      if (instance.model === args.model && isReady) {
        instance.drafterOffer = null;
        instance.drafterMissing = null;
        instance.drafterReady = true;
      }
    }
    emit();

    if (isReady) {
      const running = [...instances.values()].some(i => i.model === args.model && i.status === 'ready');
      return {
        summary: running
          ? 'Draft layer ready: used from the next load. Reload the model to use it now.'
          : 'Draft layer ready: used from the next load.',
        ...(running ? { reload: true } : {}),
      };
    }
    throw new Error(
      job.drafterNote ?? 'The draft layer could not be downloaded. It is offered again next time.'
    );
  }

  async function declineDrafter(_job, args) {
    if (!safeId(args.model)) throw new Error('Choose an installed model.');
    const { path: configFile } = recordFile(args.model);
    rememberSetting(configFile, 'ui_drafter_offer', 'declined');
    for (const instance of instances.values()) {
      if (instance.model === args.model) instance.drafterOffer = null;
    }
    emit();
    return { summary: 'Not now. The Drafting choice keeps the download.' };
  }

  function rememberSetting(configFile, key, value) {
    try {
      const current = readJson(configFile);
      if (value === null ? !(key in current) : current[key] === value) return;
      const next = { ...current };
      if (value === null) delete next[key];
      else next[key] = value;
      writeJsonAtomic(configFile, next, { trailingNewline: true });
    } catch {
      // Launch proceeds with the in-memory choice if config directory is read-only.
    }
  }

  async function noteContext(job, instance, key) {
    try {
      const response = await fetcher(`http://127.0.0.1:${instance.port}/v1/models`, {
        headers: { authorization: `Bearer ${key}` },
        signal: AbortSignal.timeout(2000),
      });
      if (!response.ok) return;
      const announced = announcedContext(await response.json());
      const asked = Number(instance.context);
      const use = effectiveContext(asked, announced);
      if (announced > 0 && asked > 0 && use < asked) {
        instance.askedContext = asked;
        instance.context = use;
        const note = announcedContextNote(asked, announced);
        if (note) job.details = [job.details, note].filter(Boolean).join('\n');
      }
    } catch {
      // Keep requested context when /v1/models metadata is unavailable.
    }
  }

  async function noteDrafting(job, instance, key) {
    let note = '';
    let fellBack = false;
    try {
      const response = await fetcher(`http://127.0.0.1:${instance.port}/metrics`, {
        headers: { authorization: `Bearer ${key}` },
        signal: AbortSignal.timeout(2000),
      });
      if (response.ok) {
        const engine = (await response.json())?.engine;
        note = String(engine?.drafting_note ?? '');
        fellBack = engine?.split_fallback === true;
        instance.slotCache = Number(engine?.slot_cache_mib) || 0;
        if (engine && 'conversation_cache_mib' in engine) {
          instance.convCache = Number(engine.conversation_cache_mib) || 0;
        }
      }
    } catch {
      // Optional metrics enrichment.
    }
    const lines = [job.drafterNote, fellBack ? SPLIT_FELL_BACK : instance.splitNote, note].filter(Boolean);
    if (lines.length) {
      job.details = [job.details, ...lines].filter(Boolean).join('\n');
    }
  }

  const askedPictures = value => ['yes', 'gpu', 'cpu'].includes(value);
  const pictureFileGone = config =>
    !config.vision?.mmproj || !existsSync(resolve(repo(), String(config.vision.mmproj)));

  function pictureCard(config) {
    const make = snapshot.hardware?.engine_vendor;
    const named = Array.isArray(config.gpu)
      ? config.gpu
      : config.gpu === undefined || config.gpu === null
        ? null
        : [config.gpu];
    const cards = (snapshot.hardware?.gpus ?? []).filter(
      g =>
        g.usable !== false &&
        (!make || !g.vendor || g.vendor === make) &&
        (!named || named.includes(g.index))
    );
    const best = [...cards].sort((a, b) => (Number(b.vram_gb) || 0) - (Number(a.vram_gb) || 0))[0];
    return best
      ? {
          vram_gb: Number(best.vram_gb) || 0,
          make: best.vendor ?? make ?? null,
          arch: best.arch ?? null,
        }
      : null;
  }

  function resolvePictureFallbackData(modelId) {
    const here = snapshot.installed?.models?.find(m => m.model === modelId);
    try {
      return (
        here?.runDataFolder ??
        here?.dataFolder ??
        nativeDataDirectory(preferences.downloadDirectory ?? modelsDirectory?.()) ??
        null
      );
    } catch {
      return here?.runDataFolder ?? here?.dataFolder ?? null;
    }
  }

  function pictureProgressHandler(job) {
    return event => {
      if (event?.event !== 'progress' || job.state !== 'running') return;
      const total = Number(event.total) || 0;
      const done = Number(event.done) || 0;
      if (/^Checking/i.test(String(event.step))) {
        job.summary = PICTURES_WORDS.check;
      } else {
        job.summary = PICTURES_WORDS.download;
        if (total > 0) {
          job.result = {
            install: {
              download: {
                file: 'picture reader',
                done_gb: done / 1e9,
                total_gb: total / 1e9,
                remaining_gb: Math.max(0, total - done) / 1e9,
                percent: Math.min(99, Math.floor((100 * done) / total)),
              },
            },
          };
        }
      }
      emit();
    };
  }

  function handlePictureFetchError(job, args, config, error, strict) {
    job.result = null;
    if (job.state !== 'running') return { config, args, note: null };
    const code = error?.code;
    const details = error?.output?.error?.details;
    append(args.model, `Picture files: ${error?.message ?? error}${details ? ` (${details})` : ''}`);
    if (strict) {
      const msg = PLAIN_PICTURE_CODES.includes(code)
        ? String(error.message)
        : 'The picture files could not be downloaded. Try again.';
      throw Object.assign(new Error(msg), { details: details ? [details] : undefined });
    }
    job.summary = PICTURES_WORDS.loading;
    job.details = undefined;
    emit();
    const note =
      code === 'offline'
        ? PICTURES_WORDS.offline
        : code === 'disk'
          ? PICTURES_WORDS.disk
          : PICTURES_WORDS.failed;
    return {
      config,
      args: { ...args, vision: 'no', visionUnavailable: true },
      note,
    };
  }

  async function ensurePictures(job, args, configFile, config, { strict = false, missing = false } = {}) {
    const keep = { config, args, note: null };
    if (
      !packaged ||
      args.visionUnavailable === true ||
      args.vision === 'no' ||
      (args.vision === undefined && config.ui_vision_enabled === false)
    ) {
      return keep;
    }

    const readerKind = isPolyConfig(config) && polyReaderKind(config);
    if (readerKind) {
      job.abort ??= new AbortController();
      job.summary = PICTURES_WORDS.check;
      emit();
      try {
        const engine =
          readerKind === 'nemoVision' || readerKind === 'museVision'
            ? null
            : (await control.engine()).engine;
        const engineRoot = engine?.root || (engine?.exe && dirname(engine.exe));
        const vision = await preparePolyReader(config, readerKind, engineRoot, {
          signal: job.abort.signal,
          progress: () => {
            job.summary = PICTURES_WORDS.download;
            emit();
          },
        });
        if (job.state !== 'running') return keep;
        const next = { ...config, vision };
        if (JSON.stringify(config.vision) !== JSON.stringify(vision)) {
          writeModelConfig(configFile, next);
        }
        job.summary = PICTURES_WORDS.loading;
        emit();
        return { ...keep, config: next };
      } catch (error) {
        if (job.state !== 'running') return keep;
        append(args.model, `Picture files: ${error.message}`);
        if (strict || (readerKind === 'nemoVision' && askedPictures(args.vision))) {
          throw error;
        }
        job.summary = PICTURES_WORDS.loading;
        emit();
        return {
          config,
          args: { ...args, vision: 'no', visionUnavailable: true },
          note: PICTURES_WORDS.failed,
        };
      }
    }

    if (isNativeStrata(config)) {
      const pictureFamily = isLing32(config)
        ? 'ling-3.2-air'
        : isQwen4(config)
          ? 'qwen4-35b-a3b'
          : isInkling(config)
            ? 'inkling-2-mini'
            : 'hy4-flash';
      const shard = nativeStrataVisionShard(config);
      const asked = askedPictures(args.vision);
      if (shard && !missing && existsSync(resolve(repo(), shard))) return keep;
      if (isHy4Gguf(config)) {
        return asked || shard
          ? { config, args: { ...args, vision: 'no', visionUnavailable: true }, note: PICTURES_WORDS.gone }
          : keep;
      }
      if (!asked) {
        const none = { ...args, vision: 'no', visionUnavailable: true };
        return shard ? { config, args: none, note: PICTURES_WORDS.gone } : keep;
      }
      if (typeof control.picturesFetch !== 'function') {
        return { config, args: { ...args, vision: 'no', visionUnavailable: true }, note: PICTURES_WORDS.gone };
      }

      job.abort = new AbortController();
      job.summary = PICTURES_WORDS.download;
      job.details = undefined;
      emit();
      try {
        const engine = await control.engine().catch(() => null);
        const got = await control.picturesFetch({
          configPath: configFile,
          engineDir: engine?.engine?.root ?? '',
          vision: args.vision,
          dataDir: resolvePictureFallbackData(args.model),
          family: pictureFamily,
          hardware: pictureCard(config),
          signal: job.abort.signal,
          onEvent: pictureProgressHandler(job),
        });
        if (job.state !== 'running') return keep;
        const nextArgs = [...withoutNativeStrataVision(config, config.args), '--vision', got.mmproj];
        const next = {
          ...config,
          args: nextArgs,
          ...(Array.isArray(config.args_written) ? { args_written: [...nextArgs] } : {}),
        };
        writeModelConfig(configFile, next);
        if (got.note) append(args.model, `Picture files: ${got.note}`);
        job.result = null;
        job.summary = PICTURES_WORDS.loading;
        job.details = undefined;
        emit();
        return { config: next, args, note: null };
      } catch (error) {
        return handlePictureFetchError(job, args, config, error, strict);
      }
    }

    const prepared = Boolean(config.vision);
    const asked = askedPictures(args.vision);
    if (prepared && !missing && !(asked && pictureFileGone(config))) return keep;
    if (!asked) {
      const none = { ...args, vision: 'no', visionUnavailable: true };
      return prepared ? { config, args: none, note: PICTURES_WORDS.gone } : keep;
    }
    if (typeof control.picturesFetch !== 'function') return keep;

    job.abort = new AbortController();
    job.summary = PICTURES_WORDS.download;
    job.details = undefined;
    emit();
    try {
      const engine = await control.engine();
      const engineDir = engine?.engine?.root;
      if (!engineDir) {
        throw Object.assign(new Error('This engine has no picture reader.'), { code: 'no_reader' });
      }
      const family =
        snapshot.catalog?.families?.find(f => f.sizes?.some(s => s.id === args.model))?.family ?? null;
      const got = await control.picturesFetch({
        configPath: configFile,
        engineDir,
        vision: args.vision,
        dataDir: resolvePictureFallbackData(args.model),
        family,
        hardware: pictureCard(config),
        signal: job.abort.signal,
        onEvent: pictureProgressHandler(job),
      });
      if (job.state !== 'running') return keep;
      const next = { ...config, vision: got.vision };
      writeModelConfig(configFile, next);
      if (got.note) append(args.model, `Picture files: ${got.note}`);
      job.result = null;
      job.summary = PICTURES_WORDS.loading;
      job.details = undefined;
      emit();
      return { config: next, args, note: null };
    } catch (error) {
      return handlePictureFetchError(job, args, config, error, strict);
    }
  }

  async function picturesOnly(job, args) {
    await refresh(true);
    if (job.state !== 'running') return;
    const { entry, path: configFile } = recordFile(args.model);
    const config = checkedSettingsConfig(readFileSync(configFile, 'utf8'));
    if (!packaged) {
      throw new Error('The picture files are downloaded by the installed app.');
    }
    const nativeShard = nativeStrataVisionShard(config);
    const alreadyReady = isNativeStrata(config)
      ? Boolean(nativeShard && !entry.picturesMissing && existsSync(resolve(repo(), nativeShard)))
      : Boolean(config.vision && !entry.picturesMissing && !pictureFileGone(config));
    if (alreadyReady) {
      return { summary: 'The picture files are ready.' };
    }
    await ensurePictures(
      job,
      { ...args, vision: askedPictures(args.vision) ? args.vision : 'yes' },
      configFile,
      config,
      { strict: true, missing: entry.picturesMissing === true }
    );
    if (job.state !== 'running') return;
    await refresh(true);
    return { summary: 'The picture files are ready.' };
  }

  // Serialize load and detached owner shutdown so profile slots cannot collide after cancellation.
  function loadEngine(job, args) {
    const load = { job, instance: null, starting: false, cancellation: null };
    loading.set(job.id, load);
    load.task = runLoad(job, args, load).finally(() => {
      if (!load.cancellation) loading.delete(job.id);
    });
    return load.task;
  }

  async function cancelLoad(load) {
    const { job } = load;
    job.state = 'cancelling';
    job.summary = 'Stopping…';
    job.engineAbort?.abort();
    job.abort?.abort();
    emit();

    try {
      while (load.starting && typeof control?.status === 'function') {
        const status = await control.status(load.instance.profile).catch(() => null);
        if (!load.starting) break;
        if (status && ['starting', 'ready'].includes(status.state)) {
          try {
            await control.stop(load.instance.profile);
          } catch (error) {
            append(load.instance.id, error.message);
          }
          break;
        }
        await sleep(250);
      }
      await load.task.catch(() => {});
      const target = load.instance;
      if (target && instances.get(target.id) === target) {
        await unload(target.id);
      }
      Object.assign(job, {
        state: 'cancelled',
        summary: 'Stopped.',
        finishedAt: new Date().toISOString(),
      });
    } catch (error) {
      Object.assign(job, {
        state: 'error',
        error: error.message,
        summary: error.message,
        finishedAt: new Date().toISOString(),
      });
      throw error;
    } finally {
      loading.delete(job.id);
      emit();
    }
    return state();
  }

  function tryWriteConfigExact(configFile, nextConfig) {
    try {
      writeConfigExact(configFile, nextConfig);
      return true;
    } catch {
      return false;
    }
  }

  async function runLoad(job, args, load) {
    repairAllControlPaths();
    await refresh(true);
    if (job.state !== 'running') return;

    const { entry, path: configFile } = recordFile(args.model);
    if (entry.retired) throw new Error(entry.retired.refusal);

    let config = checkedSettingsConfig(readFileSync(configFile, 'utf8'));
    if (packaged && !isNativeStrata(config) && !isPolyConfig(config)) {
      const engine = await control.engine();
      if (!engine.usable) {
        throw new Error(ENGINE_NOT_RECOGNISED + (engine.notice ? ` ${engine.notice}` : ''));
      }
    }
    if (!entry.ready) {
      const error = missingFilesError(args.model, entry.missing);
      append(args.model, error.details[0]);
      throw error;
    }

    job.abort ??= new AbortController();
    config = relocateModelResources(config);
    await prepareModelResources(config, args.values, {
      signal: job.abort.signal,
      progress: row => {
        const mb = (row.bytes / 1e6).toFixed(1);
        const done =
          Number.isFinite(row.done) && row.done > 0 && row.done < row.bytes
            ? `${(row.done / 1e6).toFixed(1)} / ${mb} MB`
            : `${mb} MB`;
        job.summary = `Preparing model resource: ${row.file} (${done})`;
        emit();
      },
    });
    if (job.state !== 'running') return;

    if (externalRunning().length) {
      throw new Error(
        'A PolyStrata server is already running outside this UI. Stop it before loading here, or connect its API in Settings → Models.'
      );
    }
    if (args.multiple && instances.size >= 8) {
      throw new Error(
        'Unload an instance before adding another. Up to eight native instances can run here.'
      );
    }

    if (
      isLing32(config) &&
      LING32_SKIP_CHOICES.includes(args.values?.ling_skip) &&
      ling32SkipChoice(config) !== args.values.ling_skip
    ) {
      const saved = ling32WithSkip(config, args.values.ling_skip);
      if (tryWriteConfigExact(configFile, saved)) config = saved;
    }

    const q4LoopWant = qwen4LoopReadyFor(config)
      ? args.values?.q4_loop
      : isQwen4(config) && qwen4LoopChoice(config) !== 'off'
        ? 'off'
        : undefined;
    if (
      isQwen4(config) &&
      QWEN4_LOOP_CHOICES.includes(q4LoopWant) &&
      qwen4LoopChoice(config) !== q4LoopWant
    ) {
      const loopPath = qwen4LoopPath(config, repo());
      if (q4LoopWant !== 'off' && !loopPath) throw new Error(QWEN4_LOOP_MISSING);
      const saved = qwen4WithLoop(config, q4LoopWant, loopPath);
      if (tryWriteConfigExact(configFile, saved)) config = saved;
    }
    if (isQwen4(config)) {
      const clean = qwen4WithoutStaleLoop(config);
      if (clean !== config) {
        tryWriteConfigExact(configFile, clean);
        config = clean;
      }
    }

    if (args.values?.lora_adapter !== undefined || args.values?.lora_scale !== undefined) {
      const curLora = loraConfigOf(config);
      const wantAdapter =
        args.values?.lora_adapter !== undefined ? args.values.lora_adapter : curLora.adapter;
      const wantScale = args.values?.lora_scale !== undefined ? args.values.lora_scale : curLora.scale;
      const saved = withLoraConfig(config, wantAdapter, wantScale);
      if (JSON.stringify(saved) !== JSON.stringify(config) && tryWriteConfigExact(configFile, saved)) {
        config = saved;
      }
    }

    if (isUnmigratedNemoK(config)) {
      const migrated = structuredClone(config);
      if (!args.values?.drafting && migrated.drafting === 'off' && migrated.mtp === false) {
        migrated.drafting = 'auto';
        migrated.mtp = true;
      }
      migrated.nemo_k = true;
      const dir = dirname(String(migrated.exe ?? ''));
      migrated.exe = join(basename(dir) === 'maya-l' ? dir : join(dir, 'maya-l'), 'maya-nemochonk');
      if (tryWriteConfigExact(configFile, migrated)) config = migrated;
    }

    if (args.values?.low_ram_mode !== undefined) {
      const saved = applyLowRamMode(config, args.values.low_ram_mode);
      if (JSON.stringify(saved) !== JSON.stringify(config) && tryWriteConfigExact(configFile, saved)) {
        config = saved;
      }
    }

    if (args.values?.attention_mode !== undefined) {
      const saved = applyAttentionMode(config, args.values.attention_mode);
      if (JSON.stringify(saved) !== JSON.stringify(config) && tryWriteConfigExact(configFile, saved)) {
        config = saved;
      }
    }

    if (args.values?.subquad_clsa_group !== undefined) {
      const saved = applySubquadClsaGroup(config, args.values.subquad_clsa_group);
      if (JSON.stringify(saved) !== JSON.stringify(config) && tryWriteConfigExact(configFile, saved)) {
        config = saved;
      }
    }

    if (args.values?.drafting && nemoK(config)) {
      if (!['auto', 'mtp', 'off'].includes(args.values.drafting)) {
        throw new Error('NemoChonk supports Auto, MTP or Off.');
      }
      const saved = {
        ...config,
        drafting: args.values.drafting,
        mtp: args.values.drafting !== 'off',
      };
      reconcileDrafting(saved, saved.drafting);
      if (JSON.stringify(saved) !== JSON.stringify(config)) writeConfigExact(configFile, saved);
      config = saved;
    } else if (
      args.values?.drafting &&
      args.values.drafting !== 'off' &&
      (config.mtp === false || isPolyConfig(config))
    ) {
      const saved = structuredClone(config);
      reconcileDrafting(saved, args.values.drafting);
      if (JSON.stringify(saved) !== JSON.stringify(config)) writeConfigExact(configFile, saved);
      config = saved;
    }

    let picturesNote = null;
    {
      const got = await ensurePictures(job, args, configFile, config, {
        missing: entry.picturesMissing === true,
      });
      if (job.state !== 'running') return;
      config = got.config;
      args = got.args;
      picturesNote = got.note;
    }

    let drafts = await draftPlan(args, configFile);
    let noSplit = false;
    const shouldFetchMtp =
      args.downloadDrafter === true &&
      drafts?.mtp_needed === true &&
      (args.values?.drafting !== undefined ||
        ((drafts.split === true || args.firstLoad === true) && autoChoice(config.drafting)));

    if (shouldFetchMtp) {
      await installMtpLayer(job, args, config);
      if (job.state !== 'running') return;
      await refresh(true);
      config = checkedSettingsConfig(readFileSync(recordFile(args.model).path, 'utf8'));
      drafts = await draftPlan(args, configFile);
      if (
        job.drafterNote === MTP_OFFLINE_NOTE &&
        typeof drafts?.drafter === 'string' &&
        drafts.drafter !== 'off'
      ) {
        job.drafterNote = undefined;
        emit();
      }
      if (drafts?.split === true && drafts.mtp_needed === true) {
        noSplit = true;
        job.drafterNote = job.drafterNote ?? 'The MTP drafter could not be downloaded.';
        job.summary = 'Loading the model…';
        emit();
        drafts = await draftPlan(args, configFile, { noSplit: true });
      }
    }

    if (args.downloadDrafter === true && args.values?.drafting === undefined && drafts?.needed === true) {
      const got = await fetchAutoDrafter(job, args, configFile, drafts, {
        noSplit,
        after: 'Loading the model…',
      });
      if (job.state !== 'running') return;
      if (got) {
        drafts = await draftPlan(args, configFile, { noSplit });
        if (job.drafterNote === MTP_OFFLINE_NOTE) {
          job.drafterNote = undefined;
          emit();
        }
      }
    }

    const drafterOffer = drafterOfferOf(drafts, config, args);
    const drafterMissing = drafterOfferOf(drafts, config, args, true);
    const {
      cfg,
      resources,
      visionPreferences,
      parallelChoice,
      parallelNote: chosenNote,
    } = buildConfig(args, config, drafts?.choice ?? null);

    if (
      isFlashNext(config) &&
      FLASH_LOOP_CHOICES.includes(cfg.flash_loop) &&
      config.flash_loop !== cfg.flash_loop
    ) {
      config = { ...config, flash_loop: cfg.flash_loop };
      writeConfigExact(configFile, config);
    }

    let parallelNote = chosenNote;
    await prepareDrafter(job, args, cfg, configFile, drafts, { noSplit });
    if (job.state !== 'running') return;

    cfg.preserve_thinking = false;
    if (cfg.arch === 'nemochonk' && cfg.reasoning_loop_recovery === undefined) {
      cfg.reasoning_loop_recovery = 'wrap';
    }
    applyInferencePower(cfg, inferencePower().mode);

    const fingerprint = createHash('sha256')
      .update(JSON.stringify({ ...cfg, api_key: undefined, port: undefined }))
      .digest('hex');
    const placement = Array.isArray(cfg.gpu) ? cfg.gpu : cfg.gpu === undefined ? [] : [cfg.gpu];
    const matching = [...instances.values()].find(
      i => i.model === args.model && JSON.stringify(i.gpus) === JSON.stringify(placement)
    );
    if (
      matching?.status === 'ready' &&
      matching.fingerprint === fingerprint &&
      (args.multiple || instances.size === 1)
    ) {
      return { summary: `${matching.label} is already ready.`, instanceId: matching.id };
    }

    const wasDefault = matching?.id === defaultId;
    const id = matching?.id ?? randomUUID();
    let apiModelId = matching?.apiModelId ?? args.model;
    let suffix = 1;
    while (!matching && [...instances.values()].some(i => i.apiModelId === apiModelId)) {
      apiModelId = `${args.model}--${++suffix}`;
    }

    const existingAliases = Array.isArray(cfg.aliases)
      ? cfg.aliases
      : typeof cfg.aliases === 'string'
        ? cfg.aliases.split(',').map(s => s.trim()).filter(Boolean)
        : [];
    cfg.aliases = [...new Set([...existingAliases, apiModelId])];

    const key = randomBytes(32).toString('hex');
    cfg.api_key = key;
    cfg.port = await freePort(args.port);

    const work = join(directory, 'native-instances');
    mkdirSync(work, { recursive: true });
    const configPath = join(work, `${id}.json`);

    const py = packaged ? null : venvPython(repo());
    if (!packaged && !existsSync(py)) {
      throw new Error('The PolyStrata Python environment is missing. Use Download / repair first.');
    }
    if (job.state !== 'running') return;

    await beforeLoad();
    if (job.state !== 'running') return;

    if (!args.multiple) {
      if (busy(requests().filter(r => instances.has(r.instanceId)))) {
        throw new Error('Finish or cancel native requests before switching models.');
      }
      for (const runningId of [...instances.keys()]) await unload(runningId);
    } else if (matching) {
      await unload(matching.id);
    }
    if (job.state !== 'running') return;

    writeJsonAtomic(configPath, cfg);

    let instanceArch = cfg.arch ?? null;
    if (isHy4(cfg)) instanceArch = 'hy4flash';
    else if (isInkling(cfg)) instanceArch = 'inkling2_loop';
    else if (isLing32(cfg)) instanceArch = LING32_ARCH;
    else if (isQwen4(cfg)) instanceArch = QWEN4_ARCH;

    const customDisplayName = entry.custom === true ? (entry.display_name || entry.model_name) : null;
    const instanceLabel =
      (customDisplayName || friendlyModelName(snapshot.catalog, args.model)) ??
      entry.model_name ??
      args.model;

    const instanceVision =
      isNativeStrata(cfg) && !qwen4ReadsWithASection(cfg)
        ? Boolean(nativeStrataVisionShard(cfg))
        : Boolean(cfg.vision);

    const instance = {
      id,
      apiModelId,
      fingerprint,
      ...(drafterOffer ? { drafterOffer } : {}),
      ...(drafterMissing ? { drafterMissing } : {}),
      loadArgs: normalizeLoadArgs(args, cfg.port),
      context: entry.context ?? 0,
      aliases: cfg.aliases ?? [],
      arch: instanceArch,
      vision: instanceVision,
      ...(isQwen4(cfg) ? { visionReady: qwen4VisionReadyFor(cfg) } : {}),
      resourceProfile: cfg.ui_resource_profile ?? null,
      model: args.model,
      ...(entry.custom === true ? { custom: true } : {}),
      label: instanceLabel,
      port: cfg.port,
      gpus: placement,
      status: 'loading',
      phase: 'loading',
      parallel: cfg.parallel ?? 1,
      mcpServers: cfg.mcp_servers ?? cfg.mcpServers ?? {},
      mcpTimeoutS: cfg.mcp_timeout_s ?? null,
      key,
      configPath,
      loadedAt: new Date().toISOString(),
      metrics: null,
      error: null,
      ...(picturesNote ? { picturesNote } : {}),
    };

    const sharedWith = instance.gpus.length
      ? [...instances.values()].find(
          i =>
            i.id !== id &&
            i.status !== 'error' &&
            i.model !== args.model &&
            i.gpus.some(g => instance.gpus.includes(g))
        )
      : null;
    const sharedSentence = sharedWith
      ? `GPU ${instance.gpus.find(g => sharedWith.gpus.includes(g)) + 1} is already used by ${sharedWith.label}, so this model did not fit there. Load it on another GPU, or unload ${sharedWith.label} first.`
      : null;

    load.instance = instance;
    let proc = null;
    let retried = null;
    let startWait = null;
    let adopted = false;

    if (packaged) {
      startWait = startWaitFor(config, entry, args.model);
      if (!noSplit && drafts?.split === true) {
        startWait = Math.min(startWaitCeiling(), Math.max(startWait, 600));
      }
      if (startWait + 60 > Math.max(900, Number(cfg.engine_ready_s) || 0)) {
        cfg.engine_ready_s = startWait + 60;
      }

      const usedProfiles = new Set([...instances.values()].map(i => i.profile));
      let slot = 1;
      while (usedProfiles.has(`app-${slot}`)) slot++;
      instance.profile = `app-${slot}`;
      instances.set(id, instance);
      if (!defaultId || !args.multiple || wasDefault) defaultId = id;
      emit();

      const splitStart = async value => {
        if (noSplit || drafts?.split !== true || typeof control.splitEngine !== 'function') {
          return value;
        }
        const input = join(work, `${id}.layer.json`);
        const output = join(work, `${id}.split.json`);
        try {
          writeFileSync(input, JSON.stringify(value, null, 2), { mode: 0o600 });
          rmSync(output, { force: true });
          const answer = await control.splitEngine({ configPath: input, outPath: output });
          if (answer.line) {
            instance.splitNote = answer.line;
            append(id, answer.line);
          }
          if (answer.split === true && answer.written) {
            return JSON.parse(readFileSync(output, 'utf8'));
          }
        } catch {
          // Fall back to regular layer split config.
        } finally {
          for (const tempFile of [input, output]) {
            try {
              rmSync(tempFile, { force: true });
            } catch {
              // Best-effort temp cleanup.
            }
          }
        }
        return value;
      };

      const startWith = async (value, split = true) => {
        const run = split ? await splitStart(value) : value;
        if (job.state !== 'running') return;
        writeJsonAtomic(configPath, run);
        await control.stop(instance.profile);
        if (job.state !== 'running') return;
        await control.saveProfile(instance.profile, configPath);
        if (job.state !== 'running') return;
        load.starting = true;
        try {
          const drainExtra = isLing32(run)
            ? { drainSeconds: LING32_DRAIN_S }
            : instance.arch === QWEN4_ARCH
              ? { drainSeconds: QWEN4_DRAIN_S }
              : {};
          return await control.start(instance.profile, {
            waitSeconds: startWait,
            ...drainExtra,
          });
        } finally {
          load.starting = false;
        }
      };

      const stillLoading = async err => {
        const combined = String(err?.message ?? '') + JSON.stringify(err?.output ?? '');
        if (!/startup_wait_expired|runtime operation wait expired/i.test(combined)) return false;
        if (!instance.profile || typeof control.status !== 'function' || job.state !== 'running') {
          return false;
        }
        try {
          const st = await control.status(instance.profile);
          return st?.state === 'starting' || st?.state === 'ready';
        } catch {
          return false;
        }
      };

      const started = startWith(cfg);
      started.then(
        () => append(id, 'PolyStrata Control reports the engine is ready.'),
        err => append(id, err.message)
      );

      try {
        await started;
      } catch (firstError) {
        if (job.state !== 'running') return;
        let error = firstError;
        const isAccess = err =>
          /PermissionError|access is denied|EACCES/i.test(
            String(err?.message ?? '') + JSON.stringify(err?.output ?? '')
          );

        if (isAccess(error) && typeof control.repairAccess === 'function' && job.state === 'running') {
          await control.repairAccess();
          append(id, 'PolyStrata repaired access to its own files; starting again.');
          try {
            await startWith(cfg);
            error = null;
          } catch (again) {
            error = again;
          }
        }
        if (error && (await stillLoading(error))) {
          adopted = true;
          error = null;
        }
        if (error && sharedSentence && !isAccess(error)) {
          instance.status = 'error';
          instance.error = sharedSentence;
          emit();
          throw new Error(sharedSentence);
        }
        if (error) {
          const said = humanStartError(error);
          if (isAccess(error)) {
            instance.status = 'error';
            instance.error = said;
            emit();
            throw new Error(said);
          }

          const allowed = args.retrySafer !== false && job.state === 'running';
          const safer = allowed
            ? saferStart(cfg, snapshot.hardware, modelArena(args.model), said)
            : null;
          const dropParallel = allowed && cfg.parallel > 1 && !parallelChoice?.explicit;
          if (!safer && !dropParallel) {
            instance.status = 'error';
            instance.error = said;
            emit();
            throw new Error(said);
          }

          let retryConfig = safer ? safer.config : cfg;
          if (dropParallel) retryConfig = withoutParallel(retryConfig);
          const words = safer ? safer.words : FALLBACK_NOTE;
          const detail = [safer?.detail, dropParallel ? 'one request at a time' : null]
            .filter(Boolean)
            .join('; ');
          retried = { words, detail };
          if (dropParallel) {
            instance.parallel = 1;
            if (!safer) parallelNote = FALLBACK_NOTE;
          }
          append(id, `The first start stopped (${said}). Starting once more: ${detail}`);
          job.summary = words;
          job.details = [said, `Second try: ${detail}`];
          instance.notice = words;
          emit();
          delete instance.splitNote;

          try {
            await startWith(retryConfig, false);
            append(id, 'PolyStrata Control reports the engine is ready (second try).');
          } catch (second) {
            if (job.state !== 'running') return;
            if (await stillLoading(second)) {
              adopted = true;
            } else {
              const said2 = humanStartError(second);
              instance.status = 'error';
              instance.error = said2;
              emit();
              throw new Error(instance.error);
            }
          }
        }
      }
    } else {
      proc = spawnProcess(
        py,
        [
          join(repo(), 'serve/server.py'),
          '--engine',
          'strata',
          '--config',
          configPath,
          '--port',
          String(cfg.port),
          '--host',
          '127.0.0.1',
        ],
        {
          cwd: repo(),
          detached: process.platform !== 'win32',
          stdio: ['ignore', 'pipe', 'pipe'],
          env: sourceServerEnvironment(),
        }
      );
      instances.set(id, instance);
      processes.set(id, proc);
      if (!defaultId || !args.multiple || wasDefault) defaultId = id;

      for (const stream of [proc.stdout, proc.stderr]) {
        stream.on('data', chunk => {
          const lines = chunk.toString().split('\n').filter(Boolean);
          for (const line of lines) {
            append(id, line.replaceAll(key, '[redacted]'));
          }
          job.summary = lines.at(-1) ?? job.summary;
          emit();
        });
      }
      proc.on('error', error => {
        instance.status = 'error';
        instance.error = error.message;
        emit();
      });
      proc.on('exit', code => {
        if (instances.has(id) && instance.status !== 'unloading') {
          instance.status = 'error';
          instance.error = `Engine stopped${code === null ? '' : ` (exit ${code})`}. Open diagnostics or reload.`;
          emit();
        }
      });
      emit();
    }

    const deadline = Date.now() + (adopted ? Math.max(300, startWait ?? 300) * 1000 : 300000);
    let lastAsked = 0;

    while (Date.now() < deadline && job.state === 'running') {
      if (instance.status === 'error') throw new Error(instance.error);
      if (adopted && instance.profile && Date.now() - lastAsked > 10000) {
        lastAsked = Date.now();
        const st = await control.status(instance.profile).catch(() => null);
        if (st && ['failed', 'stopped', 'stale'].includes(st.state)) {
          instance.status = 'error';
          instance.error = humanStartError({ message: st.error || 'server_exited', output: st });
          emit();
          throw new Error(instance.error);
        }
      }

      try {
        const healthSignal = job.abort
          ? AbortSignal.any([job.abort.signal, AbortSignal.timeout(2000)])
          : AbortSignal.timeout(2000);
        const response = await raceAbort(
          job.abort?.signal,
          fetcher(`http://127.0.0.1:${instance.port}/health`, {
            headers: { authorization: `Bearer ${key}` },
            signal: healthSignal,
          })
        );
        if (job.state !== 'running') return;

        if (response.ok) {
          await noteDrafting(job, instance, key);
          await noteContext(job, instance, key);
          if (job.state !== 'running') return;

          instance.status = 'ready';
          instance.phase = 'idle';

          const rolePatch =
            args.gpuRoles !== undefined
              ? {
                  gpu: cfg.gpu,
                  gpu_order: cfg.gpu_order,
                  gpu_none: cfg.gpu_none,
                  gpu_roles: cfg.gpu_roles,
                  gpu_cards: cfg.gpu_cards,
                  hip_ordinal: undefined,
                  gpus_asked: true,
                }
              : null;

          const choicePatch = {
            ...(args.values?.drafting !== undefined ? { drafting: cfg.drafting } : {}),
            ...(args.values?.attention_mode !== undefined ? { attention_mode: cfg.attention_mode } : {}),
            ...(args.values?.subquad_clsa_group !== undefined ? { subquad_clsa_group: cfg.subquad_clsa_group } : {}),
            ...(args.values?.flash_loop !== undefined ? { flash_loop: cfg.flash_loop } : {}),
            ...(args.values?.q4_loop !== undefined
              ? { qwen4_loop: cfg.qwen4_loop, qwen4_loop_passes: cfg.qwen4_loop_passes }
              : {}),
            ...(args.values?.q4_mtp !== undefined ? { qwen4_mtp_mode: cfg.qwen4_mtp_mode } : {}),
          };

          const hasLoraPatch =
            args.values?.lora_adapter !== undefined || args.values?.lora_scale !== undefined;
          const userArgsChanged =
            JSON.stringify(cfg[USER_KEY] ?? null) !== JSON.stringify(config[USER_KEY] ?? null);

          if (
            resources ||
            rolePatch ||
            Object.keys(offloadPatch(args.values)).length ||
            Object.keys(choicePatch).length ||
            hasLoraPatch ||
            args.resourceProfile ||
            args.vision !== undefined ||
            args.contextChosen === true ||
            userArgsChanged
          ) {
            const targetPath = record(args.model).path;
            let baseSaved = savedNow(targetPath, config);
            if (args.values?.attention_mode !== undefined) {
              baseSaved = applyAttentionMode(baseSaved, cfg.attention_mode ?? null);
            }
            if (args.values?.subquad_clsa_group !== undefined) {
              baseSaved = applySubquadClsaGroup(baseSaved, cfg.subquad_clsa_group ?? null);
            }
            const curSavedLora = loraConfigOf(baseSaved);
            const loraBase = hasLoraPatch
              ? withLoraConfig(
                  baseSaved,
                  args.values?.lora_adapter !== undefined
                    ? args.values.lora_adapter
                    : curSavedLora.adapter,
                  args.values?.lora_scale !== undefined ? args.values.lora_scale : curSavedLora.scale
                )
              : null;
            const loraPatch = loraBase
              ? {
                  args: loraBase.args,
                  lora_adapter: loraBase.lora_adapter,
                  lora_scale: loraBase.lora_scale,
                }
              : null;

            const mergedSaved = {
              ...baseSaved,
              ...(resources ?? {}),
              ...(args.resourceProfile ? { ui_resource_profile: args.resourceProfile } : {}),
              ...offloadPatch(args.values),
              ...choicePatch,
              ...(loraPatch ?? {}),
              ...(rolePatch ?? {}),
              ...visionPreferences,
              ...(args.contextChosen === true ? { ui_context_chosen: true } : {}),
              ...(!isPolyConfig(cfg) && cfg[USER_KEY] ? { [USER_KEY]: cfg[USER_KEY] } : {}),
            };
            if (mergedSaved.attention_mode === undefined) delete mergedSaved.attention_mode;
            if (mergedSaved.subquad_clsa_group === undefined) delete mergedSaved.subquad_clsa_group;
            writeModelConfig(targetPath, mergedSaved);
          }

          noteLastLoaded(args);
          emit();
          ensurePoll();
          instance.parallelNote = parallelNote;
          const summary = retried
            ? `${instance.label} is ready, after a second try: ${retried.words}`
            : `${instance.label} is ready.${parallelNote ? ` ${parallelNote}` : ''}${picturesNote ? ` ${picturesNote}` : ''}`;
          return { summary, instanceId: id };
        }
      } catch {
        // Retry health check until ready, cancelled, or deadline reached.
      }
      await sleep(1200, job.abort?.signal).catch(() => {});
    }

    if (job.state !== 'running') return;
    if (instance.profile) await control.stop(instance.profile).catch(() => {});
    else await stopProcess(proc);
    instance.status = 'error';
    instance.error = 'Loading took more than five minutes. Check the engine log and free memory.';
    throw new Error(instance.error);
  }

  async function freePort(requested) {
    const configured = modelPort().port;
    const base = Number(requested ?? configured ?? 18500);
    if (!Number.isInteger(base) || base < 1024 || base > 65535) {
      throw new Error('Choose a port from 1024 to 65535.');
    }
    const allow8080 = Number(requested) === 8080 || configured === 8080;
    const busyPortError =
      'This private engine port is already in use. Choose another model server port in Settings → General, or stop the other program.';

    for (let port = base; port <= Math.min(65535, base + 20); port++) {
      if (!allow8080 && port === 8080) continue;
      if ([...instances.values()].some(i => i.port === port)) {
        if (requested) throw new Error(busyPortError);
        continue;
      }
      const available = await new Promise(resolvePromise => {
        const probe = createServer();
        probe.once('error', () => resolvePromise(false));
        probe.listen(port, '127.0.0.1', () => probe.close(() => resolvePromise(true)));
      });
      if (available) return port;
      if (requested) throw new Error(busyPortError);
    }
    throw new Error(
      'No free private engine port was found. Choose another model server port in Settings → General.'
    );
  }

  // Delta-poll /metrics (fetching ?requests=all only when totals.requests changes) and throttle /mcp.
  async function poll() {
    if (polling || closing) return;
    polling = true;
    try {
      await Promise.all(
        [...instances.values()].map(async instance => {
          if (instance.status !== 'ready') return;
          try {
            const hadMetrics = Boolean(instance.metrics);
            const full =
              !hadMetrics || instance.metrics.totals?.requests !== instance.lastFullRequestsTotal;
            const response = await fetcher(
              `http://127.0.0.1:${instance.port}/metrics${full ? '?requests=all' : ''}`,
              {
                headers: { authorization: `Bearer ${instance.key}` },
                signal: AbortSignal.timeout(1500),
              }
            );
            if (!response.ok) throw new Error('Metrics unavailable');

            const fresh = await response.json();
            if (full) instance.lastFullRequestsTotal = fresh.totals?.requests;

            const older = instance.metrics?.requests;
            const recent = fresh.requests;
            let merged =
              full || !Array.isArray(older) || !Array.isArray(recent) || !recent.length
                ? recent
                : [
                    ...recent,
                    ...older.filter(
                      r => Number(r.time) < Math.min(...recent.map(x => Number(x.time)))
                    ),
                  ];
            if (Array.isArray(merged) && merged.length > MAX_METRICS_REQUESTS) {
              merged = [...merged]
                .sort((a, b) => (Number(b?.time) || 0) - (Number(a?.time) || 0))
                .slice(0, MAX_METRICS_REQUESTS);
            }
            instance.metrics = Array.isArray(merged) ? { ...fresh, requests: merged } : fresh;

            const ticks = instance.pollTicks ?? 0;
            const wantMcp = !hadMetrics || instance.lastMcp === undefined || ticks % 15 === 0;
            instance.pollTicks = ticks + 1;
            if (wantMcp) {
              const tools = await fetcher(`http://127.0.0.1:${instance.port}/mcp`, {
                headers: { authorization: `Bearer ${instance.key}` },
                signal: AbortSignal.timeout(1500),
              });
              instance.lastMcp = tools.ok ? await tools.json() : null;
            }
            if (instance.lastMcp) instance.metrics.mcp = instance.lastMcp;

            instance.phase = instance.metrics.live?.state ?? 'idle';
            instance.misses = 0;
            noteEnginePower(instance.id, metricsPowerW(instance.metrics));
          } catch {
            instance.metrics = null;
            instance.pollTicks = 0;
            noteEnginePower(instance.id, null);
            instance.phase = 'unavailable';
            instance.misses = (instance.misses ?? 0) + 1;
            await reconcileLost(instance);
          }
        })
      );
      if (![...instances.values()].some(i => i.status === 'ready') && timer) {
        clearInterval(timer);
        timer = null;
      }
      emit();
    } catch (error) {
      console.warn('[strata host] Native polling failed; the next poll will retry:', error);
    } finally {
      polling = false;
    }
  }

  async function reconcileLost(instance) {
    if (
      instance.misses < 3 ||
      instance.status !== 'ready' ||
      !instance.profile ||
      typeof control.status !== 'function'
    ) {
      return;
    }
    let st = null;
    try {
      st = await control.status(instance.profile);
    } catch {
      return;
    }
    if (instance.status === 'ready' && ['stopped', 'failed', 'stale'].includes(st?.state)) {
      instance.status = 'error';
      instance.error = 'Engine stopped. Open diagnostics or reload.';
    }
  }

  function ensurePoll() {
    if (!timer) {
      timer = setInterval(() => void poll(), 2000);
      timer.unref?.();
    }
    void poll();
  }

  async function benchmark(job, args) {
    const instance = resolveInstance(args.instanceId);
    job.instanceId = instance.id;
    if (busy(requests().filter(r => r.instanceId === instance.id))) {
      throw new Error('Wait for this model to finish before benchmarking.');
    }
    const started = Date.now();
    job.abort = new AbortController();
    const response = await fetcher(`http://127.0.0.1:${instance.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: `Bearer ${instance.key}`,
      },
      signal: AbortSignal.any([job.abort.signal, AbortSignal.timeout(180000)]),
      body: JSON.stringify({
        model: instance.apiModelId,
        messages: [
          { role: 'user', content: 'Explain how a rainbow forms in clear, simple language.' },
        ],
        temperature: 0,
        reasoning_effort: 'none',
        max_tokens: 200,
        stream: false,
      }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error?.message ?? 'Benchmark failed.');
    if (job.state !== 'running') return;

    const result = {
      summary: 'Measured benchmark complete.',
      at: new Date().toISOString(),
      model: instance.apiModelId,
      durationMs: Date.now() - started,
      tokensIn: body.usage?.prompt_tokens ?? null,
      tokensOut: body.usage?.completion_tokens ?? null,
      outputTps: body.timings?.predicted_per_second ?? null,
      promptTps: body.timings?.prompt_per_second ?? null,
      source: 'engine',
      settings: 'Greedy · thinking off · up to 200 output tokens',
    };
    writeJsonAtomic(join(directory, 'native-benchmark.json'), result);
    return result;
  }

  function resolveInstance(id) {
    const aliases = [...instances.values()].filter(i => i.aliases?.includes(id));
    if (
      aliases.length > 1 &&
      !instances.has(id) &&
      ![...instances.values()].some(i => i.apiModelId === id)
    ) {
      throw new Error('This alias matches more than one instance. Choose its exact model ID.');
    }
    const instance =
      instances.get(id) ??
      [...instances.values()].find(i => i.apiModelId === id) ??
      aliases[0] ??
      (!id && instances.size === 1 ? [...instances.values()][0] : undefined);
    if (!instance) throw new Error('Choose a loaded model ID.');
    if (instance.status !== 'ready') throw new Error('This model is not ready.');
    return instance;
  }

  async function dropFailedInstances() {
    for (const [id, instance] of [...instances]) {
      if (instance.status !== 'error') continue;
      try {
        await unload(id, true);
      } catch {
        instances.delete(id);
        processes.delete(id);
      }
    }
  }

  async function program(job, args) {
    if (packaged) return componentProgram(job, args);
    if (externalRunning().length) {
      throw new Error('Stop the native server running outside this UI before changing engine files.');
    }
    await dropFailedInstances();
    if (instances.size) {
      throw new Error('Unload native models before changing engine files.');
    }

    const folder = repo();
    let { command, args: prefix } = python();
    let argv;

    if (job.kind === 'calibrate' || job.kind === 'tune') {
      if (!state().capabilities.calibration) {
        throw new Error(
          'This installation calibrates NVIDIA GPUs only. Use the short benchmark on other devices.'
        );
      }
      const model = args.model ?? snapshot.installed?.models?.[0]?.model;
      const chosen = record(model);
      if (!chosen.entry.ready) throw new Error('Prepare this model before calibrating.');
      command = venvPython(folder);
      prefix = [];
      if (!existsSync(command)) throw new Error('Prepare the Python environment first.');
      argv = [
        '-c',
        'import sys; from pathlib import Path; import setup; sys.exit(0 if setup.calibrate_config(Path(sys.argv[1])) else 1)',
        chosen.path,
      ];
    } else if (job.kind === 'rollback') {
      if (!previousEngine()) throw new Error('No saved previous engine is available.');
      argv = [join(folder, 'setup.py'), '--rollback-engine'];
    } else if (job.kind === 'update-engine') {
      if (!snapshot.installed?.models?.length) {
        throw new Error('Prepare a model first. Its installer downloads the matching engine.');
      }
      argv = [join(folder, 'setup.py'), '--update'];
    } else {
      throw new Error('Unsupported native operation.');
    }

    return new Promise((resolvePromise, rejectPromise) => {
      const proc = spawnProcess(command, [...prefix, ...argv], {
        cwd: folder,
        windowsHide: true,
        detached: process.platform !== 'win32',
        stdio: ['ignore', 'pipe', 'pipe'],
        env: {
          ...process.env,
          PYTHONUNBUFFERED: '1',
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
        },
      });
      job.process = proc;
      for (const stream of [proc.stdout, proc.stderr]) {
        stream.on('data', chunk => {
          for (const line of chunk.toString().split('\n').filter(Boolean)) {
            append(job.id, line);
          }
          job.summary = chunk.toString().trim().slice(-500);
          emit();
        });
      }
      proc.on('error', rejectPromise);
      proc.on('exit', code => {
        delete job.process;
        if (code === 0) {
          resolvePromise({
            summary:
              job.kind === 'calibrate'
                ? 'Calibration complete. Native settings were saved.'
                : 'Native installation updated.',
          });
        } else {
          rejectPromise(new Error(`Operation stopped (exit ${code}). Open diagnostics for details.`));
        }
      });
    });
  }

  async function componentProgram(job, args = {}) {
    if (!COMPONENT_KINDS.includes(job.kind) || typeof control.update !== 'function') {
      throw new Error(NO_INSTALL);
    }
    repairAllControlPaths();
    await dropFailedInstances();
    if (instances.size && !(job.kind === 'update-engine' && args.stopModel === true)) {
      throw new Error('Unload native models before changing engine files.');
    }
    job.abort = new AbortController();
    const subject = 'engine';
    try {
      return await withUpdateLock(job, () => componentSteps(job, subject, args));
    } catch (error) {
      updateLog(`${job.kind} failed: ${String(error?.message ?? error).slice(0, 400)}`);
      throw error?.details !== undefined && error.message
        ? error
        : plainError(error, subject, args?.firstRun === true ? 'Continue' : undefined);
    }
  }

  async function withUpdateLock(job, run) {
    const until = Date.now() + lockWaitMs;
    for (;;) {
      try {
        return await run();
      } catch (error) {
        const lockHeld =
          error?.code === 'update_busy' || UPDATE_LOCK_HELD.test(String(error?.message ?? ''));
        if (!lockHeld || Date.now() >= until || job.state !== 'running' || job.abort?.signal.aborted) {
          throw error;
        }
        job.summary = UPDATE_WAITING_FOR_LOCK;
        emit();
        await sleep(lockPollMs);
        if (job.state !== 'running') throw error;
      }
    }
  }

  async function componentSteps(job, _subject, args = {}) {
    const onEvent = event => {
      if (event.event === 'progress') {
        job.summary = `Downloading: ${event.percent}%`;
        job.result = {
          install: {
            step: job.summary,
            download: { file: event.label, percent: event.percent },
          },
        };
      } else if (event.event === 'phase' && PHASE_TEXT[event.phase]) {
        job.summary = PHASE_TEXT[event.phase];
      } else if (event.event === 'waiting') {
        job.summary = 'Waiting for the running model to stop…';
      }
      emit();
    };

    updateLog(`${job.kind} started (app ${thisAppVersion() ?? 'unknown'})`);

    if (job.kind === 'install-engine-file') {
      if (typeof args.path !== 'string' || !args.path) {
        throw new Error('Choose the engine file first.');
      }
      let done;
      try {
        done = await control.installEngineFile(args.path, { onEvent, signal: job.abort.signal });
      } finally {
        try {
          const own = resolve(directory, 'incoming-engine') + sep;
          if (resolve(args.path).startsWith(own)) rmSync(args.path, { force: true });
        } catch {
          // Best-effort cleanup of staged incoming engine archive.
        }
      }
      const summaryText = updateSummary(done);
      return {
        summary:
          summaryText === 'Everything is already up to date.'
            ? (done.results?.[0]?.note ?? 'Nothing was changed.')
            : summaryText,
        result: done,
      };
    }

    if (job.kind === 'rollback') {
      const done = await control.rollbackEngine();
      return {
        summary: 'The previous engine is back. Your models and settings are unchanged.',
        result: done,
      };
    }

    if (job.kind === 'update-engine') {
      const gate = args.stopModel === true && instances.size ? updateGate(job) : null;
      try {
        const done = await control.update({
          engine: true,
          control: false,
          force: true,
          stopModel: Boolean(gate),
          onEvent: gate
            ? e => {
                onEvent(e);
                gate.event(e);
              }
            : onEvent,
          signal: job.abort.signal,
        });
        gate?.finish(true);
        return { summary: updateSummary(done), result: done };
      } catch (error) {
        gate?.finish(false);
        if (gate?.refusal) {
          throw Object.assign(new Error(gate.refusal), {
            details: `Running outside this app: ${gate.outside.join(', ')}`,
          });
        }
        throw error;
      }
    }

    throw new Error('Unsupported engine operation.');
  }

  function updateGate(job) {
    const mine = new Map([...instances.values()].filter(i => i.profile).map(i => [i.profile, i]));
    const stopped = [];
    const gate = {
      refusal: null,
      outside: [],
      event(event) {
        if (event.event !== 'models') return;
        const models = Array.isArray(event.models) ? event.models : [];
        const label = m => mine.get(m.profile)?.label ?? m.name ?? 'The model';

        if (event.phase === 'consent') {
          const other = models.filter(m => !mine.has(m.profile));
          if (other.length) {
            gate.refusal =
              'A model that was not started from this app is running, so nothing was changed. Stop it, then update the engine again.';
            gate.outside = other.map(label);
            job.abort.abort();
            return;
          }
          job.step = 'getting-ready';
          job.models = models.map(label);
          job.summary = `Getting the new engine ready. ${job.models.join(' and ')} keeps running until it is ready.`;
        } else if (event.phase === 'stopping') {
          for (const m of models) {
            const inst = mine.get(m.profile);
            if (inst) inst.status = 'unloading';
          }
          job.step = 'stopping';
          job.models = models.map(label);
          job.summary = `Stopping ${job.models.join(' and ')}. Answers in progress finish first.`;
        } else if (event.phase === 'stopped') {
          for (const m of models) {
            const inst = mine.get(m.profile);
            if (inst && instances.get(inst.id) === inst) {
              instances.delete(inst.id);
              stopped.push(inst);
              if (defaultId === inst.id) defaultId = instances.keys().next().value ?? null;
            }
          }
          job.step = 'stopped';
          job.models = models.map(label);
          job.summary = `${job.models.join(' and ')} stopped. Updating the engine…`;
        }
        emit();
      },
      finish(updated) {
        stoppedForUpdate = stopped.length
          ? { updated, at: new Date().toISOString(), instances: stopped }
          : null;
        emit();
      },
    };
    return gate;
  }

  async function restartStopped(job) {
    const offer = stoppedForUpdate;
    if (!offer?.instances?.length) throw new Error('There is no stopped model to start again.');
    stoppedForUpdate = null;
    emit();

    const labels = [];
    for (const old of offer.instances) {
      const instance = {
        ...old,
        status: 'loading',
        phase: 'loading',
        error: null,
        metrics: null,
        loadedAt: new Date().toISOString(),
      };
      instances.set(instance.id, instance);
      if (!defaultId || !instances.has(defaultId)) defaultId = instance.id;
      job.summary = `Starting ${instance.label}. Loading can take a few minutes.`;
      emit();

      let wait = 960;
      try {
        const { config, entry } = record(instance.model);
        wait = startWaitFor(config, entry, instance.model);
      } catch {
        // Use default wait if saved config lookup fails.
      }

      try {
        const drainExtra =
          instance.arch === LING32_ARCH
            ? { drainSeconds: LING32_DRAIN_S }
            : instance.arch === QWEN4_ARCH
              ? { drainSeconds: QWEN4_DRAIN_S }
              : {};
        await control.start(instance.profile, {
          waitSeconds: wait,
          ...drainExtra,
        });

        const deadline = Date.now() + 300000;
        let isReady = false;
        while (!isReady && Date.now() < deadline && job.state === 'running') {
          try {
            const response = await fetcher(`http://127.0.0.1:${instance.port}/health`, {
              headers: { authorization: `Bearer ${instance.key}` },
              signal: AbortSignal.timeout(2000),
            });
            isReady = response.ok;
          } catch {
            // Engine still starting.
          }
          if (!isReady) await sleep(1200);
        }
        if (!isReady) {
          throw new Error('Loading took more than five minutes. Check the engine log and free memory.');
        }

        await noteContext(job, instance, instance.key);
        instance.status = 'ready';
        instance.phase = 'idle';
        ensurePoll();
        emit();
        labels.push(instance.label);
      } catch (error) {
        await control.stop(instance.profile).catch(() => {});
        instance.status = 'error';
        instance.error = humanStartError(error);
        emit();
        throw new Error(`${instance.label} did not start again. ${instance.error}`);
      }
    }
    return {
      summary: `${labels.join(' and ')} ${labels.length > 1 ? 'are' : 'is'} running again with the same settings.`,
    };
  }

  function dismissRestart() {
    stoppedForUpdate = null;
    emit();
    return state();
  }

  function updateSummary(done) {
    const isEngine = c =>
      c === 'engine' || (typeof c === 'string' && c.startsWith('strata-') && c !== 'strata-control');
    const lines = [
      ...new Set(
        (done.results ?? [])
          .filter(x => x.status === 'updated')
          .map(x => (isEngine(x.component) ? 'The engine is updated and ready.' : CONTROL_UPDATED))
      ),
    ];
    return lines.length ? lines.join(' ') : 'Everything is already up to date.';
  }

  function execute(cmd, args, cwd) {
    return new Promise((resolvePromise, rejectPromise) => {
      let output = '';
      const proc = spawnProcess(cmd, args, { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
      proc.stdout.on('data', chunk => {
        output += chunk;
        if (output.length > 100000) proc.kill();
      });
      proc.stderr.on('data', chunk => append('update', chunk.toString()));
      proc.on('error', rejectPromise);
      proc.on('exit', code =>
        code === 0
          ? resolvePromise(output)
          : rejectPromise(new Error('Git could not update this installation. Open diagnostics.'))
      );
    });
  }

  function savedNow(path, fallback) {
    try {
      return checkedSettingsConfig(readFileSync(path, 'utf8'));
    } catch {
      return fallback;
    }
  }

  function writeConfigExact(path, next) {
    copyFileSync(path, `${path}.bak`);
    chmodSync(`${path}.bak`, 0o600);
    writeJsonAtomic(path, next, { trailingNewline: true });
  }

  function writeModelConfig(path, next) {
    const mine = mergeUserArgs(captureUserArgs(readJson(path)), next[USER_KEY] ?? []);
    const stamped = stampedUserArgs(next, mine);
    writeConfigExact(path, stamped);
  }

  async function tune(job, args) {
    await refresh(true);
    if (job.state !== 'running') return;
    const chosen = record(args.model);
    const resourceFor = config =>
      retiredDeepSeek(config) || isPolyConfig(config)
        ? {}
        : resourceSettings(config, snapshot.hardware, args.profile, modelArena(args.model));

    // Validate profile before unloading running instances.
    const initialValues = resourceFor(chosen.config);
    if (!chosen.entry.ready) throw new Error('Prepare the model before tuning.');
    if (externalRunning().length) {
      throw new Error('Stop the native server outside this UI before tuning.');
    }
    if (busy(requests().filter(r => instances.has(r.instanceId)))) {
      throw new Error('Finish requests before tuning.');
    }
    for (const id of [...instances.keys()]) await unload(id);
    if (job.state !== 'running') return;

    writeModelConfig(chosen.path, {
      ...chosen.config,
      ...initialValues,
      ui_resource_profile: args.profile,
    });
    if (args.calibrate !== false && state().capabilities.calibration) {
      job.summary = 'Measuring the best engine settings for this computer…';
      emit();
      await program(job, args);
    }
    if (job.state !== 'running') return;

    const current = record(args.model);
    const values = resourceFor(current.config);
    writeModelConfig(current.path, {
      ...current.config,
      ...values,
      ui_resource_profile: args.profile,
    });

    job.summary = 'Applying your resource preference and loading the model…';
    emit();
    const hasVision = Boolean(
      isNativeStrata(current.config) || current.config.vision || polyReaderKind(current.config)
    );
    const loaded = await loadEngine(job, {
      model: args.model,
      multiple: false,
      vision: hasVision ? args.vision : 'no',
      ...(args.visionUnavailable === true ? { visionUnavailable: true } : {}),
    });
    if (job.state !== 'running' || !loaded?.instanceId) return;

    job.summary = 'Checking your model’s speed…';
    emit();
    const measured = await benchmark(job, { instanceId: loaded.instanceId });
    return {
      ...loaded,
      ...measured,
      summary: 'Your model is tuned and ready.',
      profile: args.profile,
    };
  }

  function tuneConfig(args) {
    const { config, entry } = record(args.model);
    if (!entry.ready) throw new Error('Prepare the model before tuning it.');
    const { cfg } = buildConfig(
      {
        model: args.model,
        vision: args.vision,
        resourceProfile: args.resourceProfile,
        gpus: args.gpus,
        values: args.values,
      },
      config
    );
    return cfg;
  }

  async function tuneStatus(args) {
    await refresh();
    return withTuneConfig(directory, tuneConfig(args), path => autotuner.status(path));
  }

  async function tuneEffective(args) {
    await refresh();
    return withTuneConfig(directory, tuneConfig(args), path => autotuner.effective(path));
  }

  async function tuneOff(args) {
    await refresh();
    return withTuneConfig(directory, tuneConfig(args), path => autotuner.off(path));
  }

  async function autotune(job, args) {
    await refresh(true);
    if (job.state !== 'running') return;
    if (packaged) {
      const engine = await control.engine();
      if (!engine.usable) {
        throw new Error(ENGINE_NOT_RECOGNISED + (engine.notice ? ` ${engine.notice}` : ''));
      }
    }
    const cfg = tuneConfig(args);
    if (externalRunning().length) {
      throw new Error('Stop the native server running outside this UI before tuning.');
    }
    if (busy(requests().filter(r => instances.has(r.instanceId)))) {
      throw new Error('Finish requests before tuning.');
    }
    for (const id of [...instances.keys()]) await unload(id);
    if (job.state !== 'running') return;

    job.summary = 'Finding the fastest settings for your PC…';
    emit();
    const room = args.resourceProfile === 'work';
    return withTuneConfig(directory, cfg, path =>
      autotuner.start(
        job,
        job.kind === 'recheck' ? 'recheck' : 'tune',
        {
          configPath: path,
          presetId: args.presetId,
          mode: args.mode,
          use: args.use,
          goal: room ? 'room' : 'speed',
          leaveRam: room ? 20 : 0,
          allowSmallDifferences: args.allowSmallDifferences === true,
          name: args.name,
        },
        {
          onProgress: p => {
            job.summary = p.text ?? job.summary;
            emit();
          },
        }
      )
    );
  }

  function prepareHub(download, values) {
    const family = snapshot.catalog?.families?.find(f => f.family === values.family);
    const version = family?.sizes?.find(s => s.model === values.model);
    if (!values.custom_label && !version) {
      throw new Error('This model is not supported by the installed engine.');
    }
    const installed = snapshot.installed?.models ?? [];
    const alreadyInstalled = installed.some(m =>
      values.custom_label
        ? m.custom && m.display_name === values.custom_label
        : m.ready && m.model === version.id
    );
    if (alreadyInstalled) throw new Error('This model is already installed.');

    const refusal = engineRefusal(
      snapshot.catalog,
      version?.id ?? values.model,
      snapshot.engineInfo
    );
    if (refusal) throw new Error(refusal);

    async function setup(job) {
      const result = await install(job, values);
      if (job.state !== 'running') {
        throw new Error('Preparation did not finish. Retry to reuse completed files.');
      }
      const id =
        result?.install?.run_id ||
        (values.custom_label
          ? snapshot.installed?.models?.find(
              m => m.custom && m.display_name === values.custom_label
            )?.model
          : version.id);
      if (
        !id ||
        (POLY_FAMILIES.has(values.family) &&
          !snapshot.installed?.models?.some(m => m.model === id && m.ready))
      ) {
        throw new Error('Could not identify the installed model.');
      }
      hubLibrary.remember(id, download, values);
      const library = snapshot.installed;
      if (library?.models) {
        snapshot = {
          ...snapshot,
          installed: {
            ...library,
            models: library.models.map(m => (m.model === id ? { ...m, hubManaged: true } : m)),
          },
        };
      }
      return result;
    }

    let completion;
    begin(
      'install',
      job => {
        completion = setup(job);
        return completion;
      },
      { family: values.family, model: values.model, library: true }
    );
    return completion;
  }

  function dispatchJob(kind, job, args) {
    switch (kind) {
      case 'install':
        return install(job, args);
      case 'load':
        return loadEngine(job, args).catch(async error => {
          if (job.state === 'cancelling') return;
          await dropFailedInstances().catch(() => {});
          emit();
          throw error;
        });
      case 'pictures':
        return picturesOnly(job, args);
      case 'benchmark':
        return benchmark(job, args);
      case 'tune':
        return tune(job, args);
      case 'autotune':
      case 'recheck':
        return autotune(job, args);
      case 'remove':
        return removeModel(job, args);
      case 'drafter':
        return drafterDownload(job, args);
      case 'drafter-decline':
        return declineDrafter(job, args);
      case 'restart-models':
        return restartStopped(job);
      default:
        return program(job, args);
    }
  }

  function operation(kind, args = {}) {
    if (kind === 'install') args = hubLibrary.restore(args);

    if (kind === 'studio-import') {
      if (!packaged || !snapshot.available) {
        throw new Error('Connect the native PolyStrata installation first.');
      }
      return begin(
        'install',
        async job => {
          const values = await studioSelection(args.id, control);
          return install(job, {
            ...values,
            context: args.context ?? values.context,
            contextChosen: true,
            resourceProfile: args.resourceProfile,
            drafting: args.drafting,
            attention_mode: args.attention_mode,
            subquad_clsa_group: args.subquad_clsa_group,
            loadVision: args.vision,
            loadAfter: true,
          });
        },
        { model: args.model }
      );
    }

    if (kind === 'hub-install' || kind === 'catalog-install') {
      if (!packaged || !snapshot.available) {
        throw new Error('Connect the native PolyStrata installation first.');
      }
      if (kind === 'hub-install') return hubTransfer.start(args);
      if (instances.size || externalRunning().length) {
        throw new Error('Unload running models before installing.');
      }
      const family = snapshot.catalog?.families?.find(f => f.family === args.family);
      const version = family?.sizes?.find(v => v.model === args.model && v.offered !== false);
      if (!version || version.needsNewerEngine) {
        throw new Error('This model is not supported by the installed engine.');
      }
      if (snapshot.installed?.models?.some(m => m.model === version.id && m.ready)) {
        throw new Error('This model is already installed.');
      }
      const refusal = engineRefusal(snapshot.catalog, version.model, snapshot.engineInfo);
      if (refusal) throw new Error(refusal);

      if (version.polyHub?.arch === 'nemochonk') {
        const { repo: hubRepo, revision, siblings } = version.polyHub;
        return hubTransfer.start({ repo: hubRepo, revision, path: siblings[0].rfilename });
      }
      const options = {
        family: family.family,
        model: version.model,
        vision: 'no',
        context: isInklingFamily(family.family) ? 32768 : 131072,
        kv: 'int8',
        drafting: 'off',
        loadAfter: false,
      };
      return begin('install', job => install(job, options), {
        family: family.family,
        model: version.model,
        library: true,
      });
    }

    if (!SUPPORTED_OPERATIONS.has(kind)) {
      throw new Error('Choose a supported native operation.');
    }
    if (kind === 'restart-models' && !packaged) {
      throw new Error('Choose a supported native operation.');
    }
    if (
      !snapshot.available &&
      !(packaged && (COMPONENT_KINDS.includes(kind) || kind === 'restart-models'))
    ) {
      throw new Error(snapshot.error ?? 'Connect the native PolyStrata installation first.');
    }
    if (kind === 'install' || kind === 'load') {
      const refusal = engineRefusal(snapshot.catalog, args.model, snapshot.engineInfo);
      if (refusal) throw new Error(refusal);
    }

    return begin(kind, job => dispatchJob(kind, job, args), {
      guided: args.guided === true,
      model: args.model,
      ...(args.family ? { family: args.family } : {}),
    });
  }

  const currentModelsFolder = () =>
    preferences.downloadDirectory ??
    (modelsDirectory ? modelsDirectory() : snapshot.installed?.data_folder) ??
    null;

  hubTransfer = createHubTransfer({
    directory,
    root: currentModelsFolder,
    installRoot,
    control,
    fetcher,
    emit,
    catalog: () => snapshot.catalog,
    installed: () => snapshot.installed?.models ?? [],
    prepare: prepareHub,
    idle: () =>
      !closing &&
      snapshot.available &&
      !instances.size &&
      !externalRunning().length &&
      !loading.size &&
      !hasRunningJob(),
  });

  const moveFile = () => join(directory, 'models-move.cancel');

  function pickedModelsFolder(input) {
    if (typeof input !== 'string' || !input.trim() || /[\r\n\0]/.test(input)) {
      throw new Error('Choose a models folder.');
    }
    const picked = resolve(input.trim());
    const target = dataFolderFromPick(picked);
    return {
      picked,
      folder: target.path,
      wholeDrive: Boolean(target.note),
      shown: target.note ? join(target.path, 'Models') : target.path,
    };
  }

  async function planModelsFolder(input) {
    if (!packaged) throw new Error('Changing the models folder is part of the PolyStrata app.');
    const now = currentModelsFolder();
    if (!now) {
      throw new Error('PolyStrata is still reading your models folder. Try again in a moment.');
    }
    const pick = pickedModelsFolder(input);
    const movePlan = await control.planModelsMove(now, pick.folder);
    return {
      ...movePlan,
      ...pick,
      current: now,
      running: instances.size,
      busy: hasRunningJob(),
    };
  }

  function setAsideConfigs(oldFolder) {
    const folder = repo();
    const kept = join(folder, 'old-models');
    const aside = [];
    const underOld = value =>
      typeof value === 'string' &&
      ['models', 'packs', 'mtp'].some(item => {
        const base = join(oldFolder, item).toLowerCase();
        const lower = value.toLowerCase();
        return lower === base || lower.startsWith(base + sep) || lower.startsWith(`${base}/`);
      });
    const scanValue = value => {
      if (Array.isArray(value)) return value.some(scanValue);
      if (value && typeof value === 'object') return Object.values(value).some(scanValue);
      return underOld(value);
    };

    for (const name of readdirSync(folder)) {
      if (!/^strata-[a-z0-9_.-]+\.json$/i.test(name) || name.endsWith('.shared-settings.json')) {
        continue;
      }
      if (!scanValue(readJson(join(folder, name)))) continue;
      mkdirSync(kept, { recursive: true });
      renameSync(join(folder, name), join(kept, name));
      aside.push(name);
    }
    return aside;
  }

  async function startModelsFolder({ folder: input, choice, stopRunning = false }) {
    if (hubTransfer.state()) throw new Error('Finish or discard the current download first.');
    if (!packaged) throw new Error('Changing the models folder is part of the PolyStrata app.');
    if (!['move', 'keep', 'empty'].includes(choice)) {
      throw new Error('Choose what to do with your models.');
    }
    if (hasRunningJob()) {
      throw new Error('Finish or stop the download to change the folder.');
    }

    const movePlan = await planModelsFolder(input);
    if (movePlan.issue) {
      throw Object.assign(new Error(movePlan.issue.message), {
        details: movePlan.issue.details,
        code: movePlan.issue.code,
      });
    }
    if (!movePlan.choices[choice].possible) {
      throw Object.assign(
        new Error(movePlan.choices[choice].reason || 'That choice is not possible here.'),
        { code: 'not_possible' }
      );
    }
    if (instances.size) {
      if (!stopRunning) {
        throw Object.assign(
          new Error('A model is running. Stop it first, then change the folder.'),
          { code: 'running' }
        );
      }
      for (const id of [...instances.keys()]) await unload(id);
    }

    const oldFolder = movePlan.current;
    const target = movePlan.folder;
    if (choice !== 'move') {
      makeFolder(target);
      const aside = choice === 'empty' ? setAsideConfigs(oldFolder) : [];
      setDownloadDirectory(target);
      lastRead = 0;
      await refresh(true);
      return { done: true, choice, folder: target, oldFolder, setAside: aside };
    }
    return runModelsMove(oldFolder, target, (from, to, options) =>
      control.moveModels(from, to, options)
    );
  }

  function runModelsMove(oldFolder, target, run) {
    rmSync(moveFile(), { force: true });
    return begin(
      'models-move',
      async job => {
        job.cancelFile = moveFile();
        job.summary = 'Starting…';
        try {
          const result = await run(oldFolder, target, {
            installDir: repo(),
            cancelFile: moveFile(),
            onEvent: event => {
              if (event.event !== 'progress') return;
              job.progress = {
                done: event.done,
                total: event.total,
                file: event.file,
                group: event.group,
                index: event.index,
                count: event.count,
                secondsLeft: event.seconds_left || 0,
                sameDrive: Boolean(event.same_drive),
              };
              job.summary = `${Math.round(event.done / 1e8) / 10} of ${Math.round(event.total / 1e8) / 10} GB`;
              emit();
            },
          });

          const finished = {
            done: Boolean(result.done),
            stopped: Boolean(result.stopped),
            moved: result.moved ?? [],
            remaining: result.remaining ?? [],
            bytes: result.bytes_moved ?? 0,
            total: result.total_bytes ?? 0,
            from: oldFolder,
            to: target,
            files: result.files_moved ?? 0,
            sameDrive: Boolean(result.same_drive),
          };
          if (result.done) {
            setDownloadDirectory(target, { insideJob: true });
            finished.folder = target;
          }
          job.progress = null;
          return {
            summary: result.done ? 'Your models are moved.' : 'Moving stopped. Nothing was lost.',
            ...finished,
          };
        } catch (error) {
          const left = error.output;
          job.result = {
            failed: true,
            code: error.code,
            moved: left?.moved ?? [],
            remaining: left?.remaining ?? [],
            bytes: left?.bytes_moved ?? 0,
            total: left?.total_bytes ?? 0,
            from: oldFolder,
            to: target,
          };
          job.progress = null;
          throw error;
        } finally {
          rmSync(moveFile(), { force: true });
        }
      },
      { family: undefined }
    );
  }

  async function interruptedMove() {
    if (!packaged) return null;
    const now = currentModelsFolder();
    if (!now) return null;
    if ([...jobs.values()].some(j => j.kind === 'models-move' && j.state === 'running')) return null;
    try {
      return await control.interruptedModelsMove(now);
    } catch {
      return null;
    }
  }

  async function finishInterruptedMove({ stopRunning = false } = {}) {
    const st = await interruptedMove();
    if (!st) throw new Error('No move was interrupted.');
    if (hasRunningJob()) {
      throw new Error('Finish or stop the download to change the folder.');
    }
    if (instances.size) {
      if (!stopRunning) {
        throw Object.assign(
          new Error('A model is running. Stop it first, then change the folder.'),
          { code: 'running' }
        );
      }
      for (const id of [...instances.keys()]) await unload(id);
    }
    return runModelsMove(st.from, st.to, (from, _to, options) =>
      control.resumeModelsMove(from, options)
    );
  }

  async function leaveInterruptedMove() {
    const st = await interruptedMove();
    if (!st) throw new Error('No move was interrupted.');
    if (hasRunningJob()) {
      throw new Error('Finish or stop the download to change the folder.');
    }
    const result = await control.leaveModelsMove(st.from, { installDir: repo() });
    invalidateDiskSpace();
    lastRead = 0;
    await refresh(true);
    return {
      done: true,
      folder: st.from,
      partial: st.to,
      removed: result.removed ?? 0,
      restored: result.restored ?? 0,
    };
  }

  async function cancel(id) {
    const load = loading.get(id);
    if (load) {
      load.cancellation ??= cancelLoad(load);
      return load.cancellation;
    }

    const job = jobs.get(id);
    if (!job || job.state !== 'running') {
      throw new Error('This operation is no longer running.');
    }
    job.engineAbort?.abort();

    if (job.kind === 'install') {
      await tool('strata_install', { cancel: true });
    } else if (job.kind === 'models-move') {
      try {
        writeFileSync(job.cancelFile, 'stop');
      } catch {
        // Move operation finishes or exits anyway.
      }
      job.summary = 'Stopping…';
      emit();
      return state();
    } else if (job.abort) {
      job.abort.abort();
    } else if (job.process) {
      if (!['tune', 'calibrate', 'autotune', 'recheck'].includes(job.kind)) {
        throw new Error('File updates cannot be cancelled safely while files are being replaced.');
      }
      job.state = 'cancelled';
      await stopProcess(job.process);
    }

    job.state = 'cancelled';
    job.summary = job.kind === 'install' ? 'Stopped. Completed downloads are kept.' : 'Stopped.';
    emit();
    return state();
  }

  async function quitCall(name, args, timeout) {
    if (!child || !definitions.length) {
      if (connecting) await connecting;
      else await startClient();
    }
    const result = await send('tools/call', { name, arguments: args }, timeout);
    let value = result.structuredContent;
    if (!value) {
      const text = result.content?.find(c => c.type === 'text')?.text;
      try {
        value = JSON.parse(text);
      } catch {
        value = { summary: text };
      }
    }
    return value ?? {};
  }

  async function stopInstallForQuit() {
    const starting = installStart;
    if (starting) {
      await Promise.race([
        starting.catch(() => {}),
        new Promise(resolvePromise => {
          const timeout = setTimeout(resolvePromise, 20000);
          timeout.unref?.();
        }),
      ]);
    }
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        await quitCall('strata_install', { cancel: true }, 15000);
      } catch (error) {
        updateLog(
          `quit: stopping the model preparation did not answer (${String(error?.message ?? error).slice(0, 200)})`
        );
      }
      try {
        const answer = await quitCall('strata_install', {}, 10000);
        if (!answer.install?.running) {
          if (attempt > 1) updateLog('quit: the model preparation is stopped');
          return true;
        }
      } catch {
        // Retry confirmation.
      }
    }
    updateLog(
      'quit: the model preparation could not be confirmed stopped; it continues in the background and can be stopped from Settings'
    );
    return false;
  }

  async function close() {
    closing = true;
    const transferStop = hubTransfer.close();
    clearInterval(timer);
    timer = null;
    clearMcpIdle();

    await Promise.all([...loading.keys()].map(id => cancel(id).catch(() => {})));
    for (const job of jobs.values()) {
      job.abort?.abort();
      job.engineAbort?.abort();
    }

    const installing =
      packaged &&
      (installStart || [...jobs.values()].some(j => j.kind === 'install' && j.state === 'running'));
    if (installing) await stopInstallForQuit();

    const activeProcesses = [];
    for (const job of jobs.values()) {
      job.abort?.abort();
      if (job.process) activeProcesses.push(stopProcess(job.process));
      if (
        job.state === 'running' &&
        !(job.kind === 'update-strata' && typeof job.appUpdateFrom === 'string')
      ) {
        job.state = 'cancelled';
      }
    }
    await Promise.all(activeProcesses);
    await Promise.all([...instances.keys()].map(id => unload(id, true).catch(() => {})));

    if (typeof control?.killChildren === 'function') {
      await control.killChildren().catch(() => {});
    }
    await transferStop;
    jobStore.close();
    polyBridge.close();
    disconnect();
  }

  function publicState() {
    const value = state();
    value.jobs = value.jobs.map(
      ({ process: _proc, engineAbort: _eAbort, rawResult: _raw, ...job }) => job
    );
    return value;
  }

  async function localPreview(path) {
    if (!packaged) {
      throw new Error('Checking local model files is part of the PolyStrata app.');
    }
    if (
      typeof path !== 'string' ||
      !path.trim() ||
      [...path].some(c => c.charCodeAt(0) < 32)
    ) {
      throw new Error('Choose a folder.');
    }
    const trimmed = path.trim();
    const base = await control.importPlan(trimmed);
    if (base?.file_set_status === 'plausible' || !polyBridge.available) {
      return base;
    }

    try {
      let inspectedInfo = null;
      if (statSync(trimmed).isDirectory()) {
        const candidates = browseLocalModels(trimmed).entries.filter(
          e =>
            e.kind === 'model' &&
            /\.gguf$/i.test(e.name) &&
            (!/-(\d{5})-of-(\d{5})\.gguf$/i.test(e.name) || /-00001-of-\d{5}\.gguf$/i.test(e.name))
        );
        const validModels = [];
        for (const candidate of candidates) {
          try {
            const info = inspectDirectPolyGguf(candidate.path);
            if (info?.architecture && Object.hasOwn(POLY_GGUF_ARCHITECTURES, info.architecture)) {
              validModels.push(info);
            }
          } catch {
            // Skip auxiliary / non-model GGUFs such as mmproj, adapters, or drafters.
          }
        }
        if (validModels.length === 1) {
          inspectedInfo = validModels[0];
        }
      } else {
        inspectedInfo = inspectDirectPolyGguf(trimmed);
      }

      const arch = inspectedInfo?.architecture;
      const archInfo = arch && Object.hasOwn(POLY_GGUF_ARCHITECTURES, arch)
        ? POLY_GGUF_ARCHITECTURES[arch]
        : null;

      if (archInfo && inspectedInfo?.path) {
        const id = createHash('sha256').update(inspectedInfo.path).digest('hex').slice(0, 16);
        return {
          file_set_status: 'plausible',
          file_kind: 'gguf',
          model_dir: inspectedInfo.path,
          file_count: inspectedInfo.fileCount,
          total_bytes: inspectedInfo.totalBytes,
          layer_count: inspectedInfo.layerCount,
          issues: [],
          plain_issues: [],
          messages: [],
          candidate_selection: {
            family: archInfo.family,
            model: `local-${id}`,
            custom: true,
            suggested_label: inspectedInfo.name,
            family_title: archInfo.title,
          },
        };
      }
    } catch {
      // Return Control's original preview when not a direct Poly GGUF.
    }

    return base;
  }

  return {
    state: publicState,
    hubTransfer,
    hasPendingResume: () => existsSync(resumePath),
    writeUpdateResume,
    offloadBudget,
    saveOffloadBudget,
    inferencePower,
    saveInferencePower,
    ramReserve,
    saveRamReserve,
    loraState,
    saveLoraFolder,
    modelPort,
    saveModelPort,
    promptCacheSpread,
    savePromptCacheSpread,
    autoLoad,
    saveAutoLoad,
    settingsHints,
    tuneStatus,
    tuneEffective,
    tuneOff,
    tunePresets: {
      list: () => autotuner.list(),
      action: (kind, id, extra) => autotuner.action(kind, id, extra),
      undoFor: async args =>
        withTuneConfig(directory, tuneConfig(args), path => autotuner.undoFor(path)),
    },
    refresh,
    localPreview,
    configure,
    setDownloadDirectory,
    planModelsFolder,
    startModelsFolder,
    interruptedMove,
    finishInterruptedMove,
    leaveInterruptedMove,
    plan,
    settings,
    save,
    settingsFile,
    openSettingsFile,
    operation,
    dismissRestart,
    cancel,
    unload,
    resolveInstance,
    poll,
    hasPollTimer: () => timer !== null,
    hasMcpClient: () => child !== null,
    logs: () => logs.slice(),
    benchmarkReport: () => readJson(join(directory, 'native-benchmark.json'), null),
    setDefault(id) {
      const inst = resolveInstance(id);
      defaultId = inst.id;
      noteLastLoaded({
        model: inst.model,
        ...(inst.resourceProfile ? { resourceProfile: inst.resourceProfile } : {}),
      });
      emit();
      return publicState();
    },
    hasLive: () => [...instances.values()].some(i => i.status === 'ready'),
    hasActiveWork: () =>
      [...instances.values()].some(
        i =>
          i.status === 'loading' ||
          (i.status === 'ready' && i.phase && i.phase !== 'idle' && i.phase !== 'unavailable')
      ) || busy(requests().filter(r => instances.has(r.instanceId))),
    readyInstances: () => [...instances.values()].filter(i => i.status === 'ready'),
    defaultInstanceId: () => defaultId,
    close,
  };
}

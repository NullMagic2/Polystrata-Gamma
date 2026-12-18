import { randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';

export const samplingDefaults = Object.freeze({
  model_temperature: true, temperature: 0.6, dry_multiplier: 0, dry_base: 1.75, dry_allowed_length: 2, dry_penalty_last_n: -1,
});

function samplingFile() {
  return join(process.env.XDG_CONFIG_HOME || join(homedir(), '.config'), 'polystrata', 'sampling.json');
}

function validate(values) {
  const fields = [
    ['temperature', 0, false], ['dry_multiplier', 0, false], ['dry_base', 1, false],
    ['dry_allowed_length', 0, true], ['dry_penalty_last_n', -1, true],
  ];
  // Existing files contain a user-selected temperature. Only opt in on reset or explicit choice.
  const result = { model_temperature: values?.model_temperature === true };
  for (const [key, min, tokenCount] of fields) {
    const value = values?.[key];
    if (!Number.isFinite(value) || value < min || (tokenCount ? value > 2147483647 : value > 3.4028234e38)) {
      throw new RangeError(`Invalid sampling value for ${key}.`);
    }
    result[key] = value;
  }
  return result;
}

export function readSamplingControls(file = samplingFile()) {
  try { return validate(JSON.parse(readFileSync(file, 'utf8'))); }
  catch (error) { if (error.code === 'ENOENT') return { ...samplingDefaults }; throw error; }
}

export function readGlobalSampling(file = samplingFile()) {
  const { model_temperature, ...settings } = readSamplingControls(file);
  if (model_temperature && settings.dry_multiplier === 0) return {};
  if (model_temperature) delete settings.temperature;
  settings.dry_allowed_length = Math.round(settings.dry_allowed_length);
  settings.dry_penalty_last_n = Math.round(settings.dry_penalty_last_n);
  return settings;
}

export function saveGlobalSampling(values, file = samplingFile()) {
  const checked = validate(values);
  mkdirSync(dirname(file), { recursive: true });
  const temp = file + '.' + randomUUID() + '.tmp';
  try {
    writeFileSync(temp, JSON.stringify(checked) + '\n', { mode: 0o600, flag: 'wx' });
    renameSync(temp, file);
  } finally { rmSync(temp, { force: true }); }
  return checked;
}

import test from 'node:test';
import assert from 'node:assert/strict';
import ts from 'typescript';
import { readdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { build } from 'esbuild';

const languages = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const read = async name => JSON.parse(await readFile(`src/locales/${name}.json`, 'utf8'));
const built = await build({ stdin: { contents: "export * from './src/lib/i18n';", resolveDir: process.cwd() }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
const { tr, setTranslationLanguage, loadCatalog } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
for (const l of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) await loadCatalog(l);  // the non-English catalogs load on first use (src/lib/i18n.ts loadCatalog); load them before the first tr()

test('every tr("...") literal and every command hint has a key in the English catalog, so no language is stuck in English (#3479)', async () => {
  const known = new Set();
  for (const name of ['en', 'tune-en', 'tools-en', 'fix-en', 'gh-en', 'ui-en', 'engine-en', 'pick-en', 'df2-en', 'upd-en', 'r3-en', 'pic-en', 'gui-en', 'sav-en', 'dmg-en', 'guic-en', 'fixa-en', 'gtui-en', 'files-en']) for (const v of Object.values(await read(name))) known.add(String(v));
  const missing = [];
  const scan = async dir => {
    for (const entry of await readdir(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) { if (entry.name !== 'locales') await scan(path); continue; }
      if (!/\.tsx?$/.test(path)) continue;
      const source = await readFile(path, 'utf8'), sf = ts.createSourceFile(path, source, ts.ScriptTarget.Latest, true, path.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
      const visit = node => {
        if (ts.isCallExpression(node) && node.expression.getText(sf) === 'tr' && node.arguments[0] && (ts.isStringLiteral(node.arguments[0]) || ts.isNoSubstitutionTemplateLiteral(node.arguments[0]))) {
          const text = node.arguments[0].text.trim();
          if (text && /[a-zA-Z]{2}/.test(text) && !known.has(text)) missing.push(`${path}: ${text}`);
        }
        if (ts.isPropertyAssignment(node) && node.name.getText(sf) === 'hint' && ts.isStringLiteral(node.initializer) && !path.endsWith('chat-showcase.ts')) {
          const text = node.initializer.text.trim();
          if (text && !known.has(text)) missing.push(`${path}: hint ${text}`);
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);
    }
  };
  await scan('src');
  assert.deepEqual(missing, []);
});

test('the fix catalogs have the same keys and placeholders in all nine languages', async () => {
  const en = await read('fix-en');
  for (const language of languages) {
    const catalog = await read(`fix-${language}`);
    assert.deepEqual(Object.keys(catalog), Object.keys(en), language);
    for (const [id, text] of Object.entries(catalog)) assert.deepEqual((text.match(/\{\d+\}/g) ?? []).sort(), (en[id].match(/\{\d+\}/g) ?? []).sort(), `${language} ${id}`);
  }
});

test('the /plan, /research and /new hints and the four "Open ..." hints are translated (#3479, #3825)', () => {
  for (const language of ['zh', 'ru']) {
    setTranslationLanguage(language);
    for (const hint of ['Have the assistant write a plan first; nothing runs until you approve it', 'Search the web, read the pages and answer with sources', 'Start a new conversation; keep this one'])
      assert.notEqual(tr(hint), hint, `${language}: ${hint}`);
    for (const label of ['Model settings', 'Serving', 'Models', 'Skills']) {
      const hint = tr(`Open ${label}`);
      assert.notEqual(hint, `Open ${label}`, `${language}: ${label} template`);
      assert.ok(!hint.includes(label), `${language}: the label is translated too: ${hint}`);
    }
  }
  setTranslationLanguage('zh');
  assert.equal(tr('Open Skills'), '打开 技能');
  setTranslationLanguage('en');
  assert.equal(tr('Open Skills'), 'Open Skills');
});

test('Studio actions, accessible labels and generated model messages follow the active language', async () => {
  const labels = [
    'Generation settings', 'DRY base', 'DRY multiplier (0 disables)', 'LoRA adapter folder',
    'Browse…', 'Refresh', 'Find an engine', 'Wrap lines', 'Unwrap lines', 'Loop',
    'Delete this version?', 'Remove this model from PolyStrata?', 'Some parts of this model are missing.',
  ];
  const model = 'Qwen4-35B-A3B', folder = '/demo/My models/weights.gguf';
  const status = 'DeepSeek - no longer supported. 22 GB in ' + folder + '.';
  try {
    for (const language of languages.filter(l => l !== 'en')) {
      await setTranslationLanguage(language);
      for (const label of labels) assert.notEqual(tr(label), label, language + ' · ' + label);
      const step = tr('Increase {0} by 0.1', [tr('DRY base')]);
      assert.ok(step.includes(tr('DRY base')) && !step.includes('{0}'), language + ' · ' + step);
      const selected = tr(model + ' selected');
      assert.ok(selected.includes(model) && !selected.includes(' selected'), language + ' · ' + selected);
      const local = tr(status);
      assert.notEqual(local, status, language);
      assert.ok(local.includes('22 GB') && local.includes(folder), language + ' · ' + local);
    }
    await setTranslationLanguage('pt');
    assert.equal(tr('Delete'), 'Apagar');
    assert.equal(tr('Loop'), 'Passagens extras');
  } finally {
    await setTranslationLanguage('en');
  }
});

test('generation controls and the history picker are localized in both Portuguese variants and all other languages', async () => {
  const controls = [
    'Flash Next Loop needs a single gfx1100 GPU.',
    'Set the gfx1100 card to Main and all other cards to Off, or turn off Loop.',
    'Display only · unavailable for inference',
    'Force send',
    'Send a correction during this response',
    'Could not send during this response. Your draft is still here.',

    'Generation settings', 'Restore defaults', 'Temperature', 'More precise', 'More creative',
    'Reduce repetition (DRY)', 'Stronger', 'Off', 'DRY settings', 'DRY base',
    'Allowed repetition (tokens)', 'History', 'Full context', 'Custom', 'DRY history (−1 uses the full context)',
    'All local models', 'Save', 'Saved', 'Search…', 'No matches found', 'Clear search',
  ];
  try {
    for (const language of [...languages, 'pt-PT']) {
      await setTranslationLanguage(language);
      if (language === 'en') continue;
      for (const label of controls) assert.notEqual(tr(label), label, language + ' · ' + label);
      if (language.startsWith('pt')) {
        assert.equal(tr('Reduce repetition (DRY)'), 'Reduzir Repetições (DRY)');
        assert.equal(tr('Allowed repetition (tokens)'), 'Repetição permitida (tokens)');
      }
      assert.ok(tr('{0} tokens', [512]).includes('512'));
    }
  } finally {
    await setTranslationLanguage('en');
  }
});

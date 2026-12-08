from pathlib import Path
import hashlib,json,shutil,subprocess,tarfile
ROOT=Path(__file__).resolve().parent.parent
W=ROOT/'work'; STAGE=W/'deb-latest'; APP=STAGE/'usr/lib/polystrata'
VERSION='0.2.28+poly.12-11'
if STAGE.exists():shutil.rmtree(STAGE)
shutil.copytree(W/'deb-root',STAGE,symlinks=True)
for name in ('host','harness','control'):
 p=APP/name
 if p.is_symlink():p.unlink()
 else:shutil.rmtree(p)
source=W/'Strata-latest';desktop=source/'app'
shutil.copytree(desktop/'host/dist',APP/'host/dist')
shutil.copytree(desktop/'host/server',APP/'host/server')
shutil.copy2(desktop/'host/package.json',APP/'host/package.json')
shutil.copytree(W/'latest-runtime/usr/lib/Strata/harness',APP/'harness',symlinks=True)
shutil.copytree(W/'latest-control',APP/'control',symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copy2(W/'PolyStrata-desktop/app/desktop/src-tauri/target/release/strata-desktop',APP/'polystrata-desktop')
shutil.copytree(W/'dflash2-port/runtime',APP/'engines/qwen4-dflash2')
(APP/'integrations').mkdir(exist_ok=True)
shutil.copy2(W/'polystrata_bridge.py',APP/'integrations/polystrata_bridge.py')
shutil.copy2(W/'polystrata-dock.py',APP/'integrations/polystrata-dock.py')
shutil.copy2(W/'libpolystrata-memory-guard.so',APP/'integrations/libpolystrata-memory-guard.so')
shutil.copy2(W/'polystrata-memory-guard.c',APP/'integrations/polystrata-memory-guard.c')
shutil.copy2(W/'polystrata-launcher.py',STAGE/'usr/bin/polystrata')
(STAGE/'usr/bin/polystrata').chmod(0o755)
# GNOME matches the GTK/Wayland application ID to <application-id>.desktop.
# Keep the old entry hidden for compatibility with existing shortcuts.
launcher=STAGE/'usr/share/applications/polystrata.desktop'
canonical=launcher.with_name('ai.polystrata.desktop.desktop')
canonical.write_text(launcher.read_text()+'StartupWMClass=ai.polystrata.desktop\n')
launcher.write_text(launcher.read_text()+'NoDisplay=true\n')
(APP/'PACKAGE_VERSION').write_text(VERSION+'\n')
p=json.loads((APP/'PROVENANCE.json').read_text());p.update(version=VERSION,desktop_source='https://github.com/Niko1221/Strata',desktop_tag='v0.2.28',desktop_commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),chat_runtime_source='https://github.com/Niko1221/Strata/releases/tag/v0.2.28',chat_runtime_archive_sha256='b8146e9d3360b0e9776709d7649f4294efa2d55fd313eddf2ccfd5b5cd09e8b7',control_version='0.1.75.2',control_archive_sha256='f642c09664d6fc4fb8cfea597d933537c5cfc0626ac410881b36f1399ae4998b',models_bundled=False,qwen4_variants=json.loads((W/'qwen4-extra-variants.json').read_text()))
p['dflash2']=json.loads((W/'dflash2-port/runtime/BUILD.json').read_text())
p['qwen4_mtp']=json.loads((W/'dflash2-port/runtime/mtp-20261207/source.json').read_text())
p['draft_model_bundled']=True
p['local_changes']=['Native runtime GGUF LoRA support (--lora, --lora-scale, --lora-scaled) in gfx1100 Strata engine plus GUI LoRA adapter picker, scale slider, and configurable LoRA adapter folder','Independent translated Off/1 Pass/2 Passes controls (extra passes), Flash Next Loop adapter and drafting, model-manager state restoration, AMD cache-resize and graph-workspace fixes','Validated opt-in DFlash2 plus Loop on gfx1100, with bundled adapter, final-pass taps, cache isolation and custom reserve preservation','Opt-in Qwen4 DFlash2 for HIP gfx1100, integrating PR 8605 via the prerequisite/superset PR 7927; causal attention, dynamic geometry, prompt taps and ring rebuild; single drafter and custom memory limits preserved','Latest upstream Strata desktop with PolyStrata branding and package resource lookup','Keep PolyStrata backend and AMD engine for its additional families through isolated bridge','Bundle latest compatible Control, with missing upstream launch support modules supplied from v0.2.28 source','Checksum-pinned additional Qwen4 SC117 native and Unsloth Dynamic GGUF variants','Preserve Strata user model library and settings','Manage desktop updates through Ubuntu package','One-time per-user Ubuntu GNOME dock integration on installation or login','Match GTK/Wayland application identity to canonical launcher and embed the native window icon','Chat model picker Manage models opens the local Models screen','Linux HIP memory guard bounds free memory by the kernel counter to account for other applications','Apply Qwen4 Work RAM reserve to GGUF engines and capability-gated standalone engines; preserve original 2 GiB default GPU headroom and honor custom reserves first; forecast respects free memory and reserves']
(APP/'PROVENANCE.json').write_text(json.dumps(p,indent=2)+'\n')
doc=STAGE/'usr/share/doc/polystrata';shutil.copy2(APP/'PROVENANCE.json',doc/'provenance.json')
(doc/'desktop-restoration.patch').unlink(missing_ok=True)
(doc/'desktop-integration.patch').write_bytes(subprocess.check_output(['git','-C',str(source),'diff','--','app','terminal']))
with tarfile.open(doc/'integration-sources.tar.gz','w:gz') as tf:
 for f in ('polystrata_bridge.py','polystrata-bridge.mjs','polystrata_catalog.py','qwen4-extra-variants.json','prepare-latest-desktop.py','finish-integration.py','make-qwen4-catalog.py','final-polish.py','polystrata-dock.py','polystrata-memory-guard.c','polystrata-launcher.py','test-memory-guard.py'):
  tf.add(W/f,arcname=f)
 for f in ('qwen4-extra.ts','qwen4-extra.mjs'):
  path=desktop/'host'/('src/lib' if f.endswith('.ts') else 'server')/f
  tf.add(path,arcname=f)
with tarfile.open(doc/'qwen4-dflash2-sources.tar.gz','w:gz') as tf:
 for name in ('8605.patch','7927.patch','7797.patch','INTEGRATION.md'):
  tf.add(W/'dflash2-port'/name,arcname=name)
 paths=subprocess.check_output(['git','-C',str(source),'diff','--name-only','--','engine'],text=True).splitlines()
 paths+=subprocess.check_output(['git','-C',str(source),'ls-files','--others','--exclude-standard','--','engine'],text=True).splitlines()
 for name in sorted(set(paths)):
  tf.add(source/name,arcname=name)
 tf.add(source/'terminal/tools/qwen4_mtp_rt.py',arcname='terminal/tools/qwen4_mtp_rt.py')
 tf.add(source/'terminal/tools/dflash2_pack.py',arcname='terminal/tools/dflash2_pack.py')
 tf.add(source/'app/host/server/qwen4-dflash2.mjs',arcname='app/host/server/qwen4-dflash2.mjs')
 tf.add(source/'app/host/server/qwen4-loop-package.mjs',arcname='app/host/server/qwen4-loop-package.mjs')
 for name in ('server/flash-next-loop.mjs','server/lora-adapters.mjs','src/components/LoopPicker.tsx','src/components/LoraPicker.tsx','tests/loop-controls.test.mjs','tests/lora-adapters.test.mjs'):
  tf.add(source/'app/host'/name,arcname='app/host/'+name)
 for name in ('validation.json','host-check.mjs','flash-check.py','flash-host-check.mjs','gui-test.mjs','pressure-guard.c','pressure-check.mjs'):
  tf.add(W/'loop-controls'/name,arcname='validation/loop-controls/'+name)
 tf.add(W/'dflash2-loop/check.py',arcname='validation/loop-dflash2-check.py')
 tf.add(W/'dflash2-loop/compatibility.json',arcname='validation/compatibility.json')
shutil.copy2(W/'dflash2-port/benchmark-summary.json',doc/'dflash2-benchmarks.json')
shutil.copy2(W/'dflash2-loop/compatibility.json',doc/'loop-dflash2-validation-previous.json')
shutil.copy2(W/'loop-controls/validation.json',doc/'loop-dflash2-validation.json')
notes='''PolyStrata Ubuntu package 0.2.28+poly.12-10 (amd64, AMD RDNA3).
Qwen4-35B-A3B GGUF includes the December 7 Unsloth Q8_0 MTP draft layer.
Choose MTP under Drafting with Loop off. The native engine shares the target model's
embedding and output head. The draft weights and checksum are in provenance.json.
Latest Strata graphical interface v0.2.28, PolyStrata backend v0.2.20-poly.12.
Control 0.1.75.2 and latest bundled chat harness. Open PolyStrata from Applications.
Ubuntu GNOME: the installer adds the dock icon once per user, now or at next login.
Later manual changes to the dock are respected.
The running GUI uses the canonical desktop identity and an embedded native icon.
Chat model picker: Manage models opens the local Models screen.
Qwen4 Work mode defaults to a 20% RAM reserve and 2 GiB discrete GPU reserve,
with explicit user reserves taking precedence. The forecast respects these budgets.
The Linux AMD guard accounts for VRAM already used by other applications.
Qwen4 HIP graph workspace is budgeted separately from the user reserve.
Qwen4 GGUF on RX 7900 XTX/gfx1100: choose DFlash2 in the Drafting menu.
The compatible engine and draft checkpoint are bundled; no extra setup is needed.
With Loop off, Auto retains MTP. DFlash2 supports one card and one request.
Loop controls: Off / 1 Pass / 2 Passes, translated in all ten UI languages.
The counts are EXTRA passes: normal execution / one extra / two extra.
Thinking and Loop are independent; the obsolete thinking requirement is removed.
Loop supports DFlash2 or Drafting Off, one gfx1100 card and one request at a time.
Both Qwen4 (147 MB adapter) and Qwen3.8 Flash Next (281 MB adapter) are bundled.
Flash Next also includes its 340 MB DFlash2 runtime pack; target weights are reused.
Saved Loop and Drafting choices are restored when reopening the model manager.
The AMD expert-cache resize waits for asynchronous kernel memory reclamation.
Graph workspace is priced separately for the selected Loop depth.
Tested Qwen4 UD-IQ4_XS with explicit 3 GiB RAM / 512 MiB VRAM reserves.
Tested Flash Next IQ3_S with explicit 8 GiB RAM / 512 MiB VRAM reserves.
Both extra-pass depths generated with DFlash2; thinking on/off and cache reuse
were exercised. A forced cache-shrink startup recovered and generated a reply.
Drafter caches are isolated across Loop mode changes; prompt/decode taps use
the final pass. Custom RAM/GPU reserves remain authoritative.
MTP plus Loop remains blocked. No combined-mode speed or quality gain is promised.
Performance depends on the prompt and model; DFlash2 is optional.
Its kernels, graph replay and ring restoration were tested on gfx1100.
Earlier measurements with Loop OFF, 512-token coding replies: about 20% faster on Unsloth IQ4_XS and
24% faster on SC117 IQ4_XS; other prompts range from slower to 13% faster.
These are single-run comparisons, not general guarantees. Actual prompts up to
5797 tokens, at 128K capacity; full 128K prompts were not benchmarked.
Greedy output was not bit-identical between MTP and DFlash2.
The broad CPU suite has one Q5_K AVX512 golden-parity failure, reproduced
unchanged on the unmodified upstream base. CUDA/SYCL were not tested.
36 Qwen4 choices: 3 original native tiers, 3 SC117 abliterated native tiers,
21 official Unsloth Dynamic GGUF and 9 SC117 abliterated Dynamic GGUF.
Target model files are downloaded only when selected and installed in the interface.
The RadixArk Qwen4 and incoai Flash Next DFlash2 checkpoints are Apache-2.0.
The merged Flash Next Loop v3.1 adapter by sliderforthewin is MIT-licensed.
Exact revisions, sizes and SHA256 pins are recorded in provenance.json.
Additional community variants have not been generation-benchmarked here.
Preparation space for extra GGUF variants is estimated, not a measured benchmark.
Existing Strata model files and configs are reused. Installation does not delete models.
Package updates are managed by Ubuntu; PolyStrata terminal remains available.
'''
(doc/'README.Ubuntu').write_text(notes)
control=STAGE/'DEBIAN/control';s=control.read_text().replace('Depends: python3,','Depends: python3, python3-gi,');s=s.replace('Version: 0.2.20+poly.12-2','Version: '+VERSION).replace(' Restores the original upstream graphical desktop, chat and model controls.',' Includes the latest upstream 0.2.28 graphical desktop, chat and model controls.\n Offers SC117 abliterated and Unsloth Dynamic GGUF Qwen4 variants.')
import re
size=sum(p.lstat().st_size for p in STAGE.rglob('*') if p.is_file())//1024
s=re.sub(r'Installed-Size: \d+',f'Installed-Size: {size}',s);control.write_text(s)
# dpkg must move the old control -> terminal symlink before unpacking a real
# Control directory, and restore it if the upgrade aborts.
helper='dpkg-maintscript-helper symlink_to_dir /usr/lib/polystrata/control terminal 0.2.28+poly.12-1~ -- "$@"\n'
for name in ('preinst','postinst','postrm'):
 script=STAGE/'DEBIAN'/name
 text=script.read_text() if script.exists() else '#!/bin/sh\nset -e\n'
 text=text.replace('set -e\n','set -e\n'+helper,1)
 script.write_text(text);script.chmod(0o755)
# An active GNOME session gets the icon immediately. XDG autostart covers
# offline installations and accounts that log in after installation.
autostart=STAGE/'etc/xdg/autostart/polystrata-dock.desktop'
autostart.parent.mkdir(parents=True,exist_ok=True)
autostart.write_text('[Desktop Entry]\nType=Application\nName=PolyStrata dock integration\nExec=/usr/bin/python3 /usr/lib/polystrata/integrations/polystrata-dock.py\nOnlyShowIn=GNOME;Unity;\nNoDisplay=true\nX-GNOME-Autostart-enabled=true\n')
postinst=STAGE/'DEBIAN/postinst'
postinst.write_text(postinst.read_text()+'if [ "$1" = configure ]; then\n    /usr/bin/python3 /usr/lib/polystrata/integrations/polystrata-dock.py --install || true\nfi\n')
out=ROOT/'outputs'/f'polystrata_{VERSION}_amd64.deb'
building=out.with_suffix('.deb.building')
subprocess.run(['dpkg-deb','--root-owner-group','-Zzstd','-z6','--build',str(STAGE),str(building)],check=True)
building.replace(out)
sha=hashlib.file_digest(out.open('rb'),'sha256').hexdigest()
(ROOT/'outputs'/f'{out.name}.sha256').write_text(sha+'  '+out.name+'\n')
(ROOT/'outputs'/f'PolyStrata-{VERSION}-notes.txt').write_text(notes)
print(out)

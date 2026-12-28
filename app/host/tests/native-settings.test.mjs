import test from 'node:test';
import assert from 'node:assert/strict';
import {validateNativeSettings,validateMcpServers,publicMcpServers,publicNativeEnv,restoreNativeEnv} from '../server/native-settings.mjs';
import {applyLowRamMode,savedLowRamMode,applyKvFormat} from '../server/native-control.mjs';
import {checkRunConfig} from '../server/run-config-check.mjs';
import {validateChatImages} from '../server/chat-images.mjs';
test('native settings reject invalid ranges and unmanaged network arguments',()=>{
 assert.deepEqual(validateNativeSettings({parallel:2,layer_split:'16,32',reasoning_budget_tokens:null,sampling:{temperature:.7}}),{parallel:2,layer_split:'16,32',reasoning_budget_tokens:null,sampling:{temperature:.7}});
 for(const value of [{parallel:0},{parallel:1.2},{layer_split:'32,16'},{layer_split:'48'},{exe:'/tmp/program'},{args:['--host','0.0.0.0']},{env:{HOME:'/tmp'}},{sampling:{top_p:2}},{anthropic_thinking:'always'}])assert.throws(()=>validateNativeSettings(value));
});
test('MCP secrets round trip masked values and reject malformed transport settings',()=>{
 const previous={files:{command:'node',args:['server.mjs'],env:{API_KEY:'private-key'},disabled:false},remote:{url:'https://example.test/mcp',headers:{Authorization:'Bearer private'}}};
 const masked=publicMcpServers(previous);assert.equal(masked.files.env.API_KEY,'••••••••');assert.equal(JSON.stringify(masked).includes('private'),false);assert.deepEqual(validateMcpServers(masked,previous),previous);
 for(const value of [{x:{command:'node',url:'https://example.test'}},{x:{url:'file:///tmp'}},{x:{command:'node',cwd:123}},{x:{url:'https://example.test',headers:{Authorization:'secret\r\nX: bad'}}},{x:{command:'node',env:{KEY:'••••••••'}}}])assert.throws(()=>validateMcpServers(value));
});
test('environment masks preserve credentials and unrelated existing configuration',()=>{
 const previous={PATH:'/native/bin',STRATA_API_KEY:'private',STRATA_PREFILL:'2'};
 assert.deepEqual(publicNativeEnv(previous),{STRATA_API_KEY:'••••••••',STRATA_PREFILL:'2'});
 assert.deepEqual(restoreNativeEnv({STRATA_API_KEY:'••••••••',STRATA_PREFILL:'3'},previous),{...previous,STRATA_PREFILL:'3'});
 assert.throws(()=>restoreNativeEnv({STRATA_TOKEN:'••••••••'}));
});
test('chat accepts bounded attached images and rejects remote or oversized image payloads',()=>{
 const photo={name:'photo.png',url:'data:image/png;base64,aGVsbG8='};assert.deepEqual(validateChatImages([photo]),[photo]);
 assert.throws(()=>validateChatImages([{url:'https://private.test/image.png'}]));assert.throws(()=>validateChatImages(Array(5).fill(photo)));assert.throws(()=>validateChatImages([{url:'data:image/png;base64,'+Buffer.alloc(6*1024*1024+1).toString('base64')}]));
});
test('low_ram_mode and kv_format validate, persist cleanly in run configs, and produce zero run-config warnings',()=>{
 for(const mode of ['auto','resident','mmap']){
  assert.deepEqual(validateNativeSettings({low_ram_mode:mode}),{low_ram_mode:mode});
 }
 assert.throws(()=>validateNativeSettings({low_ram_mode:'invalid'}));
 assert.equal(savedLowRamMode({args:['--model','x.gguf']}),undefined);

 const flash=applyLowRamMode({exe:'/bin/strata-flash-next',args:['--model','x.gguf'],args_written:['--model','x.gguf']},'mmap');
 assert.equal(savedLowRamMode(flash),'mmap');
 assert.ok(flash.args.includes('--mmap-experts'));
 const flashAuto=applyLowRamMode(flash,'auto');
 assert.equal(savedLowRamMode(flashAuto),'auto');
 assert.ok(!flashAuto.args.includes('--mmap-experts'));

 const poly=applyLowRamMode({exe:'/usr/lib/polystrata/terminal/engine-poly/maya-l/maya-nemochonk',arch:'nemochonk',args:['--model','x.gguf']},'mmap');
 assert.equal(savedLowRamMode(poly),'mmap');
 assert.ok(!poly.args.includes('--mmap-experts'));
 const checked=checkRunConfig(JSON.stringify(poly));
 assert.equal(checked.ok,true);
 assert.deepEqual(checked.issues,[]);

 const kvUpdated=applyKvFormat({exe:'/bin/strata-flash-next',args:['--model','x.gguf','--kv','int8'],args_written:['--model','x.gguf','--kv','int8']},'q4_0');
 assert.deepEqual(kvUpdated.args,['--model','x.gguf','--kv','q4_0']);
});

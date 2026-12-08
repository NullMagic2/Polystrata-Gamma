from unittest import mock
import pytest
from serve import server, qwen4_kind
from strata_control import drafting

@pytest.mark.parametrize('passes', [2,3])
@pytest.mark.parametrize('spec', [4,8])
@pytest.mark.parametrize('draft', ['dflash2','off'])
def test_bundled_loop_preserves_draft_window_and_bypass(tmp_path,monkeypatch,spec,draft,passes):
    for f in ('strata','loop-supported.json','Qwen4-35B-A3B-Loop.safetensors'):
        (tmp_path/f).touch()
    monkeypatch.setenv('POLYSTRATA_QWEN4_DFLASH2_DIR',str(tmp_path))
    loop=str(tmp_path/'Qwen4-35B-A3B-Loop.safetensors')
    cfg={'arch':'qwen4exp_q4_lite','model_name':'qwen4-35b-a3b-ud-iq4_xs','backend':'hip',
         'exe':str(tmp_path/'strata'),'polystrata_loop_engine':True,'qwen4_loop':loop,'mtp':False,
         'env':{'STRATA_DF2_HEAD':'n','STRATA_RAM_KEEP_GIB':'32'},'drafting':draft,
         'args':['--native','trunk40-UD-IQ4_XS.gguf','--vram-reserve-mib','6144','--loop-passes',str(passes)]}
    # Saved arguments may still contain the previous DFlash2 selection when Off is chosen.
    cfg['args']+=['--draft','dflash2','--draft-model','/fixture/q4.pack','--draft-fallback','none','--spec',str(spec)]
    with mock.patch.object(drafting,'hardware_for',return_value=('hip',['gfx1100'])):
        args=server.engine_args(cfg,announce=False)
    assert args[args.index('--loop-adapter')+1]==loop
    assert args[args.index('--loop-passes')+1]==str(passes)
    assert args[args.index('--vram-reserve-mib')+1]=='6144'
    assert '--mtp' not in args
    assert not qwen4_kind.loop_direct_default(cfg)
    if draft=='dflash2':
        assert args[args.index('--spec')+1]==str(spec)
        assert args.count('--spec')==1
    else:
        assert '--draft' not in args and '--draft-model' not in args
    # A stale launch marker cannot opt a stock or different engine into HIP Loop.
    assert not qwen4_kind.bundled_loop_ready({**cfg,'exe':'/different/strata'})
    (tmp_path/'loop-supported.json').unlink()
    assert not qwen4_kind.bundled_loop_ready(cfg)

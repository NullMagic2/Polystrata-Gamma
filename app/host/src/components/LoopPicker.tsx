import {useState} from 'react';
import {VersionMemoryTooltip} from './VersionMemoryTooltip';
import {tr} from '../lib/i18n';
import {Select,Icon} from './ui';
export const loopOptions = (twoExtra=true) => [
 {value:'off',label:tr('Off')},
 {value:'on',label:tr('1 Pass')},
 ...(twoExtra?[{value:'twice',label:tr('2 Passes')}]:[])
];
export function LoopPicker({value,onChange,disabled=false,twoExtra=true}:{value:string;onChange:(value:string)=>void;disabled?:boolean;twoExtra?:boolean}) {
 return <div className="native-qwen4-plan"><div className="native-choice__row"><div className="native-choice__col"><span className="native-choice__label">{tr('Loop')} <LoopInfo/></span><Select ariaLabel={tr('Loop')} value={value} disabled={disabled} options={loopOptions(twoExtra)} onChange={v=>onChange(String(v))}/></div></div></div>;
}
export const LOOP_INFO = "Passes are additional to normal execution. Thinking is controlled separately.";
function LoopInfo() {
    const [anchor, setAnchor] = useState<HTMLElement | null>(null);
    const close = () => setAnchor(null);
    return <>
        <button type="button" className="native-info-icon" aria-label={tr(LOOP_INFO)} aria-describedby={anchor ? 'native-loop-info' : undefined} onPointerEnter={e => setAnchor(e.currentTarget)} onPointerLeave={close} onFocus={e => setAnchor(e.currentTarget)} onBlur={close}><Icon name="info" size={14}/></button>
        {anchor ? <VersionMemoryTooltip id="native-loop-info" anchor={anchor} text={LOOP_INFO} onClose={close} onEnter={() => setAnchor(anchor)} onLeave={close}/> : null}
    </>;
}

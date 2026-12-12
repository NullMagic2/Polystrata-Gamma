import { memo, useEffect, useRef } from 'react';

// Static artwork. Paint once, never on monitor updates or animation frames.
export const StudioWave = memo(function StudioWave() {
    const ref = useRef<HTMLCanvasElement>(null);
    useEffect(() => {
        const ctx = ref.current?.getContext('2d');
        if (!ctx) return;
        ctx.setTransform(2, 0, 0, 2, 0, 0);
        ctx.clearRect(0, 0, 620, 240);
        for (let layer = 0; layer < 3; layer++) {
            const color = layer === 1 ? '#1eaf94' : '#087965';
            const start = [67, 107, 161][layer];
            function curve(j: number) {
                for (let x = 0; x <= 620; x += 2) {
                    const y = start + Math.cos(x/105 + layer*1.76 + j*.022)*42
                        + Math.sin(x/63 + layer*.2 + j*.013)*14 + j*3.6 - (x-300)*.14;
                    ctx!.lineTo(x, y);
                }
            }
            ctx.beginPath();
            ctx.moveTo(0, 240);
            curve(0);
            ctx.lineTo(620, 240);
            ctx.closePath();
            ctx.globalAlpha = [.12, .28, .87][layer];
            ctx.fillStyle = color;
            ctx.fill();
            ctx.globalAlpha = layer === 2 ? .35 : .5;
            ctx.strokeStyle = layer === 2 ? '#c8f4df' : color;
            ctx.lineWidth = 1.1;
            for (let j = 0; j < 68; j++) {
                ctx.beginPath();
                curve(j);
                ctx.stroke();
            }
        }
    }, []);
    return <canvas ref={ref} width={1240} height={480} className="studio-wave" aria-hidden="true"/>;
});

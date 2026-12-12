import { Icon } from './ui';

export function Brand({ variant, height, decorative = false, className = '' }: {
    variant: 'mark' | 'lockup';
    height: number;
    decorative?: boolean;
    className?: string;
}) {
    const size = variant === 'mark' ? height : Math.round(height * .78);
    return <span className={`gamma-brand ${className}`} style={{ height, fontSize: Math.round(height * .6) }}
        role={decorative ? undefined : 'img'} aria-label={decorative ? undefined : 'Polystrata-γ'} aria-hidden={decorative || undefined}>
        <Icon name="layers" size={size}/>
        {variant === 'lockup' && <span>Polystrata-<b>γ</b></span>}
    </span>;
}

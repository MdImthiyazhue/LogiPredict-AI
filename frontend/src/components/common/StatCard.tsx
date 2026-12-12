import React from 'react';
import { LucideIcon } from 'lucide-react';

interface StatCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  /** Kept for API compatibility; stat cells no longer draw icons. */
  icon?: LucideIcon;
  trend?: {
    value: string;
    isPositive?: boolean;
    isNeutral?: boolean;
  };
  accentColor?: 'brand' | 'emerald' | 'amber' | 'rose' | 'slate';
  footnote?: string;
}

// The tone marks what the number means (risk, good outcome), not decoration.
const TONE: Record<NonNullable<StatCardProps['accentColor']>, string> = {
  brand: 'bg-accent',
  emerald: 'bg-risk-low',
  amber: 'bg-risk-moderate',
  rose: 'bg-risk-critical',
  slate: 'bg-ink-faint',
};

/**
 * One figure in a stat strip. Place several inside an element with the `stat-grid`
 * class so they share hairline dividers instead of floating as separate cards.
 */
export const StatCard: React.FC<StatCardProps> = ({ title, value, subtitle, trend, accentColor = 'slate', footnote }) => (
  <div className="flex flex-col bg-surface px-4 py-3.5">
    <div className="flex items-center gap-1.5">
      <span className={`mt-1 h-2 w-2 shrink-0 self-start rounded-[1px] ${TONE[accentColor]}`} aria-hidden="true" />
      <span className="eyebrow">{title}</span>
    </div>

    <div className="mt-2 flex items-baseline gap-2">
      <span className="text-[26px] font-semibold leading-8 tracking-tight text-ink tabular-nums">{value}</span>
      {trend && (
        <span
          className={`text-xs font-medium ${
            trend.isNeutral ? 'text-ink-muted' : trend.isPositive ? 'text-risk-low' : 'text-risk-critical'
          }`}
        >
          {trend.value}
        </span>
      )}
    </div>

    {subtitle && <p className="mt-0.5 text-xs leading-snug text-ink-muted">{subtitle}</p>}

    {footnote && <p className="mt-auto pt-2 text-2xs text-ink-faint">{footnote}</p>}
  </div>
);

import React from 'react';
import { RiskCategory } from '../../types';

interface RiskBadgeProps {
  category?: RiskCategory | string;
  probability?: number;
  showProbability?: boolean;
  size?: 'sm' | 'md' | 'lg';
}

const LEVELS = [
  { key: 'critical', label: 'Critical', bars: 4, text: 'text-risk-critical', fill: 'bg-risk-critical' },
  { key: 'high', label: 'High', bars: 3, text: 'text-risk-high', fill: 'bg-risk-high' },
  { key: 'moderate', label: 'Moderate', bars: 2, text: 'text-risk-moderate', fill: 'bg-risk-moderate' },
  { key: 'low', label: 'Low', bars: 1, text: 'text-risk-low', fill: 'bg-risk-low' },
] as const;

export const riskLevel = (category: string) => {
  const c = category.toLowerCase();
  return LEVELS.find((l) => c.includes(l.key)) ?? LEVELS[3];
};

/**
 * Risk band shown as a four-segment meter plus label, so the level reads without
 * relying on color alone.
 */
export const RiskBadge: React.FC<RiskBadgeProps> = ({
  category = 'Low Risk',
  probability,
  showProbability = false,
  size = 'md',
}) => {
  const level = riskLevel(String(category));
  const textSize = size === 'lg' ? 'text-sm' : 'text-xs';
  const segH = size === 'lg' ? 'h-3' : 'h-2.5';

  return (
    <span className={`inline-flex items-center gap-2 whitespace-nowrap ${textSize}`} title={String(category)}>
      <span className="inline-flex items-end gap-[2px]" aria-hidden="true">
        {[1, 2, 3, 4].map((i) => (
          <span key={i} className={`w-[3px] rounded-[1px] ${segH} ${i <= level.bars ? level.fill : 'bg-line-strong'}`} />
        ))}
      </span>
      <span className={`font-medium ${level.text}`}>{level.label}</span>
      {showProbability && probability !== undefined && (
        <span className="font-mono text-ink-muted tabular-nums">{(probability * 100).toFixed(1)}%</span>
      )}
    </span>
  );
};

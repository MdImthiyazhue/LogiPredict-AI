import React from 'react';
import { RiskCategory } from '../../types';

interface RiskBadgeProps {
  category?: RiskCategory | string;
  probability?: number;
  showProbability?: boolean;
  size?: 'sm' | 'md' | 'lg';
}

export const RiskBadge: React.FC<RiskBadgeProps> = ({
  category = 'Low Risk',
  probability,
  showProbability = false,
  size = 'md',
}) => {
  let badgeColor = 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30';
  let dotColor = 'bg-emerald-400';

  const catStr = String(category).toLowerCase();

  if (catStr.includes('critical')) {
    badgeColor = 'bg-red-500/10 text-red-400 border-red-500/30 shadow-glowRed';
    dotColor = 'bg-red-500 animate-pulse';
  } else if (catStr.includes('high')) {
    badgeColor = 'bg-orange-500/10 text-orange-400 border-orange-500/30';
    dotColor = 'bg-orange-400';
  } else if (catStr.includes('moderate')) {
    badgeColor = 'bg-amber-500/10 text-amber-400 border-amber-500/30';
    dotColor = 'bg-amber-400';
  }

  const sizeClasses = {
    sm: 'px-2 py-0.5 text-xs',
    md: 'px-2.5 py-1 text-xs',
    lg: 'px-3 py-1.5 text-sm',
  };

  return (
    <span
      className={`inline-flex items-center gap-1.5 font-medium rounded-full border ${badgeColor} ${sizeClasses[size]} transition-all`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${dotColor}`} />
      <span>{category}</span>
      {showProbability && probability !== undefined && (
        <span className="font-mono opacity-80 pl-1 border-l border-white/10">
          {(probability * 100).toFixed(1)}%
        </span>
      )}
    </span>
  );
};


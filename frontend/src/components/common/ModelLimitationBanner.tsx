import React, { useState } from 'react';
import { ChevronDown, ChevronUp, Info } from 'lucide-react';

interface OperationalContextNoticeProps {
  compact?: boolean;
}

export const ModelLimitationBanner: React.FC<OperationalContextNoticeProps> = ({ compact = false }) => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 px-4 py-3 text-xs text-slate-300">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-amber-300 font-medium">
          <Info className="w-4 h-4 shrink-0 text-amber-400" />
          <span>Operational Decision Support Notice: Historical Benchmark Mode</span>
        </div>
        <button
          onClick={() => setExpanded(!expanded)}
          className="flex items-center gap-1 text-[11px] font-medium text-amber-400/90 hover:text-amber-300 transition-colors"
        >
          <span>{expanded ? 'Hide Details' : 'View Contextual Audit Details'}</span>
          {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      <p className="mt-1 text-slate-400 leading-relaxed">
        Risk assessments estimate delay probabilities before warehouse dispatch using order-time attributes. LogiPredict AI operates on historical benchmark data without live carrier GPS or physical warehouse tracking.
      </p>

      {expanded && (
        <div className="mt-3 border-t border-amber-500/15 pt-3 space-y-2.5 text-slate-300">
          <p className="leading-relaxed">
            Key empirical findings from the Phase 3.4 scientific integrity audit:
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-2 mt-1.5">
            <div className="rounded-md bg-black/30 p-2.5 border border-white/5">
              <span className="font-semibold text-amber-300 block mb-0.5">Same Day 12:00 PM Cutoff</span>
              <p className="text-[11px] text-slate-400 leading-normal">
                Benchmark rule: orders placed before 12 PM take 0 days; orders placed after 12 PM slip to 1 day (100% late against 0-day SLA).
              </p>
            </div>
            <div className="rounded-md bg-black/30 p-2.5 border border-white/5">
              <span className="font-semibold text-amber-300 block mb-0.5">First Class Universal Delay</span>
              <p className="text-[11px] text-slate-400 leading-normal">
                100% of historical First Class shipments take 2 days to deliver against an unrealistic 1-day promise.
              </p>
            </div>
            <div className="rounded-md bg-black/30 p-2.5 border border-white/5">
              <span className="font-semibold text-amber-300 block mb-0.5">Standard Class Random Walk</span>
              <p className="text-[11px] text-slate-400 leading-normal">
                Transit duration is uniform random integer {"{2, 3, 4, 5, 6}"}; intra-group ROC-AUC is 0.5045. A calibrated threshold (&tau; = 0.42) is recommended.
              </p>
            </div>
          </div>
          <p className="text-[11px] text-slate-500 italic">
            This system provides risk guidance at order placement and should be combined with carrier operational confirmation before dispatch commitments.
          </p>
        </div>
      )}
    </div>
  );
};

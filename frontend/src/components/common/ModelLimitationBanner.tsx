import React, { useState } from 'react';
import { ChevronDown, Info } from 'lucide-react';

interface OperationalContextNoticeProps {
  compact?: boolean;
}

const FINDINGS = [
  {
    title: 'Same Day has a noon cutoff',
    body: 'Orders placed before 12 PM arrived the same day. Orders placed after 12 PM took 1 day, so every one of them missed its 0-day promise.',
  },
  {
    title: 'First Class is always late',
    body: 'Every historical First Class order took 2 days against a 1-day promise.',
  },
  {
    title: 'Standard Class is close to random',
    body: 'Transit time is spread evenly between 2 and 6 days. Within this mode the model barely beats chance (ROC-AUC 0.50), so a lower threshold of 0.42 is suggested.',
  },
];

export const ModelLimitationBanner: React.FC<OperationalContextNoticeProps> = () => {
  const [expanded, setExpanded] = useState(false);

  return (
    <section className="rounded-md border border-line bg-surface text-xs">
      <div className="flex flex-wrap items-start gap-x-2.5 gap-y-1.5 px-4 py-2.5">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
        <p className="min-w-[14rem] flex-1 leading-relaxed text-ink-muted">
          <span className="font-medium text-ink">Scores come from order-time data only.</span> They are estimates made
          before dispatch, based on historical orders. There is no live carrier tracking.
        </p>
        <button
          type="button"
          onClick={() => setExpanded(!expanded)}
          aria-expanded={expanded}
          className="link ml-6 flex shrink-0 items-center gap-1 text-xs sm:ml-0"
        >
          {expanded ? 'Hide findings' : 'What the audit found'}
          <ChevronDown className={`h-3.5 w-3.5 transition-transform ${expanded ? 'rotate-180' : ''}`} />
        </button>
      </div>

      {expanded && (
        <div className="grid grid-cols-1 gap-px border-t border-line bg-line md:grid-cols-3">
          {FINDINGS.map((f) => (
            <div key={f.title} className="bg-surface px-4 py-3">
              <p className="font-medium text-ink">{f.title}</p>
              <p className="mt-1 leading-relaxed text-ink-muted">{f.body}</p>
            </div>
          ))}
          <p className="bg-sunken px-4 py-2 text-2xs text-ink-faint md:col-span-3">
            Confirm with the carrier before committing a delivery date to a customer.
          </p>
        </div>
      )}
    </section>
  );
};

import React from 'react';
import { RotateCcw } from 'lucide-react';
import { DEFAULT_SETTINGS, saveSettings, useSettings } from '../services/settings';
import { HealthStatus } from '../types';

interface SettingsPageProps {
  health?: HealthStatus | null;
}

const RISK_TIERS = [
  ['Low', 'below 35%'],
  ['Moderate', '35% to 50%'],
  ['High', '50% to 75%'],
  ['Critical', '75% and above'],
];

const PROVIDERS = [
  ['Anthropic', 'ANTHROPIC_API_KEY=your-key'],
  ['OpenAI', 'OPENAI_API_KEY=your-key'],
  ['Google Gemini', 'GOOGLE_API_KEY=your-key'],
  ['Groq', 'GROQ_API_KEY=your-key'],
  ['Ollama (local, no key)', 'LLM_PROVIDER=ollama'],
];

const Row: React.FC<{ label: string; children: React.ReactNode }> = ({ label, children }) => (
  <div className="flex flex-wrap justify-between gap-x-4 gap-y-0.5 py-2">
    <dt className="text-ink-muted">{label}</dt>
    <dd className="text-right font-medium text-ink">{children}</dd>
  </div>
);

export const SettingsPage: React.FC<SettingsPageProps> = ({ health }) => {
  const settings = useSettings();
  const threshold = Math.round(settings.decisionThreshold * 100);

  return (
    <div className="max-w-4xl space-y-6">
      <section className="surface-card p-6">
        <h2 className="text-sm font-semibold text-ink">Review threshold</h2>
        <p className="mt-1 text-xs leading-relaxed text-ink-muted">
          The Risk Assessment page flags an order for review when its delay probability reaches this value. On the test
          data, 50% caught 59% of late orders with 90% precision, and 42% caught 64% with 82% precision.
        </p>
        <div className="mt-4 flex items-center gap-4">
          <input
            type="range"
            min={30}
            max={90}
            step={1}
            value={threshold}
            aria-label="Review threshold in percent"
            onChange={(event) => saveSettings({ ...settings, decisionThreshold: Number(event.target.value) / 100 })}
            className="w-full cursor-pointer accent-accent"
          />
          <span className="w-12 text-right text-base font-semibold tabular-nums text-accent">{threshold}%</span>
        </div>
        <p className="mt-4 text-[11px] text-ink-faint">
          Risk tiers are fixed: {RISK_TIERS.map(([tier, range]) => `${tier} ${range}`).join(', ')}.
        </p>

        <label className="mt-5 flex cursor-pointer items-center gap-2.5 border-t border-line pt-5 text-xs text-ink-muted">
          <input
            type="checkbox"
            checked={settings.showHistoricalBadges}
            onChange={(event) => saveSettings({ ...settings, showHistoricalBadges: event.target.checked })}
            className="accent-accent"
          />
          Show the “Historical data” label in the header
        </label>

        <div className="mt-5 flex items-center justify-between border-t border-line pt-4 text-[11px] text-ink-faint">
          <span>Changes are saved in this browser as you make them.</span>
          <button
            type="button"
            onClick={() => saveSettings(DEFAULT_SETTINGS)}
            className="flex items-center gap-1.5 text-xs text-ink-muted hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset to defaults
          </button>
        </div>
      </section>

      <section className="surface-card p-6">
        <h2 className="text-sm font-semibold text-ink">System status</h2>
        {health ? (
          <dl className="mt-2 divide-y divide-line text-xs">
            <Row label="Language model">
              {health.copilot.mode === 'llm' ? `${health.copilot.label} · ${health.copilot.model}` : 'None (offline mode)'}
            </Row>
            <Row label="Knowledge base">
              {health.knowledge_base.ready
                ? `${health.knowledge_base.chunks} passages, ${health.knowledge_base.retrieval} search`
                : 'Indexing'}
            </Row>
            <Row label="Database">
              {health.database.status === 'connected'
                ? `${health.database.engine === 'sqlite' ? 'SQLite' : 'PostgreSQL'}, ${health.database.shipments.toLocaleString()} orders`
                : health.database.status}
            </Row>
            <Row label="Prediction model">
              {health.model.champion}, {health.model.status}
            </Row>
          </dl>
        ) : (
          <p className="mt-2 text-xs text-risk-critical">The backend is not reachable.</p>
        )}
      </section>

      {health?.copilot.mode === 'offline' && (
        <section className="surface-card p-6 text-xs">
          <h2 className="text-sm font-semibold text-ink">Connect a language model</h2>
          <p className="mt-1 leading-relaxed text-ink-muted">
            {health.copilot.reason} Add one of these lines to the <code className="text-ink">.env</code> file in the
            project folder and restart the backend. With a hosted provider, your questions and the data needed to answer
            them are sent to that provider. With Ollama, everything stays on this computer.
          </p>
          <dl className="mt-3 divide-y divide-line">
            {PROVIDERS.map(([name, line]) => (
              <Row key={name} label={name}>
                <code className="text-accent">{line}</code>
              </Row>
            ))}
          </dl>
        </section>
      )}
    </div>
  );
};

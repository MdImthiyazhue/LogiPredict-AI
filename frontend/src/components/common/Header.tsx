import React from 'react';
import { Gauge, Menu, MessageSquareText } from 'lucide-react';
import { useSettings } from '../../services/settings';
import { HealthStatus } from '../../types';

interface HeaderProps {
  currentTab: string;
  onNavigate: (tab: string) => void;
  health?: HealthStatus | null;
  onToggleMobileMenu?: () => void;
}

const PAGES: Record<string, { title: string; subtitle: string }> = {
  overview: {
    title: 'Overview',
    subtitle: 'Delay risk across all orders, and what to act on first.',
  },
  monitor: {
    title: 'Shipments',
    subtitle: 'Search, filter and inspect every order in the dataset.',
  },
  assessment: {
    title: 'Risk assessment',
    subtitle: 'Score one order before dispatch and see what drives its risk.',
  },
  batch: {
    title: 'Batch scoring',
    subtitle: 'Upload a CSV of orders, score them all, and download the results.',
  },
  recommendations: {
    title: 'Actions',
    subtitle: 'Orders and shipping lanes that need a dispatcher’s decision.',
  },
  insights: {
    title: 'Performance',
    subtitle: 'Historical delivery performance by shipping mode, market and time.',
  },
  assistant: {
    title: 'Assistant',
    subtitle: 'Ask about orders, delays and documents. Every answer shows its sources.',
  },
  knowledge: {
    title: 'Documents',
    subtitle: 'Documents the assistant can search and cite.',
  },
  'about-model': {
    title: 'About the model',
    subtitle: 'How the model works, how it was tested, and where it falls short.',
  },
  settings: {
    title: 'Settings',
    subtitle: 'Decision threshold, risk bands and display preferences.',
  },
};

export const Header: React.FC<HeaderProps> = ({ currentTab, onNavigate, health, onToggleMobileMenu }) => {
  const { showHistoricalBadges } = useSettings();
  const page = PAGES[currentTab] ?? { title: 'LogiPredict', subtitle: '' };

  const systemReady = health?.model.status === 'loaded' && health?.database.status === 'connected';

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-canvas">
      <div className="mx-auto flex h-14 w-full max-w-[1400px] items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex min-w-0 items-center gap-3">
          {onToggleMobileMenu && (
            <button
              type="button"
              onClick={onToggleMobileMenu}
              className="rounded p-1.5 text-ink-muted transition-colors hover:bg-sunken hover:text-ink md:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
          )}
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="truncate text-[15px] font-semibold text-ink">{page.title}</h1>
              {showHistoricalBadges && (
                <span className="hidden rounded-sm border border-line px-1.5 font-mono text-2xs uppercase tracking-wide text-ink-faint lg:inline">
                  Historical data
                </span>
              )}
            </div>
            <p className="hidden truncate text-xs text-ink-muted sm:block">{page.subtitle}</p>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {health && (
            <span
              className="mr-1 hidden items-center gap-1.5 text-xs text-ink-muted xl:flex"
              title={`Model: ${health.model.status} · Database: ${health.database.status}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${systemReady ? 'bg-risk-low' : 'bg-risk-moderate'}`} aria-hidden="true" />
              {systemReady ? 'Model ready' : 'Model starting'}
            </span>
          )}
          {currentTab !== 'assistant' && (
            <button type="button" onClick={() => onNavigate('assistant')} className="btn btn-secondary">
              <MessageSquareText className="h-4 w-4 text-ink-faint" />
              <span className="hidden sm:inline">Ask assistant</span>
            </button>
          )}
          {currentTab !== 'assessment' && (
            <button type="button" onClick={() => onNavigate('assessment')} className="btn btn-primary">
              <Gauge className="h-4 w-4" />
              <span className="hidden sm:inline">Assess an order</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
};

import React from 'react';
import {
  AlertCircle,
  Bot,
  Database,
  ExternalLink,
  Gauge,
  Menu,
  PlusCircle,
  Search,
  Sparkles,
} from 'lucide-react';
import { useSettings } from '../../services/settings';
import { HealthStatus } from '../../types';

interface HeaderProps {
  currentTab: string;
  onNavigate: (tab: string) => void;
  health?: HealthStatus | null;
  onToggleMobileMenu?: () => void;
}

export const Header: React.FC<HeaderProps> = ({ currentTab, onNavigate, onToggleMobileMenu }) => {
  const { showHistoricalBadges } = useSettings();
  const tabTitles: Record<string, { title: string; subtitle: string }> = {
    overview: {
      title: 'Shipment Risk Command Center',
      subtitle: 'Your operational overview of shipment risk, delivery performance, and recommended actions.',
    },
    monitor: {
      title: 'Shipment Monitor',
      subtitle: 'Search, filter, and inspect shipment records across the 62,894 order historical database.',
    },
    assessment: {
      title: 'Risk Assessment Workspace',
      subtitle: 'Estimate delivery delay probability and identify contributing risk factors before warehouse dispatch.',
    },
    batch: {
      title: 'Batch Assessment Hub',
      subtitle: 'Upload multi-order CSV manifests for automated pre-dispatch risk scoring and export.',
    },
    recommendations: {
      title: 'Operational Recommendations',
      subtitle: 'Evidence-backed decision support guidance to review priority shipments and carrier commitments.',
    },
    insights: {
      title: 'Performance Insights',
      subtitle: 'Historical delivery trends, carrier SLA reliability, and destination market analysis.',
    },
    assistant: {
      title: 'AI Logistics Assistant',
      subtitle: 'Ask questions about orders, delays and documents. Every answer shows its sources.',
    },
    knowledge: {
      title: 'Knowledge Base',
      subtitle: 'Documents the assistant can search and cite.',
    },
    'about-model': {
      title: 'About the Model & Scientific Audit',
      subtitle: 'Technical architecture, evaluation metrics, and Phase 3.4 scientific integrity disclosures.',
    },
    settings: {
      title: 'Operational Settings',
      subtitle: 'Configure decision thresholds, risk boundaries, and interface preferences.',
    },
  };

  const currentInfo = tabTitles[currentTab] || {
    title: 'LogiPredict AI',
    subtitle: 'Pre-Dispatch Shipment Risk Intelligence Platform',
  };

  return (
    <header className="sticky top-0 z-30 flex h-16 w-full items-center justify-between border-b border-white/5 bg-[#090D16]/90 px-4 sm:px-6 backdrop-blur-md">
      {/* Title & Context */}
      <div className="flex items-center gap-3">
        {onToggleMobileMenu && (
          <button
            onClick={onToggleMobileMenu}
            className="md:hidden p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/5 transition-colors"
            title="Open Menu"
          >
            <Menu className="w-5 h-5" />
          </button>
        )}
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-base font-semibold text-white tracking-tight">
              {currentInfo.title}
            </h1>
            {showHistoricalBadges && (
              <span className="hidden lg:inline-flex items-center gap-1 rounded-full bg-slate-800/80 px-2 py-0.5 text-[11px] font-medium text-slate-300 border border-white/5">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                Historical Dataset Demo
              </span>
            )}
          </div>
          <p className="text-xs text-slate-400 hidden sm:block mt-0.5">
            {currentInfo.subtitle}
          </p>
        </div>
      </div>

      {/* Action Controls */}
      <div className="flex items-center gap-2.5">
        {currentTab !== 'assessment' && (
          <button
            onClick={() => onNavigate('assessment')}
            className="flex items-center gap-1.5 rounded-lg bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-400 border border-sky-500/20 hover:bg-sky-500/20 transition-colors"
          >
            <Gauge className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Assess Shipment</span>
          </button>
        )}

        {currentTab !== 'assistant' && (
          <button
            onClick={() => onNavigate('assistant')}
            className="flex items-center gap-1.5 rounded-lg bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-300 border border-white/10 hover:bg-white/10 hover:text-white transition-colors"
          >
            <Bot className="w-3.5 h-3.5 text-sky-400" />
            <span className="hidden sm:inline">AI Assistant</span>
          </button>
        )}
      </div>
    </header>
  );
};

import React from 'react';
import {
  BarChart3,
  BookOpen,
  Brain,
  ClipboardList,
  FileSpreadsheet,
  Gauge,
  LayoutGrid,
  MessageSquareText,
  Monitor,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Rows3,
  SlidersHorizontal,
  Sun,
} from 'lucide-react';
import { setThemePreference, ThemePreference, useThemePreference } from '../../services/theme';

interface SidebarProps {
  currentTab: string;
  onNavigate: (tab: string) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  criticalRecCount?: number;
  shipmentCount?: number;
  mobileOpen?: boolean;
  onCloseMobile?: () => void;
}

type NavItem = { id: string; label: string; icon: React.ComponentType<{ className?: string }>; count?: string | null; alert?: boolean };

const BrandMark: React.FC = () => (
  <svg viewBox="0 0 24 24" className="h-7 w-7 shrink-0" aria-hidden="true">
    <rect x="0.5" y="0.5" width="23" height="23" rx="4" className="fill-ink" />
    {/* A parcel crossing a deadline mark */}
    <path d="M6 15.5h7.5V9H6z" className="fill-canvas" />
    <path d="M17.5 6v12" strokeWidth="1.75" strokeLinecap="round" className="stroke-risk-high" />
  </svg>
);

export const Sidebar: React.FC<SidebarProps> = ({
  currentTab,
  onNavigate,
  collapsed,
  onToggleCollapse,
  criticalRecCount = 0,
  shipmentCount,
  mobileOpen = false,
  onCloseMobile,
}) => {
  const theme = useThemePreference();

  const groups: { label: string; items: NavItem[] }[] = [
    {
      label: 'Operations',
      items: [
        { id: 'overview', label: 'Overview', icon: LayoutGrid },
        { id: 'monitor', label: 'Shipments', icon: Rows3, count: shipmentCount ? shipmentCount.toLocaleString() : null },
        { id: 'assessment', label: 'Risk assessment', icon: Gauge },
        { id: 'batch', label: 'Batch scoring', icon: FileSpreadsheet },
        { id: 'recommendations', label: 'Actions', icon: ClipboardList, count: criticalRecCount ? String(criticalRecCount) : null, alert: criticalRecCount > 0 },
      ],
    },
    {
      label: 'Analysis',
      items: [
        { id: 'insights', label: 'Performance', icon: BarChart3 },
        { id: 'assistant', label: 'Assistant', icon: MessageSquareText },
        { id: 'knowledge', label: 'Documents', icon: BookOpen },
      ],
    },
    {
      label: 'System',
      items: [
        { id: 'about-model', label: 'About the model', icon: Brain },
        { id: 'settings', label: 'Settings', icon: SlidersHorizontal },
      ],
    },
  ];

  const themeOptions: { id: ThemePreference; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
    { id: 'system', label: 'Match system', icon: Monitor },
    { id: 'light', label: 'Light', icon: Sun },
    { id: 'dark', label: 'Dark', icon: Moon },
  ];

  return (
    <>
      {mobileOpen && (
        <div onClick={onCloseMobile} className="fixed inset-0 z-40 bg-ink/40 md:hidden" aria-hidden="true" />
      )}

      <aside
        className={`fixed left-0 top-0 z-50 flex h-screen flex-col border-r border-line bg-surface transition-[width,transform] duration-200 ${
          collapsed ? 'w-14' : 'w-60'
        } ${mobileOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}`}
        aria-label="Main navigation"
      >
        {/* Brand */}
        <div className={`flex h-14 shrink-0 items-center border-b border-line ${collapsed ? 'justify-center' : 'gap-2.5 px-4'}`}>
          <BrandMark />
          {!collapsed && (
            <div className="min-w-0 leading-tight">
              <div className="text-sm font-semibold text-ink">LogiPredict</div>
              <div className="truncate text-2xs text-ink-faint">Delivery delay risk</div>
            </div>
          )}
        </div>

        {/* Navigation */}
        <nav className="flex-1 overflow-y-auto py-3">
          {groups.map((group, gi) => (
            <div key={group.label} className={gi > 0 ? 'mt-4' : ''}>
              {!collapsed ? (
                <p className="eyebrow px-4 pb-1">{group.label}</p>
              ) : (
                gi > 0 && <div className="mx-3 mb-2 border-t border-line" />
              )}
              <ul>
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const isActive = currentTab === item.id;
                  return (
                    <li key={item.id} className="px-2">
                      <button
                        type="button"
                        onClick={() => {
                          onNavigate(item.id);
                          onCloseMobile?.();
                        }}
                        title={collapsed ? item.label : undefined}
                        aria-current={isActive ? 'page' : undefined}
                        className={`relative flex w-full items-center gap-2.5 rounded py-1.5 text-[13px] transition-colors ${
                          collapsed ? 'justify-center px-0' : 'px-2'
                        } ${
                          isActive
                            ? 'bg-sunken font-medium text-ink'
                            : 'text-ink-muted hover:bg-sunken hover:text-ink'
                        }`}
                      >
                        {isActive && <span className="absolute -left-2 top-1 bottom-1 w-0.5 rounded-r bg-accent" aria-hidden="true" />}
                        <Icon className={`h-4 w-4 shrink-0 ${isActive ? 'text-accent' : 'text-ink-faint'}`} />
                        {!collapsed && (
                          <>
                            <span className="flex-1 truncate text-left">{item.label}</span>
                            {item.count && (
                              <span
                                className={`font-mono text-2xs tabular-nums ${
                                  item.alert ? 'rounded-sm bg-risk-critical/10 px-1.5 font-medium text-risk-critical' : 'text-ink-faint'
                                }`}
                              >
                                {item.count}
                              </span>
                            )}
                          </>
                        )}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        {/* Footer: data source, theme, collapse */}
        <div className="shrink-0 border-t border-line p-2">
          {!collapsed && (
            <div className="px-2 pb-2 pt-1">
              <div className="flex items-center gap-1.5 text-2xs text-ink-muted">
                <span className="h-1.5 w-1.5 rounded-full bg-risk-low" aria-hidden="true" />
                Historical dataset · not live tracking
              </div>
            </div>
          )}
          <div className={`flex items-center ${collapsed ? 'flex-col gap-1' : 'justify-between'}`}>
            <div className={`flex ${collapsed ? 'flex-col' : ''} rounded border border-line p-0.5`} role="radiogroup" aria-label="Color theme">
              {themeOptions.map((opt) => {
                const Icon = opt.icon;
                const selected = theme === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    title={opt.label}
                    onClick={() => setThemePreference(opt.id)}
                    className={`rounded-sm p-1.5 transition-colors ${
                      selected ? 'bg-sunken text-ink' : 'text-ink-faint hover:text-ink'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              onClick={onToggleCollapse}
              className="hidden rounded p-1.5 text-ink-faint transition-colors hover:bg-sunken hover:text-ink md:block"
              title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            >
              {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </aside>
    </>
  );
};

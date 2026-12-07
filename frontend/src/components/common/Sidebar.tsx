import React from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  Bot,
  Brain,
  ChevronLeft,
  ChevronRight,
  ClipboardCheck,
  Compass,
  FileSpreadsheet,
  Gauge,
  HelpCircle,
  LayoutDashboard,
  Package,
  Search,
  Settings,
  ShieldAlert,
  Sliders,
  Sparkles,
  Truck,
} from 'lucide-react';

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
  const primaryNavItems = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard, badge: null },
    { id: 'monitor', label: 'Shipment Monitor', icon: Package, badge: shipmentCount ? `${(shipmentCount / 1000).toFixed(1)}k` : null },
    { id: 'assessment', label: 'Risk Assessment', icon: Gauge, badge: null },
    { id: 'batch', label: 'Batch Assessment', icon: FileSpreadsheet, badge: null },
    { id: 'recommendations', label: 'Recommendations', icon: AlertTriangle, badge: criticalRecCount ? String(criticalRecCount) : null },
    { id: 'insights', label: 'Performance Insights', icon: BarChart3, badge: null },
    { id: 'assistant', label: 'AI Assistant', icon: Bot, badge: null },
    { id: 'knowledge', label: 'Knowledge Base', icon: BookOpen, badge: null },
  ];

  const secondaryNavItems = [
    { id: 'about-model', label: 'About the Model', icon: Brain },
    { id: 'settings', label: 'Settings', icon: Sliders },
  ];

  return (
    <>
      {/* Mobile Backdrop */}
      {mobileOpen && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-sm md:hidden transition-opacity"
        />
      )}

      <aside
        className={`fixed left-0 top-0 z-50 flex h-screen flex-col border-r border-white/5 bg-[#090D16] transition-all duration-300 ${
          collapsed ? 'w-18' : 'w-64'
        } ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'
        }`}
      >
      {/* Brand Header */}
      <div className="flex h-16 items-center justify-between border-b border-white/5 px-4">
        {!collapsed ? (
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/10 text-sky-400 border border-sky-500/20 shadow-sm">
              <Truck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-1.5">
                <span className="font-semibold tracking-tight text-white text-base">LogiPredict</span>
                <span className="rounded bg-sky-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-sky-400 border border-sky-500/20">AI</span>
              </div>
              <span className="text-[10px] text-slate-400 block tracking-tight">Pre-Dispatch Risk Intelligence</span>
            </div>
          </div>
        ) : (
          <div className="mx-auto flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/10 text-sky-400 border border-sky-500/20">
            <Truck className="w-5 h-5" />
          </div>
        )}

        <button
          onClick={onToggleCollapse}
          className="rounded-md p-1.5 text-slate-400 hover:bg-white/5 hover:text-white transition-colors"
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>

      {/* Navigation Groups */}
      <div className="flex-1 overflow-y-auto px-3 py-4 space-y-6">
        {/* Primary Group */}
        <div>
          {!collapsed && (
            <p className="px-3 pb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Operations Center
            </p>
          )}
          <nav className="space-y-1">
            {primaryNavItems.map((item) => {
              const Icon = item.icon;
              const isActive = currentTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => {
                    onNavigate(item.id);
                    if (onCloseMobile) onCloseMobile();
                  }}
                  title={collapsed ? item.label : undefined}
                  className={`group flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-all ${
                    isActive
                      ? 'bg-sky-500/10 text-sky-400 border border-sky-500/20 shadow-sm font-semibold'
                      : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'
                  } ${collapsed ? 'justify-center px-0' : ''}`}
                >
                  <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-sky-400' : 'text-slate-400 group-hover:text-slate-200'}`} />
                  {!collapsed && (
                    <>
                      <span className="flex-1 text-left truncate">{item.label}</span>
                      {item.badge && (
                        <span
                          className={`text-[10px] font-medium px-1.5 py-0.5 rounded-full ${
                            isActive
                              ? 'bg-sky-400/20 text-sky-300'
                              : item.id === 'recommendations'
                              ? 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                              : 'bg-white/5 text-slate-400'
                          }`}
                        >
                          {item.badge}
                        </span>
                      )}
                    </>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Secondary Group */}
        <div className="pt-2 border-t border-white/5">
          {!collapsed && (
            <p className="px-3 pb-2 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              System & Governance
            </p>
          )}
          <nav className="space-y-1">
            {secondaryNavItems.map((item) => {
              const Icon = item.icon;
              const isActive = currentTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => {
                    onNavigate(item.id);
                    if (onCloseMobile) onCloseMobile();
                  }}
                  title={collapsed ? item.label : undefined}
                  className={`group flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-all ${
                    isActive
                      ? 'bg-sky-500/10 text-sky-400 border border-sky-500/20 font-semibold'
                      : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'
                  } ${collapsed ? 'justify-center px-0' : ''}`}
                >
                  <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-sky-400' : 'text-slate-400 group-hover:text-slate-200'}`} />
                  {!collapsed && <span className="flex-1 text-left truncate">{item.label}</span>}
                </button>
              );
            })}
          </nav>
        </div>
      </div>

      {/* Footer Tagline & Status */}
      {!collapsed ? (
        <div className="border-t border-white/5 p-3.5 bg-black/20">
          <div className="rounded-lg bg-slate-900/60 p-2.5 border border-white/5 text-xs">
            <div className="flex items-center gap-1.5 text-slate-300 font-medium mb-1">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
              <span>Historical Dataset Demo</span>
            </div>
            <p className="text-[11px] text-slate-500 leading-relaxed">
              Pre-dispatch benchmark analysis of 62,894 orders. Non-telemetry mode.
            </p>
          </div>
        </div>
      ) : (
        <div className="border-t border-white/5 p-3 flex justify-center">
          <span className="w-2 h-2 rounded-full bg-emerald-400" title="Historical Dataset Demo" />
        </div>
      )}
    </aside>
    </>
  );
};

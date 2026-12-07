import React, { useEffect, useState } from 'react';
import { Header } from './components/common/Header';
import { Sidebar } from './components/common/Sidebar';
import { AssistantPage } from './pages/AssistantPage';
import { BatchAssessmentPage } from './pages/BatchAssessmentPage';
import { KnowledgePage } from './pages/KnowledgePage';
import { ModelAboutPage } from './pages/ModelAboutPage';
import { OverviewPage } from './pages/OverviewPage';
import { PerformanceInsightsPage } from './pages/PerformanceInsightsPage';
import { RecommendationsPage } from './pages/RecommendationsPage';
import { RiskAssessmentPage } from './pages/RiskAssessmentPage';
import { SettingsPage } from './pages/SettingsPage';
import { ShipmentMonitorPage } from './pages/ShipmentMonitorPage';
import { fetchHealth, fetchRecommendations } from './services/api';
import { HealthStatus } from './types';

const TABS = ['overview', 'monitor', 'assessment', 'batch', 'recommendations', 'insights', 'assistant', 'knowledge', 'about-model', 'settings'];

export const App: React.FC = () => {
  const getInitialTab = () => {
    const hash = window.location.hash.replace('#', '');
    if (TABS.includes(hash)) return hash;
    const params = new URLSearchParams(window.location.search);
    const tab = params.get('tab');
    if (tab && TABS.includes(tab)) return tab;
    return 'overview';
  };

  const [currentTab, setCurrentTab] = useState<string>(getInitialTab);
  const [selectedOrderId, setSelectedOrderId] = useState<number | null>(null);
  const [assessmentOrderContext, setAssessmentOrderContext] = useState<any>(null);
  const [assistantOrderId, setAssistantOrderId] = useState<number | null>(null);
  const [criticalCount, setCriticalCount] = useState(0);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then((res) => setHealth(res))
      .catch((err) => console.error('Health fetch error:', err));
    fetchRecommendations(1)
      .then((res) => setCriticalCount(res.critical_count))
      .catch((err) => console.error('Recommendations fetch error:', err));

    const handleHashChange = () => {
      const h = window.location.hash.replace('#', '');
      if (TABS.includes(h)) {
        setCurrentTab(h);
      }
    };
    window.addEventListener('hashchange', handleHashChange);
    return () => window.removeEventListener('hashchange', handleHashChange);
  }, []);

  const handleNavigate = (tab: string, context?: any) => {
    window.location.hash = tab;
    setCurrentTab(tab);
    if (tab === 'settings') {
      // The knowledge base may still have been indexing when the app loaded.
      fetchHealth().then(setHealth).catch(() => setHealth(null));
    }
    if (tab === 'monitor') {
      setSelectedOrderId(context?.orderId ?? null);
    } else if (tab === 'assistant' && context?.orderId) {
      setAssistantOrderId(context.orderId);
    } else if (tab === 'assessment' && context?.order) {
      setAssessmentOrderContext(context.order);
    }
  };

  const renderActivePage = () => {
    switch (currentTab) {
      case 'overview':
        return <OverviewPage onNavigate={handleNavigate} />;
      case 'monitor':
        return <ShipmentMonitorPage onNavigate={handleNavigate} initialOrderId={selectedOrderId} />;
      case 'assessment':
        return <RiskAssessmentPage initialOrderContext={assessmentOrderContext} />;
      case 'batch':
        return <BatchAssessmentPage />;
      case 'recommendations':
        return <RecommendationsPage onNavigate={handleNavigate} />;
      case 'insights':
        return <PerformanceInsightsPage />;
      case 'assistant':
        return (
          <AssistantPage
            status={health?.copilot}
            contextOrderId={assistantOrderId}
            onClearContext={() => setAssistantOrderId(null)}
            onNavigate={handleNavigate}
          />
        );
      case 'knowledge':
        return <KnowledgePage />;
      case 'about-model':
        return <ModelAboutPage />;
      case 'settings':
        return <SettingsPage health={health} />;
      default:
        return <OverviewPage onNavigate={handleNavigate} />;
    }
  };

  return (
    <div className="flex min-h-screen bg-[#090D16] text-slate-100 font-sans antialiased selection:bg-sky-500/20 selection:text-sky-300">
      {/* Sidebar Navigation */}
      <Sidebar
        currentTab={currentTab}
        onNavigate={handleNavigate}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed(!sidebarCollapsed)}
        criticalRecCount={criticalCount}
        shipmentCount={health?.database.shipments}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      {/* Main Content Area */}
      <div
        className={`flex min-w-0 flex-1 flex-col transition-all duration-300 pl-0 ${
          sidebarCollapsed ? 'md:pl-18' : 'md:pl-64'
        }`}
      >
        <Header
          currentTab={currentTab}
          onNavigate={handleNavigate}
          health={health}
          onToggleMobileMenu={() => setMobileMenuOpen(!mobileMenuOpen)}
        />

        <main className="flex-1 p-4 sm:p-6 max-w-7xl w-full mx-auto">
          {renderActivePage()}
        </main>
      </div>
    </div>
  );
};

export default App;

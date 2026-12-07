import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  CheckCircle2,
  Clock,
  Compass,
  Database,
  ExternalLink,
  FileText,
  Info,
  Layers,
  RefreshCw,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';
import { StatCard } from '../components/common/StatCard';
import { fetchModelInfo, fetchModelPerformance } from '../services/api';
import { ModelPerformanceReport } from '../types';

export const ModelAboutPage: React.FC = () => {
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [performance, setPerformance] = useState<ModelPerformanceReport | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadModelData();
  }, []);

  const loadModelData = async () => {
    setLoading(true);
    try {
      const [info, perf] = await Promise.all([
        fetchModelInfo().catch(() => null),
        fetchModelPerformance().catch(() => null),
      ]);
      setModelInfo(info);
      setPerformance(perf);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Overview Card */}
      <div className="surface-card p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="text-[10px] uppercase font-mono tracking-wider text-sky-400 font-semibold bg-sky-500/10 px-2 py-0.5 rounded border border-sky-500/20">
              Technical Documentation & Scientific Audit
            </span>
          </div>
          <h2 className="text-lg font-semibold text-white tracking-tight">
            CatBoost Champion Model Architecture & Validation Audit
          </h2>
          <p className="text-xs text-slate-400 mt-1 max-w-2xl leading-relaxed">
            Technical specifications, chronological test-set evaluation metrics, and empirical subgroup audits conducted in Phase 3.3 and Phase 3.4. Provided for data scientists, auditors, and systems engineers.
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <div className="px-3 py-2 rounded-lg bg-black/30 border border-white/5 text-center">
            <span className="text-[10px] text-slate-400 block uppercase">Algorithm</span>
            <span className="text-xs font-semibold text-white">CatBoost GBDT</span>
          </div>
          <div className="px-3 py-2 rounded-lg bg-black/30 border border-white/5 text-center">
            <span className="text-[10px] text-slate-400 block uppercase">Test Split</span>
            <span className="text-xs font-semibold text-white">13,068 Orders</span>
          </div>
        </div>
      </div>

      {/* Test Evaluation Metrics Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Test ROC-AUC"
          value="0.7790"
          subtitle="Test-set discrimination score"
          icon={TrendingUp}
          accentColor="brand"
          footnote="Champion vs Dummy (0.5000)"
        />
        <StatCard
          title="Test PR-AUC"
          value="0.8605"
          subtitle="Precision-recall balance"
          icon={CheckCircle2}
          accentColor="emerald"
          footnote="Baseline prevalence: 57.57%"
        />
        <StatCard
          title="Brier Score"
          value="0.1735"
          subtitle="Probability calibration error"
          icon={Layers}
          accentColor="slate"
          footnote="Lower is better (0 to 1)"
        />
        <StatCard
          title="Calibrated Threshold"
          value="τ = 0.42"
          subtitle="Optimized for imbalanced recall"
          icon={ShieldCheck}
          accentColor="amber"
          footnote="Standard 0.50 yields 0% STD recall"
        />
      </div>

      {/* Phase 3.4 Scientific Integrity Findings (Core Disclosure) */}
      <div className="surface-card p-6 space-y-4 border-amber-500/20 bg-amber-500/[0.02]">
        <div className="flex items-center gap-2 text-amber-300 font-semibold text-sm">
          <AlertTriangle className="w-5 h-5 text-amber-400" />
          <span>Phase 3.4 Empirical Integrity Audit & DataCo Subgroup Disclosures</span>
        </div>
        <p className="text-xs text-slate-300 leading-relaxed">
          The rigorous Phase 3.4 read-only audit revealed that the aggregate test ROC-AUC ($0.7790$) is primarily an <strong>inter-subgroup sorting phenomenon</strong> driven by synthetic carrier SLA rules embedded in the DataCo benchmark rather than predicting physical transit variance:
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-1">
          <div className="p-4 rounded-lg bg-black/30 border border-white/5 space-y-1.5">
            <span className="text-xs font-semibold text-amber-300 block">
              1. Same Day 12:00 PM Synthetic Cutoff
            </span>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              In the DataCo benchmark, orders placed before 12:00 PM universally take 0 days (100% on-time), while orders placed at or after 12:00 PM take 1 day (100% late). The model’s 100% precision and recall on this subgroup reflects capturing this synthetic boundary.
            </p>
          </div>

          <div className="p-4 rounded-lg bg-black/30 border border-white/5 space-y-1.5">
            <span className="text-xs font-semibold text-amber-300 block">
              2. First Class Degenerate Class Space
            </span>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              All 9,601 historical First Class orders require exactly 2 days against an unrealistic 1-day promise, producing 100% historical delay prevalence. True negative rate and within-group ROC-AUC are mathematically undefined.
            </p>
          </div>

          <div className="p-4 rounded-lg bg-black/30 border border-white/5 space-y-1.5">
            <span className="text-xs font-semibold text-amber-300 block">
              3. Standard Class Random Transit Walk
            </span>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              Actual transit duration for Standard Class is uniform discrete random integer {"{2, 3, 4, 5, 6}"}. Within-group ROC-AUC is 0.5045 (indistinguishable from random guessing). All predicted probabilities cluster below 0.50, requiring threshold &tau; = 0.42 to attain recall.
            </p>
          </div>
        </div>
      </div>

      {/* Confusion Matrix & Subgroup Metrics */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Confusion Matrix Table */}
        <div className="surface-card p-5 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
            <Layers className="w-4 h-4 text-sky-400" />
            Held-Out Test Set Confusion Matrix (13,068 Orders)
          </h3>
          <p className="text-xs text-slate-400">
            Performance comparison at default threshold (&tau; = 0.50) vs calibrated operational threshold (&tau; = 0.42):
          </p>

          <div className="overflow-x-auto mt-2">
            <table className="w-full text-xs text-left">
              <thead>
                <tr className="border-b border-white/5 text-[10px] uppercase text-slate-400">
                  <th className="py-2.5 px-3">Threshold</th>
                  <th className="py-2.5 px-3 text-right">True Pos (Late)</th>
                  <th className="py-2.5 px-3 text-right">False Pos</th>
                  <th className="py-2.5 px-3 text-right">True Neg (On-Time)</th>
                  <th className="py-2.5 px-3 text-right">False Neg</th>
                  <th className="py-2.5 px-3 text-right">Recall</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 font-mono">
                <tr className="table-row-saas">
                  <td className="py-2.5 px-3 text-white font-sans font-medium">&tau; = 0.50 (Default)</td>
                  <td className="py-2.5 px-3 text-right text-emerald-400">4,450</td>
                  <td className="py-2.5 px-3 text-right text-rose-400">503</td>
                  <td className="py-2.5 px-3 text-right text-slate-300">5,042</td>
                  <td className="py-2.5 px-3 text-right text-amber-400">3,073</td>
                  <td className="py-2.5 px-3 text-right text-white">59.15%</td>
                </tr>
                <tr className="table-row-saas bg-sky-500/[0.04]">
                  <td className="py-2.5 px-3 text-sky-400 font-sans font-semibold">&tau; = 0.42 (Calibrated)</td>
                  <td className="py-2.5 px-3 text-right text-emerald-400">7,061</td>
                  <td className="py-2.5 px-3 text-right text-rose-400">3,745</td>
                  <td className="py-2.5 px-3 text-right text-slate-300">1,800</td>
                  <td className="py-2.5 px-3 text-right text-amber-400">462</td>
                  <td className="py-2.5 px-3 text-right text-sky-400 font-semibold">93.86%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Feature Taxonomy & Explainer Methodology */}
        <div className="surface-card p-5 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
            <Brain className="w-4 h-4 text-sky-400" />
            SHAP TreeExplainer Methodology
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            LogiPredict uses CatBoost’s native TreeExplainer algorithm to compute exact Shapley values. The sum of the baseline log-odds and all feature contributions equals the raw margin output, ensuring mathematical consistency.
          </p>

          <div className="rounded-lg bg-black/20 p-3 border border-white/5 text-xs text-slate-300 space-y-1.5 font-mono">
            <span className="text-[11px] text-slate-400 block font-sans font-medium">
              Additive Attribution Property:
            </span>
            <div className="text-sky-300 text-xs">
              f(x) = E[f(x)] + &sum; &phi;<sub>i</sub>(x)
            </div>
            <p className="text-[11px] text-slate-400 font-sans leading-normal">
              Probability is derived through the logistic sigmoid: P(delayed) = 1 / (1 + e<sup>-f(x)</sup>).
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};


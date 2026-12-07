import React, { useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  Download,
  FileSpreadsheet,
  Filter,
  Package,
  RefreshCw,
  UploadCloud,
} from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { RiskBadge } from '../components/common/RiskBadge';
import { predictBatch } from '../services/api';
import { BatchPredictionResponse, BatchPredictionRow } from '../types';

export const BatchAssessmentPage: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchPredictionResponse | null>(null);
  const [riskFilter, setRiskFilter] = useState('all');

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setError(null);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0]);
      setError(null);
    }
  };

  const handleDownloadSample = () => {
    const csvContent =
      'order_id,shipping_mode,order_total_value,total_quantity,items_in_order,order_hour,market,customer_segment,customer_city,order_city\n' +
      '70001,Standard Class,145.50,2,2,10,LATAM,Consumer,Los Angeles,Bogota\n' +
      '70002,First Class,420.00,3,1,15,Europe,Corporate,New York,Paris\n' +
      '70003,Same Day,89.00,1,1,9,USCA,Consumer,Chicago,Chicago\n' +
      '70004,Same Day,89.00,1,1,14,USCA,Consumer,Chicago,Chicago\n' +
      '70005,Second Class,210.00,2,2,11,Pacific Asia,Home Office,San Jose,Sydney\n';

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', 'logipredict_sample_manifest.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const handleEvaluateBatch = async () => {
    if (!file) {
      setError('Please select a CSV manifest file to evaluate.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await predictBatch(file);
      setResult(res);
    } catch (err: any) {
      setError(err.message || 'Batch evaluation failed');
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadResults = () => {
    if (!result) return;
    let csv = 'row_index,order_id,shipping_mode,delay_probability,risk_category,decision\n';
    result.results.forEach((r) => {
      csv += `${r.row_index},${r.order_id || ''},"${r.shipping_mode}",${r.predicted_probability?.toFixed(4) || ''},"${r.risk_category || ''}",${r.predicted_class === 1 ? 'Delayed' : 'On-Time'}\n`;
    });
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `logipredict_assessed_manifest_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const filteredResults = result
    ? result.results.filter((r) => {
        if (riskFilter === 'all') return true;
        return r.risk_category === riskFilter;
      })
    : [];

  return (
    <div className="space-y-6">
      {/* Contextual Notice */}
      <ModelLimitationBanner />

      {/* Header Info & Template Download */}
      <div className="surface-card p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-white tracking-tight flex items-center gap-2">
            <FileSpreadsheet className="w-5 h-5 text-sky-400" />
            Batch Manifest Assessment Hub
          </h2>
          <p className="text-xs text-slate-400 mt-1 max-w-xl leading-relaxed">
            Upload CSV shipment rosters to evaluate pre-dispatch delay probabilities across hundreds of orders simultaneously. Validates required pre-fulfillment parameters automatically.
          </p>
        </div>

        <button
          onClick={handleDownloadSample}
          className="flex items-center gap-2 rounded-lg bg-white/5 hover:bg-white/10 px-4 py-2.5 text-xs font-medium text-slate-300 border border-white/10 transition-colors shrink-0"
        >
          <Download className="w-4 h-4 text-sky-400" />
          <span>Download Sample CSV Template</span>
        </button>
      </div>

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
        className="surface-card border-dashed border-2 border-white/10 hover:border-sky-500/40 p-8 text-center transition-all"
      >
        <div className="w-12 h-12 rounded-full bg-sky-500/10 text-sky-400 flex items-center justify-center mx-auto mb-3">
          <UploadCloud className="w-6 h-6" />
        </div>
        <h3 className="text-sm font-semibold text-white mb-1">
          {file ? file.name : 'Drag & Drop CSV Manifest Here'}
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          {file
            ? `${(file.size / 1024).toFixed(1)} KB ready for evaluation`
            : 'Supports UTF-8 CSV files with order attributes. Maximum 10,000 orders per batch.'}
        </p>

        <div className="flex items-center justify-center gap-3">
          <label className="cursor-pointer rounded-lg bg-white/5 hover:bg-white/10 px-4 py-2 text-xs font-medium text-slate-300 border border-white/10 transition-colors">
            <span>Browse Computer</span>
            <input type="file" accept=".csv" onChange={handleFileChange} className="hidden" />
          </label>

          {file && (
            <button
              onClick={handleEvaluateBatch}
              disabled={loading}
              className="rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold px-5 py-2 text-xs transition-colors shadow-sm disabled:opacity-50 flex items-center gap-2"
            >
              {loading ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Evaluating Manifest...</span>
                </>
              ) : (
                <>
                  <span>Evaluate Manifest</span>
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-lg bg-rose-500/10 border border-rose-500/20 text-xs text-rose-300 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 shrink-0 text-rose-400 mt-0.5" />
          <div>
            <strong className="block font-semibold">Batch Evaluation Error</strong>
            <span>{error}</span>
          </div>
        </div>
      )}

      {/* Results View */}
      {result && (
        <div className="space-y-4">
          {/* Summary KPIs */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="surface-card p-4">
              <span className="text-[10px] font-semibold uppercase text-slate-400 block">Total Evaluated</span>
              <span className="text-2xl font-bold font-mono text-white mt-1 block">{result.total_rows}</span>
            </div>
            <div className="surface-card p-4">
              <span className="text-[10px] font-semibold uppercase text-rose-400 block">Critical Risk</span>
              <span className="text-2xl font-bold font-mono text-rose-400 mt-1 block">
                {result.risk_distribution['Critical Risk'] || 0}
              </span>
            </div>
            <div className="surface-card p-4">
              <span className="text-[10px] font-semibold uppercase text-amber-400 block">High Risk</span>
              <span className="text-2xl font-bold font-mono text-amber-400 mt-1 block">
                {result.risk_distribution['High Risk'] || 0}
              </span>
            </div>
            <div className="surface-card p-4">
              <span className="text-[10px] font-semibold uppercase text-emerald-400 block">Low / Moderate Risk</span>
              <span className="text-2xl font-bold font-mono text-emerald-400 mt-1 block">
                {(result.risk_distribution['Low Risk'] || 0) + (result.risk_distribution['Moderate Risk'] || 0)}
              </span>
            </div>
          </div>

          {/* Results Table Header & Download Action */}
          <div className="surface-card overflow-hidden">
            <div className="p-4 border-b border-white/5 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold text-white">Batch Assessment Results</span>
                <span className="text-xs text-slate-400">({result.results.length} rows)</span>
              </div>

              <div className="flex items-center gap-2.5">
                <select
                  value={riskFilter}
                  onChange={(e) => setRiskFilter(e.target.value)}
                  className="input-saas py-1 text-xs"
                >
                  <option value="all">All Risk Tiers</option>
                  <option value="Critical Risk">Critical Risk Only</option>
                  <option value="High Risk">High Risk Only</option>
                  <option value="Moderate Risk">Moderate Risk Only</option>
                  <option value="Low Risk">Low Risk Only</option>
                </select>

                <button
                  onClick={handleDownloadResults}
                  className="flex items-center gap-1.5 rounded-lg bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-400 border border-sky-500/20 hover:bg-sky-500/20 transition-colors"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download Scored Manifest CSV</span>
                </button>
              </div>
            </div>

            {/* Results Table */}
            <div className="overflow-x-auto max-h-96">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[#0E1422] border-b border-white/5 text-[10px] uppercase text-slate-400">
                  <tr>
                    <th className="py-2.5 px-4">Row</th>
                    <th className="py-2.5 px-4">Shipment Ref</th>
                    <th className="py-2.5 px-4">Shipping Method</th>
                    <th className="py-2.5 px-4 text-right">Delay Probability</th>
                    <th className="py-2.5 px-4">Risk Tier</th>
                    <th className="py-2.5 px-4">Predicted Decision</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {filteredResults.map((r) => {
                    const prob = r.predicted_probability || 0;
                    return (
                      <tr key={r.row_index} className="table-row-saas">
                        <td className="py-2.5 px-4 text-slate-500 font-mono">#{r.row_index}</td>
                        <td className="py-2.5 px-4 font-mono text-white">#{r.order_id || 'N/A'}</td>
                        <td className="py-2.5 px-4 text-slate-300">{r.shipping_mode}</td>
                        <td className="py-2.5 px-4 text-right font-mono font-medium text-white tabular-nums">
                          {(prob * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-4">
                          <RiskBadge category={r.risk_category} size="sm" />
                        </td>
                        <td className="py-2.5 px-4">
                          <span
                            className={`text-[11px] font-medium ${
                              r.predicted_class === 1 ? 'text-rose-400' : 'text-emerald-400'
                            }`}
                          >
                            {r.predicted_class === 1 ? 'Delayed (> 42%)' : 'On-Time'}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};


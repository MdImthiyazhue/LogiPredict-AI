import React, { useState } from 'react';
import { AlertCircle, ArrowRight, Download, RefreshCw, UploadCloud } from 'lucide-react';
import { ModelLimitationBanner } from '../components/common/ModelLimitationBanner';
import { RiskBadge } from '../components/common/RiskBadge';
import { StatCard } from '../components/common/StatCard';
import { predictBatch } from '../services/api';
import { BatchPredictionResponse } from '../types';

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

  const handleDrop = (e: React.DragEvent<HTMLElement>) => {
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
    <div className="space-y-5">
      <ModelLimitationBanner />

      <section className="surface-card" aria-labelledby="upload-title">
        <div className="panel-header">
          <div>
            <h2 id="upload-title" className="panel-title">Upload orders</h2>
            <p className="text-xs text-ink-muted">A CSV with one order per row. Up to 10,000 orders per file.</p>
          </div>
          <button type="button" onClick={handleDownloadSample} className="btn btn-secondary shrink-0">
            <Download className="h-4 w-4 text-ink-faint" />
            CSV template
          </button>
        </div>

        <div className="p-4">
          <label
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            className="flex cursor-pointer flex-col items-center justify-center rounded border border-dashed border-line-strong bg-sunken px-6 py-10 text-center transition-colors hover:border-accent"
          >
            <UploadCloud className="h-6 w-6 text-ink-faint" aria-hidden="true" />
            {file ? (
              <>
                <span className="mt-2 font-mono text-[13px] font-medium text-ink">{file.name}</span>
                <span className="mt-0.5 text-xs text-ink-muted">{(file.size / 1024).toFixed(1)} KB · select to replace</span>
              </>
            ) : (
              <>
                <span className="mt-2 text-[13px] font-medium text-ink">Drop a CSV here, or select a file</span>
                <span className="mt-0.5 text-xs text-ink-muted">UTF-8, with the columns from the template</span>
              </>
            )}
            <input type="file" accept=".csv" onChange={handleFileChange} className="sr-only" />
          </label>
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-line bg-sunken px-4 py-3">
          <button type="button" onClick={handleEvaluateBatch} disabled={!file || loading} className="btn btn-primary">
            {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <ArrowRight className="h-4 w-4" />}
            {loading ? 'Scoring…' : 'Score all orders'}
          </button>
        </div>
      </section>

      {error && (
        <div role="alert" className="flex items-start gap-2.5 rounded-md border border-risk-critical/40 bg-risk-critical/5 p-3 text-xs">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-risk-critical" />
          <div>
            <p className="font-medium text-ink">The file could not be scored</p>
            <p className="mt-0.5 text-ink-muted">{error}</p>
          </div>
        </div>
      )}

      {result && (
        <>
          <section aria-label="Batch summary" className="stat-grid grid-cols-2 lg:grid-cols-4">
            <StatCard title="Orders scored" value={result.total_rows.toLocaleString()} accentColor="slate" />
            <StatCard title="Critical" value={(result.risk_distribution['Critical Risk'] || 0).toLocaleString()} accentColor="rose" />
            <StatCard title="High" value={(result.risk_distribution['High Risk'] || 0).toLocaleString()} accentColor="amber" />
            <StatCard
              title="Low or moderate"
              value={((result.risk_distribution['Low Risk'] || 0) + (result.risk_distribution['Moderate Risk'] || 0)).toLocaleString()}
              accentColor="emerald"
            />
          </section>

          <section className="surface-card overflow-hidden" aria-labelledby="results-title">
            <div className="panel-header">
              <div>
                <h2 id="results-title" className="panel-title">Results</h2>
                <p className="font-mono text-xs text-ink-muted tabular-nums">{filteredResults.length} of {result.results.length} rows</p>
              </div>
              <div className="flex items-center gap-2">
                <label>
                  <span className="sr-only">Risk band</span>
                  <select value={riskFilter} onChange={(e) => setRiskFilter(e.target.value)} className="input-saas py-1">
                    <option value="all">All risk bands</option>
                    <option value="Critical Risk">Critical</option>
                    <option value="High Risk">High</option>
                    <option value="Moderate Risk">Moderate</option>
                    <option value="Low Risk">Low</option>
                  </select>
                </label>
                <button type="button" onClick={handleDownloadResults} className="btn btn-secondary">
                  <Download className="h-4 w-4 text-ink-faint" />
                  Download CSV
                </button>
              </div>
            </div>

            <div className="max-h-[28rem] overflow-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Row</th>
                    <th>Order</th>
                    <th>Mode</th>
                    <th className="text-right">Delay probability</th>
                    <th>Risk</th>
                    <th>Prediction</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredResults.map((r) => {
                    const prob = r.predicted_probability || 0;
                    return (
                      <tr key={r.row_index} className="table-row-saas">
                        <td className="font-mono text-ink-faint tabular-nums">{r.row_index}</td>
                        <td className="font-mono text-ink">{r.order_id || '—'}</td>
                        <td className="text-ink-muted">{r.shipping_mode}</td>
                        <td className="text-right font-mono text-ink tabular-nums">{(prob * 100).toFixed(1)}%</td>
                        <td>
                          <RiskBadge category={r.risk_category} />
                        </td>
                        <td className={`text-xs ${r.predicted_class === 1 ? 'text-risk-critical' : 'text-risk-low'}`}>
                          {r.predicted_class === 1 ? 'Late (above 42%)' : 'On time'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};

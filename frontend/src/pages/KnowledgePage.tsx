import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, FileText, Loader2, Search, Trash2, Upload } from 'lucide-react';
import { AnswerMarkdown } from '../components/assistant/AnswerMarkdown';
import {
  deleteKnowledgeDocument,
  fetchKnowledgeDocuments,
  fetchKnowledgeStatus,
  searchKnowledge,
  uploadKnowledgeDocument,
} from '../services/api';
import { KnowledgeDocument, KnowledgeSearchHit, KnowledgeStatus } from '../types';

const messageOf = (err: unknown) => (err instanceof Error ? err.message : 'Something went wrong.');

export const KnowledgePage: React.FC = () => {
  const [documents, setDocuments] = useState<KnowledgeDocument[] | null>(null);
  const [status, setStatus] = useState<KnowledgeStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [confirming, setConfirming] = useState<string | null>(null);

  const [query, setQuery] = useState('');
  const [searching, setSearching] = useState(false);
  const [hits, setHits] = useState<KnowledgeSearchHit[] | null>(null);

  const fileRef = useRef<HTMLInputElement>(null);

  const refresh = async () => {
    // Listing waits for indexing to finish, so the status is read afterwards.
    const listed = await fetchKnowledgeDocuments();
    setDocuments(listed);
    setStatus(await fetchKnowledgeStatus());
  };

  useEffect(() => {
    refresh().catch((err) => setError(messageOf(err)));
  }, []);

  const upload = async (file?: File) => {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      await uploadKnowledgeDocument(file);
      await refresh();
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const remove = async (document: KnowledgeDocument) => {
    setConfirming(null);
    setError(null);
    try {
      await deleteKnowledgeDocument(document.source.replace('uploads/', ''));
      await refresh();
    } catch (err) {
      setError(messageOf(err));
    }
  };

  const search = async (event: React.FormEvent) => {
    event.preventDefault();
    if (query.trim().length < 2) return;
    setSearching(true);
    setError(null);
    try {
      setHits(await searchKnowledge(query.trim()));
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="space-y-6">
      {error && (
        <p role="alert" className="flex items-center gap-2 rounded-lg border border-risk-critical/20 bg-risk-critical/5 px-4 py-3 text-xs text-risk-critical">
          <AlertCircle className="h-4 w-4 shrink-0" />
          {error}
        </p>
      )}

      <section className="surface-card p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-ink">Documents</h2>
            <p className="mt-0.5 text-xs text-ink-muted">
              {status
                ? `${documents?.length ?? 0} documents in ${status.chunks} passages, ${status.retrieval} search${
                    status.reranker_model ? ' with reranking' : ''
                  }.`
                : 'Preparing the index. The first start takes about a minute.'}
            </p>
          </div>
          <div>
            <input
              ref={fileRef}
              type="file"
              accept=".md,.txt,.pdf"
              aria-label="Choose a document to add"
              className="sr-only"
              onChange={(event) => upload(event.target.files?.[0])}
            />
            <button
              type="button"
              disabled={uploading}
              onClick={() => fileRef.current?.click()}
              className="btn btn-primary flex items-center gap-1.5"
            >
              {uploading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
              {uploading ? 'Adding document' : 'Add document'}
            </button>
            <p className="mt-1 text-right text-[10px] text-ink-faint">PDF, Markdown or text, up to 10 MB</p>
          </div>
        </div>

        {status?.error && (
          <p className="mt-3 rounded-md border border-risk-moderate/20 bg-risk-moderate/5 px-3 py-2 text-xs text-risk-moderate">
            The embedding model could not be loaded, so only keyword search is available. Connect to the internet and
            restart the backend to download it.
          </p>
        )}

        {documents === null ? (
          !error && (
            <p className="mt-5 flex items-center gap-2 text-xs text-ink-muted">
              <Loader2 className="h-4 w-4 animate-spin text-accent" />
              Loading documents
            </p>
          )
        ) : (
          <ul className="mt-4 divide-y divide-line">
            {documents.map((document) => (
              <li key={document.source} className="flex items-center gap-3 py-2.5 text-xs">
                <FileText className="h-4 w-4 shrink-0 text-ink-faint" />
                <div className="min-w-0 flex-1">
                  <p className="truncate font-medium text-ink">{document.title}</p>
                  <p className="truncate text-[11px] text-ink-faint">
                    {document.chunks} {document.chunks === 1 ? 'passage' : 'passages'} · {document.source}
                  </p>
                </div>
                <span className="flex shrink-0 justify-end sm:w-28">
                  {!document.uploaded ? (
                    <span className="text-ink-faint">Built in</span>
                  ) : confirming === document.source ? (
                    <span className="flex items-center gap-2">
                      <button type="button" onClick={() => remove(document)} className="font-semibold text-risk-critical hover:underline">
                        Delete
                      </button>
                      <button type="button" onClick={() => setConfirming(null)} className="text-ink-muted hover:underline">
                        Keep
                      </button>
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirming(document.source)}
                      aria-label={`Delete ${document.title}`}
                      className="rounded p-1.5 text-ink-muted hover:bg-sunken hover:text-risk-critical"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="surface-card p-5">
        <h2 className="text-sm font-semibold text-ink">Test a search</h2>
        <p className="mt-0.5 text-xs text-ink-muted">See which passages the assistant would read for a question.</p>
        <form onSubmit={search} className="mt-3 flex gap-2">
          <input
            type="text"
            value={query}
            maxLength={500}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Search question"
            placeholder="Why were cancelled orders removed?"
            className="input-saas min-w-0 flex-1 text-xs"
          />
          <button
            type="submit"
            disabled={searching || query.trim().length < 2}
            className="btn btn-secondary flex items-center gap-1.5"
          >
            {searching ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
            Search
          </button>
        </form>
        {hits && (
          <ol className="mt-4 space-y-3">
            {hits.length === 0 && <li className="text-xs text-ink-muted">No passages matched.</li>}
            {hits.map((hit, index) => (
              <li key={index} className="rounded-lg border border-line bg-sunken p-3.5 text-xs text-ink-muted">
                <div className="mb-2 flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <p className="font-medium text-ink">{hit.title}</p>
                    {hit.section && <p className="text-[11px] text-ink-faint">{hit.section}</p>}
                  </div>
                  {status?.reranker_model && (
                    <span className="shrink-0 tabular-nums text-ink-muted">Relevance {Math.round(hit.score * 100)}%</span>
                  )}
                </div>
                <div className="max-h-48 overflow-y-auto">
                  <AnswerMarkdown text={hit.text} />
                </div>
              </li>
            ))}
          </ol>
        )}
      </section>
    </div>
  );
};

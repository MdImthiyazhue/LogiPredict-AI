import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

interface AnswerMarkdownProps {
  text: string;
  onCitation?: (number: number) => void;
}

const CITATION = '#source-';

/** Renders an answer. Citations such as [2] become buttons that reveal the source. */
export const AnswerMarkdown: React.FC<AnswerMarkdownProps> = ({ text, onCitation }) => (
  <div className="answer-markdown">
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      // Answers can quote uploaded documents, and a remote image would contact its server when shown.
      disallowedElements={['img']}
      components={{
        a: ({ href, children }) => {
          if (href?.startsWith(CITATION)) {
            const number = Number(href.slice(CITATION.length));
            return (
              <button
                type="button"
                onClick={() => onCitation?.(number)}
                aria-label={`Show source ${number}`}
                className="mx-0.5 inline-flex h-4 min-w-4 items-center justify-center rounded bg-sky-500/15 px-1 align-text-top text-[10px] font-semibold text-sky-300 hover:bg-sky-500/30 transition-colors"
              >
                {number}
              </button>
            );
          }
          return (
            <a href={href} target="_blank" rel="noreferrer" className="text-sky-400 hover:underline">
              {children}
            </a>
          );
        },
        table: ({ children }) => (
          <div className="overflow-x-auto">
            <table>{children}</table>
          </div>
        ),
      }}
    >
      {text.replace(/\[(\d+(?:\s*,\s*\d+)*)\](?!\()/g, (_, numbers: string) =>
        numbers
          .split(',')
          .map((n) => `[${n.trim()}](${CITATION}${n.trim()})`)
          .join('')
      )}
    </ReactMarkdown>
  </div>
);

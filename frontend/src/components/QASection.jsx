import React from 'react';
import ReactMarkdown from 'react-markdown';
import { SUGGESTED_QUESTIONS } from '../constants/api';
import {
  IconAlertCircle,
  IconBookOpen,
  IconBot,
  IconCheck,
  IconFileText,
  IconLightbulb,
  IconScale,
} from './Icons';

export default function QASection({
  indexingState,
  isOperationRunning,
  agentQuery,
  agentState,
  agentResult,
  agentError,
  onQueryChange,
  onSubmit,
}) {
  return (
    <>
      {/* Suggested Questions */}
      <section className="bg-white rounded-xl p-6 sm:p-7 border border-slate-200 shadow-xs space-y-4">
        <div>
          <h2 className="text-base sm:text-lg font-bold text-slate-900 flex items-center space-x-2 leading-snug">
            <IconLightbulb className="w-4 h-4 text-slate-700" />
            <span>Suggested Questions</span>
          </h2>
          <p className="text-xs sm:text-sm text-slate-600 mt-1 leading-normal font-normal">
            Quickly query key terms, clauses, and obligations in your document:
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5">
          {SUGGESTED_QUESTIONS.map((item, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => onSubmit(null, item.query)}
              disabled={indexingState !== 'indexed' || isOperationRunning}
              className="bg-white hover:bg-slate-50 border border-slate-200 hover:border-slate-300 text-slate-800 px-3.5 py-2.5 rounded-lg text-xs sm:text-sm font-medium text-left leading-snug transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed shadow-xs"
            >
              {item.query}
            </button>
          ))}
        </div>

        {indexingState !== 'indexed' && (
          <p className="text-xs text-slate-500 italic font-normal">
            Please index the document above to enable instant question answering.
          </p>
        )}
      </section>

      {/* Ask About Your Document */}
      <section className="bg-white rounded-xl p-6 sm:p-7 border border-slate-200 shadow-xs space-y-6">
        <div className="border-b border-slate-100 pb-3">
          <h2 className="text-base sm:text-lg font-bold text-slate-900 flex items-center space-x-2 leading-snug">
            <IconBot className="w-4 h-4 text-blue-700" />
            <span>Ask About Your Document</span>
          </h2>
          <p className="text-xs sm:text-sm text-slate-600 mt-1 leading-normal font-normal">
            Supervisor routes your query to the appropriate specialist agent.
          </p>
        </div>

        <form onSubmit={onSubmit} className="space-y-3">
          <div className="flex flex-col sm:flex-row gap-3">
            <input
              type="text"
              value={agentQuery}
              onChange={(e) => onQueryChange(e.target.value)}
              placeholder="Ask something about your document... (e.g. What is the notice period?)"
              disabled={indexingState !== 'indexed' || isOperationRunning}
              className="flex-grow px-3.5 py-2.5 rounded-lg border border-slate-300 focus:border-blue-600 focus:ring-1 focus:ring-blue-600 outline-none text-sm text-slate-900 font-normal bg-white placeholder:text-slate-400 disabled:bg-slate-50 disabled:text-slate-400 disabled:cursor-not-allowed transition-all"
            />
            <button
              type="submit"
              disabled={indexingState !== 'indexed' || !agentQuery.trim() || isOperationRunning}
              className="bg-blue-700 hover:bg-blue-800 disabled:bg-slate-300 text-white font-semibold px-5 py-2.5 rounded-lg text-xs sm:text-sm transition-colors shadow-xs flex items-center justify-center space-x-2 cursor-pointer disabled:cursor-not-allowed flex-shrink-0"
            >
              {agentState === 'thinking' ? (
                <>
                  <span className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></span>
                  <span>Analyzing...</span>
                </>
              ) : (
                <span>Ask AI</span>
              )}
            </button>
          </div>
        </form>

        {agentState === 'error' && agentError && (
          <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-xl text-xs sm:text-sm flex items-start space-x-3">
            <IconAlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold text-red-900">Query Failure</p>
              <p className="text-red-700 mt-1 font-normal leading-relaxed">{agentError}</p>
            </div>
          </div>
        )}

        {agentState === 'idle' && !agentResult && (
          <div className="text-center py-4 text-xs sm:text-sm text-slate-500 font-normal">
            {indexingState === 'indexed'
              ? 'Ask a question about your uploaded document or select one of the suggested questions above.'
              : 'Upload and index a document to begin asking questions.'}
          </div>
        )}

        {agentState === 'success' && agentResult && (
          <div className="space-y-5 pt-3 border-t border-slate-100">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="inline-flex items-center space-x-2 bg-slate-100 border border-slate-200 rounded-md px-2.5 py-1 text-xs">
                <span className="w-2 h-2 rounded-full bg-blue-700"></span>
                <span className="font-semibold text-slate-800">
                  Agent: {agentResult.agent_label || agentResult.route || 'Document Analysis'}
                </span>
              </div>

              <span className="inline-flex items-center space-x-1.5 text-xs text-slate-600 font-medium">
                <IconCheck className="w-3.5 h-3.5 text-slate-500" />
                <span>Grounded in verified local context</span>
              </span>
            </div>

            <div className="bg-white rounded-lg p-5 border border-slate-200 shadow-xs space-y-3">
              <div className="border-b border-slate-100 pb-2.5">
                <h3 className="text-xs font-semibold text-slate-600 uppercase tracking-wider">
                  AI Explanation
                </h3>
              </div>
              <div className="text-sm text-slate-800 leading-relaxed font-normal prose prose-sm prose-slate max-w-none prose-p:text-slate-800 prose-p:leading-relaxed prose-strong:font-semibold prose-strong:text-slate-900 prose-p:my-1.5 prose-li:text-slate-800 prose-li:my-0.5 prose-ol:my-1.5 prose-ul:my-1.5">
                <ReactMarkdown>{agentResult.answer}</ReactMarkdown>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="bg-white p-4 rounded-lg border border-slate-200 shadow-xs space-y-2.5">
                <div className="flex items-center space-x-2 text-xs font-semibold text-slate-700 uppercase tracking-wider">
                  <IconFileText className="w-4 h-4 text-blue-700" />
                  <span>From Your Document</span>
                </div>

                {agentResult.citations && agentResult.citations.length > 0 ? (
                  <div className="flex flex-wrap gap-2 pt-0.5">
                    {agentResult.citations.map((c, idx) => (
                      <div
                        key={idx}
                        className="inline-flex items-center space-x-1.5 bg-slate-50 border border-slate-200 text-slate-800 px-2.5 py-1 rounded-md text-xs font-medium"
                      >
                        <span className="font-semibold text-slate-900">Page {c.page}</span>
                        <span className="text-slate-600 truncate max-w-[150px]">({c.filename})</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-slate-500 italic font-normal">No specific page citations returned.</p>
                )}
              </div>

              <div className="bg-white p-4 rounded-lg border border-slate-200 shadow-xs space-y-2.5">
                <div className="flex items-center space-x-2 text-xs font-semibold text-slate-700 uppercase tracking-wider">
                  <IconBookOpen className="w-4 h-4 text-blue-700" />
                  <span>Supporting Legal Knowledge</span>
                </div>

                {agentResult.knowledge_citations && agentResult.knowledge_citations.length > 0 ? (
                  <div className="flex flex-wrap gap-2 pt-0.5">
                    {agentResult.knowledge_citations.map((kc, idx) => (
                      <div
                        key={idx}
                        className="inline-flex items-center space-x-1.5 bg-slate-50 border border-slate-200 text-slate-800 px-2.5 py-1 rounded-md text-xs font-medium"
                      >
                        <span className="font-semibold text-slate-900">{kc.source}</span>
                        {kc.page > 0 && <span className="text-slate-600 font-medium">(p. {kc.page})</span>}
                        <span className="text-[11px] bg-slate-200/80 text-slate-700 px-1.5 py-0.5 rounded font-mono uppercase font-semibold">
                          {kc.source_type || 'reference'}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-slate-500 italic font-normal">No direct statutory references cited.</p>
                )}
              </div>
            </div>

            <div className="bg-amber-50/70 border border-amber-200 text-amber-900 p-3.5 rounded-lg text-xs flex items-start space-x-2.5 leading-relaxed">
              <IconScale className="w-4 h-4 text-amber-700 flex-shrink-0 mt-0.5" />
              <p className="font-normal">
                <strong className="font-semibold text-amber-950">Legal Disclaimer:</strong> This tool provides informational explanations of legal documents and is not a substitute for professional legal advice.
              </p>
            </div>
          </div>
        )}
      </section>
    </>
  );
}

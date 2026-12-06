import React from 'react';
import ReactMarkdown from 'react-markdown';
import { DEMYSTIFY_TABS } from '../constants/api';
import {
  IconAlertCircle,
  IconBookOpen,
  IconChevronDown,
  IconChevronUp,
  IconFileText,
  IconLayers,
  IconScale,
} from './Icons';

export default function DemystifySection({
  filename,
  indexingState,
  isOperationRunning,
  demystifyFocus,
  demystifyState,
  demystifyProgressStep,
  demystifyResult,
  demystifyError,
  expandedKbSections,
  onSelectFocus,
  onDemystify,
  onToggleKbExpanded,
}) {
  return (
    <section className="bg-white rounded-xl p-6 sm:p-7 border border-slate-200 shadow-xs space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-100 pb-4">
        <div>
          <div className="flex items-center space-x-2">
            <IconLayers className="w-5 h-5 text-blue-700" />
            <h2 className="text-base sm:text-lg font-bold text-slate-900 leading-snug">Demystify Document</h2>
            <span className="bg-slate-100 border border-slate-200 text-slate-700 text-xs px-2.5 py-0.5 rounded-md font-semibold">
              Full Analysis
            </span>
          </div>
          <p className="text-xs sm:text-sm text-slate-600 mt-1 leading-normal font-normal">
            Generate a comprehensive plain-language breakdown connecting your document's terms with statutory reference material.
          </p>
        </div>

        <div className="flex items-center flex-wrap gap-1 bg-slate-100 p-1 rounded-lg">
          {DEMYSTIFY_TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => onSelectFocus(tab.id)}
              className={`px-3 py-1.5 text-xs font-semibold rounded-md transition-colors cursor-pointer ${
                demystifyFocus === tab.id
                  ? 'bg-white text-slate-900 shadow-xs border border-slate-200/80 font-bold'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {indexingState === 'indexed' && (
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 bg-slate-50 p-4 rounded-lg border border-slate-200">
          <div>
            <p className="text-sm font-bold text-slate-900">Ready to Demystify {filename}</p>
            <p className="text-xs sm:text-sm text-slate-600 mt-0.5 font-normal">
              Synthesizes section summaries, extracts direct document citations, and retrieves legal knowledge-base context.
            </p>
          </div>

          <button
            type="button"
            onClick={() => onDemystify(demystifyFocus)}
            disabled={isOperationRunning}
            className="bg-blue-700 hover:bg-blue-800 disabled:bg-blue-400 text-white font-semibold px-5 py-2.5 rounded-lg text-xs sm:text-sm transition-colors shadow-xs flex items-center space-x-2 cursor-pointer flex-shrink-0 disabled:cursor-not-allowed"
          >
            {demystifyState === 'demystifying' ? (
              <>
                <span className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></span>
                <span>Demystifying...</span>
              </>
            ) : (
              <>
                <IconLayers className="w-4 h-4 text-white" />
                <span>Demystify This Document</span>
              </>
            )}
          </button>
        </div>
      )}

      {demystifyState === 'demystifying' && (
        <div className="bg-slate-50 border border-slate-200 p-5 rounded-lg space-y-4">
          <div className="flex items-center space-x-3">
            <span className="w-4 h-4 border-2 border-blue-700 border-t-transparent rounded-full animate-spin"></span>
            <span className="text-sm font-semibold text-slate-900">
              {demystifyProgressStep === 1 && 'Analyzing document and identifying core sections...'}
              {demystifyProgressStep === 2 && 'Finding relevant legal references in Legal Knowledge Base...'}
              {demystifyProgressStep >= 3 && 'Preparing simplified, knowledge-grounded explanation...'}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1">
            {[
              { step: 1, text: 'Analyzing document...' },
              { step: 2, text: 'Finding legal references...' },
              { step: 3, text: 'Preparing explanation...' },
            ].map((item) => (
              <div
                key={item.step}
                className={`p-2.5 rounded-lg border text-xs font-semibold flex items-center space-x-2 ${
                  demystifyProgressStep >= item.step
                    ? 'bg-white border-blue-300 text-blue-900 shadow-xs'
                    : 'bg-slate-100 border-slate-200 text-slate-500'
                }`}
              >
                <span>{demystifyProgressStep > item.step ? '✓' : `${item.step}.`}</span>
                <span>{item.text}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {demystifyState === 'error' && demystifyError && (
        <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-xl text-xs sm:text-sm flex items-start space-x-3">
          <IconAlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-red-900">Demystification Error</p>
            <p className="text-red-700 mt-1 font-normal leading-relaxed">{demystifyError}</p>
          </div>
        </div>
      )}

      {demystifyState === 'idle' && !demystifyResult && indexingState !== 'indexed' && (
        <div className="text-center py-4 text-xs sm:text-sm text-slate-500 font-normal">
          Upload and index a document to generate a detailed explanation.
        </div>
      )}

      {demystifyState === 'success' && demystifyResult && (
        <div className="space-y-6 pt-2">
          <div className="bg-slate-50/50 rounded-lg border border-slate-200 p-5 space-y-3 shadow-xs">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-200 pb-3">
              <div>
                <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-1.5">
                  <IconFileText className="w-4 h-4 text-blue-700" />
                  <span>Executive Summary</span>
                </h3>
                <p className="text-xs text-slate-600 font-medium">
                  Overview for <strong className="text-slate-800">{filename}</strong>
                </p>
              </div>
              <div className="flex items-center space-x-2 text-xs">
                <span className="bg-slate-100 text-slate-800 border border-slate-200 px-2.5 py-0.5 rounded-md font-semibold">
                  {demystifyResult.total_sections} Sections
                </span>
                <span className="bg-green-50 text-green-800 border border-green-200 px-2.5 py-0.5 rounded-md font-semibold">
                  {demystifyResult.knowledge_base_references_count} KB References
                </span>
              </div>
            </div>

            <div className="text-sm text-slate-800 leading-relaxed font-normal prose prose-sm prose-slate max-w-none prose-p:my-1.5 prose-p:text-slate-800 prose-p:leading-relaxed prose-strong:font-semibold prose-strong:text-slate-900">
              <ReactMarkdown>{demystifyResult.document_summary}</ReactMarkdown>
            </div>
          </div>

          <div className="space-y-4">
            <h3 className="text-xs font-semibold text-slate-600 uppercase tracking-wider">
              Important Identified Sections ({demystifyResult.sections.length})
            </h3>

            {demystifyResult.sections.map((section, idx) => {
              const isKbExpanded = !!expandedKbSections[idx];
              return (
                <div
                  key={idx}
                  className="bg-white rounded-lg border border-slate-200 shadow-xs overflow-hidden transition-all"
                >
                  <div className="bg-slate-50 px-5 py-3 border-b border-slate-200 flex items-center justify-between">
                    <div className="flex items-center space-x-2.5">
                      <span className="w-5 h-5 rounded bg-slate-200 text-slate-800 font-bold text-xs flex items-center justify-center">
                        {idx + 1}
                      </span>
                      <span className="font-bold text-slate-900 text-sm sm:text-base leading-snug">{section.title}</span>
                    </div>
                    {section.knowledge_sources && section.knowledge_sources.length > 0 && (
                      <span className="text-xs font-semibold text-green-800 bg-green-50 px-2.5 py-0.5 rounded-md border border-green-200">
                        {section.knowledge_sources.length} KB ref{section.knowledge_sources.length > 1 ? 's' : ''}
                      </span>
                    )}
                  </div>

                  <div className="p-5 space-y-4">
                    <div className="text-sm text-slate-800 leading-relaxed font-normal prose prose-sm prose-slate max-w-none prose-strong:font-semibold prose-strong:text-slate-900 prose-p:my-1.5 prose-p:text-slate-800 prose-p:leading-relaxed prose-li:text-slate-800 prose-li:my-0.5 prose-ol:my-1.5 prose-ul:my-1.5 prose-ol:pl-4 prose-ul:pl-4">
                      <ReactMarkdown>{section.explanation}</ReactMarkdown>
                    </div>

                    <div className="pt-3 border-t border-slate-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-semibold text-slate-600 uppercase tracking-wider text-[11px]">
                          From Your Document:
                        </span>
                        {section.document_citations && section.document_citations.length > 0 ? (
                          section.document_citations.map((c, cIdx) => (
                            <span
                              key={cIdx}
                              className="inline-flex items-center space-x-1 bg-slate-50 text-slate-800 border border-slate-200 px-2 py-0.5 rounded-md text-xs font-medium"
                            >
                              <span>Page {c.page}</span>
                            </span>
                          ))
                        ) : (
                          <span className="text-slate-500 font-normal">Document Body</span>
                        )}
                      </div>

                      {section.knowledge_sources && section.knowledge_sources.length > 0 && (
                        <button
                          type="button"
                          onClick={() => onToggleKbExpanded(idx)}
                          className="text-blue-700 hover:text-blue-800 font-semibold inline-flex items-center space-x-1.5 cursor-pointer self-start sm:self-auto text-xs"
                        >
                          <IconBookOpen className="w-3.5 h-3.5 text-blue-700" />
                          <span>Supporting Legal Knowledge ({section.knowledge_sources.length})</span>
                          {isKbExpanded ? <IconChevronUp className="w-3.5 h-3.5" /> : <IconChevronDown className="w-3.5 h-3.5" />}
                        </button>
                      )}
                    </div>

                    {isKbExpanded && section.knowledge_sources && (
                      <div className="bg-slate-50 p-3.5 rounded-lg border border-slate-200 space-y-2 text-xs">
                        <p className="font-semibold text-slate-700 text-xs uppercase tracking-wider">
                          Supporting Reference Documents in Knowledge Base
                        </p>
                        <div className="flex flex-wrap gap-2">
                          {section.knowledge_sources.map((ks, ksIdx) => (
                            <div
                              key={ksIdx}
                              className="bg-white border border-slate-200 rounded-md p-2 flex items-center space-x-2 text-xs shadow-xs"
                            >
                              <IconBookOpen className="w-3.5 h-3.5 text-slate-600" />
                              <span className="font-semibold text-slate-900">{ks.source}</span>
                              {ks.page > 0 && (
                                <span className="text-slate-600 font-mono text-xs">(p. {ks.page})</span>
                              )}
                              <span className="bg-slate-100 text-slate-700 text-[11px] px-1.5 py-0.5 rounded font-mono uppercase font-semibold">
                                {ks.source_type}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3.5 text-xs text-slate-700 flex items-start space-x-2.5 leading-relaxed">
            <IconScale className="w-4 h-4 text-slate-600 flex-shrink-0 mt-0.5" />
            <p className="font-normal">
              <strong className="font-semibold text-slate-900">Legal Disclaimer:</strong> This tool provides informational explanations of legal documents and is not a substitute for professional legal advice.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}

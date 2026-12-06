import React from 'react';
import { IconAlertCircle, IconChevronDown, IconChevronUp, IconWrench } from './Icons';

export default function AdvancedToolsSection({
  showAdvancedTools,
  indexingState,
  searchQuery,
  searchState,
  searchResults,
  searchError,
  kbStats,
  kbStatsLoading,
  kbSearchQuery,
  kbSearching,
  kbSearchResults,
  kbSearchError,
  onToggleTools,
  onSearchQueryChange,
  onSearchSubmit,
  onRefreshKbStats,
  onKbSearchQueryChange,
  onKbSearchSubmit,
}) {
  return (
    <section className="bg-white rounded-xl border border-slate-200 shadow-xs overflow-hidden">
      <button
        type="button"
        onClick={onToggleTools}
        className="w-full p-5 bg-slate-50 hover:bg-slate-100/80 flex items-center justify-between text-left cursor-pointer transition-colors border-b border-slate-200"
      >
        <div className="flex items-center space-x-2.5">
          <IconWrench className="w-4 h-4 text-slate-700" />
          <div>
            <h3 className="text-sm font-bold text-slate-900 leading-snug">
              Advanced Tools &amp; Local Knowledge Base Explorer
            </h3>
            <p className="text-xs text-slate-600 font-normal mt-0.5">
              Direct vector similarity search, chunk inspector, and local statutory references.
            </p>
          </div>
        </div>
        <span className="text-xs font-semibold text-slate-600 flex items-center gap-1">
          {showAdvancedTools ? (
            <>
              <span>Hide Tools</span>
              <IconChevronUp className="w-4 h-4" />
            </>
          ) : (
            <>
              <span>Show Tools</span>
              <IconChevronDown className="w-4 h-4" />
            </>
          )}
        </span>
      </button>

      {showAdvancedTools && (
        <div className="p-6 space-y-8 bg-white">
          <div className="space-y-4">
            <h4 className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
              Direct Document Vector Search
            </h4>
            <form onSubmit={onSearchSubmit} className="flex flex-col sm:flex-row gap-3">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => onSearchQueryChange(e.target.value)}
                placeholder="Search raw indexed chunks in current document..."
                disabled={indexingState !== 'indexed'}
                className="flex-grow px-3.5 py-2 rounded-lg border border-slate-300 focus:border-blue-600 focus:ring-1 focus:ring-blue-600 text-xs text-slate-900 font-normal outline-none bg-white placeholder:text-slate-400"
              />
              <button
                type="submit"
                disabled={indexingState !== 'indexed' || !searchQuery.trim()}
                className="bg-slate-800 hover:bg-slate-900 text-white font-semibold px-4 py-2 rounded-lg text-xs cursor-pointer disabled:opacity-40"
              >
                {searchState === 'searching' ? 'Searching...' : 'Search Chunks'}
              </button>
            </form>

            {searchState === 'error' && searchError && (
              <div className="bg-red-50 border border-red-200 text-red-800 p-3 rounded-lg text-xs flex items-center space-x-2">
                <IconAlertCircle className="w-4 h-4 text-red-600 flex-shrink-0" />
                <span>{searchError}</span>
              </div>
            )}

            {searchResults && searchResults.results && (
              <div className="space-y-2 pt-2">
                {searchResults.results.map((res) => (
                  <div key={res.rank} className="bg-slate-50 p-3 rounded-lg border border-slate-200 text-xs space-y-1">
                    <div className="flex justify-between font-semibold text-slate-800">
                      <span>Page {res.metadata?.page}</span>
                      <span className="text-green-800 font-mono">Similarity: {(res.score * 100).toFixed(1)}%</span>
                    </div>
                    <p className="font-mono text-xs text-slate-700 whitespace-pre-wrap leading-relaxed">{res.text}</p>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="space-y-4 pt-4 border-t border-slate-100">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
                Statutory Knowledge Base ({kbStats?.chunk_count || 10107} Chunks)
              </h4>
              <button
                type="button"
                onClick={onRefreshKbStats}
                disabled={kbStatsLoading}
                className="text-xs font-semibold text-blue-700 hover:underline cursor-pointer disabled:opacity-50"
              >
                {kbStatsLoading ? 'Refreshing...' : 'Refresh Stats'}
              </button>
            </div>

            <form onSubmit={onKbSearchSubmit} className="flex flex-col sm:flex-row gap-3">
              <input
                type="text"
                value={kbSearchQuery}
                onChange={(e) => onKbSearchQueryChange(e.target.value)}
                placeholder="Search statutory acts, consumer judgments, FAQs..."
                className="flex-grow px-3.5 py-2 rounded-lg border border-slate-300 focus:border-blue-600 focus:ring-1 focus:ring-blue-600 text-xs text-slate-900 font-normal outline-none bg-white placeholder:text-slate-400"
              />
              <button
                type="submit"
                disabled={!kbSearchQuery.trim() || kbSearching}
                className="bg-blue-700 hover:bg-blue-800 text-white font-semibold px-4 py-2 rounded-lg text-xs cursor-pointer disabled:opacity-40"
              >
                {kbSearching ? 'Searching...' : 'Search KB'}
              </button>
            </form>

            {kbSearchError && (
              <div className="bg-red-50 border border-red-200 text-red-800 p-3 rounded-lg text-xs flex items-center space-x-2">
                <IconAlertCircle className="w-4 h-4 text-red-600 flex-shrink-0" />
                <span>{kbSearchError}</span>
              </div>
            )}

            {kbSearchResults && (
              <div className="space-y-2 pt-2">
                {kbSearchResults.map((res, idx) => (
                  <div key={idx} className="bg-slate-50 p-3 rounded-lg border border-slate-200 text-xs space-y-1">
                    <div className="flex justify-between font-semibold text-slate-800">
                      <span>{res.source} (p. {res.page})</span>
                      <span className="text-green-800 font-mono">Relevance: {(res.score * 100).toFixed(1)}%</span>
                    </div>
                    <p className="font-mono text-xs text-slate-700 whitespace-pre-wrap leading-relaxed">{res.text}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

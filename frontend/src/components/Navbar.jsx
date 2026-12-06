import React from 'react';
import { IconRefresh, IconScale } from './Icons';

export default function Navbar({ backendStatus, llmStatus, onRefresh }) {
  return (
    <header className="bg-white border-b border-slate-200 sticky top-0 z-30 shadow-xs">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-9 h-9 rounded-lg bg-blue-700 flex items-center justify-center text-white shadow-xs">
            <IconScale className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-base sm:text-lg font-bold text-slate-900 leading-tight">
              Demystifying Legal Documents
            </h1>
            <p className="text-xs text-slate-600 hidden sm:block font-normal">
              Understand your legal documents simply
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-2 sm:space-x-3">
          {backendStatus === 'connected' && llmStatus.available ? (
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs bg-slate-50 text-slate-700 border border-slate-200">
              <span className="w-2 h-2 rounded-full bg-emerald-600"></span>
              <span className="font-semibold text-slate-800">Local AI: Online</span>
              <span className="text-slate-300">·</span>
              <span className="text-xs text-slate-600 font-medium">Qwen3 4B · BGE-small</span>
            </div>
          ) : backendStatus === 'connected' ? (
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs bg-slate-50 text-slate-700 border border-slate-200">
              <span className="w-2 h-2 rounded-full bg-amber-500"></span>
              <span className="font-semibold text-slate-800">Local AI: Ollama Offline</span>
            </div>
          ) : (
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs bg-red-50 text-red-800 border border-red-200">
              <span className="w-2 h-2 rounded-full bg-red-600"></span>
              <span className="font-semibold text-red-800">Backend Unavailable</span>
            </div>
          )}

          <button
            type="button"
            onClick={onRefresh}
            className="p-1.5 text-slate-500 hover:text-slate-800 rounded-lg hover:bg-slate-100 transition-colors cursor-pointer border border-transparent hover:border-slate-200"
            title="Refresh status"
          >
            <IconRefresh className="w-4 h-4" />
          </button>
        </div>
      </div>
    </header>
  );
}

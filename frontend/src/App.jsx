import React, { useCallback, useEffect, useState } from 'react';
import {
  ALLOWED_EXTENSIONS,
  API_URLS,
  MAX_FILE_SIZE_BYTES,
} from './constants/api';
import { IconAlertCircle } from './components/Icons';
import Navbar from './components/Navbar';
import UploadSection from './components/UploadSection';
import QASection from './components/QASection';
import DemystifySection from './components/DemystifySection';
import AdvancedToolsSection from './components/AdvancedToolsSection';

export default function App() {
  // System Status
  const [backendStatus, setBackendStatus] = useState('checking');
  const [llmStatus, setLlmStatus] = useState({ available: false, model: 'qwen3:4b', checked: false });

  // Upload & Extraction: 'idle' | 'selected' | 'uploading' | 'success' | 'error'
  const [uploadState, setUploadState] = useState('idle');
  const [selectedFile, setSelectedFile] = useState(null);
  const [extractionResult, setExtractionResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [activePreviewPage, setActivePreviewPage] = useState(1);
  const [showDocumentPreview, setShowDocumentPreview] = useState(false);

  // Document Type / Classification
  const [docTypeInfo, setDocTypeInfo] = useState(null);

  // RAG Indexing: 'idle' | 'indexing' | 'indexed' | 'error'
  const [indexingState, setIndexingState] = useState('idle');
  const [indexingInfo, setIndexingInfo] = useState(null);
  const [indexingError, setIndexingError] = useState('');

  // AI Agent Query: 'idle' | 'thinking' | 'success' | 'error'
  const [agentQuery, setAgentQuery] = useState('');
  const [agentState, setAgentState] = useState('idle');
  const [agentResult, setAgentResult] = useState(null);
  const [agentError, setAgentError] = useState('');

  // Demystification: 'idle' | 'demystifying' | 'success' | 'error'
  const [demystifyState, setDemystifyState] = useState('idle');
  const [demystifyProgressStep, setDemystifyProgressStep] = useState(1);
  const [demystifyFocus, setDemystifyFocus] = useState('full_document');
  const [demystifyResult, setDemystifyResult] = useState(null);
  const [demystifyError, setDemystifyError] = useState('');
  const [expandedKbSections, setExpandedKbSections] = useState({});

  // Direct Semantic Search (Collapsible Utility)
  const [searchQuery, setSearchQuery] = useState('');
  const [searchState, setSearchState] = useState('idle');
  const [searchResults, setSearchResults] = useState(null);
  const [searchError, setSearchError] = useState('');
  const [showAdvancedTools, setShowAdvancedTools] = useState(false);

  // Knowledge Base Stats & Search
  const [kbStats, setKbStats] = useState(null);
  const [kbStatsLoading, setKbStatsLoading] = useState(false);
  const [kbSearchQuery, setKbSearchQuery] = useState('');
  const [kbSearching, setKbSearching] = useState(false);
  const [kbSearchResults, setKbSearchResults] = useState(null);
  const [kbSearchError, setKbSearchError] = useState('');

  const checkLlmStatus = useCallback(async () => {
    try {
      const response = await fetch(API_URLS.LLM_STATUS);
      if (response.ok) {
        const data = await response.json();
        setLlmStatus({ ...data, checked: true });
      } else {
        setLlmStatus({ available: false, model: 'qwen3:4b', checked: true });
      }
    } catch {
      setLlmStatus({ available: false, model: 'qwen3:4b', checked: true });
    }
  }, []);

  const checkBackendHealth = useCallback(async () => {
    try {
      const response = await fetch(API_URLS.HEALTH, { method: 'GET' });
      setBackendStatus(response.ok ? 'connected' : 'disconnected');
    } catch (error) {
      console.error('Backend health check error:', error);
      setBackendStatus('disconnected');
    }
  }, []);

  const fetchKbStats = useCallback(async () => {
    setKbStatsLoading(true);
    try {
      const response = await fetch(API_URLS.KB_STATS);
      if (response.ok) {
        const data = await response.json();
        setKbStats(data);
      }
    } catch (err) {
      console.error('Failed to fetch KB stats:', err);
    } finally {
      setKbStatsLoading(false);
    }
  }, []);

  useEffect(() => {
    const refreshInitial = async () => {
      await Promise.all([checkBackendHealth(), checkLlmStatus(), fetchKbStats()]);
    };
    void refreshInitial();

    const interval = setInterval(() => {
      void checkBackendHealth();
      void checkLlmStatus();
    }, 15000);
    return () => clearInterval(interval);
  }, [checkBackendHealth, checkLlmStatus, fetchKbStats]);

  const clearDocumentDerivedState = () => {
    setExtractionResult(null);
    setIndexingState('idle');
    setIndexingInfo(null);
    setIndexingError('');
    setSearchResults(null);
    setSearchError('');
    setAgentResult(null);
    setAgentQuery('');
    setAgentState('idle');
    setAgentError('');
    setDocTypeInfo(null);
    setDemystifyState('idle');
    setDemystifyResult(null);
    setDemystifyError('');
    setExpandedKbSections({});
  };

  const handleFileSelection = (file) => {
    if (!file) return;

    if (file.size > MAX_FILE_SIZE_BYTES) {
      setUploadState('error');
      setErrorMessage('This file exceeds the 10 MB limit. Please upload a smaller legal document.');
      setSelectedFile(null);
      setExtractionResult(null);
      return;
    }

    const ext = file.name.split('.').pop().toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      setUploadState('error');
      setErrorMessage('This file type is not supported. Please upload a supported legal document (PDF, PNG, JPG, JPEG).');
      setSelectedFile(null);
      setExtractionResult(null);
      return;
    }

    setSelectedFile(file);
    setUploadState('selected');
    setErrorMessage('');
    clearDocumentDerivedState();
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelection(e.target.files[0]);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  };

  const handleUploadSubmit = async (e) => {
    if (e && e.preventDefault) e.preventDefault();
    if (!selectedFile) return;

    setUploadState('uploading');
    setErrorMessage('');

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch(API_URLS.UPLOAD, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "We couldn't process this document. Please try again.");
      }

      setExtractionResult(data);
      setUploadState('success');
      setActivePreviewPage(1);
    } catch (err) {
      console.error('Upload error:', err);
      setUploadState('error');
      setErrorMessage(err.message || "We couldn't process this document. Please make sure the backend is running.");
    }
  };

  const resetUpload = () => {
    setSelectedFile(null);
    setUploadState('idle');
    setErrorMessage('');
    setSearchQuery('');
    clearDocumentDerivedState();
  };

  const handleIndexDocument = async () => {
    if (!extractionResult?.document_id) return;

    setIndexingState('indexing');
    setIndexingError('');

    try {
      const response = await fetch(`${API_URLS.INGEST}/${extractionResult.document_id}`, {
        method: 'POST',
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || 'Document indexing failed. Please try again.');
      }

      setIndexingInfo(data);
      setIndexingState('indexed');

      try {
        const typeRes = await fetch(`${API_URLS.DOCUMENTS_BASE}/${extractionResult.document_id}/type`);
        if (typeRes.ok) {
          setDocTypeInfo(await typeRes.json());
        }
      } catch (tErr) {
        console.warn('Non-blocking document type fetch notice:', tErr);
      }
    } catch (err) {
      console.error('Indexing error:', err);
      setIndexingState('error');
      setIndexingError(err.message || 'Failed to index document in the local vector database.');
    }
  };

  const handleAgentSubmit = async (e, directQuery = null) => {
    if (e && e.preventDefault) e.preventDefault();
    const queryToSend = (directQuery !== null ? directQuery : agentQuery).trim();
    if (!queryToSend) return;

    if (directQuery !== null) {
      setAgentQuery(queryToSend);
    }

    setAgentState('thinking');
    setAgentError('');
    setAgentResult(null);

    try {
      const response = await fetch(API_URLS.AGENT_QUERY, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: queryToSend,
          document_id: extractionResult ? extractionResult.document_id : null,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "We couldn't generate an answer right now. Please try again.");
      }
      setAgentResult(data);
      setAgentState('success');
    } catch (err) {
      console.error('Agent error:', err);
      setAgentState('error');
      setAgentError(err.message || "We couldn't generate an answer right now. Please try again.");
    }
  };

  const handleDemystify = async (selectedFocus) => {
    if (!extractionResult?.document_id) return;
    const focusToUse = selectedFocus || demystifyFocus;
    setDemystifyState('demystifying');
    setDemystifyProgressStep(1);
    setDemystifyError('');
    setDemystifyResult(null);

    const t1 = setTimeout(() => setDemystifyProgressStep(2), 1200);
    const t2 = setTimeout(() => setDemystifyProgressStep(3), 2600);

    try {
      const response = await fetch(`${API_URLS.DOCUMENTS_BASE}/${extractionResult.document_id}/demystify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ focus: focusToUse }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || 'Failed to demystify document.');
      }
      setDemystifyResult(data);
      setDemystifyState('success');
      if (data.document_type) {
        setDocTypeInfo({
          document_type: data.document_type,
          confidence: data.classification_confidence || 0.0,
          detected_indicators: data.detected_indicators || [],
        });
      }
    } catch (err) {
      console.error('Demystification error:', err);
      setDemystifyState('error');
      setDemystifyError(err.message || 'Error occurred while demystifying document.');
    } finally {
      clearTimeout(t1);
      clearTimeout(t2);
    }
  };

  const handleSearchSubmit = async (e) => {
    if (e && e.preventDefault) e.preventDefault();
    if (!searchQuery.trim()) return;

    setSearchState('searching');
    setSearchError('');

    try {
      const response = await fetch(API_URLS.SEARCH, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: searchQuery.trim(),
          document_id: extractionResult ? extractionResult.document_id : null,
          top_k: 4,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || 'Search request failed.');
      }
      setSearchResults(data);
      setSearchState('success');
    } catch (err) {
      console.error('Search error:', err);
      setSearchState('error');
      setSearchError(err.message || 'Error executing semantic search.');
    }
  };

  const handleKbSearch = async (e) => {
    if (e && e.preventDefault) e.preventDefault();
    if (!kbSearchQuery.trim()) return;

    setKbSearching(true);
    setKbSearchResults(null);
    setKbSearchError('');
    try {
      const response = await fetch(API_URLS.KB_SEARCH, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: kbSearchQuery.trim(), top_k: 5 }),
      });
      const data = await response.json();
      if (response.ok) {
        setKbSearchResults(data.results || []);
      } else {
        setKbSearchError(data.detail || 'Knowledge base search failed.');
      }
    } catch (err) {
      console.error('KB search error:', err);
      setKbSearchError(err.message || 'Network error during search.');
    } finally {
      setKbSearching(false);
    }
  };

  const isOperationRunning =
    uploadState === 'uploading' ||
    indexingState === 'indexing' ||
    agentState === 'thinking' ||
    demystifyState === 'demystifying';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col font-sans selection:bg-blue-100 selection:text-blue-900">
      <Navbar
        backendStatus={backendStatus}
        llmStatus={llmStatus}
        onRefresh={() => {
          setBackendStatus('checking');
          void checkBackendHealth();
          void checkLlmStatus();
        }}
      />

      <main className="flex-grow max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        {backendStatus === 'disconnected' && (
          <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-xl text-sm flex items-start space-x-3 shadow-xs">
            <IconAlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold text-red-900">The local AI backend is unavailable.</p>
              <p className="text-xs text-red-700 mt-1 font-normal leading-relaxed">
                Please make sure the backend is running at <code className="font-mono bg-red-100/60 px-1 py-0.5 rounded text-red-900 font-semibold">http://localhost:8000</code> and Ollama is active.
              </p>
            </div>
          </div>
        )}

        <UploadSection
          uploadState={uploadState}
          selectedFile={selectedFile}
          extractionResult={extractionResult}
          errorMessage={errorMessage}
          dragActive={dragActive}
          activePreviewPage={activePreviewPage}
          showDocumentPreview={showDocumentPreview}
          docTypeInfo={docTypeInfo}
          indexingState={indexingState}
          indexingInfo={indexingInfo}
          indexingError={indexingError}
          isOperationRunning={isOperationRunning}
          onReset={resetUpload}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onFileChange={handleFileChange}
          onUploadSubmit={handleUploadSubmit}
          onIndexDocument={handleIndexDocument}
          onTogglePreview={() => setShowDocumentPreview((prev) => !prev)}
          onSelectPreviewPage={setActivePreviewPage}
        />

        <QASection
          indexingState={indexingState}
          isOperationRunning={isOperationRunning}
          agentQuery={agentQuery}
          agentState={agentState}
          agentResult={agentResult}
          agentError={agentError}
          onQueryChange={setAgentQuery}
          onSubmit={handleAgentSubmit}
        />

        <DemystifySection
          filename={extractionResult?.filename}
          indexingState={indexingState}
          isOperationRunning={isOperationRunning}
          demystifyFocus={demystifyFocus}
          demystifyState={demystifyState}
          demystifyProgressStep={demystifyProgressStep}
          demystifyResult={demystifyResult}
          demystifyError={demystifyError}
          expandedKbSections={expandedKbSections}
          onSelectFocus={(tabId) => {
            setDemystifyFocus(tabId);
            if (indexingState === 'indexed' && demystifyState === 'success') {
              void handleDemystify(tabId);
            }
          }}
          onDemystify={handleDemystify}
          onToggleKbExpanded={(idx) => setExpandedKbSections((prev) => ({ ...prev, [idx]: !prev[idx] }))}
        />

        <AdvancedToolsSection
          showAdvancedTools={showAdvancedTools}
          indexingState={indexingState}
          searchQuery={searchQuery}
          searchState={searchState}
          searchResults={searchResults}
          searchError={searchError}
          kbStats={kbStats}
          kbStatsLoading={kbStatsLoading}
          kbSearchQuery={kbSearchQuery}
          kbSearching={kbSearching}
          kbSearchResults={kbSearchResults}
          kbSearchError={kbSearchError}
          onToggleTools={() => setShowAdvancedTools((prev) => !prev)}
          onSearchQueryChange={setSearchQuery}
          onSearchSubmit={handleSearchSubmit}
          onRefreshKbStats={fetchKbStats}
          onKbSearchQueryChange={setKbSearchQuery}
          onKbSearchSubmit={handleKbSearch}
        />
      </main>

      <footer className="bg-white border-t border-slate-200 py-6 text-center text-xs text-slate-500 space-y-1">
        <p className="font-bold text-slate-800">Demystifying Legal Documents</p>
        <p className="text-slate-500 font-normal">
          Local Agentic AI Pipeline · Qwen3 4B · BGE-small · ChromaDB · LangGraph
        </p>
      </footer>
    </div>
  );
}

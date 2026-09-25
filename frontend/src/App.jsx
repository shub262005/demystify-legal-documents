import React, { useState, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  IconScale,
  IconFileText,
  IconUpload,
  IconCheck,
  IconAlertCircle,
  IconRefresh,
  IconBookOpen,
  IconLightbulb,
  IconBot,
  IconLayers,
  IconChevronDown,
  IconChevronUp,
  IconWrench,
} from './components/Icons';

const BACKEND_HEALTH_URL = 'http://localhost:8000/health';
const UPLOAD_API_URL = 'http://localhost:8000/api/documents/upload';
const INGEST_API_URL = 'http://localhost:8000/api/rag/ingest';
const SEARCH_API_URL = 'http://localhost:8000/api/rag/search';
const AGENT_API_URL = 'http://localhost:8000/api/agents/query';
const DEMYSTIFY_API_BASE_URL = 'http://localhost:8000/api/documents';
const LLM_STATUS_URL = 'http://localhost:8000/api/llm/status';
const KB_STATS_URL = 'http://localhost:8000/api/knowledge-base/stats';
const KB_SEARCH_URL = 'http://localhost:8000/api/knowledge-base/search';
const KB_INGEST_URL = 'http://localhost:8000/api/knowledge-base/ingest';

const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

const SUGGESTED_QUESTIONS = [
  { label: 'Notice Period', query: 'What is the notice period?' },
  { label: 'Obligations', query: 'What are my obligations under this agreement?' },
  { label: 'Termination', query: 'What is the termination condition?' },
  { label: 'Breach of Agreement', query: 'What happens if I breach the agreement?' },
  { label: 'Financial Terms', query: 'What are the payment and compensation terms?' },
  { label: 'Confidentiality', query: 'What information is considered confidential?' },
];

export default function App() {
  // System Status
  const [backendStatus, setBackendStatus] = useState('checking'); // 'checking' | 'connected' | 'disconnected'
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
  const [kbIngestLoading, setKbIngestLoading] = useState(false);
  const [kbIngestResult, setKbIngestResult] = useState(null);
  const [kbIngestError, setKbIngestError] = useState('');
  const [kbSearchQuery, setKbSearchQuery] = useState('');
  const [kbSearching, setKbSearching] = useState(false);
  const [kbSearchResults, setKbSearchResults] = useState(null);
  const [kbSearchError, setKbSearchError] = useState('');

  // Initial Health & Status Check
  const checkLlmStatus = async () => {
    try {
      const response = await fetch(LLM_STATUS_URL);
      if (response.ok) {
        const data = await response.json();
        setLlmStatus({ ...data, checked: true });
      } else {
        setLlmStatus({ available: false, model: 'qwen3:4b', checked: true });
      }
    } catch {
      setLlmStatus({ available: false, model: 'qwen3:4b', checked: true });
    }
  };

  const checkBackendHealth = async () => {
    setBackendStatus('checking');
    try {
      const response = await fetch(BACKEND_HEALTH_URL, { method: 'GET' });
      if (response.ok) {
        setBackendStatus('connected');
      } else {
        setBackendStatus('disconnected');
      }
    } catch (error) {
      console.error('Backend health check error:', error);
      setBackendStatus('disconnected');
    }
  };

  const fetchKbStats = async () => {
    setKbStatsLoading(true);
    try {
      const response = await fetch(KB_STATS_URL);
      if (response.ok) {
        const data = await response.json();
        setKbStats(data);
      }
    } catch (err) {
      console.error('Failed to fetch KB stats:', err);
    } finally {
      setKbStatsLoading(false);
    }
  };

  useEffect(() => {
    checkBackendHealth();
    checkLlmStatus();
    fetchKbStats();
    const interval = setInterval(() => {
      checkBackendHealth();
      checkLlmStatus();
    }, 15000);
    return () => clearInterval(interval);
  }, []);

  // Format Bytes Utility
  const formatFileSize = (bytes) => {
    if (!bytes) return '0 B';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  // Upload Handlers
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
    const allowed = ['pdf', 'png', 'jpg', 'jpeg'];
    if (!allowed.includes(ext)) {
      setUploadState('error');
      setErrorMessage('This file type is not supported. Please upload a supported legal document (PDF, PNG, JPG, JPEG).');
      setSelectedFile(null);
      setExtractionResult(null);
      return;
    }

    setSelectedFile(file);
    setUploadState('selected');
    setErrorMessage('');
    setExtractionResult(null);
    setIndexingState('idle');
    setIndexingInfo(null);
    setSearchResults(null);
    setDemystifyState('idle');
    setDemystifyResult(null);
    setDemystifyError('');
    setDocTypeInfo(null);
    setAgentResult(null);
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
      const response = await fetch(UPLOAD_API_URL, {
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
    setExtractionResult(null);
    setErrorMessage('');
    setIndexingState('idle');
    setIndexingInfo(null);
    setIndexingError('');
    setSearchResults(null);
    setSearchQuery('');
    setAgentResult(null);
    setAgentQuery('');
    setAgentState('idle');
    setAgentError('');
    setDocTypeInfo(null);
    setDemystifyState('idle');
    setDemystifyResult(null);
    setDemystifyError('');
  };

  // Indexing Handler
  const handleIndexDocument = async () => {
    if (!extractionResult || !extractionResult.document_id) return;

    setIndexingState('indexing');
    setIndexingError('');

    try {
      const response = await fetch(`${INGEST_API_URL}/${extractionResult.document_id}`, {
        method: 'POST',
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Document indexing failed. Please try again.');
      }

      setIndexingInfo(data);
      setIndexingState('indexed');

      // Fetch Document Classification metadata non-blockingly
      try {
        const typeRes = await fetch(`${DEMYSTIFY_API_BASE_URL}/${extractionResult.document_id}/type`);
        if (typeRes.ok) {
          const typeData = await typeRes.json();
          setDocTypeInfo(typeData);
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

  // Agent Query Handler (Can be called from form or suggested buttons)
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

    const payload = {
      query: queryToSend,
      document_id: extractionResult ? extractionResult.document_id : null,
    };

    try {
      const response = await fetch(AGENT_API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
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

  // Demystify Handler
  const handleDemystify = async (selectedFocus) => {
    if (!extractionResult || !extractionResult.document_id) return;
    const focusToUse = selectedFocus || demystifyFocus;
    setDemystifyState('demystifying');
    setDemystifyProgressStep(1);
    setDemystifyError('');
    setDemystifyResult(null);

    const t1 = setTimeout(() => setDemystifyProgressStep(2), 1200);
    const t2 = setTimeout(() => setDemystifyProgressStep(3), 2600);

    try {
      const response = await fetch(`${DEMYSTIFY_API_BASE_URL}/${extractionResult.document_id}/demystify`, {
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

  const toggleKbExpanded = (idx) => {
    setExpandedKbSections((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  // Search in Document Chunks
  const handleSearchSubmit = async (e) => {
    if (e && e.preventDefault) e.preventDefault();
    if (!searchQuery.trim()) return;

    setSearchState('searching');
    setSearchError('');

    const payload = {
      query: searchQuery.trim(),
      document_id: extractionResult ? extractionResult.document_id : null,
      top_k: 4,
    };

    try {
      const response = await fetch(SEARCH_API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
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

  // Knowledge Base Search
  const handleKbSearch = async (e) => {
    if (e && e.preventDefault) e.preventDefault();
    if (!kbSearchQuery.trim()) return;

    setKbSearching(true);
    setKbSearchResults(null);
    setKbSearchError('');
    try {
      const response = await fetch(KB_SEARCH_URL, {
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

  const handleKbIngest = async () => {
    setKbIngestLoading(true);
    setKbIngestResult(null);
    setKbIngestError('');
    try {
      const response = await fetch(KB_INGEST_URL, { method: 'POST' });
      const data = await response.json();
      if (response.ok) {
        setKbIngestResult(data);
        await fetchKbStats();
      } else {
        setKbIngestError(data.detail || 'Knowledge base ingestion failed.');
      }
    } catch (err) {
      console.error('KB ingestion error:', err);
      setKbIngestError(err.message || 'Network error during ingestion.');
    } finally {
      setKbIngestLoading(false);
    }
  };

  const isOperationRunning =
    uploadState === 'uploading' ||
    indexingState === 'indexing' ||
    agentState === 'thinking' ||
    demystifyState === 'demystifying';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col font-sans selection:bg-blue-100 selection:text-blue-900">
      
      {/* ── Top Navigation Bar ────────────────────────────────────────── */}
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
            {/* Local AI Status Indicator */}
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
              onClick={() => { checkBackendHealth(); checkLlmStatus(); }}
              className="p-1.5 text-slate-500 hover:text-slate-800 rounded-lg hover:bg-slate-100 transition-colors cursor-pointer border border-transparent hover:border-slate-200"
              title="Refresh status"
            >
              <IconRefresh className="w-4 h-4" />
            </button>
          </div>

        </div>
      </header>

      {/* ── Main Layout Body ─────────────────────────────────────────── */}
      <main className="flex-grow max-w-5xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">

        {/* Backend Warning Banner if offline */}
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

        {/* ── 1. Upload Legal Document Section ───────────────────────── */}
        <section className="bg-white rounded-xl p-6 sm:p-7 border border-slate-200 shadow-xs space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div>
              <h2 className="text-base sm:text-lg font-bold text-slate-900 flex items-center space-x-2 leading-snug">
                <IconFileText className="w-5 h-5 text-blue-700" />
                <span>Upload Legal Document</span>
              </h2>
              <p className="text-xs sm:text-sm text-slate-600 mt-1 leading-normal font-normal">
                Supported formats: <span className="font-semibold text-slate-700">PDF, PNG, JPG, JPEG</span> (Max 10 MB). Processed completely locally on your system.
              </p>
            </div>
            {uploadState !== 'idle' && (
              <button
                type="button"
                onClick={resetUpload}
                disabled={isOperationRunning}
                className="text-xs font-semibold text-slate-700 hover:text-slate-900 hover:bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 transition-colors self-start sm:self-auto disabled:opacity-50 cursor-pointer"
              >
                Reset / New Document
              </button>
            )}
          </div>

          {/* Drag & Drop Zone */}
          {uploadState !== 'success' && (
            <div className="space-y-4">
              <div
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                className={`border border-dashed rounded-xl p-8 sm:p-10 text-center transition-all ${
                  dragActive
                    ? 'border-blue-600 bg-blue-50/40'
                    : 'border-slate-300 hover:border-slate-400 bg-slate-50/50'
                }`}
              >
                <div className="flex flex-col items-center space-y-3">
                  <div className="w-11 h-11 rounded-lg bg-white border border-slate-200 text-slate-600 flex items-center justify-center shadow-xs">
                    <IconUpload className="w-5 h-5 text-blue-700" />
                  </div>
                  <div>
                    <label
                      htmlFor="legal-doc-upload"
                      className="cursor-pointer font-semibold text-blue-700 hover:text-blue-800 text-sm hover:underline"
                    >
                      Click to choose file
                    </label>
                    <span className="text-slate-600 text-sm font-normal"> or drag and drop here</span>
                  </div>
                  <p className="text-xs text-slate-500 font-normal">PDF, PNG, JPG, JPEG (Max 10 MB)</p>
                  <input
                    id="legal-doc-upload"
                    type="file"
                    accept=".pdf, .png, .jpg, .jpeg"
                    onChange={handleFileChange}
                    className="hidden"
                    disabled={isOperationRunning}
                  />
                </div>
              </div>

              {/* Selected File Card & Upload Trigger */}
              {selectedFile && (
                <div className="bg-slate-50 p-4 rounded-lg border border-slate-200 flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
                  <div className="flex items-center space-x-3 truncate">
                    <div className="w-8 h-8 rounded bg-white border border-slate-200 flex items-center justify-center text-slate-700 flex-shrink-0">
                      <IconFileText className="w-4 h-4 text-slate-700" />
                    </div>
                    <div className="truncate">
                      <p className="text-sm font-semibold text-slate-900 truncate" title={selectedFile.name}>
                        {selectedFile.name}
                      </p>
                      <p className="text-xs text-slate-500 font-medium">Size: {formatFileSize(selectedFile.size)}</p>
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={handleUploadSubmit}
                    disabled={uploadState === 'uploading'}
                    className="w-full sm:w-auto bg-blue-700 hover:bg-blue-800 disabled:bg-blue-400 text-white font-semibold px-5 py-2 rounded-lg text-xs sm:text-sm transition-colors shadow-xs flex items-center justify-center space-x-2 cursor-pointer disabled:cursor-not-allowed flex-shrink-0"
                  >
                    {uploadState === 'uploading' ? (
                      <>
                        <span className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></span>
                        <span>Extracting Document...</span>
                      </>
                    ) : (
                      <span>Upload &amp; Extract</span>
                    )}
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Upload Error Banner */}
          {uploadState === 'error' && errorMessage && (
            <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-xl flex items-start space-x-3 text-xs sm:text-sm">
              <IconAlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold text-red-900">Upload Issue</p>
                <p className="text-red-700 mt-1 font-normal leading-relaxed">{errorMessage}</p>
              </div>
            </div>
          )}

          {/* Empty State before upload */}
          {uploadState === 'idle' && !selectedFile && (
            <div className="text-center py-4 text-xs sm:text-sm text-slate-500 font-normal">
              Upload a legal document to begin analysis.
            </div>
          )}

          {/* ── 2. Document Information Card (Upon Success) ─────────── */}
          {uploadState === 'success' && extractionResult && (
            <div className="space-y-4 pt-2">
              <div className="bg-slate-50/70 p-5 rounded-xl border border-slate-200">
                <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                  
                  {/* Metadata items */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 flex-grow">
                    <div>
                      <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">Filename</p>
                      <p className="text-sm font-semibold text-slate-900 truncate mt-0.5" title={extractionResult.filename}>
                        {extractionResult.filename}
                      </p>
                    </div>

                    <div>
                      <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">Document Type</p>
                      <div className="mt-1">
                        {docTypeInfo && docTypeInfo.document_type && docTypeInfo.document_type !== 'other' ? (
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-xs font-semibold text-blue-800 capitalize bg-blue-50 border border-blue-200 px-2.5 py-0.5 rounded-md">
                              {docTypeInfo.document_type.replace(/_/g, ' ')}
                            </span>
                            {docTypeInfo.confidence > 0 && (
                              <span className="text-xs text-slate-600 font-medium">
                                {Math.round(docTypeInfo.confidence * 100)}% confidence
                              </span>
                            )}
                          </div>
                        ) : (
                          <span className="text-xs text-slate-800 font-semibold">Document</span>
                        )}
                      </div>
                    </div>

                    <div>
                      <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">Pages</p>
                      <p className="text-sm font-semibold text-slate-900 mt-0.5">
                        {extractionResult.pages} {extractionResult.pages === 1 ? 'Page' : 'Pages'}
                      </p>
                    </div>

                    <div>
                      <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">Status</p>
                      <div className="mt-1">
                        {indexingState === 'indexed' ? (
                          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-green-800 bg-green-50 border border-green-200 px-2.5 py-0.5 rounded-md">
                            <span className="w-1.5 h-1.5 rounded-full bg-green-600"></span>
                            <span>Ready</span>
                          </span>
                        ) : indexingState === 'indexing' ? (
                          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-blue-800 bg-blue-50 border border-blue-200 px-2.5 py-0.5 rounded-md">
                            <span className="w-3 h-3 border-2 border-blue-600 border-t-transparent rounded-full animate-spin"></span>
                            <span>Indexing...</span>
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 border border-slate-200 px-2.5 py-0.5 rounded-md">
                            <span>Extracted</span>
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Indexing Action Trigger */}
                  <div className="flex-shrink-0 pt-2 lg:pt-0">
                    {indexingState === 'idle' && (
                      <button
                        type="button"
                        onClick={handleIndexDocument}
                        disabled={isOperationRunning}
                        className="w-full sm:w-auto bg-blue-700 hover:bg-blue-800 disabled:bg-blue-400 text-white font-semibold px-4 py-2 rounded-lg text-xs sm:text-sm transition-colors shadow-xs flex items-center justify-center space-x-1.5 cursor-pointer"
                      >
                        <span>Index Document (RAG)</span>
                      </button>
                    )}

                    {indexingState === 'indexing' && (
                      <div className="flex items-center space-x-2 bg-blue-50 text-blue-800 px-4 py-2 rounded-lg border border-blue-200 text-xs font-medium">
                        <span className="w-3.5 h-3.5 border-2 border-blue-600 border-t-transparent rounded-full animate-spin"></span>
                        <span>Chunking &amp; Local Embeddings...</span>
                      </div>
                    )}

                    {indexingState === 'indexed' && (
                      <div className="flex items-center space-x-1.5 bg-green-50 text-green-800 px-3 py-1.5 rounded-lg border border-green-200 text-xs font-medium">
                        <IconCheck className="w-3.5 h-3.5 text-green-700" />
                        <span>Indexed ({indexingInfo?.chunks_created || 'all'} chunks)</span>
                      </div>
                    )}
                  </div>

                </div>

                {/* Indexing Error Notification */}
                {indexingError && (
                  <div className="mt-3 bg-red-50 text-red-800 p-3 rounded-lg border border-red-200 text-xs flex items-center space-x-2">
                    <IconAlertCircle className="w-4 h-4 text-red-600 flex-shrink-0" />
                    <span className="font-medium">{indexingError}</span>
                  </div>
                )}
              </div>

              {/* Collapsible Document Text Preview */}
              <div className="border border-slate-200 rounded-xl overflow-hidden bg-white text-xs">
                <button
                  type="button"
                  onClick={() => setShowDocumentPreview(!showDocumentPreview)}
                  className="w-full px-5 py-3 bg-slate-50 hover:bg-slate-100 flex items-center justify-between text-slate-800 font-semibold cursor-pointer border-b border-slate-200"
                >
                  <span className="flex items-center space-x-2">
                    <IconFileText className="w-4 h-4 text-slate-600" />
                    <span>Document Text Preview</span>
                    <span className="text-slate-500 font-medium">({extractionResult.pages} pages)</span>
                  </span>
                  <span className="text-slate-600 flex items-center gap-1 font-medium">
                    {showDocumentPreview ? (
                      <>
                        <span>Hide Preview</span>
                        <IconChevronUp className="w-4 h-4" />
                      </>
                    ) : (
                      <>
                        <span>View Text</span>
                        <IconChevronDown className="w-4 h-4" />
                      </>
                    )}
                  </span>
                </button>

                {showDocumentPreview && (
                  <div className="p-4 space-y-3">
                    {extractionResult.page_text && extractionResult.page_text.length > 1 && (
                      <div className="flex space-x-1.5 overflow-x-auto pb-2">
                        {extractionResult.page_text.map((pt) => (
                          <button
                            key={pt.page}
                            type="button"
                            onClick={() => setActivePreviewPage(pt.page)}
                            className={`px-3 py-1 rounded-md text-xs font-semibold cursor-pointer transition-colors ${
                              activePreviewPage === pt.page
                                ? 'bg-blue-700 text-white shadow-xs'
                                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                            }`}
                          >
                            Page {pt.page}
                          </button>
                        ))}
                      </div>
                    )}
                    <div className="max-h-60 overflow-y-auto bg-slate-50 p-4 rounded-lg font-mono text-xs text-slate-800 leading-relaxed whitespace-pre-wrap border border-slate-200">
                      {extractionResult.page_text.find((pt) => pt.page === activePreviewPage)?.text || '[No text extracted for this page]'}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>

        {/* ── 3. Suggested Questions ─────────────────────────────────── */}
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
                onClick={() => handleAgentSubmit(null, item.query)}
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

        {/* ── 4. Ask About Your Document ─────────────────────────────── */}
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

          <form onSubmit={handleAgentSubmit} className="space-y-3">
            <div className="flex flex-col sm:flex-row gap-3">
              <input
                type="text"
                value={agentQuery}
                onChange={(e) => setAgentQuery(e.target.value)}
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

          {/* Agent Error Banner */}
          {agentState === 'error' && agentError && (
            <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-xl text-xs sm:text-sm flex items-start space-x-3">
              <IconAlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold text-red-900">Query Failure</p>
                <p className="text-red-700 mt-1 font-normal leading-relaxed">{agentError}</p>
              </div>
            </div>
          )}

          {/* Empty State before asking question */}
          {agentState === 'idle' && !agentResult && (
            <div className="text-center py-4 text-xs sm:text-sm text-slate-500 font-normal">
              {indexingState === 'indexed'
                ? 'Ask a question about your uploaded document or select one of the suggested questions above.'
                : 'Upload and index a document to begin asking questions.'}
            </div>
          )}

          {/* Agent Response & Explanation Card */}
          {agentState === 'success' && agentResult && (
            <div className="space-y-5 pt-3 border-t border-slate-100">
              
              {/* Agent Badge Header */}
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

              {/* AI Explanation Box */}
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

              {/* Sources Separation Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                
                {/* 1. From Your Document */}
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

                {/* 2. Supporting Legal Knowledge */}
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

              {/* Legal Disclaimer */}
              <div className="bg-amber-50/70 border border-amber-200 text-amber-900 p-3.5 rounded-lg text-xs flex items-start space-x-2.5 leading-relaxed">
                <IconScale className="w-4 h-4 text-amber-700 flex-shrink-0 mt-0.5" />
                <p className="font-normal">
                  <strong className="font-semibold text-amber-950">Legal Disclaimer:</strong> This tool provides informational explanations of legal documents and is not a substitute for professional legal advice.
                </p>
              </div>

            </div>
          )}
        </section>

        {/* ── 5. Demystify Document Section ──────────────────────────── */}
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

            {/* Focus Filter Tabs */}
            <div className="flex items-center flex-wrap gap-1 bg-slate-100 p-1 rounded-lg">
              {[
                { id: 'full_document', label: 'Full Document' },
                { id: 'clauses', label: 'Clauses' },
                { id: 'obligations', label: 'Obligations' },
                { id: 'risks', label: 'Risks & Review' },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setDemystifyFocus(tab.id);
                    if (indexingState === 'indexed' && demystifyState === 'success') {
                      handleDemystify(tab.id);
                    }
                  }}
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

          {/* Action Trigger Banner */}
          {indexingState === 'indexed' && (
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 bg-slate-50 p-4 rounded-lg border border-slate-200">
              <div>
                <p className="text-sm font-bold text-slate-900">
                  Ready to Demystify {extractionResult?.filename}
                </p>
                <p className="text-xs sm:text-sm text-slate-600 mt-0.5 font-normal">
                  Synthesizes section summaries, extracts direct document citations, and retrieves legal knowledge-base context.
                </p>
              </div>

              <button
                type="button"
                onClick={() => handleDemystify(demystifyFocus)}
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

          {/* Multi-stage Progress Bar */}
          {demystifyState === 'demystifying' && (
            <div className="bg-slate-50 border border-slate-200 p-5 rounded-lg space-y-4">
              <div className="flex items-center space-x-3">
                <span className="w-4 h-4 border-2 border-blue-700 border-t-transparent rounded-full animate-spin"></span>
                <span className="text-sm font-semibold text-slate-900">
                  {demystifyProgressStep === 1 && "Analyzing document and identifying core sections..."}
                  {demystifyProgressStep === 2 && "Finding relevant legal references in Legal Knowledge Base..."}
                  {demystifyProgressStep >= 3 && "Preparing simplified, knowledge-grounded explanation..."}
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1">
                <div className={`p-2.5 rounded-lg border text-xs font-semibold flex items-center space-x-2 ${
                  demystifyProgressStep >= 1 ? 'bg-white border-blue-300 text-blue-900 shadow-xs' : 'bg-slate-100 border-slate-200 text-slate-500'
                }`}>
                  <span>{demystifyProgressStep > 1 ? '✓' : '1.'}</span>
                  <span>Analyzing document...</span>
                </div>
                <div className={`p-2.5 rounded-lg border text-xs font-semibold flex items-center space-x-2 ${
                  demystifyProgressStep >= 2 ? 'bg-white border-blue-300 text-blue-900 shadow-xs' : 'bg-slate-100 border-slate-200 text-slate-500'
                }`}>
                  <span>{demystifyProgressStep > 2 ? '✓' : '2.'}</span>
                  <span>Finding legal references...</span>
                </div>
                <div className={`p-2.5 rounded-lg border text-xs font-semibold flex items-center space-x-2 ${
                  demystifyProgressStep >= 3 ? 'bg-white border-blue-300 text-blue-900 shadow-xs' : 'bg-slate-100 border-slate-200 text-slate-500'
                }`}>
                  <span>3.</span>
                  <span>Preparing explanation...</span>
                </div>
              </div>
            </div>
          )}

          {/* Demystify Error */}
          {demystifyState === 'error' && demystifyError && (
            <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-xl text-xs sm:text-sm flex items-start space-x-3">
              <IconAlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold text-red-900">Demystification Error</p>
                <p className="text-red-700 mt-1 font-normal leading-relaxed">{demystifyError}</p>
              </div>
            </div>
          )}

          {/* Empty state before demystification */}
          {demystifyState === 'idle' && !demystifyResult && indexingState !== 'indexed' && (
            <div className="text-center py-4 text-xs sm:text-sm text-slate-500 font-normal">
              Upload and index a document to generate a detailed explanation.
            </div>
          )}

          {/* Demystification Results Cards */}
          {demystifyState === 'success' && demystifyResult && (
            <div className="space-y-6 pt-2">
              
              {/* Executive Overview Card */}
              <div className="bg-slate-50/50 rounded-lg border border-slate-200 p-5 space-y-3 shadow-xs">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-200 pb-3">
                  <div>
                    <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-1.5">
                      <IconFileText className="w-4 h-4 text-blue-700" />
                      <span>Executive Summary</span>
                    </h3>
                    <p className="text-xs text-slate-600 font-medium">
                      Overview for <strong className="text-slate-800">{extractionResult?.filename}</strong>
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

              {/* Section Breakdown List */}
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
                      {/* Section Title Header */}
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

                      {/* Section Content */}
                      <div className="p-5 space-y-4">
                        <div className="text-sm text-slate-800 leading-relaxed font-normal prose prose-sm prose-slate max-w-none prose-strong:font-semibold prose-strong:text-slate-900 prose-p:my-1.5 prose-p:text-slate-800 prose-p:leading-relaxed prose-li:text-slate-800 prose-li:my-0.5 prose-ol:my-1.5 prose-ul:my-1.5 prose-ol:pl-4 prose-ul:pl-4">
                          <ReactMarkdown>{section.explanation}</ReactMarkdown>
                        </div>

                        {/* Citations Footer */}
                        <div className="pt-3 border-t border-slate-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
                          {/* Document Citations */}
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

                          {/* Knowledge Base Reference Toggle */}
                          {section.knowledge_sources && section.knowledge_sources.length > 0 && (
                            <button
                              type="button"
                              onClick={() => toggleKbExpanded(idx)}
                              className="text-blue-700 hover:text-blue-800 font-semibold inline-flex items-center space-x-1.5 cursor-pointer self-start sm:self-auto text-xs"
                            >
                              <IconBookOpen className="w-3.5 h-3.5 text-blue-700" />
                              <span>Supporting Legal Knowledge ({section.knowledge_sources.length})</span>
                              {isKbExpanded ? (
                                <IconChevronUp className="w-3.5 h-3.5" />
                              ) : (
                                <IconChevronDown className="w-3.5 h-3.5" />
                              )}
                            </button>
                          )}
                        </div>

                        {/* Expandable Supporting Legal Knowledge Drawer */}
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

              {/* Informational Legal Safety Notice */}
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3.5 text-xs text-slate-700 flex items-start space-x-2.5 leading-relaxed">
                <IconScale className="w-4 h-4 text-slate-600 flex-shrink-0 mt-0.5" />
                <p className="font-normal">
                  <strong className="font-semibold text-slate-900">Legal Disclaimer:</strong> This tool provides informational explanations of legal documents and is not a substitute for professional legal advice.
                </p>
              </div>

            </div>
          )}
        </section>

        {/* ── 6. Advanced Tools & Knowledge Base Explorer (Collapsible) ─ */}
        <section className="bg-white rounded-xl border border-slate-200 shadow-xs overflow-hidden">
          <button
            type="button"
            onClick={() => setShowAdvancedTools(!showAdvancedTools)}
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
              
              {/* Direct Document Chunk Search */}
              <div className="space-y-4">
                <h4 className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
                  Direct Document Vector Search
                </h4>
                <form onSubmit={handleSearchSubmit} className="flex flex-col sm:flex-row gap-3">
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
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

              {/* Knowledge Base Stats & Search */}
              <div className="space-y-4 pt-4 border-t border-slate-100">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
                    Statutory Knowledge Base ({kbStats?.chunk_count || 10107} Chunks)
                  </h4>
                  <button
                    type="button"
                    onClick={fetchKbStats}
                    className="text-xs font-semibold text-blue-700 hover:underline cursor-pointer"
                  >
                    Refresh Stats
                  </button>
                </div>

                <form onSubmit={handleKbSearch} className="flex flex-col sm:flex-row gap-3">
                  <input
                    type="text"
                    value={kbSearchQuery}
                    onChange={(e) => setKbSearchQuery(e.target.value)}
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

      </main>

      {/* ── Footer ──────────────────────────────────────────────────── */}
      <footer className="bg-white border-t border-slate-200 py-6 text-center text-xs text-slate-500 space-y-1">
        <p className="font-bold text-slate-800">Demystifying Legal Documents</p>
        <p className="text-slate-500 font-normal">
          Local Agentic AI Pipeline · Qwen3 4B · BGE-small · ChromaDB · LangGraph
        </p>
      </footer>

    </div>
  );
}

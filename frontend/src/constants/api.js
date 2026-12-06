const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export const API_URLS = {
  HEALTH: `${API_BASE_URL}/health`,
  UPLOAD: `${API_BASE_URL}/api/documents/upload`,
  INGEST: `${API_BASE_URL}/api/rag/ingest`,
  SEARCH: `${API_BASE_URL}/api/rag/search`,
  AGENT_QUERY: `${API_BASE_URL}/api/agents/query`,
  DOCUMENTS_BASE: `${API_BASE_URL}/api/documents`,
  LLM_STATUS: `${API_BASE_URL}/api/llm/status`,
  KB_STATS: `${API_BASE_URL}/api/knowledge-base/stats`,
  KB_SEARCH: `${API_BASE_URL}/api/knowledge-base/search`,
};

export const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB
export const ALLOWED_EXTENSIONS = ['pdf', 'png', 'jpg', 'jpeg'];

export const SUGGESTED_QUESTIONS = [
  { label: 'Notice Period', query: 'What is the notice period?' },
  { label: 'Obligations', query: 'What are my obligations under this agreement?' },
  { label: 'Termination', query: 'What is the termination condition?' },
  { label: 'Breach of Agreement', query: 'What happens if I breach the agreement?' },
  { label: 'Financial Terms', query: 'What are the payment and compensation terms?' },
  { label: 'Confidentiality', query: 'What information is considered confidential?' },
];

export const DEMYSTIFY_TABS = [
  { id: 'full_document', label: 'Full Document' },
  { id: 'clauses', label: 'Clauses' },
  { id: 'obligations', label: 'Obligations' },
  { id: 'risks', label: 'Risks & Review' },
];

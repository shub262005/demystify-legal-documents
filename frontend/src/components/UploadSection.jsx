import React from 'react';
import {
  IconAlertCircle,
  IconCheck,
  IconChevronDown,
  IconChevronUp,
  IconFileText,
  IconUpload,
} from './Icons';

function formatFileSize(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function UploadSection({
  uploadState,
  selectedFile,
  extractionResult,
  errorMessage,
  dragActive,
  activePreviewPage,
  showDocumentPreview,
  docTypeInfo,
  indexingState,
  indexingInfo,
  indexingError,
  isOperationRunning,
  onReset,
  onDragOver,
  onDragLeave,
  onDrop,
  onFileChange,
  onUploadSubmit,
  onIndexDocument,
  onTogglePreview,
  onSelectPreviewPage,
}) {
  return (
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
            onClick={onReset}
            disabled={isOperationRunning}
            className="text-xs font-semibold text-slate-700 hover:text-slate-900 hover:bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 transition-colors self-start sm:self-auto disabled:opacity-50 cursor-pointer"
          >
            Reset / New Document
          </button>
        )}
      </div>

      {uploadState !== 'success' && (
        <div className="space-y-4">
          <div
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
            onDrop={onDrop}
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
                onChange={onFileChange}
                className="hidden"
                disabled={isOperationRunning}
              />
            </div>
          </div>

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
                onClick={onUploadSubmit}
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

      {uploadState === 'error' && errorMessage && (
        <div className="bg-red-50 border border-red-200 text-red-800 p-4 rounded-xl flex items-start space-x-3 text-xs sm:text-sm">
          <IconAlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-red-900">Upload Issue</p>
            <p className="text-red-700 mt-1 font-normal leading-relaxed">{errorMessage}</p>
          </div>
        </div>
      )}

      {uploadState === 'idle' && !selectedFile && (
        <div className="text-center py-4 text-xs sm:text-sm text-slate-500 font-normal">
          Upload a legal document to begin analysis.
        </div>
      )}

      {uploadState === 'success' && extractionResult && (
        <div className="space-y-4 pt-2">
          <div className="bg-slate-50/70 p-5 rounded-xl border border-slate-200">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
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

              <div className="flex-shrink-0 pt-2 lg:pt-0">
                {indexingState === 'idle' && (
                  <button
                    type="button"
                    onClick={onIndexDocument}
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

            {indexingError && (
              <div className="mt-3 bg-red-50 text-red-800 p-3 rounded-lg border border-red-200 text-xs flex items-center space-x-2">
                <IconAlertCircle className="w-4 h-4 text-red-600 flex-shrink-0" />
                <span className="font-medium">{indexingError}</span>
              </div>
            )}
          </div>

          <div className="border border-slate-200 rounded-xl overflow-hidden bg-white text-xs">
            <button
              type="button"
              onClick={onTogglePreview}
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
                        onClick={() => onSelectPreviewPage(pt.page)}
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
  );
}

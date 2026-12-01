'use client';

import { useEffect, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';

type CsvOverview = { rows: number; columns: number };
type ModelStatus = 'checking' | 'connected' | 'disconnected';
type AnalysisState = 'idle' | 'running' | 'complete' | 'error';
type Prediction = {
  row: number;
  text: string;
  label: string;
  top_candidate: string;
  confidence: number;
  scores?: Record<string, number>;
  expected_label?: string;
  influential_phrases: { phrase: string; contribution: number }[];
};
type PredictionResults = { total: number; summary: Record<string, number>; predictions: Prediction[] };
type CustomPrediction = Prediction & { top_candidate: string; scores?: Record<string, number>; notice?: string };
type KeyFeature = { phrase: string; weight: number };

const isStaticPages = process.env.NEXT_PUBLIC_STATIC_EXPORT === 'true';
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? '';
const predictUrl = `${basePath}/api/predict`;
const trainingSampleUrl = isStaticPages
  ? `${basePath}/samples/sample.csv`
  : `${basePath}/api/sample-data`;
const balancedSampleUrl = isStaticPages
  ? `${basePath}/samples/manipulation-sample.csv`
  : `${basePath}/api/sample-data?example=balanced`;

function countCsvRecords(contents: string): CsvOverview {
  let quoted = false;
  let rows = 0;
  let columns = 0;
  let firstRecord = true;

  for (let index = 0; index < contents.length; index += 1) {
    const character = contents[index];
    if (character === '"') {
      if (quoted && contents[index + 1] === '"') index += 1;
      else quoted = !quoted;
    } else if (character === ',' && firstRecord && !quoted) {
      columns += 1;
    } else if (character === '\n' && !quoted) {
      if (firstRecord) {
        columns += 1;
        firstRecord = false;
      } else if (contents.slice(0, index).trim()) {
        rows += 1;
      }
    }
  }

  if (firstRecord && contents.trim()) columns += 1;
  if (!contents.endsWith('\n') && !quoted && !firstRecord) rows += 1;
  return { rows, columns };
}

function formatFileSize(bytes: number) {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function Home() {
  const fileInput = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [overview, setOverview] = useState<CsvOverview | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus>(isStaticPages ? 'disconnected' : 'checking');
  const [analysisState, setAnalysisState] = useState<AnalysisState>('idle');
  const [message, setMessage] = useState('');
  const [results, setResults] = useState<PredictionResults | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [customText, setCustomText] = useState('');
  const [customState, setCustomState] = useState<AnalysisState>('idle');
  const [customMessage, setCustomMessage] = useState('');
  const [customPrediction, setCustomPrediction] = useState<CustomPrediction | null>(null);
  const [keyFeatures, setKeyFeatures] = useState<Record<string, KeyFeature[]>>({});

  useEffect(() => {
    if (isStaticPages) return;

    fetch(predictUrl)
      .then((response) => response.json())
      .then((data: { configured?: boolean; keyFeatures?: Record<string, KeyFeature[]> }) => {
        setModelStatus(data.configured ? 'connected' : 'disconnected');
        if (data.keyFeatures) setKeyFeatures(data.keyFeatures);
      })
      .catch(() => setModelStatus('disconnected'));
  }, []);

  async function selectFile(selectedFile: File | undefined) {
    if (!selectedFile) return;
    if (!selectedFile.name.toLowerCase().endsWith('.csv')) {
      setAnalysisState('error');
      setMessage('Choose a CSV file to continue.');
      return;
    }
    if (selectedFile.size > 25 * 1024 * 1024) {
      setAnalysisState('error');
      setMessage('This file is larger than the 25 MB upload limit.');
      return;
    }

    setFile(selectedFile);
    setOverview(countCsvRecords(await selectedFile.text()));
    setAnalysisState('idle');
    setMessage('');
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    void selectFile(event.target.files?.[0]);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    void selectFile(event.dataTransfer.files[0]);
  }

  async function loadSample(url = trainingSampleUrl, filename = 'manipulation-synthetic.csv') {
    const response = await fetch(url);
    const sample = new File([await response.blob()], filename, { type: 'text/csv' });
    await selectFile(sample);
  }

  async function analyzeCustomText() {
    if (!customText.trim() || modelStatus !== 'connected') return;
    setCustomState('running');
    setCustomMessage('');
    setCustomPrediction(null);

    try {
      const response = await fetch(predictUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: customText, threshold: 0.25 }),
      });
      const data = await response.json() as CustomPrediction & { error?: string };
      if (!response.ok) throw new Error(data.error || 'The custom phrase could not be analyzed.');
      setCustomPrediction(data);
      setCustomState('complete');
    } catch (error) {
      setCustomMessage(error instanceof Error ? error.message : 'The custom phrase could not be analyzed.');
      setCustomState('error');
    }
  }

  async function analyzeFile() {
    if (!file || modelStatus !== 'connected') return;
    setAnalysisState('running');
    setMessage('');
    setResults(null);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(predictUrl, { method: 'POST', body: formData });
      const responseText = await response.text();
      let responseData: unknown = responseText;
      try {
        responseData = JSON.parse(responseText);
      } catch {
        // Keep plain-text model responses readable.
      }
      if (!response.ok) {
        const errorMessage = typeof responseData === 'object' && responseData !== null && 'error' in responseData
          ? String(responseData.error)
          : responseText || 'The model service returned an error.';
        throw new Error(errorMessage);
      }
      if (typeof responseData === 'object' && responseData !== null && 'predictions' in responseData) {
        setResults(responseData as PredictionResults);
      } else {
        setMessage(typeof responseData === 'string' ? responseData : JSON.stringify(responseData, null, 2));
      }
      setAnalysisState('complete');
    } catch (error) {
      setResults(null);
      setMessage(error instanceof Error ? error.message : 'The analysis could not be completed.');
      setAnalysisState('error');
    }
  }

  const statusLabel = {
    checking: 'Checking model',
    connected: 'Model connected',
    disconnected: 'Model not connected',
  }[modelStatus];

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="Signal home">
          <span className="brand-mark" aria-hidden="true"><span /><span /><span /></span>
          <span>signal<span className="brand-period">.</span></span>
        </a>
        <div className={`model-status model-status-${modelStatus}`} role="status">
          <span className="status-dot" />{statusLabel}
        </div>
      </header>

      <section className="hero-band" aria-labelledby="hero-title">
        <div className="hero-inner">
          <div className="intro">
            <div className="eyebrow"><span className="eyebrow-line" /> CONVERSATION ANALYSIS</div>
            <h1 id="hero-title">Find the <em>signal.</em></h1>
            <p>Conversation patterns, made visible.</p>
          </div>
          <div className="signal-art" aria-hidden="true">
            <div className="signal-art-label"><span>LIVE TRACE</span><span>01 / 03</span></div>
            <div className="signal-bars">
              <i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i />
            </div>
            <div className="signal-art-footer"><span>LANGUAGE PATTERNS</span><span className="signal-art-live"><span /> READY</span></div>
          </div>
        </div>
      </section>

      <div className="workspace" id="top">

        <section className="workbench" aria-label="Conversation analysis workspace">
          <div className="upload-column">
            <div className="section-heading">
              <div><h2>Dataset</h2></div>
              <span className="file-type">CSV · 25 MB MAX</span>
            </div>
            <div
              className={`dropzone${isDragging ? ' dropzone-active' : ''}${file ? ' dropzone-loaded' : ''}`}
              onDragEnter={(event) => { event.preventDefault(); setIsDragging(true); }}
              onDragOver={(event) => event.preventDefault()}
              onDragLeave={(event) => {
                if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setIsDragging(false);
              }}
              onDrop={handleDrop}
            >
              <input ref={fileInput} className="visually-hidden" type="file" accept=".csv,text/csv" onChange={handleFileChange} aria-label="Choose a CSV file" />
              {file ? (
                <>
                  <div className="file-badge" aria-hidden="true">CSV</div>
                  <div className="file-details">
                    <strong>{file.name}</strong>
                    <span>{formatFileSize(file.size)}{overview ? ` · ${overview.rows.toLocaleString()} records · ${overview.columns} columns` : ''}</span>
                  </div>
                  <button className="icon-button" type="button" onClick={() => fileInput.current?.click()} aria-label="Replace selected file" title="Replace file">
                    <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v12M4 10h12" /></svg>
                  </button>
                </>
              ) : (
                <>
                  <div className="upload-icon" aria-hidden="true"><svg viewBox="0 0 28 28"><path d="M14 19V5m0 0L8.5 10.5M14 5l5.5 5.5M5 17v5h18v-5" /></svg></div>
                  <div className="drop-copy">
                    <strong>Drop a CSV here</strong>
                    <span>or <button className="text-button" type="button" onClick={() => fileInput.current?.click()}>browse files</button></span>
                  </div>
                </>
              )}
            </div>
            {analysisState === 'error' && <p className="inline-error" role="alert">{message}</p>}
            <div className="run-row">
              <button className="analyze-button" type="button" onClick={analyzeFile} disabled={!file || modelStatus !== 'connected' || analysisState === 'running'}>
                {analysisState === 'running' ? 'Analyzing…' : 'Analyze data'}
                {analysisState !== 'running' && <span aria-hidden="true">↗</span>}
              </button>
            </div>

            <section className="custom-input-panel" aria-labelledby="custom-input-title">
              <div className="section-heading custom-input-heading">
                <div><h2 id="custom-input-title">Custom phrase</h2></div>
                <span className="file-type">TEXT · 10,000 CHARACTERS</span>
              </div>
              <label className="custom-input-label" htmlFor="custom-phrase">Enter a phrase or short conversation</label>
              <textarea
                id="custom-phrase"
                className="custom-phrase-input"
                value={customText}
                onChange={(event) => setCustomText(event.target.value)}
                maxLength={10_000}
                placeholder="Example: That never happened; you're imagining the whole conversation."
                rows={4}
              />
              <div className="custom-input-actions">
                <span className="character-count">{customText.length.toLocaleString()} / 10,000 characters</span>
                <button
                  className="custom-analyze-button"
                  type="button"
                  onClick={analyzeCustomText}
                  disabled={!customText.trim() || modelStatus !== 'connected' || customState === 'running'}
                >
                  {customState === 'running' ? 'Analyzing…' : 'Analyze phrase'}
                  {customState !== 'running' && <span aria-hidden="true">↗</span>}
                </button>
              </div>
              {customState === 'error' && <p className="inline-error" role="alert">{customMessage}</p>}
              {customState === 'complete' && customPrediction && (
                <div className="custom-result" aria-live="polite">
                  <div className="prediction-topline">
                    <div className="prediction-pattern">
                      <span className="prediction-meta-label">Predicted pattern</span>
                      <span className={`prediction-label prediction-label-${customPrediction.label}`}>{customPrediction.label.replaceAll('_', ' ')}</span>
                    </div>
                    <div className="prediction-confidence" aria-label={`Top candidate score: ${Math.round(customPrediction.confidence * 100)} percent`}>
                      <span className="prediction-meta-label">Top candidate score</span>
                      <strong>{Math.round(customPrediction.confidence * 100)}%</strong>
                      <span className="confidence-caption">{customPrediction.top_candidate.replaceAll('_', ' ')}</span>
                    </div>
                  </div>
                  {customPrediction.influential_phrases.length > 0 && (
                    <div className="influential-phrases">
                      <span className="conversation-label">Influential phrases</span>
                      <div className="phrase-list">{customPrediction.influential_phrases.map(({ phrase }) => <span key={phrase}>{phrase}</span>)}</div>
                    </div>
                  )}
                  {customPrediction.scores && (
                    <details className="score-details">
                      <summary>View all model scores</summary>
                      <div className="score-list" aria-label="All pattern scores">
                        {Object.entries(customPrediction.scores)
                          .sort(([, left], [, right]) => right - left)
                          .map(([label, score]) => (
                            <div className="score-row" key={label}>
                              <span>{label.replaceAll('_', ' ')}</span>
                              <strong>{Math.round(score * 100)}%</strong>
                            </div>
                          ))}
                      </div>
                    </details>
                  )}
                  <p className="custom-result-disclaimer">The percentage is a model score, not a probability of intent or harm.</p>
                </div>
              )}
            </section>

            {analysisState === 'complete' && results && (
              <section className="result-panel" aria-live="polite">
                <div className="result-heading"><span className="result-check">✓</span><h3>{results.total} conversations analyzed</h3></div>
                <h4 className="result-subheading">Predicted pattern counts</h4>
                <div className="result-summary">
                  {Object.entries(results.summary).map(([label, count]) => (
                    <span className="summary-chip" key={label}>
                      <strong>{count}</strong> {label.replaceAll('_', ' ')}
                      <span className="summary-chip-unit">{count === 1 ? 'prediction' : 'predictions'}</span>
                    </span>
                  ))}
                </div>
                <h4 className="result-subheading">Row-by-row predictions</h4>
                <div className="prediction-list">
                  {results.predictions.map((prediction) => (
                    <article className="prediction-row" key={prediction.row}>
                      <div className="prediction-topline">
                        <div className="prediction-pattern">
                          <span className="prediction-meta-label">Predicted pattern</span>
                          <span className={`prediction-label prediction-label-${prediction.label}`}>{prediction.label.replaceAll('_', ' ')}</span>
                        </div>
                        <div className="prediction-confidence" aria-label={`Top candidate score: ${Math.round(prediction.confidence * 100)} percent`}>
                          <span className="prediction-meta-label">Top candidate score</span>
                          <strong>{Math.round(prediction.confidence * 100)}%</strong>
                          <span className="confidence-caption">{prediction.top_candidate.replaceAll('_', ' ')}</span>
                        </div>
                      </div>
                      <span className="conversation-label">Conversation text</span>
                      <p>{prediction.text}</p>
                      {prediction.expected_label && <span className="expected-label">Provided sample label: {prediction.expected_label.replaceAll('_', ' ')}</span>}
                      {prediction.influential_phrases.length > 0 && (
                        <div className="influential-phrases">
                          <span className="conversation-label">Influential phrases</span>
                          <div className="phrase-list">{prediction.influential_phrases.map(({ phrase }) => <span key={phrase}>{phrase}</span>)}</div>
                        </div>
                      )}
                      {prediction.scores && (
                        <details className="score-details">
                          <summary>View all model scores</summary>
                          <div className="score-list" aria-label="All pattern scores">
                            {Object.entries(prediction.scores)
                              .sort(([, left], [, right]) => right - left)
                              .map(([label, score]) => (
                                <div className="score-row" key={label}>
                                  <span>{label.replaceAll('_', ' ')}</span>
                                  <strong>{Math.round(score * 100)}%</strong>
                                </div>
                              ))}
                          </div>
                        </details>
                      )}
                    </article>
                  ))}
                </div>
                <p className="result-disclaimer">Synthetic demonstration model. The percentage is the model&apos;s strongest class score, not a probability of intent or harm. Predictions are language-pattern signals, not conclusions about intent.</p>
              </section>
            )}
            {analysisState === 'complete' && !results && (
              <section className="result-panel" aria-live="polite">
                <div className="result-heading"><span className="result-check">✓</span><h3>Analysis complete</h3></div>
                <pre>{message}</pre>
              </section>
            )}
          </div>

          <aside className="sample-column" aria-labelledby="sample-title">
            <div className="section-heading"><div><h2 id="sample-title">Sample data</h2></div><span className="sample-count">240 RECORDS</span></div>
            <div className="sample-list">
              <div className="sample-file">
                <div className="sample-file-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M6 3.75h8l4 4v12.5H6zM14 4v4h4M9 12h6M9 15h6" /></svg></div>
                <div className="sample-file-copy"><strong>Training dataset</strong><span>240 labeled rows · 6 patterns</span></div>
                <a className="download-link" href={trainingSampleUrl} download aria-label="Download 240-row training dataset" title="Download training dataset">
                  <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 3v10m0 0 4-4m-4 4L6 9M4 15v2h12v-2" /></svg>
                </a>
              </div>
              <button className="sample-button" type="button" onClick={() => loadSample(trainingSampleUrl, 'manipulation-synthetic.csv')}>Load training dataset <span aria-hidden="true">→</span></button>

              <div className="sample-file">
                <div className="sample-file-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M6 3.75h8l4 4v12.5H6zM14 4v4h4M9 12h6M9 15h6" /></svg></div>
                <div className="sample-file-copy"><strong>Balanced example file</strong><span>48 labeled rows · 8 per pattern</span></div>
                <a className="download-link" href={balancedSampleUrl} download aria-label="Download 48-row balanced example" title="Download balanced example">
                  <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 3v10m0 0 4-4m-4 4L6 9M4 15v2h12v-2" /></svg>
                </a>
              </div>
              <button className="sample-button" type="button" onClick={() => loadSample(balancedSampleUrl, 'manipulation-sample.csv')}>Load balanced example <span aria-hidden="true">→</span></button>
            </div>
          </aside>
        </section>

        {modelStatus === 'disconnected' && (
          <div className="connection-note" role="status">
            <span className="connection-icon" aria-hidden="true">!</span>
            <p><strong>Model not connected</strong><span>{isStaticPages ? ' · GitHub Pages serves a static demo and cannot run the Python prediction service.' : ' · Start the Next.js app with its Python model service to enable analysis.'}</span></p>
          </div>
        )}

        <details className="model-details">
          <summary>View model statistics and key features</summary>
          <div className="model-details-content">
            <section className="model-stats-section" aria-labelledby="model-stats-title">
              <h3 id="model-stats-title">Model performance</h3>
              <p className="model-details-note">Fixed 60-row holdout evaluation from the 240-row synthetic dataset.</p>
              <div className="model-stat-grid">
                <div><strong>70%</strong><span>Holdout accuracy</span></div>
                <div><strong>69.1%</strong><span>Holdout macro F1</span></div>
                <div><strong>74.08%</strong><span>Repeated-CV accuracy</span></div>
                <div><strong>73.67%</strong><span>Repeated-CV macro F1</span></div>
              </div>
              <p className="model-details-note">Repeated cross-validation used 5 folds × 5 repeats. These results are demonstration metrics, not evidence of real-world clinical or safety validity.</p>
            </section>

            <section className="prediction-features-section" aria-labelledby="prediction-features-title">
              <h3 id="prediction-features-title">Top key features by prediction label</h3>
              {Object.entries(keyFeatures).length > 0 ? (
                Object.entries(keyFeatures).map(([label, features]) => (
                  <div className="key-feature-row" key={label}>
                    <span className="key-feature-number">{label.replaceAll('_', ' ')}</span>
                    <div>
                      <strong>Strongly associated words / word pairs</strong>
                      <p>{features.map(({ phrase }) => phrase).join(' · ')}</p>
                    </div>
                  </div>
                ))
              ) : (
                <p className="model-details-note">Model key features are unavailable until the local model is connected.</p>
              )}
              <p className="model-details-note">These are the model-wide TF-IDF words and word pairs with the largest positive coefficients for each label. They show learned associations, not proof of speaker intent or causation.</p>
            </section>
          </div>
        </details>

        <footer className="page-footer">
          <div className="footer-brand">
            <span>Signal <span className="footer-divider">/</span> Conversation analysis</span>
            <span>For research use</span>
          </div>
          <p className="footer-disclaimer">
            Disclaimer: This synthetic demonstration predicts language patterns, not intent, truth, or psychological state.
            It is not professional, clinical, legal, or safety advice and should not be used to diagnose or judge a person.
          </p>
        </footer>
      </div>
    </main>
  );
}

import React, { useState, useEffect } from 'react';
import { Sparkles, Activity } from 'lucide-react';
import Header from './components/Header';
import UploadZone from './components/UploadZone';
import PreviewSection from './components/PreviewSection';
import LocalizationView from './components/LocalizationView';
import ExplainableCard from './components/ExplainableCard';
import AdaptiveStatus from './components/AdaptiveStatus';
import PipelineSpecs from './components/PipelineSpecs';

const API_BASE = 'http://127.0.0.1:8000';

function dataURLtoFile(dataurl, filename) {
  if (!dataurl) return null;
  const arr = dataurl.split(',');
  const mime = arr[0].match(/:(.*?);/)?.[1] || 'image/png';
  const bstr = atob(arr[1]);
  let n = bstr.length;
  const u8arr = new Uint8Array(n);
  while (n--) {
    u8arr[n] = bstr.charCodeAt(n);
  }
  return new File([u8arr], filename || 'sample.png', { type: mime });
}

export default function App() {
  const [activeTab, setActiveTab] = useState('inspector');
  const [selectedProduct, setSelectedProduct] = useState('Bottle');
  const [samples, setSamples] = useState([]);
  const [activeFileName, setActiveFileName] = useState('');
  const [selectedSample, setSelectedSample] = useState(null);
  const [uploadedFile, setUploadedFile] = useState(null);
  const [previewImage, setPreviewImage] = useState(null);

  const [threshold, setThreshold] = useState(0.58);
  const [showRoi, setShowRoi] = useState(true);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);

  const [systemStatus, setSystemStatus] = useState(null);
  const [adaptiveData, setAdaptiveData] = useState(null);
  const [prevPrototypes, setPrevPrototypes] = useState(1500);

  // Load backend telemetry & sample presets
  useEffect(() => {
    fetchSystemStatus();
    fetchAdaptiveData();
    fetchSamples();
  }, []);

  const fetchSystemStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/status`);
      if (res.ok) {
        const data = await res.json();
        setSystemStatus(data);
        if (data.models?.calibrated_threshold) {
          setThreshold(Number(data.models.calibrated_threshold));
        }
      }
    } catch (err) {
      console.warn('Backend connection pending:', err);
    }
  };

  const fetchAdaptiveData = async () => {
    try {
      const statusRes = await fetch(`${API_BASE}/adaptive/status`);
      const historyRes = await fetch(`${API_BASE}/database/adaptive-updates?limit=50`);

      if (!statusRes.ok || !historyRes.ok) {
        throw new Error('Adaptive telemetry fetch failed');
      }

      const statusData = await statusRes.json();
      const historyData = await historyRes.json();

      const updates = Array.isArray(historyData.updates) ? historyData.updates : [];
      const latestUpdate = updates.length > 0 ? updates[0] : null;

      const basePrototypes = Number(statusData.base_prototypes ?? 1500);
      const adaptivePrototypes = Number(
        latestUpdate?.prototypes_total ?? statusData.adaptive_prototypes ?? basePrototypes
      );
      const prototypesAdded = Math.max(adaptivePrototypes - basePrototypes, 0);
      const driftIndex = Number(latestUpdate?.drift_index ?? statusData.drift_index ?? 0);
      const driftThreshold = Number(statusData.drift_threshold ?? 0.15);
      const onlineUpdates = Number(historyData.count ?? statusData.online_updates_count ?? updates.length);

      const normalized = {
        drift_index: driftIndex,
        drift_threshold: driftThreshold,
        base_prototypes: basePrototypes,
        adaptive_prototypes: adaptivePrototypes,
        prototypes_added: prototypesAdded,
        online_updates_count: onlineUpdates,
        adaptation_history: updates,
        is_drift_normal: driftIndex < driftThreshold,
        memory_status: latestUpdate?.status ?? statusData.memory_status ?? 'Nominal Adaptation'
      };

      setAdaptiveData(normalized);
    } catch (err) {
      console.error('Adaptive status fetch failed:', err);
    }
  };

  const fetchSamples = async () => {
    try {
      const res = await fetch(`${API_BASE}/samples`);
      if (res.ok) {
        const data = await res.json();
        setSamples(data);
      }
    } catch (err) {
      console.warn('Samples fetch error:', err);
    }
  };

  const handleSelectSample = (sample) => {
    setSelectedSample(sample);
    setUploadedFile(null);
    setActiveFileName(sample.name);
    setPreviewImage(sample.thumbnail);
    setResult(null);
    setErrorMsg(null);
  };

  const handleFileUpload = (file) => {
    setSelectedSample(null);
    setUploadedFile(file);
    setActiveFileName(file.name);
    setPreviewImage(URL.createObjectURL(file));
    setResult(null);
    setErrorMsg(null);
  };

  const handleAnalyze = async () => {
    let fileToSend = uploadedFile;
    if (!fileToSend && selectedSample && selectedSample.thumbnail) {
      fileToSend = dataURLtoFile(selectedSample.thumbnail, selectedSample.id || 'sample.png');
    }

    if (!fileToSend && samples.length > 0) {
      const fallback = samples[0];
      setSelectedSample(fallback);
      setActiveFileName(fallback.name);
      setPreviewImage(fallback.thumbnail);
      fileToSend = dataURLtoFile(fallback.thumbnail, fallback.id || 'sample.png');
    }

    if (!fileToSend) {
      setErrorMsg('Please select or upload an inspection image first.');
      return;
    }

    setIsLoading(true);
    setErrorMsg(null);

    // Save previous count for transition comparison
    const oldPrototypes = adaptiveData?.adaptive_prototypes || 1500;
    setPrevPrototypes(oldPrototypes);

    try {
      const formData = new FormData();
      formData.append('file', fileToSend);
      formData.append('product', selectedProduct);
      formData.append('threshold', threshold);

      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        throw new Error(`Inference returned HTTP ${res.status}`);
      }

      const data = await res.json();
      setResult(data);

      if (data.images && data.images.original) {
        setPreviewImage(data.images.original);
      }

      // Re-query database updates to observe changes in SQLite
      await fetchAdaptiveData();
    } catch (err) {
      console.error('Analysis error:', err);
      setErrorMsg(`Analysis error: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div style={{ minHeight: '100vh', background: 'var(--bg-app)', color: 'var(--text-main)' }}>
      
      {/* 1. AEGIS VISION Header */}
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        systemStatus={systemStatus}
      />

      {/* 2. Main Page Container */}
      <main style={{ maxWidth: '1600px', margin: '0 auto', padding: '24px 28px 60px' }}>
        
        {/* Operations Breadcrumb Bar (Matching Reference Screenshots) */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '22px', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <div style={{ fontSize: '0.68rem', fontWeight: 800, color: '#0ea5e9', letterSpacing: '0.1em', textTransform: 'uppercase', marginBottom: '4px' }}>
              OPERATIONS &gt; {activeTab === 'inspector' ? 'LIVE INSPECTION' : activeTab === 'adaptive' ? 'ADAPTIVE MEMORY' : 'PIPELINE SPECS'}
            </div>
            <h1 style={{ fontSize: '1.75rem', fontWeight: 800, color: '#f8fafc', letterSpacing: '-0.02em', margin: 0 }}>
              {activeTab === 'inspector' ? 'Live Inspection' : activeTab === 'adaptive' ? 'Adaptive Memory' : 'Pipeline Specs'}
            </h1>
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              padding: '6px 14px',
              borderRadius: '20px',
              background: 'rgba(0, 229, 255, 0.05)',
              border: '1px solid rgba(0, 229, 255, 0.25)',
              color: '#38bdf8',
              fontSize: '0.78rem',
              fontWeight: 600
            }}
          >
            <Sparkles size={14} color="#00e5ff" />
            <span>Open-vocabulary inspection</span>
          </div>
        </div>

        {/* Dismissible Error Banner */}
        {errorMsg && (
          <div
            style={{
              marginBottom: '20px',
              padding: '12px 18px',
              borderRadius: '7px',
              background: 'rgba(239, 68, 68, 0.12)',
              border: '1px solid rgba(239, 68, 68, 0.35)',
              color: '#fca5a5',
              fontSize: '0.86rem',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between'
            }}
          >
            <span>{errorMsg}</span>
            <button
              onClick={() => setErrorMsg(null)}
              style={{ background: 'transparent', border: 'none', color: '#fca5a5', cursor: 'pointer', fontWeight: 700 }}
            >
              &times;
            </button>
          </div>
        )}

        {/* TAB 1: LIVE INSPECTION */}
        {activeTab === 'inspector' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '22px' }}>
            
            {/* Top Row: 2-Column Inspection Area */}
            <div style={{ display: 'grid', gridTemplateColumns: '360px 1fr', gap: '22px', alignItems: 'start' }}>
              
              {/* Left Column: Target Product & Input */}
              <UploadZone
                selectedProduct={selectedProduct}
                setSelectedProduct={setSelectedProduct}
                samples={samples}
                onSelectSample={handleSelectSample}
                selectedSample={selectedSample}
                onFileUpload={handleFileUpload}
                activeFileName={activeFileName}
                onAnalyze={handleAnalyze}
                isLoading={isLoading}
                hasImage={!!previewImage}
              />

              {/* Right Column: Vision Workspace + Decision Output + Contamination Control */}
              <PreviewSection
                previewImage={previewImage}
                isLoading={isLoading}
                productName={selectedProduct}
                threshold={threshold}
                setThreshold={setThreshold}
                showRoi={showRoi}
                setShowRoi={setShowRoi}
                result={result}
                adaptiveData={adaptiveData}
                prevPrototypes={prevPrototypes}
              />

            </div>

            {/* Bottom Section: Localization Heatmaps & Decision Breakdown (When Analyzed) */}
            {result && (
              <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: '22px', marginTop: '4px' }}>
                <LocalizationView
                  images={result.images}
                  hasDefectHotspot={result.has_defect_hotspot}
                  defectBbox={result.defect_bbox}
                />
                <ExplainableCard result={result} />
              </div>
            )}

          </div>
        )}

        {/* TAB 2: ADAPTIVE MEMORY */}
        {activeTab === 'adaptive' && (
          <AdaptiveStatus
            adaptiveData={adaptiveData}
            onRefresh={fetchAdaptiveData}
          />
        )}

        {/* TAB 3: PIPELINE SPECS */}
        {activeTab === 'specs' && (
          <PipelineSpecs />
        )}

      </main>

    </div>
  );
}

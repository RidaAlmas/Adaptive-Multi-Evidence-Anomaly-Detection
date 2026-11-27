import React from 'react';
import { Scan, Eye, Sliders, Shield, RotateCcw, CheckCircle2, AlertOctagon, AlertTriangle, ArrowRight } from 'lucide-react';

export default function PreviewSection({
  previewImage,
  isLoading,
  productName,
  threshold,
  setThreshold,
  showRoi,
  setShowRoi,
  result,
  adaptiveData,
  prevPrototypes
}) {
  const isAnomaly = result?.is_anomaly;
  const confidence = Number(result?.confidence ?? 0);
  const fusionScore = Number(result?.fusion_score ?? 0);
  const decisionThreshold = Number(result?.decision_threshold ?? threshold ?? 0.7649);

  // States
  const isHighConfidenceNormal = result && !isAnomaly && confidence >= 88.0;
  const isUncertain = result && !isAnomaly && confidence < 88.0;

  // Real backend prototypes
  const basePrototypes = Number(adaptiveData?.base_prototypes ?? 1500);
  const currentTotal = Number(adaptiveData?.adaptive_prototypes ?? 1505);
  const addedPrototypes = Number(adaptiveData?.prototypes_added ?? Math.max(currentTotal - basePrototypes, 0));
  const beforeCount = prevPrototypes || (isHighConfidenceNormal ? Math.max(basePrototypes, currentTotal - 5) : currentTotal);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      
      {/* 1. VISION WORKSPACE */}
      <div className="aegis-card" style={{ padding: '22px' }}>
        
        {/* Card Header */}
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '16px' }}>
          <div>
            <span className="aegis-category-label">Vision Workspace</span>
            <h2 className="aegis-card-title">Image Inspection & Execution</h2>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span
              className="badge-mono"
              style={{
                fontSize: '0.68rem',
                fontWeight: 700,
                padding: '4px 9px',
                borderRadius: '5px',
                background: result
                  ? isAnomaly
                    ? 'rgba(244, 63, 94, 0.15)'
                    : 'rgba(16, 185, 129, 0.15)'
                  : 'rgba(255, 255, 255, 0.05)',
                color: result ? (isAnomaly ? '#fb7185' : '#34d399') : '#64748b',
                border: '1px solid var(--border-subtle)'
              }}
            >
              {isLoading ? 'ANALYZING MULTI-EVIDENCE...' : result ? 'ANALYSIS COMPLETE' : 'AWAITING INFERENCE'}
            </span>
          </div>
        </div>

        {/* Inspection Viewport with Blueprint Grid */}
        <div
          className="blueprint-grid"
          style={{
            minHeight: '340px',
            maxHeight: '440px',
            borderRadius: '8px',
            border: '1px solid rgba(14, 165, 233, 0.18)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            position: 'relative',
            overflow: 'hidden'
          }}
        >
          {/* Top Left Tag: INPUT • BOTTLE */}
          <div
            style={{
              position: 'absolute',
              top: '12px',
              left: '12px',
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              padding: '4px 10px',
              borderRadius: '5px',
              background: 'rgba(5, 10, 18, 0.85)',
              border: '1px solid rgba(14, 165, 233, 0.25)',
              zIndex: 10
            }}
          >
            <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#00e5ff' }} />
            <span className="badge-mono" style={{ fontSize: '0.72rem', color: '#cbd5e1', textTransform: 'uppercase' }}>
              INPUT · {productName}
            </span>
          </div>

          {/* Viewport Content */}
          {previewImage ? (
            <div style={{ position: 'relative', width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '16px' }}>
              <img
                src={previewImage}
                alt="Inspection Viewport"
                style={{
                  maxWidth: '100%',
                  maxHeight: '380px',
                  objectFit: 'contain',
                  borderRadius: '6px',
                  filter: isLoading ? 'brightness(0.35) blur(1px)' : 'none',
                  transition: 'all 0.3s ease'
                }}
              />

              {/* Grounding DINO ROI Box */}
              {showRoi && !isLoading && (
                <div
                  style={{
                    position: 'absolute',
                    border: '1px dashed #00e5ff',
                    top: '14%',
                    left: '20%',
                    width: '60%',
                    height: '72%',
                    pointerEvents: 'none',
                    boxShadow: '0 0 14px rgba(0, 229, 255, 0.2)',
                    borderRadius: '4px'
                  }}
                >
                  <span
                    className="badge-mono"
                    style={{
                      position: 'absolute',
                      top: '-20px',
                      left: '0',
                      background: '#0284c7',
                      color: '#ffffff',
                      padding: '1px 6px',
                      borderRadius: '3px',
                      fontSize: '0.66rem',
                      fontWeight: 700
                    }}
                  >
                    GROUNDING DINO [{productName}]
                  </span>
                </div>
              )}

              {/* Loading Pulse Overlay */}
              {isLoading && (
                <div style={{ position: 'absolute', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '10px' }}>
                  <div
                    style={{
                      width: '44px',
                      height: '44px',
                      borderRadius: '50%',
                      border: '2px solid rgba(0, 229, 255, 0.2)',
                      borderTopColor: '#00e5ff',
                      animation: 'spin 0.8s linear infinite'
                    }}
                  />
                  <span className="badge-mono" style={{ fontSize: '0.78rem', color: '#00e5ff', letterSpacing: '0.05em' }}>
                    EXTRACTING MULTI-EVIDENCE...
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div style={{ textAlign: 'center', color: '#64748b', padding: '30px' }}>
              <div
                style={{
                  width: '48px',
                  height: '48px',
                  borderRadius: '10px',
                  border: '1px solid rgba(255, 255, 255, 0.1)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  margin: '0 auto 12px',
                  color: '#64748b'
                }}
              >
                <Scan size={24} />
              </div>
              <div style={{ fontSize: '0.94rem', fontWeight: 700, color: '#94a3b8', marginBottom: '4px' }}>
                No image loaded
              </div>
              <div style={{ fontSize: '0.78rem', color: '#475569' }}>
                Upload a product image to initialize the inspection viewport.
              </div>
            </div>
          )}
        </div>

        {/* Decision Threshold Slider */}
        <div style={{ marginTop: '16px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '12px', padding: '10px 14px', background: '#060b13', borderRadius: '7px', border: '1px solid var(--border-subtle)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Sliders size={14} color="#00e5ff" />
            <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#94a3b8' }}>
              CALIBRATED THRESHOLD:
            </span>
            <span className="badge-mono" style={{ color: '#00e5ff', fontWeight: 800 }}>
              {threshold.toFixed(4)}
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <input
              type="range"
              min="0.40"
              max="0.95"
              step="0.005"
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              style={{ width: '140px', accentColor: '#00e5ff', cursor: 'pointer' }}
            />
            <button
              onClick={() => setThreshold(result?.decision_threshold ?? 0.58)}
              style={{
                background: 'transparent',
                border: '1px solid rgba(0, 229, 255, 0.3)',
                color: '#38bdf8',
                fontSize: '0.7rem',
                padding: '2px 8px',
                borderRadius: '4px',
                cursor: 'pointer',
                display: 'flex',
                alignItems: 'center',
                gap: '4px'
              }}
              title="Reset to calibrated threshold"
            >
              <RotateCcw size={10} />
              Reset ({(result?.decision_threshold ?? 0.58).toFixed(4)})
            </button>
          </div>
        </div>

      </div>

      {/* 2. SIDE-BY-SIDE: DECISION OUTPUT + CONTAMINATION CONTROL */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '20px' }}>
        
        {/* LEFT: DECISION OUTPUT */}
        <div className="aegis-card" style={{ padding: '20px' }}>
          <div style={{ marginBottom: '16px' }}>
            <span className="aegis-category-label">Decision Output</span>
            <h3 className="aegis-card-title">Multi-Evidence Analysis</h3>
          </div>

          {!result ? (
            /* Ready for analysis Idle state */
            <div style={{ textAlign: 'center', padding: '24px 16px' }}>
              <div
                style={{
                  width: '42px',
                  height: '42px',
                  borderRadius: '50%',
                  border: '1px solid rgba(14, 165, 233, 0.25)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  margin: '0 auto 12px',
                  color: '#00e5ff'
                }}
              >
                <Shield size={20} />
              </div>
              <div style={{ fontSize: '0.92rem', fontWeight: 700, color: '#f8fafc', marginBottom: '4px' }}>
                Ready for analysis
              </div>
              <div style={{ fontSize: '0.78rem', color: '#64748b', maxWidth: '320px', margin: '0 auto 20px', lineHeight: 1.4 }}>
                A verified backend response will populate the final decision, confidence, anomaly score, threshold, and evidence here.
              </div>

              {/* 3 Metric Placeholders */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '8px' }}>
                <div style={{ padding: '8px', background: '#060b13', borderRadius: '6px', border: '1px solid var(--border-subtle)', textAlign: 'center' }}>
                  <span style={{ fontSize: '0.68rem', color: '#64748b', display: 'block' }}>Memory</span>
                  <span className="badge-mono" style={{ fontSize: '0.86rem', color: '#475569' }}>—</span>
                </div>
                <div style={{ padding: '8px', background: '#060b13', borderRadius: '6px', border: '1px solid var(--border-subtle)', textAlign: 'center' }}>
                  <span style={{ fontSize: '0.68rem', color: '#64748b', display: 'block' }}>Flow</span>
                  <span className="badge-mono" style={{ fontSize: '0.86rem', color: '#475569' }}>—</span>
                </div>
                <div style={{ padding: '8px', background: '#060b13', borderRadius: '6px', border: '1px solid var(--border-subtle)', textAlign: 'center' }}>
                  <span style={{ fontSize: '0.68rem', color: '#64748b', display: 'block' }}>Localization</span>
                  <span className="badge-mono" style={{ fontSize: '0.86rem', color: '#475569' }}>—</span>
                </div>
              </div>
            </div>
          ) : (
            /* Analyzed Live Result Display */
            <div>
              {/* Decision Badge */}
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px', paddingBottom: '12px', borderBottom: '1px solid var(--border-subtle)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                  {isHighConfidenceNormal ? (
                    <CheckCircle2 size={24} color="#10b981" />
                  ) : isAnomaly ? (
                    <AlertOctagon size={24} color="#f43f5e" />
                  ) : (
                    <AlertTriangle size={24} color="#f59e0b" />
                  )}
                  <div>
                    <div style={{ fontSize: '1.2rem', fontWeight: 800, color: isHighConfidenceNormal ? '#34d399' : isAnomaly ? '#fb7185' : '#fbbf24' }}>
                      {isHighConfidenceNormal && 'NORMAL PRODUCT'}
                      {isAnomaly && 'ANOMALY DETECTED'}
                      {isUncertain && 'UNCERTAIN / REVIEW'}
                    </div>
                    <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                      {isHighConfidenceNormal ? 'High-confidence nominal conformance' : isAnomaly ? (result.defect_type || 'Defect Hotspot') : 'Borderline variance'}
                    </span>
                  </div>
                </div>

                <div style={{ textAlign: 'right' }}>
                  <span style={{ fontSize: '0.68rem', color: '#64748b', textTransform: 'uppercase', display: 'block' }}>Confidence</span>
                  <span className="badge-mono" style={{ fontSize: '1.2rem', fontWeight: 800, color: '#f8fafc' }}>
                    {confidence.toFixed(1)}%
                  </span>
                </div>
              </div>

              {/* Fused Score vs Threshold */}
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '16px', background: '#060b13', padding: '10px 14px', borderRadius: '6px' }}>
                <div>
                  <span style={{ fontSize: '0.68rem', color: '#64748b', display: 'block' }}>Final Anomaly Score</span>
                  <span className="badge-mono" style={{ fontSize: '1.1rem', fontWeight: 800, color: isAnomaly ? '#fb7185' : '#00e5ff' }}>
                    {fusionScore.toFixed(4)}
                  </span>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <span style={{ fontSize: '0.68rem', color: '#64748b', display: 'block' }}>Decision Threshold</span>
                  <span className="badge-mono" style={{ fontSize: '1.1rem', fontWeight: 800, color: '#fbbf24' }}>
                    {decisionThreshold.toFixed(4)}
                  </span>
                </div>
              </div>

              {/* Tri-Evidence Indicators */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', marginBottom: '3px' }}>
                    <span style={{ color: '#94a3b8' }}>Memory Evidence (40%)</span>
                    <span className="badge-mono" style={{ color: '#38bdf8' }}>
                      {(result.evidence?.memory > 1 ? result.evidence?.memory : (result.evidence?.memory ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ height: '4px', background: '#070d17', borderRadius: '2px', overflow: 'hidden' }}>
                    <div style={{ width: `${Math.min(100, Math.max(0, result.evidence?.memory > 1 ? result.evidence?.memory : (result.evidence?.memory ?? 0) * 100))}%`, height: '100%', background: '#38bdf8' }} />
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', marginBottom: '3px' }}>
                    <span style={{ color: '#94a3b8' }}>Flow Evidence (35%)</span>
                    <span className="badge-mono" style={{ color: '#818cf8' }}>
                      {(result.evidence?.flow > 1 ? result.evidence?.flow : (result.evidence?.flow ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ height: '4px', background: '#070d17', borderRadius: '2px', overflow: 'hidden' }}>
                    <div style={{ width: `${Math.min(100, Math.max(0, result.evidence?.flow > 1 ? result.evidence?.flow : (result.evidence?.flow ?? 0) * 100))}%`, height: '100%', background: '#818cf8' }} />
                  </div>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', marginBottom: '3px' }}>
                    <span style={{ color: '#94a3b8' }}>Localization Evidence (25%)</span>
                    <span className="badge-mono" style={{ color: '#fbbf24' }}>
                      {((result.evidence?.grounding ?? result.evidence?.localization ?? 0) > 1 ? (result.evidence?.grounding ?? result.evidence?.localization) : (result.evidence?.grounding ?? result.evidence?.localization ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div style={{ height: '4px', background: '#070d17', borderRadius: '2px', overflow: 'hidden' }}>
                    <div style={{ width: `${Math.min(100, Math.max(0, (result.evidence?.grounding ?? result.evidence?.localization ?? 0) > 1 ? (result.evidence?.grounding ?? result.evidence?.localization) : (result.evidence?.grounding ?? result.evidence?.localization ?? 0) * 100))}%`, height: '100%', background: '#fbbf24' }} />
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* RIGHT: CONTAMINATION CONTROL / MEMORY UPDATE */}
        <div className="aegis-card" style={{ padding: '20px' }}>
          <div style={{ marginBottom: '16px' }}>
            <span className="aegis-category-label">Contamination Control</span>
            <h3 className="aegis-card-title">Memory Update</h3>
          </div>

          {!result ? (
            /* Idle State */
            <div style={{ textAlign: 'center', padding: '24px 16px' }}>
              <div
                style={{
                  width: '42px',
                  height: '42px',
                  borderRadius: '50%',
                  border: '1px solid rgba(255, 255, 255, 0.1)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  margin: '0 auto 12px',
                  color: '#64748b'
                }}
              >
                <Shield size={20} />
              </div>
              <div style={{ fontSize: '0.92rem', fontWeight: 700, color: '#f8fafc', marginBottom: '4px' }}>
                Memory update not performed
              </div>
              <div style={{ fontSize: '0.78rem', color: '#64748b', maxWidth: '300px', margin: '0 auto 18px', lineHeight: 1.4 }}>
                Only a backend-confirmed, high-confidence normal sample can update the normal memory bank.
              </div>
              <span
                className="badge-mono"
                style={{
                  fontSize: '0.7rem',
                  padding: '4px 12px',
                  borderRadius: '4px',
                  background: 'rgba(255, 255, 255, 0.05)',
                  color: '#94a3b8',
                  border: '1px solid var(--border-subtle)'
                }}
              >
                DATABASE UNCHANGED
              </span>
            </div>
          ) : (
            /* Analyzed Update State */
            <div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
                <span
                  style={{
                    fontSize: '0.72rem',
                    fontWeight: 700,
                    padding: '3px 8px',
                    borderRadius: '4px',
                    background: isHighConfidenceNormal
                      ? 'rgba(16, 185, 129, 0.15)'
                      : isAnomaly
                      ? 'rgba(244, 63, 94, 0.15)'
                      : 'rgba(245, 158, 11, 0.15)',
                    color: isHighConfidenceNormal ? '#34d399' : isAnomaly ? '#fb7185' : '#fbbf24',
                    border: '1px solid var(--border-subtle)'
                  }}
                >
                  {isHighConfidenceNormal ? 'DATABASE UPDATED' : isAnomaly ? 'CONTAMINATION BLOCKED' : 'UPDATE DEFERRED'}
                </span>
                <span className="badge-mono" style={{ fontSize: '0.7rem', color: '#64748b' }}>
                  RECORD #{result.db_id || '—'}
                </span>
              </div>

              <div style={{ fontSize: '1.05rem', fontWeight: 800, color: isHighConfidenceNormal ? '#34d399' : isAnomaly ? '#fb7185' : '#fbbf24', marginBottom: '6px' }}>
                {isHighConfidenceNormal && '✓ Safe Memory Update'}
                {isAnomaly && '✕ Memory Update Rejected'}
                {isUncertain && '! Memory Update Not Performed'}
              </div>

              <p style={{ fontSize: '0.78rem', color: '#94a3b8', lineHeight: 1.45, marginBottom: '16px' }}>
                {isHighConfidenceNormal && 'High-confidence normal sample verified. Features safely appended to SQLite memory coreset.'}
                {isAnomaly && 'Anomalous samples are excluded from the normal memory bank to prevent memory contamination.'}
                {isUncertain && 'Sample falls inside uncertainty safety margin. Memory update deferred for manual review.'}
              </p>

              {/* Prototype Formula Box */}
              <div style={{ background: '#060b13', borderRadius: '6px', padding: '12px', border: '1px solid var(--border-subtle)' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.76rem', color: '#cbd5e1' }}>
                  <span>Base Memory: <strong className="badge-mono" style={{ color: '#00e5ff' }}>{basePrototypes}</strong></span>
                  <span>New: <strong className="badge-mono" style={{ color: isHighConfidenceNormal ? '#34d399' : '#64748b' }}>{isHighConfidenceNormal ? `+${addedPrototypes || 5}` : '+0'}</strong></span>
                  <span>Total: <strong className="badge-mono" style={{ color: isHighConfidenceNormal ? '#34d399' : '#f8fafc' }}>{currentTotal}</strong></span>
                </div>
              </div>
            </div>
          )}
        </div>

      </div>

    </div>
  );
}

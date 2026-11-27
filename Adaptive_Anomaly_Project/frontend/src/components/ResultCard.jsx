import React from 'react';
import { AlertOctagon, CheckCircle2, AlertTriangle, ShieldCheck, Crosshair, BarChart3 } from 'lucide-react';

export default function ResultCard({ result }) {
  if (!result) return null;

  const isAnomaly = result.is_anomaly;
  const confidence = Number(result.confidence ?? 0);
  const fusionScore = Number(result.fusion_score ?? 0);
  const decisionThreshold = Number(result.decision_threshold ?? 0.7649);

  // Distinguish high-confidence normal vs borderline uncertain
  const isHighConfidenceNormal = !isAnomaly && confidence >= 88.0;
  const isUncertain = !isAnomaly && confidence < 88.0;

  const margin = Math.abs(fusionScore - decisionThreshold).toFixed(4);

  return (
    <div
      className={`glass-card ${
        isHighConfidenceNormal
          ? 'glow-emerald'
          : isAnomaly
          ? 'glow-crimson'
          : 'glow-cyan'
      }`}
      style={{
        padding: '24px 28px',
        border: isHighConfidenceNormal
          ? '1px solid rgba(16, 185, 129, 0.45)'
          : isAnomaly
          ? '1px solid rgba(244, 63, 94, 0.45)'
          : '1px solid rgba(245, 158, 11, 0.45)',
        background: isHighConfidenceNormal
          ? 'rgba(10, 26, 22, 0.85)'
          : isAnomaly
          ? 'rgba(32, 16, 24, 0.85)'
          : 'rgba(28, 22, 12, 0.85)',
        marginBottom: '20px'
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '20px' }}>
        
        {/* Main Status Badge */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '18px' }}>
          <div
            style={{
              width: '56px',
              height: '56px',
              borderRadius: '14px',
              background: isHighConfidenceNormal
                ? 'linear-gradient(135deg, #10b981 0%, #059669 100%)'
                : isAnomaly
                ? 'linear-gradient(135deg, #f43f5e 0%, #e11d48 100%)'
                : 'linear-gradient(135deg, #f59e0b 0%, #d97706 100%)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: isHighConfidenceNormal
                ? '0 8px 24px -2px rgba(16, 185, 129, 0.45)'
                : isAnomaly
                ? '0 8px 24px -2px rgba(244, 63, 94, 0.45)'
                : '0 8px 24px -2px rgba(245, 158, 11, 0.45)'
            }}
          >
            {isHighConfidenceNormal ? (
              <CheckCircle2 size={32} color="#ffffff" />
            ) : isAnomaly ? (
              <AlertOctagon size={32} color="#ffffff" />
            ) : (
              <AlertTriangle size={32} color="#ffffff" />
            )}
          </div>

          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span
                className="badge-mono"
                style={{
                  color: isHighConfidenceNormal ? '#34d399' : isAnomaly ? '#fb7185' : '#fbbf24',
                  fontSize: '0.78rem',
                  fontWeight: 800,
                  letterSpacing: '0.04em'
                }}
              >
                FINAL CLASSIFICATION DECISION
              </span>
              <span
                style={{
                  fontSize: '0.72rem',
                  padding: '2px 8px',
                  borderRadius: '5px',
                  background: 'rgba(255, 255, 255, 0.08)',
                  color: 'var(--text-muted)',
                  fontWeight: 600
                }}
              >
                CALIBRATED MULTI-EVIDENCE
              </span>
            </div>

            <h2
              style={{
                fontSize: '1.85rem',
                fontWeight: 800,
                letterSpacing: '-0.02em',
                color: isHighConfidenceNormal ? '#6ee7b7' : isAnomaly ? '#fda4af' : '#fde047',
                marginTop: '3px'
              }}
            >
              {isHighConfidenceNormal && '✓ NORMAL PRODUCT'}
              {isAnomaly && '✕ ANOMALY DETECTED'}
              {isUncertain && '! UNCERTAIN / REVIEW REQUIRED'}
            </h2>

            <p style={{ fontSize: '0.84rem', color: 'var(--text-muted)', marginTop: '2px' }}>
              {isHighConfidenceNormal && 'High-confidence normal sample verified against nominal prototype manifold'}
              {isAnomaly && `Industrial defect flagged: ${result.defect_type || 'Defect Hotspot Detected'}`}
              {isUncertain && 'Evidence is insufficient for automatic classification — manual verification needed'}
            </p>
          </div>
        </div>

        {/* Primary Metrics: Confidence, Final Score, Adaptive Threshold */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '22px', flexWrap: 'wrap' }}>
          
          {/* Confidence */}
          <div style={{ textAlign: 'right' }}>
            <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', display: 'block', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Confidence
            </span>
            <div
              className="badge-mono"
              style={{
                fontSize: '1.65rem',
                fontWeight: 800,
                color: isHighConfidenceNormal ? '#a7f3d0' : isAnomaly ? '#fecdd3' : '#fef08a'
              }}
            >
              {confidence.toFixed(1)}%
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
              Statistical Certainty
            </span>
          </div>

          <div style={{ height: '42px', width: '1px', background: 'var(--border-subtle)' }} />

          {/* Final Anomaly Score */}
          <div style={{ textAlign: 'right' }}>
            <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', display: 'block', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Final Anomaly Score
            </span>
            <div
              className="badge-mono"
              style={{
                fontSize: '1.65rem',
                fontWeight: 800,
                color: isAnomaly ? '#fb7185' : '#38bdf8'
              }}
            >
              {fusionScore.toFixed(4)}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
              Fused Score [0, 1]
            </span>
          </div>

          <div style={{ height: '42px', width: '1px', background: 'var(--border-subtle)' }} />

          {/* Adaptive Threshold */}
          <div style={{ textAlign: 'right' }}>
            <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', display: 'block', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Adaptive Threshold
            </span>
            <div
              className="badge-mono"
              style={{
                fontSize: '1.65rem',
                fontWeight: 800,
                color: '#fbbf24'
              }}
            >
              {decisionThreshold.toFixed(4)}
            </div>
            <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
              {isAnomaly ? `+${margin} over threshold` : `${margin} below threshold`}
            </span>
          </div>

        </div>

      </div>
    </div>
  );
}

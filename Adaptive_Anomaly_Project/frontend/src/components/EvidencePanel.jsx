import React from 'react';
import { Layers, Database, Wind, Crosshair, Check, AlertCircle } from 'lucide-react';

export default function EvidencePanel({ result }) {
  if (!result || !result.evidence) return null;

  const { evidence, weights, fusion_score, decision_threshold, is_anomaly } = result;

  const evidenceItems = [
    {
      id: 'memory',
      label: 'Memory Evidence',
      weight: weights?.memory || 0.40,
      score: ((evidence.memory > 1 ? evidence.memory : (evidence.memory ?? 0) * 100)).toFixed(1),
      icon: <Database size={16} color="#38bdf8" />,
      color: '#38bdf8',
      barColor: 'linear-gradient(90deg, #0284c7, #38bdf8)',
      description: 'Nearest prototype distance in calibrated normal memory bank'
    },
    {
      id: 'flow',
      label: 'Flow Evidence',
      weight: weights?.flow || 0.35,
      score: ((evidence.flow > 1 ? evidence.flow : (evidence.flow ?? 0) * 100)).toFixed(1),
      icon: <Wind size={16} color="#818cf8" />,
      color: '#818cf8',
      barColor: 'linear-gradient(90deg, #6366f1, #818cf8)',
      description: 'Negative log-likelihood density evaluated on normalizing flow manifold'
    },
    {
      id: 'localization',
      label: 'Grounding Evidence',
      weight: weights?.grounding || 0.25,
      score: (((evidence.grounding ?? evidence.localization ?? 0) > 1 ? (evidence.grounding ?? evidence.localization) : (evidence.grounding ?? evidence.localization ?? 0) * 100)).toFixed(1),
      icon: <Crosshair size={16} color="#fbbf24" />,
      color: '#fbbf24',
      barColor: 'linear-gradient(90deg, #d97706, #fbbf24)',
      description: 'Zero-shot open-vocabulary Grounding DINO detection confidence'
    }
  ];

  const margin = (fusion_score - decision_threshold).toFixed(4);

  return (
    <div className="glass-card" style={{ padding: '24px', marginBottom: '20px' }}>
      
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '20px', flexWrap: 'wrap', gap: '8px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Layers size={18} color="#38bdf8" />
          <h3 style={{ fontSize: '1.1rem', fontWeight: 700 }}>
            Multi-Evidence Fusion Analysis
          </h3>
        </div>
        <span className="badge-mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
          WEIGHTS: MEM (40%) + FLOW (35%) + LOC (25%)
        </span>
      </div>

      {/* 3 Progress Bars */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '18px', marginBottom: '24px' }}>
        {evidenceItems.map((item) => (
          <div key={item.id}>
            
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                {item.icon}
                <span style={{ fontSize: '0.9rem', fontWeight: 600 }}>{item.label}</span>
                <span className="badge-mono" style={{ fontSize: '0.7rem', background: 'rgba(255, 255, 255, 0.05)', color: 'var(--text-muted)', padding: '2px 6px', borderRadius: '4px' }}>
                  Weight: {item.weight.toFixed(2)}
                </span>
              </div>
              <span className="badge-mono" style={{ fontSize: '0.94rem', fontWeight: 700, color: item.color }}>
                {item.score}%
              </span>
            </div>

            {/* Progress Bar Container */}
            <div style={{
              width: '100%',
              height: '8px',
              borderRadius: '9999px',
              background: 'rgba(11, 17, 28, 0.8)',
              border: '1px solid var(--border-subtle)',
              overflow: 'hidden',
              position: 'relative'
            }}>
              <div
                className="shimmer-bar"
                style={{
                  width: `${Math.min(100, Math.max(2, item.score))}%`,
                  height: '100%',
                  borderRadius: '9999px',
                  background: item.barColor,
                  transition: 'width 0.8s cubic-bezier(0.16, 1, 0.3, 1)'
                }}
              />
            </div>

            <p style={{ fontSize: '0.74rem', color: 'var(--text-dim)', marginTop: '4px' }}>
              {item.description}
            </p>

          </div>
        ))}
      </div>

      {/* Fusion Score vs Decision Threshold Panel */}
      <div style={{
        background: 'rgba(11, 17, 28, 0.65)',
        borderRadius: '12px',
        padding: '16px 20px',
        border: '1px solid var(--border-subtle)',
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
        gap: '16px',
        alignItems: 'center'
      }}>
        
        {/* Fusion Score */}
        <div>
          <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', display: 'block', marginBottom: '2px' }}>
            Multi-Evidence Fusion Score
          </span>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '6px' }}>
            <span className="badge-mono" style={{
              fontSize: '1.5rem',
              fontWeight: 800,
              color: is_anomaly ? '#fda4af' : '#6ee7b7'
            }}>
              {fusion_score.toFixed(4)}
            </span>
            <span style={{ fontSize: '0.78rem', color: 'var(--text-dim)' }}>/ 1.0000</span>
          </div>
        </div>

        {/* Decision Threshold */}
        <div>
          <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', display: 'block', marginBottom: '2px' }}>
            Decision Threshold
          </span>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '6px' }}>
            <span className="badge-mono" style={{ fontSize: '1.5rem', fontWeight: 800, color: '#fbbf24' }}>
              {decision_threshold.toFixed(4)}
            </span>
            <span style={{ fontSize: '0.78rem', color: 'var(--text-dim)' }}>Adaptive</span>
          </div>
        </div>

        {/* Safety Margin / State */}
        <div>
          <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)', display: 'block', marginBottom: '2px' }}>
            Detection Margin
          </span>
          <div style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '6px 12px',
            borderRadius: '8px',
            background: is_anomaly ? 'rgba(244, 63, 94, 0.12)' : 'rgba(16, 185, 129, 0.12)',
            border: is_anomaly ? '1px solid rgba(244, 63, 94, 0.28)' : '1px solid rgba(16, 185, 129, 0.28)',
            color: is_anomaly ? '#fda4af' : '#6ee7b7'
          }}>
            {is_anomaly ? <AlertCircle size={14} /> : <Check size={14} />}
            <span className="badge-mono" style={{ fontWeight: 700, fontSize: '0.84rem' }}>
              {is_anomaly ? `+${margin} EXCEEDED` : `${margin} SAFE`}
            </span>
          </div>
        </div>

      </div>

    </div>
  );
}

import React from 'react';
import {
  ArrowRight,
  Upload,
  Crosshair,
  Crop,
  Layers,
  Database,
  Wind,
  Shuffle,
  Sliders,
  Sparkles,
  ShieldCheck,
  CheckCircle2,
  AlertOctagon,
  AlertTriangle
} from 'lucide-react';

export default function PipelineSpecs() {
  const stageRow1 = [
    {
      num: '01',
      title: 'Image Upload',
      desc: 'Product image enters the inspection workspace.',
      icon: <Upload size={16} color="#00e5ff" />
    },
    {
      num: '02',
      title: 'Grounding DINO',
      desc: 'Open-vocabulary object localization.',
      icon: <Crosshair size={16} color="#00e5ff" />
    },
    {
      num: '03',
      title: 'Candidate Regions',
      desc: 'Relevant product regions are extracted.',
      icon: <Crop size={16} color="#00e5ff" />
    },
    {
      num: '04',
      title: 'DINOv2 / CLIP',
      desc: 'Visual and semantic features are encoded.',
      icon: <Layers size={16} color="#00e5ff" />
    }
  ];

  const stageRow2 = [
    {
      num: '05',
      title: 'FAISS Memory',
      desc: 'Features are compared to normal prototypes.',
      icon: <Database size={16} color="#00e5ff" />
    },
    {
      num: '06',
      title: 'Normalising Flow',
      desc: 'Feature likelihood supplies flow evidence.',
      icon: <Wind size={16} color="#00e5ff" />
    },
    {
      num: '07',
      title: 'Evidence Fusion',
      desc: 'Memory, flow, and localization are combined.',
      icon: <Shuffle size={16} color="#00e5ff" />
    },
    {
      num: '08',
      title: 'Adaptive Decision',
      desc: 'Product-aware threshold determines the outcome.',
      icon: <Sliders size={16} color="#00e5ff" />
    }
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '22px' }}>
      
      {/* 1. TOP: EIGHT-STAGE DECISION PIPELINE */}
      <div className="aegis-card" style={{ padding: '24px' }}>
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '22px' }}>
          <div>
            <span className="aegis-category-label">Eight-Stage Decision Pipeline</span>
            <h2 className="aegis-card-title">Inference Architecture</h2>
          </div>
          <span
            className="badge-mono"
            style={{
              fontSize: '0.68rem',
              fontWeight: 700,
              padding: '3px 8px',
              borderRadius: '4px',
              background: 'rgba(0, 229, 255, 0.1)',
              color: '#00e5ff',
              border: '1px solid rgba(0, 229, 255, 0.25)'
            }}
          >
            OPEN VOCABULARY
          </span>
        </div>

        {/* Row 1 (Stages 1 - 4) */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: '16px', marginBottom: '16px' }}>
          {stageRow1.map((stage, idx) => (
            <div
              key={stage.num}
              style={{
                background: '#060b13',
                borderRadius: '7px',
                border: '1px solid rgba(14, 165, 233, 0.16)',
                padding: '16px',
                position: 'relative'
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
                <span className="badge-mono" style={{ fontSize: '0.74rem', color: '#64748b' }}>
                  {stage.num}
                </span>
                {stage.icon}
              </div>

              <div style={{ fontSize: '0.9rem', fontWeight: 700, color: '#f8fafc', marginBottom: '4px' }}>
                {stage.title}
              </div>
              <p style={{ fontSize: '0.74rem', color: '#94a3b8', lineHeight: 1.4 }}>
                {stage.desc}
              </p>

              {/* Cyan Arrow to next stage */}
              <div
                style={{
                  position: 'absolute',
                  right: '-14px',
                  top: '50%',
                  transform: 'translateY(-50%)',
                  zIndex: 5,
                  color: '#00e5ff',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center'
                }}
              >
                <ArrowRight size={14} />
              </div>
            </div>
          ))}
        </div>

        {/* Row 2 (Stages 5 - 8) */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: '16px' }}>
          {stageRow2.map((stage, idx) => (
            <div
              key={stage.num}
              style={{
                background: '#060b13',
                borderRadius: '7px',
                border: '1px solid rgba(14, 165, 233, 0.16)',
                padding: '16px',
                position: 'relative'
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
                <span className="badge-mono" style={{ fontSize: '0.74rem', color: '#64748b' }}>
                  {stage.num}
                </span>
                {stage.icon}
              </div>

              <div style={{ fontSize: '0.9rem', fontWeight: 700, color: '#f8fafc', marginBottom: '4px' }}>
                {stage.title}
              </div>
              <p style={{ fontSize: '0.74rem', color: '#94a3b8', lineHeight: 1.4 }}>
                {stage.desc}
              </p>

              {/* Cyan Arrow between stages 5-7 */}
              {idx < stageRow2.length - 1 && (
                <div
                  style={{
                    position: 'absolute',
                    right: '-14px',
                    top: '50%',
                    transform: 'translateY(-50%)',
                    zIndex: 5,
                    color: '#00e5ff',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center'
                  }}
                >
                  <ArrowRight size={14} />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* 2. MIDDLE ROW: 3 PRINCIPLES */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px' }}>
        
        {/* Multi-evidence reasoning */}
        <div className="aegis-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '10px' }}>
            <Shuffle size={18} color="#00e5ff" />
            <h3 style={{ fontSize: '0.95rem', fontWeight: 700, color: '#f8fafc' }}>
              Multi-evidence reasoning
            </h3>
          </div>
          <p style={{ fontSize: '0.8rem', color: '#94a3b8', lineHeight: 1.5 }}>
            Memory, distributional flow, and localization evidence remain separately visible before fusion to ensure full transparency and auditability.
          </p>
        </div>

        {/* Product-aware threshold */}
        <div className="aegis-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '10px' }}>
            <Sliders size={18} color="#fbbf24" />
            <h3 style={{ fontSize: '0.95rem', fontWeight: 700, color: '#f8fafc' }}>
              Product-aware threshold
            </h3>
          </div>
          <p style={{ fontSize: '0.8rem', color: '#94a3b8', lineHeight: 1.5 }}>
            The final score is evaluated against the adaptive threshold returned for the selected product (calibrated baseline: 0.7649).
          </p>
        </div>

        {/* Confidence-controlled learning */}
        <div className="aegis-card" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '10px' }}>
            <ShieldCheck size={18} color="#10b981" />
            <h3 style={{ fontSize: '0.95rem', fontWeight: 700, color: '#f8fafc' }}>
              Confidence-controlled learning
            </h3>
          </div>
          <p style={{ fontSize: '0.8rem', color: '#94a3b8', lineHeight: 1.5 }}>
            Only backend-approved, high-confidence normal samples may enter the normal memory bank, strictly preventing memory contamination.
          </p>
        </div>

      </div>

      {/* 3. BOTTOM: SAFETY CONTRACT */}
      <div className="aegis-card" style={{ padding: '24px' }}>
        <div style={{ marginBottom: '18px' }}>
          <span className="aegis-category-label">Safety Contract</span>
          <h2 className="aegis-card-title">Decision & Memory Policy</h2>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '20px' }}>
          
          {/* Normal Policy */}
          <div style={{ padding: '16px', background: '#060b13', borderRadius: '7px', border: '1px solid rgba(16, 185, 129, 0.2)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
              <CheckCircle2 size={16} color="#10b981" />
              <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#34d399' }}>Normal</span>
            </div>
            <p style={{ fontSize: '0.78rem', color: '#94a3b8', lineHeight: 1.45 }}>
              High-confidence normal samples may be accepted into adaptive memory when approved by the backend.
            </p>
          </div>

          {/* Anomaly Policy */}
          <div style={{ padding: '16px', background: '#060b13', borderRadius: '7px', border: '1px solid rgba(244, 63, 94, 0.2)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
              <AlertOctagon size={16} color="#f43f5e" />
              <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#fb7185' }}>Anomaly</span>
            </div>
            <p style={{ fontSize: '0.78rem', color: '#94a3b8', lineHeight: 1.45 }}>
              Anomalous samples are rejected to prevent contamination of the normal memory bank.
            </p>
          </div>

          {/* Uncertain Policy */}
          <div style={{ padding: '16px', background: '#060b13', borderRadius: '7px', border: '1px solid rgba(245, 158, 11, 0.2)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
              <AlertTriangle size={16} color="#f59e0b" />
              <span style={{ fontSize: '0.9rem', fontWeight: 700, color: '#fbbf24' }}>Uncertain</span>
            </div>
            <p style={{ fontSize: '0.78rem', color: '#94a3b8', lineHeight: 1.45 }}>
              Insufficient evidence requires review. No automatic memory update is performed.
            </p>
          </div>

        </div>
      </div>

    </div>
  );
}

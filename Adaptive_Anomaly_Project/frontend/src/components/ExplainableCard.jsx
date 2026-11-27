import React from 'react';
import { Lightbulb, CheckCircle2, AlertOctagon } from 'lucide-react';

export default function ExplainableCard({ result }) {
  if (!result || !result.explanations) return null;

  const isAnomaly = result.is_anomaly;

  return (
    <div className="aegis-card" style={{ padding: '22px' }}>
      
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '16px', flexWrap: 'wrap', gap: '8px' }}>
        <div>
          <span className="aegis-category-label">Decision Audit</span>
          <h3 className="aegis-card-title">Explainable Decision Breakdown</h3>
        </div>
        <span
          className="badge-mono"
          style={{
            fontSize: '0.68rem',
            padding: '3px 8px',
            borderRadius: '4px',
            background: isAnomaly ? 'rgba(244, 63, 94, 0.12)' : 'rgba(16, 185, 129, 0.12)',
            color: isAnomaly ? '#fb7185' : '#34d399',
            border: '1px solid var(--border-subtle)'
          }}
        >
          {isAnomaly ? 'ANOMALY JUSTIFICATION' : 'CONFORMANCE JUSTIFICATION'}
        </span>
      </div>

      <p style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: '14px' }}>
        {isAnomaly
          ? 'Why was this product classified as anomalous? The multi-evidence inference engine flagged the following factors:'
          : 'Why was this product verified as normal? The multi-evidence inference engine confirmed standard conformance:'}
      </p>

      {/* Itemized Reasons List */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
        {result.explanations.map((exp, idx) => (
          <div
            key={idx}
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              gap: '10px',
              padding: '10px 14px',
              borderRadius: '6px',
              background: '#060b13',
              border: '1px solid var(--border-subtle)'
            }}
          >
            <div style={{ marginTop: '2px' }}>
              {isAnomaly ? (
                <AlertOctagon size={14} color="#fb7185" />
              ) : (
                <CheckCircle2 size={14} color="#34d399" />
              )}
            </div>
            <div>
              <span style={{ fontSize: '0.82rem', fontWeight: 500, color: '#f8fafc' }}>
                {exp}
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Defense Note */}
      <div style={{ marginTop: '14px', padding: '9px 12px', borderRadius: '6px', background: 'rgba(0, 229, 255, 0.04)', border: '1px solid rgba(0, 229, 255, 0.15)', display: 'flex', alignItems: 'center', gap: '8px' }}>
        <span className="badge-mono" style={{ color: '#00e5ff', fontSize: '0.68rem', fontWeight: 700 }}>
          DEFENSE NOTE:
        </span>
        <span style={{ fontSize: '0.74rem', color: '#94a3b8' }}>
          Multi-evidence fusion cross-validates prototype distance against normalizing flow density to eliminate single-sensor false alarms.
        </span>
      </div>

    </div>
  );
}

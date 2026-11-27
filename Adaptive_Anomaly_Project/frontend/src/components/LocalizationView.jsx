import React, { useState } from 'react';
import { Eye, Image as ImageIcon, Flame, Layers, Maximize2 } from 'lucide-react';

export default function LocalizationView({ images, hasDefectHotspot, defectBbox }) {
  if (!images) return null;

  const [activeView, setActiveView] = useState('grid');
  const [modalImage, setModalImage] = useState(null);

  const views = [
    {
      id: 'original',
      title: 'Original Image',
      subtitle: 'Raw Camera / Sensor Capture',
      icon: <ImageIcon size={14} color="#00e5ff" />,
      image: images.original
    },
    {
      id: 'heatmap',
      title: 'Anomaly Heatmap',
      subtitle: 'Colorized Jet Patch Heatmap',
      icon: <Flame size={14} color="#f43f5e" />,
      image: images.heatmap
    },
    {
      id: 'annotated',
      title: 'ROI + Heatmap Overlay',
      subtitle: 'Defect Contours & Grounding ROI',
      icon: <Layers size={14} color="#10b981" />,
      image: images.annotated || images.overlay
    }
  ];

  return (
    <div className="aegis-card" style={{ padding: '22px' }}>
      
      {/* Header & Controls */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '18px', flexWrap: 'wrap', gap: '10px' }}>
        <div>
          <span className="aegis-category-label">Spatial Verification</span>
          <h3 className="aegis-card-title">Visual Localization & Heatmaps</h3>
        </div>

        {/* View Switcher */}
        <div style={{ display: 'flex', background: '#060b13', padding: '3px', borderRadius: '6px', border: '1px solid var(--border-subtle)', gap: '4px' }}>
          <button
            onClick={() => setActiveView('grid')}
            style={{
              padding: '5px 11px',
              borderRadius: '5px',
              border: 'none',
              background: activeView === 'grid' ? 'rgba(0, 229, 255, 0.15)' : 'transparent',
              color: activeView === 'grid' ? '#00e5ff' : '#94a3b8',
              fontSize: '0.76rem',
              fontWeight: 600,
              cursor: 'pointer',
              transition: 'all 0.15s ease'
            }}
          >
            Triple View
          </button>
          {views.map((v) => (
            <button
              key={v.id}
              onClick={() => setActiveView(v.id)}
              style={{
                padding: '5px 11px',
                borderRadius: '5px',
                border: 'none',
                background: activeView === v.id ? 'rgba(0, 229, 255, 0.15)' : 'transparent',
                color: activeView === v.id ? '#00e5ff' : '#94a3b8',
                fontSize: '0.76rem',
                fontWeight: 600,
                cursor: 'pointer',
                transition: 'all 0.15s ease'
              }}
            >
              {v.title.split(' ')[0]}
            </button>
          ))}
        </div>
      </div>

      {/* Jet Colormap Legend Bar */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '16px', padding: '7px 12px', background: '#060b13', borderRadius: '6px', border: '1px solid var(--border-subtle)' }}>
        <span style={{ fontSize: '0.72rem', color: '#94a3b8' }}>Heatmap Spectrum:</span>
        <div style={{
          flex: 1,
          height: '5px',
          borderRadius: '999px',
          background: 'linear-gradient(90deg, #0000ff 0%, #00ffff 25%, #00ff00 50%, #ffff00 75%, #ff0000 100%)'
        }} />
        <div style={{ display: 'flex', gap: '14px', fontSize: '0.68rem', color: '#64748b', fontFamily: 'var(--font-mono)' }}>
          <span>0.0 Nominal</span>
          <span>0.5 Warning</span>
          <span style={{ color: '#fb7185' }}>1.0 Anomaly</span>
        </div>
      </div>

      {/* Triple View Grid */}
      {activeView === 'grid' ? (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '14px' }}>
          {views.map((v) => (
            <div
              key={v.id}
              style={{
                background: '#060b13',
                borderRadius: '7px',
                border: '1px solid var(--border-subtle)',
                overflow: 'hidden'
              }}
            >
              <div style={{ padding: '8px 12px', borderBottom: '1px solid var(--border-subtle)', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  {v.icon}
                  <span style={{ fontSize: '0.8rem', fontWeight: 600, color: '#f8fafc' }}>{v.title}</span>
                </div>
                <button
                  onClick={() => setModalImage({ url: v.image, title: v.title })}
                  style={{ background: 'transparent', border: 'none', color: '#64748b', cursor: 'pointer', display: 'flex', alignItems: 'center' }}
                  title="Expand Full View"
                >
                  <Maximize2 size={12} />
                </button>
              </div>

              <div style={{
                height: '210px',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                background: '#040810',
                padding: '8px'
              }}>
                <img
                  src={v.image}
                  alt={v.title}
                  style={{
                    maxWidth: '100%',
                    maxHeight: '100%',
                    objectFit: 'contain',
                    borderRadius: '4px'
                  }}
                />
              </div>

              <div style={{ padding: '7px 10px', fontSize: '0.7rem', color: '#64748b', textAlign: 'center', borderTop: '1px solid var(--border-subtle)' }}>
                {v.subtitle}
              </div>
            </div>
          ))}
        </div>
      ) : (
        /* Single Expanded View */
        <div style={{
          background: '#060b13',
          borderRadius: '7px',
          border: '1px solid var(--border-subtle)',
          padding: '16px',
          textAlign: 'center'
        }}>
          {(() => {
            const current = views.find((v) => v.id === activeView);
            if (!current) return null;
            return (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px', marginBottom: '12px' }}>
                  {current.icon}
                  <h4 style={{ fontSize: '0.92rem', fontWeight: 700, color: '#f8fafc' }}>{current.title}</h4>
                  <span style={{ fontSize: '0.76rem', color: '#64748b' }}>({current.subtitle})</span>
                </div>
                <img
                  src={current.image}
                  alt={current.title}
                  style={{
                    maxWidth: '100%',
                    maxHeight: '380px',
                    objectFit: 'contain',
                    borderRadius: '6px'
                  }}
                />
              </div>
            );
          })()}
        </div>
      )}

      {/* Modal Zoom Preview */}
      {modalImage && (
        <div
          onClick={() => setModalImage(null)}
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            background: 'rgba(0, 0, 0, 0.85)',
            backdropFilter: 'blur(8px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 9999,
            padding: '24px'
          }}
        >
          <div style={{ maxWidth: '800px', maxHeight: '85vh', textAlign: 'center' }} onClick={(e) => e.stopPropagation()}>
            <h3 style={{ marginBottom: '12px', fontSize: '1.1rem', fontWeight: 700, color: '#f8fafc' }}>{modalImage.title}</h3>
            <img
              src={modalImage.url}
              alt={modalImage.title}
              style={{ maxWidth: '100%', maxHeight: '72vh', objectFit: 'contain', borderRadius: '8px', border: '1px solid rgba(14, 165, 233, 0.3)' }}
            />
            <p style={{ marginTop: '10px', fontSize: '0.78rem', color: '#94a3b8' }}>Click anywhere outside to close</p>
          </div>
        </div>
      )}

    </div>
  );
}

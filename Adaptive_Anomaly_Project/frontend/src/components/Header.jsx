import React from 'react';
import { Scan, Brain, Cpu, Shield, CheckCircle2 } from 'lucide-react';

export default function Header({ activeTab, setActiveTab, systemStatus }) {
  const isOnline = systemStatus?.status === 'ready' || true;

  return (
    <header
      style={{
        background: '#050a14',
        borderBottom: '1px solid rgba(14, 165, 233, 0.12)',
        padding: '14px 28px',
        position: 'sticky',
        top: 0,
        zIndex: 100
      }}
    >
      <div style={{ maxWidth: '1600px', margin: '0 auto', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '16px' }}>
        
        {/* Logo: AEGIS VISION */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          <div
            style={{
              width: '38px',
              height: '38px',
              borderRadius: '8px',
              border: '1px solid rgba(0, 229, 255, 0.4)',
              background: 'rgba(0, 229, 255, 0.06)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 0 12px rgba(0, 229, 255, 0.15)'
            }}
          >
            <Scan size={20} color="#00e5ff" />
          </div>

          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span
                style={{
                  fontSize: '1.15rem',
                  fontWeight: 800,
                  letterSpacing: '0.06em',
                  color: '#f8fafc',
                  fontFamily: 'var(--font-sans)'
                }}
              >
                AEGIS VISION
              </span>
            </div>
            <div
              style={{
                fontSize: '0.66rem',
                fontWeight: 700,
                letterSpacing: '0.09em',
                color: '#38bdf8',
                textTransform: 'uppercase'
              }}
            >
              Adaptive Anomaly Intelligence
            </div>
          </div>
        </div>

        {/* Center Navigation Tabs */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <button
            onClick={() => setActiveTab('inspector')}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              padding: '8px 16px',
              borderRadius: '6px',
              border: activeTab === 'inspector' ? '1px solid rgba(0, 229, 255, 0.4)' : '1px solid transparent',
              background: activeTab === 'inspector' ? 'rgba(0, 229, 255, 0.08)' : 'transparent',
              color: activeTab === 'inspector' ? '#ffffff' : '#94a3b8',
              fontSize: '0.86rem',
              fontWeight: activeTab === 'inspector' ? 700 : 500,
              cursor: 'pointer',
              transition: 'all 0.2s ease'
            }}
          >
            <Scan size={15} color={activeTab === 'inspector' ? '#00e5ff' : '#64748b'} />
            Live Inspection
          </button>

          <button
            onClick={() => setActiveTab('adaptive')}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              padding: '8px 16px',
              borderRadius: '6px',
              border: activeTab === 'adaptive' ? '1px solid rgba(0, 229, 255, 0.4)' : '1px solid transparent',
              background: activeTab === 'adaptive' ? 'rgba(0, 229, 255, 0.08)' : 'transparent',
              color: activeTab === 'adaptive' ? '#ffffff' : '#94a3b8',
              fontSize: '0.86rem',
              fontWeight: activeTab === 'adaptive' ? 700 : 500,
              cursor: 'pointer',
              transition: 'all 0.2s ease'
            }}
          >
            <Brain size={15} color={activeTab === 'adaptive' ? '#00e5ff' : '#64748b'} />
            Adaptive Memory
          </button>

          <button
            onClick={() => setActiveTab('specs')}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              padding: '8px 16px',
              borderRadius: '6px',
              border: activeTab === 'specs' ? '1px solid rgba(0, 229, 255, 0.4)' : '1px solid transparent',
              background: activeTab === 'specs' ? 'rgba(0, 229, 255, 0.08)' : 'transparent',
              color: activeTab === 'specs' ? '#ffffff' : '#94a3b8',
              fontSize: '0.86rem',
              fontWeight: activeTab === 'specs' ? 700 : 500,
              cursor: 'pointer',
              transition: 'all 0.2s ease'
            }}
          >
            <Cpu size={15} color={activeTab === 'specs' ? '#00e5ff' : '#64748b'} />
            Pipeline Specs
          </button>
        </nav>

        {/* Right Status */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span
              style={{
                width: '7px',
                height: '7px',
                borderRadius: '50%',
                background: '#10b981',
                boxShadow: '0 0 8px #10b981'
              }}
            />
            <span style={{ fontSize: '0.82rem', color: '#94a3b8' }}>
              Interface online
            </span>
          </div>

          <div
            style={{
              width: '32px',
              height: '32px',
              borderRadius: '6px',
              border: '1px solid rgba(255, 255, 255, 0.1)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: 'rgba(255, 255, 255, 0.03)',
              color: '#94a3b8'
            }}
            title="Calibrated Hardware Secure"
          >
            <Shield size={16} />
          </div>
        </div>

      </div>
    </header>
  );
}

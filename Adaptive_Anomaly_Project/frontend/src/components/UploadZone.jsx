import React, { useState } from 'react';
import { Box, Upload, Scan, ArrowRight, CheckCircle2, AlertTriangle, ShieldCheck, HelpCircle } from 'lucide-react';

export default function UploadZone({
  selectedProduct,
  setSelectedProduct,
  samples,
  onSelectSample,
  selectedSample,
  onFileUpload,
  activeFileName,
  onAnalyze,
  isLoading,
  hasImage
}) {
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onFileUpload(e.dataTransfer.files[0]);
    }
  };

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files[0]) {
      onFileUpload(e.target.files[0]);
    }
  };

  // Map backend sample items to standard benchmark inputs
  const benchmarkButtons = [
    {
      id: 'normal',
      label: 'Normal reference',
      type: 'good',
      sample: samples.find((s) => s.expected === 'NORMAL' || s.id?.includes('good')) || samples[0]
    },
    {
      id: 'large_defect',
      label: 'Surface defect',
      type: 'anomaly',
      sample: samples.find((s) => s.id?.includes('large') || s.type?.includes('Fracture')) || samples[1]
    },
    {
      id: 'small_chip',
      label: 'Edge damage',
      type: 'anomaly',
      sample: samples.find((s) => s.id?.includes('small') || s.type?.includes('Chip')) || samples[2]
    },
    {
      id: 'contamination',
      label: 'Unknown sample',
      type: 'anomaly',
      sample: samples.find((s) => s.id?.includes('contamination') || s.type?.includes('Contamination')) || samples[3]
    }
  ];

  return (
    <div className="aegis-card" style={{ padding: '22px' }}>
      
      {/* Card Header: INSPECTION SETUP */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: '20px' }}>
        <div>
          <span className="aegis-category-label">Inspection Setup</span>
          <h2 className="aegis-card-title">Target Product & Input</h2>
        </div>
        <Box size={18} color="#64748b" />
      </div>

      {/* Product Category Dropdown */}
      <div style={{ marginBottom: '20px' }}>
        <label style={{ display: 'block', fontSize: '0.74rem', fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: '8px' }}>
          Product Category
        </label>
        <div style={{ position: 'relative' }}>
          <select
            value={selectedProduct}
            onChange={(e) => setSelectedProduct(e.target.value)}
            style={{
              width: '100%',
              background: '#070d17',
              color: '#f8fafc',
              border: '1px solid rgba(14, 165, 233, 0.25)',
              padding: '11px 14px',
              borderRadius: '7px',
              fontSize: '0.9rem',
              fontWeight: 600,
              cursor: 'pointer',
              outline: 'none',
              appearance: 'none',
              WebkitAppearance: 'none'
            }}
          >
            <option value="Bottle">Bottle</option>
            <option value="Tile">Tile</option>
            <option value="Cable">Cable</option>
            <option value="Capsule">Capsule</option>
            <option value="Metal Nut">Metal Nut</option>
          </select>
          <div style={{ position: 'absolute', right: '14px', top: '50%', transform: 'translateY(-50%)', pointerEvents: 'none', color: '#64748b', fontSize: '0.75rem' }}>
            ▼
          </div>
        </div>
      </div>

      {/* Inspection Image Dropzone */}
      <div style={{ marginBottom: '22px' }}>
        <label style={{ display: 'block', fontSize: '0.74rem', fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: '8px' }}>
          Inspection Image
        </label>

        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => document.getElementById('aegis-file-input').click()}
          style={{
            border: isDragging ? '1px dashed #00e5ff' : '1px dashed rgba(14, 165, 233, 0.25)',
            borderRadius: '8px',
            padding: '28px 16px',
            textAlign: 'center',
            background: isDragging ? 'rgba(0, 229, 255, 0.05)' : '#060c14',
            cursor: 'pointer',
            transition: 'all 0.2s ease'
          }}
        >
          <input
            id="aegis-file-input"
            type="file"
            accept="image/*"
            style={{ display: 'none' }}
            onChange={handleFileInput}
          />

          <div
            style={{
              width: '40px',
              height: '40px',
              borderRadius: '8px',
              background: 'rgba(0, 229, 255, 0.08)',
              border: '1px solid rgba(0, 229, 255, 0.25)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              margin: '0 auto 12px'
            }}
          >
            <Upload size={18} color="#00e5ff" />
          </div>

          <div style={{ fontSize: '0.9rem', fontWeight: 700, color: '#f8fafc', marginBottom: '4px' }}>
            {activeFileName ? activeFileName : 'Upload inspection image'}
          </div>

          <div style={{ fontSize: '0.74rem', color: '#64748b' }}>
            {activeFileName ? 'Click to replace with another file' : 'PNG or JPEG · high-resolution recommended'}
          </div>
        </div>
      </div>

      {/* Benchmark Inputs (2x2 Grid) */}
      <div style={{ marginBottom: '22px' }}>
        <label style={{ display: 'block', fontSize: '0.74rem', fontWeight: 700, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: '10px' }}>
          Benchmark Inputs
        </label>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px' }}>
          {benchmarkButtons.map((btn) => {
            const isSelected = selectedSample?.id === btn.sample?.id;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => btn.sample && onSelectSample(btn.sample)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '11px 12px',
                  borderRadius: '7px',
                  background: isSelected ? 'rgba(0, 229, 255, 0.12)' : '#070d17',
                  border: isSelected ? '1px solid #00e5ff' : '1px solid rgba(255, 255, 255, 0.08)',
                  color: isSelected ? '#00e5ff' : '#cbd5e1',
                  fontSize: '0.82rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                  textAlign: 'left',
                  transition: 'all 0.15s ease'
                }}
              >
                <Scan size={14} color={isSelected ? '#00e5ff' : '#64748b'} />
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {btn.label}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Run Analysis Button */}
      <button
        onClick={onAnalyze}
        disabled={isLoading}
        style={{
          width: '100%',
          padding: '13px 18px',
          borderRadius: '7px',
          border: 'none',
          background: !isLoading
            ? 'linear-gradient(90deg, #0e7490 0%, #0891b2 100%)'
            : 'rgba(255, 255, 255, 0.05)',
          color: '#ffffff',
          fontSize: '0.9rem',
          fontWeight: 700,
          cursor: !isLoading ? 'pointer' : 'not-allowed',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          boxShadow: !isLoading ? '0 4px 18px rgba(8, 145, 178, 0.35)' : 'none',
          transition: 'all 0.2s ease',
          opacity: isLoading ? 0.7 : 1
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Scan size={16} />
          <span>{isLoading ? 'Running Analysis...' : 'Run analysis'}</span>
        </div>
        <ArrowRight size={16} />
      </button>

    </div>
  );
}

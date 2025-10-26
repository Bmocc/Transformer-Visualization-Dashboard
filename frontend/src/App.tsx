import React, { useEffect, useMemo, useRef, useState } from 'react'
import { marked } from 'marked'

type TopkRec = { step: number; chosen: string; alternatives: [number, string, number][]; abs_idx?: number }
type EntropyRec = { step: number; entropy: number }
type AttentionLayer = { layer: number; attention: number[][] }
type AttentionEntry = { token: string; layers: AttentionLayer[]; abs_idx?: number }
type Data = {
  metadata: { prompt: string; generated_text: string; num_tokens: number; num_layers: number; num_heads: number; prompt_length: number }
  tokens: string[]
  topk_history: TopkRec[]
  entropy_history: EntropyRec[]
  attention_data: AttentionEntry[]
  attention_data_mixed?: (AttentionEntry & { abs_idx: number })[]
  _run?: { id: string; images?: string[] }
}

const API_BASE = (import.meta as any).env?.VITE_API_BASE || '/api'

export default function App() {
  marked.setOptions({ breaks: true, gfm: true })
  const [prompt, setPrompt] = useState('Explain transformers in one sentence.')
  const [loading, setLoading] = useState(false)
  const [progress, setProgress] = useState<{ pct: number; stage?: string; message?: string; log_url?: string } | null>(null)
  const [error, setError] = useState<string>('')
  const [data, setData] = useState<Data | null>(null)
  const [history, setHistory] = useState<{ id: string; mtime: number; prompt?: string; name?: string }[]>([])
  const [renaming, setRenaming] = useState<string | null>(null)
  const [renameValue, setRenameValue] = useState<string>("")
  const promptRef = useRef<HTMLTextAreaElement | null>(null)

  // Selection state
  const [absIdx, setAbsIdx] = useState(0)
  const [layer, setLayer] = useState(25)
  const [head, setHead] = useState(-1)
  const [mode, setMode] = useState<'attention' | 'confidence' | 'entropy' | 'compare'>('attention')

  const T0 = data?.metadata?.prompt_length ?? 0
  const genIdx = useMemo(() => (absIdx >= T0 ? absIdx - T0 : null), [absIdx, T0])
  const isPrompt = useMemo(() => absIdx < T0, [absIdx, T0])

  // Plotly refs
  const attRef = useRef<HTMLDivElement | null>(null)
  const confRef = useRef<HTMLDivElement | null>(null)
  const entRef = useRef<HTMLDivElement | null>(null)

  const findTopkForAbsIdx = (idx: number): TopkRec | null => {
    if (!data?.topk_history) return null
    let rec = data.topk_history.find((r) => (r as any).abs_idx === idx)
    if (!rec) {
      const gi = idx - T0
      if (gi >= 0 && gi < data.topk_history.length) rec = data.topk_history[gi]
    }
    return rec || null
  }

  const getAttentionForAbsIdx = (idx: number): AttentionEntry | null => {
    if (!isPrompt && Array.isArray(data?.attention_data)) {
      const gi = idx - T0
      return data!.attention_data[gi] || null
    }
    if (Array.isArray(data?.attention_data_mixed)) {
      return data!.attention_data_mixed!.find((e) => e.abs_idx === idx) || null
    }
    return null
  }

  const renderAttention = () => {
    if (!attRef.current || !data) return
    const entry = getAttentionForAbsIdx(absIdx)
    if (!entry) { (window as any).Plotly?.purge(attRef.current); return }
    const layerData = entry.layers.find((l) => l.layer === layer) || entry.layers[0]
    if (!layerData) { (window as any).Plotly?.purge(attRef.current); return }
    let Z = (layerData.attention || []).map((row) => row.map((v) => Number(v)))
    if (head >= 0) Z = [Z[head]]
    const cols = Z?.[0]?.length || 0
    const end = absIdx + 1
    const start = Math.max(0, end - cols)
    const ctx = (data.tokens || []).slice(start, end).map((t) => t.replace('▁', ' '))
    const titlePrefix = isPrompt ? 'PROMPT' : (genIdx === 0 ? 'GENERATED' : `Gen step ${genIdx}`)
    const trace = { z: Z, x: ctx, y: head >= 0 ? [`Head ${head}`] : Array.from({ length: Z.length }, (_, i) => `h${i}`), type: 'heatmap', colorscale: 'Viridis', showscale: true, hovertemplate: 'Head: %{y}<br>Token: %{x}<br>Attention: %{z:.4f}<extra></extra>' }
    const layout = { title: `Attention Pattern - ${titlePrefix} - Layer ${layer}`, xaxis: { title: 'Context Tokens', tickangle: -45 }, yaxis: { title: head >= 0 ? 'Head' : 'Heads' }, margin: { l: 80, r: 50, t: 80, b: 120 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)' }
    ;(window as any).Plotly?.newPlot(attRef.current, [trace], layout, { responsive: true })
  }

  const renderConfidence = () => {
    if (!confRef.current || !data) return
    const steps = data.topk_history.map((h) => h.step)
    const confidences = data.topk_history.map((h) => h.alternatives?.[0]?.[2] ?? 0)
    const tokens = data.topk_history.map((h) => (h.chosen || '').replace('▁', ' '))
    const trace = { x: steps, y: confidences, mode: 'lines+markers', type: 'scatter', name: 'Confidence', line: { color: 'rgb(102, 126, 234)', width: 3 }, marker: { size: 8, color: confidences, colorscale: 'RdYlGn', showscale: true, colorbar: { title: 'Confidence' } }, text: tokens, hovertemplate: 'Step %{x}<br>Token: %{text}<br>Confidence: %{y:.2%}<extra></extra>' }
    const threshold = { x: steps, y: Array(steps.length).fill(0.5), mode: 'lines', name: '50% Threshold', line: { color: 'red', width: 2, dash: 'dash' }, hoverinfo: 'skip' }
    const layout = { title: 'Model Confidence Over Time', xaxis: { title: 'Generation Step' }, yaxis: { title: 'Top-1 Probability', range: [0, 1] }, showlegend: true, margin: { l: 80, r: 50, t: 80, b: 80 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)' }
    ;(window as any).Plotly?.newPlot(confRef.current, [trace, threshold], layout, { responsive: true })
  }

  const renderEntropy = () => {
    if (!entRef.current || !data) return
    const steps = data.entropy_history.map((h) => h.step)
    const entropies = data.entropy_history.map((h) => h.entropy)
    const tokens = data.topk_history.map((h) => (h.chosen || '').replace('▁', ' '))
    const sorted = [...entropies].sort((a, b) => a - b)
    const median = sorted[Math.floor(sorted.length / 2)] || 0
    const colors = entropies.map((e) => (e < median ? 'rgb(132, 250, 176)' : e < sorted[Math.floor(sorted.length * 0.75)] ? 'rgb(255, 234, 167)' : 'rgb(253, 121, 168)'))
    const trace = { x: steps, y: entropies, type: 'bar', marker: { color: colors }, text: tokens, hovertemplate: 'Step %{x}<br>Token: %{text}<br>Entropy: %{y:.2f}<extra></extra>' }
    const medianLine = { x: steps, y: Array(steps.length).fill(median), mode: 'lines', name: 'Median', line: { color: 'blue', width: 2, dash: 'dash' } }
    const layout = { title: 'Generation Uncertainty (Entropy)', xaxis: { title: 'Generation Step' }, yaxis: { title: 'Entropy (nats)', range: [0, Math.max(...entropies, 1) * 1.1] }, showlegend: true, margin: { l: 80, r: 50, t: 80, b: 80 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)' }
    ;(window as any).Plotly?.newPlot(entRef.current, [trace, medianLine], layout, { responsive: true })
  }

  useEffect(() => {
    if (!data) return
    if (mode === 'attention') renderAttention()
    else if (mode === 'confidence') renderConfidence()
    else if (mode === 'entropy') renderEntropy()
  }, [data, mode, absIdx, layer, head])

  // Load history on mount
  const loadHistory = async () => {
    try {
      const res = await fetch(`${API_BASE}/history`)
      if (res.ok) {
        const items = await res.json()
        setHistory(items.map((it: any) => ({ id: it.id, mtime: it.mtime, prompt: it.prompt, name: it.name })))
      }
    } catch {}
  }
  useEffect(() => { loadHistory() }, [])

  const onRun = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    setData(null)
    setProgress({ pct: 0, stage: 'starting' })
    try {
      const res = await fetch(`${API_BASE}/run/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt }) })
      if (!res.ok) throw new Error(await res.text())
      const { run_id } = await res.json()
      const es = new EventSource(`${API_BASE}/progress/${run_id}`)
      es.onmessage = async (ev) => {
        try {
          const payload = JSON.parse(ev.data)
          if (payload.type === 'error') {
            es.close()
            setProgress({ pct: payload.pct ?? 0, stage: payload.stage, message: payload.message, log_url: payload.log_url })
            setError(payload.error || 'Unknown error')
            setLoading(false)
            return
          }
          if (typeof payload.pct === 'number') setProgress({ pct: payload.pct, stage: payload.stage, message: payload.message, log_url: payload.log_url })
          if (payload.done) {
            es.close()
            const r = await fetch(`${API_BASE}/result/${run_id}`)
            if (r.status === 200) {
              const body = await r.json()
              if (body?.type === 'result') setData(body.data)
              else setData(body) // fallback
              setAbsIdx(0)
            } else if (r.status === 500) {
              const body = await r.json().catch(async () => ({ error: await r.text() }))
              setError(body?.error || 'Run failed')
            } else {
              const body = await r.json().catch(async () => ({ msg: await r.text() }))
              if (body?.type === 'error') setError(body.error || 'Run failed')
            }
            setLoading(false)
          }
        } catch {}
      }
    } catch (err: any) {
      setError(String(err))
      setLoading(false)
    }
  }
  // Keyboard navigation for steps: ArrowLeft/ArrowRight
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (!data?.topk_history) return
      if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
        const max = data.topk_history.length - 1
        const cur = Math.max(0, Math.min(max, (genIdx ?? 0)))
        const next = ev.key === 'ArrowLeft' ? Math.max(0, cur - 1) : Math.min(max, cur + 1)
        setAbsIdx(T0 + next)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [data, genIdx, T0])

  const topkRec = !isPrompt ? findTopkForAbsIdx(absIdx) : null

  return (
    <div className="dashboard-container">
    <div className="layout">
      <aside className="sidebar">
        <div className="sidebar-header">
          <strong>History</strong>
          <button className="info-badge" style={{ cursor: 'pointer', border: 'none' }} onClick={loadHistory}>Refresh</button>
        </div>
        <div className="sidebar-list">
        {history.length === 0 && <div className="chat-meta">No runs yet</div>}
        {history.map((h) => (
          <div key={h.id} className="chat-item" onClick={async () => {
            const r = await fetch(`${API_BASE}/result/${h.id}`)
            if (r.ok) {
              const body = await r.json()
              const payload = body?.type === 'result' ? body.data : body
              setData(payload)
              setAbsIdx(0)
            }
          }}>
            <div style={{ flex: 1, minWidth: 0 }}>
              {renaming === h.id ? (
                <input autoFocus value={renameValue} onChange={(e) => setRenameValue(e.target.value)} onKeyDown={async (e) => {
                  if (e.key === 'Enter') {
                    await fetch(`${API_BASE}/history/${h.id}/rename`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: renameValue }) })
                    setRenaming(null)
                    loadHistory()
                  } else if (e.key === 'Escape') {   
                    setRenaming(null)
                  }
                }} onClick={(e) => e.stopPropagation()} style={{ width: '100%' }} />
              ) : (
                <div className="chat-title">{h.name || (h.prompt?.split('\n')[0] || '(no prompt)')}</div>
              )}
              <div className="chat-meta">{new Date(h.mtime * 1000).toLocaleString()}</div>
            </div>
            <div className="chat-actions" onClick={(e) => e.stopPropagation()}>
              {renaming === h.id ? (
                <button title="Save" onClick={async () => { await fetch(`${API_BASE}/history/${h.id}/rename`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: renameValue }) }); setRenaming(null); loadHistory(); }}>💾</button>
              ) : (
                <button title="Rename" onClick={() => { setRenaming(h.id); setRenameValue(h.name || ''); }}>✏️</button>
              )}
              <button title="Delete" onClick={async () => { if (confirm('Delete this run?')) { await fetch(`${API_BASE}/history/${h.id}`, { method: 'DELETE' }); loadHistory(); if (data?._run?.id === h.id) { setData(null); } } }}>🗑️</button>
            </div>
          </div>
        ))}
        </div>
      </aside>

      <div>
      <div className="header">
        <h1>🧠 Transformer Visualization Dashboard</h1>
        <p>Interactive exploration of attention mechanisms, token generation, and model internals</p>
        {loading && (
          <div className="progress" aria-label="Running model" title={progress?.stage || 'running'}>
            <div className="progress-bar determinate" style={{ width: `${Math.min(100, Math.max(0, progress?.pct ?? 0))}%` }} />
            <div style={{ marginTop: 8, color: '#555', fontSize: 12 }}>{progress?.stage || 'running'} {typeof progress?.pct === 'number' ? `(${progress.pct}%)` : ''}</div>
          </div>
        )}
        <form onSubmit={onRun} style={{ marginTop: 16, display: 'grid', gap: 12, gridTemplateColumns: '1fr auto' }}>
          <div className="control-group" style={{ gridColumn: '1 / -1' }}>
            <label>Prompt</label>
            <textarea ref={promptRef} value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={3} placeholder="Enter a prompt..." />
          </div>
          <div style={{ alignSelf: 'end', justifySelf: 'end', display: 'flex', gap: 8 }}>
            <button type="button" className="info-badge" style={{ cursor: 'pointer', border: 'none' }} onClick={() => { setData(null); setError(''); setProgress(null); setAbsIdx(0); setMode('attention'); promptRef.current?.focus(); window.scrollTo({ top: 0, behavior: 'smooth' }); }}>New Run</button>
            <button type="submit" disabled={loading} className="info-badge" style={{ cursor: 'pointer', border: 'none' }}>{loading ? 'Running…' : 'Run'}</button>
          </div>
        </form>
        {error && (
          <div className="error-card">
            <div dangerouslySetInnerHTML={{ __html: marked(error) }} />
            {progress?.log_url && (
              <div style={{ marginTop: 8 }}>
                <a href={progress.log_url} target="_blank" rel="noreferrer" style={{ color: '#7a0b1b', textDecoration: 'underline' }}>View logs</a>
              </div>
            )}
          </div>
        )}
      </div>
      <div className="viz-card viz-card-full">
        <h3>📝 Generated Text <span className="info-badge">Click tokens to explore</span></h3>
        <div className="token-display">
          {!data ? (
            <div className="loading">Awaiting run…</div>
          ) : (
            <>
              <div style={{ width: '100%', fontWeight: 700, marginBottom: 10, color: '#764ba2' }}>📝 Prompt Tokens</div>
              {(data.tokens || []).slice(0, T0).map((tok, idx) => (
                <div key={idx} className={`token token-green ${absIdx === idx ? 'selected' : ''}`} onClick={() => setAbsIdx(idx)}>
                  {tok.replace('▁', ' ')}
                </div>
              ))}
              <div style={{ width: '100%', height: 2, background: 'linear-gradient(90deg, #667eea, #764ba2)', margin: '15px 0' }} />
              <div style={{ width: '100%', fontWeight: 700, marginBottom: 10, color: '#667eea' }}>🤖 Generated Tokens</div>
              {(data.topk_history || []).map((item, idx) => {
                const abs = T0 + idx
                const conf = item.alternatives?.[0]?.[2] ?? 0
                const tone = conf > 0.7 ? 'token-green' : conf > 0.4 ? 'token-yellow' : 'token-red'
                return (
                  <div key={idx} className={`token ${tone} ${absIdx === abs ? 'selected' : ''}`} onClick={() => setAbsIdx(abs)}>
                    {(item.chosen || '').replace('▁', ' ')}
                  </div>
                )
              })}
            </>
          )}
        </div>
      </div>

      {/* History pane removed in favor of sidebar list */}

      {data?._run?.images && data._run.images.length > 0 && (
        <div className="viz-card viz-card-full" style={{ marginTop: 25 }}>
          <h3>🖼️ Generated Images</h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
            {data._run.images.map((url, idx) => (
              <a key={idx} href={url} target="_blank" rel="noreferrer" style={{ textDecoration: 'none', color: 'inherit' }}>
                <div style={{ background: '#fafafa', border: '1px solid #eee', borderRadius: 8, padding: 8 }}>
                  <img src={url} alt={`viz-${idx}`} style={{ width: '100%', height: 160, objectFit: 'contain' }} />
                  <div style={{ marginTop: 6, fontSize: 12, color: '#555', textAlign: 'center' }}>{url.split('/').pop()}</div>
                </div>
              </a>
            ))}
          </div>
        </div>
      )}

      <div className="viz-grid">
        <div className="viz-card">
          <h3>📊 Current Step Statistics</h3>
          <div style={{ margin: '6px 0 10px 0' }}>
            <span className="info-badge" id="stat-type">{isPrompt ? 'PROMPT' : 'GENERATED'}</span>
            {!isPrompt && (genIdx ?? 0) !== 0 ? (
              <span id="stat-pos" style={{ marginLeft: 8, color: '#555' }}>abs {absIdx} (gen index {genIdx})</span>
            ) : (
              <span id="stat-pos" style={{ marginLeft: 8, color: '#555' }}>abs {absIdx}{isPrompt ? ` (prompt index ${absIdx})` : ''}</span>
            )}
          </div>
          <div className="stats-grid">
            <div className="stat-box">
              <div className="value" id="statConfidence">{!isPrompt && topkRec ? `${(topkRec.alternatives?.[0]?.[2] * 100).toFixed(1)}%` : '--'}</div>
              <div className="label">Confidence</div>
            </div>
            <div className="stat-box">
              <div className="value" id="statEntropy">{!isPrompt && data?.entropy_history?.[genIdx ?? 0]?.entropy != null ? data!.entropy_history![genIdx!].entropy.toFixed(2) : '--'}</div>
              <div className="label">Entropy</div>
            </div>
            <div className="stat-box">
              <div className="value" id="statToken">{!isPrompt && topkRec ? (topkRec.chosen || '').replace('▁', ' ') : '--'}</div>
              <div className="label">Token</div>
            </div>
          </div>
        </div>

        <div className="viz-card">
          <h3>🎯 Top-10 Token Choices</h3>
          <table className="topk-table" id="topkTable">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Token</th>
                <th>Probability</th>
                <th>Bar</th>
              </tr>
            </thead>
            <tbody>
              {isPrompt || !topkRec ? (
                <tr><td colSpan={4}><em>Top-k not available for prompt tokens.</em></td></tr>
              ) : (
                (topkRec.alternatives || []).map((alt, i) => (
                  <tr key={i} className={i === 0 ? 'rank-1' : ''}>
                    <td><strong>{i + 1}</strong></td>
                    <td><code>{(alt[1] || '').replace('▁', ' ')}</code></td>
                    <td><strong>{((alt[2] || 0) * 100).toFixed(2)}%</strong></td>
                    <td><div className="prob-bar" style={{ width: `${(alt[2] || 0) * 100}%` }} /></td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="viz-card viz-card-full">
        <h3>🔥 Main Visualization</h3>
        <div className="controls" style={{ marginTop: 10 }}>
          <div className="control-group">
            <label>Generation Step</label>
            <input type="range" min={0} max={Math.max(0, (data?.topk_history?.length || 1) - 1)} value={genIdx ?? 0} onChange={(e) => setAbsIdx(T0 + Number(e.target.value))} />
            {/* Arrow navigation under the bar */}
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 16, marginTop: 8 }}>
              <button type="button"
                onClick={() => { if (data?.topk_history) { const max = data.topk_history.length - 1; const cur = Math.max(0, Math.min(max, (genIdx ?? 0))); const next = Math.max(0, cur - 1); setAbsIdx(T0 + next); } }}
                style={{ background: 'transparent', border: 'none', cursor: 'pointer', fontSize: 18, color: '#764ba2' }} aria-label="Previous step">&lt;</button>
              <div style={{ minWidth: 80, textAlign: 'center', fontWeight: 600 }}>Step {genIdx ?? '—'}</div>
              <button type="button"
                onClick={() => { if (data?.topk_history) { const max = data.topk_history.length - 1; const cur = Math.max(0, Math.min(max, (genIdx ?? 0))); const next = Math.min(max, cur + 1); setAbsIdx(T0 + next); } }}
                style={{ background: 'transparent', border: 'none', cursor: 'pointer', fontSize: 18, color: '#764ba2' }} aria-label="Next step">&gt;</button>
            </div>
          </div>
          <div className="control-group">
            <label>Layer</label>
            <select value={layer} onChange={(e) => setLayer(Number((e.target as HTMLSelectElement).value))}>
              <option value="0">Layer 0 (Early)</option>
              <option value="12">Layer 12 (Middle)</option>
              <option value="25">Layer 25 (Late)</option>
            </select>
          </div>
          <div className="control-group">
            <label>Head</label>
            <select value={head} onChange={(e) => setHead(Number((e.target as HTMLSelectElement).value))}>
              <option value="-1">All Heads (Average)</option>
              {Array.from({ length: data?.metadata?.num_heads || 0 }, (_, i) => (
                <option key={i} value={i}>Head {i}</option>
              ))}
            </select>
          </div>
          <div className="control-group">
            <label>Visualization Mode</label>
            <select value={mode} onChange={(e) => setMode((e.target as HTMLSelectElement).value as any)}>
              <option value="attention">Attention Heatmap</option>
              <option value="confidence">Confidence Over Time</option>
              <option value="entropy">Uncertainty Analysis</option>
            </select>
          </div>
        </div>
        <div id="mainViz">
          <div id="attentionHeatmap" ref={attRef} style={{ display: mode === 'attention' ? 'block' : 'none' }} />
          <div id="confidenceChart" ref={confRef} style={{ display: mode === 'confidence' ? 'block' : 'none' }} />
          <div id="entropyChart" ref={entRef} style={{ display: mode === 'entropy' ? 'block' : 'none' }} />
          <div id="layerCompare" style={{ display: 'none' }} />
        </div>
      </div>
      </div>
    </div>
    </div>
  )
}

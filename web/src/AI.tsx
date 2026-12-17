import { useState } from 'react'
import { api, json, useApi } from './api'
import type { Analysis, ExplanationView, Page, Prediction, RegistryModel } from './api'
import { percent } from './data'
import { Badge, PageHeader, Panel } from './ui'

const errorText = (error: unknown) => error instanceof Error ? error.message : 'The request could not be completed.'
const score = (value: number | null | undefined) => value == null ? '—' : percent(value, 2)

export function useInventory(revision = 0) {
  return useApi<{ items: RegistryModel[]; service: string }>('/model-inventory', revision)
}

export function Models() {
  const [revision, setRevision] = useState(0)
  const inventory = useInventory(revision)
  return <>
    <PageHeader tag="AI operations" title="Model Management" description="Review registered artifacts, internal-validation results, and worker readiness.">
      <button className="button secondary compact" onClick={() => setRevision(revision + 1)}>Refresh registry</button>
    </PageHeader>
    {inventory.loading && <p role="status">Loading model registry…</p>}
    {inventory.error && <p role="alert" className="empty">{inventory.error}</p>}
    {inventory.data && <Panel title="Registered models" description="Historical results and the new controlled research run use different experimental protocols.">
      <p className="muted">Worker: {inventory.data.service} · {inventory.data.items.filter(row => row.available).length} active</p>
      {inventory.data.items.length === 0 && <p className="empty">No registry is configured.</p>}
      <div className="live-table" tabIndex={0} role="region" aria-label="Model registry"><table>
        <thead><tr><th>Model / run</th><th>Execution</th><th>Custody</th><th>Artifact</th><th>Internal validation</th><th>Saved threshold</th></tr></thead>
        <tbody>{inventory.data.items.map(row => <tr key={row.model.id}>
          <td><strong>{row.model.name}</strong><br/><small>{row.source_run}</small></td>
          <td><Badge tone={row.available ? 'green' : 'amber'}>{row.available ? 'Active' : 'Unavailable'}</Badge></td>
          <td>{row.custody.replaceAll('_', ' ')}</td><td title={row.model.artifact_sha256}>{row.artifact_verified ? 'Verified for execution' : 'Manifest digest recorded'}</td>
          <td>{row.validation_result
            ? <>{score(row.validation_result.f1)} <small>{row.validation_result.metric}</small></>
            : <>{score(row.historical_metrics.f1)} <small>Historical F1</small></>}</td>
          <td>{row.model.decision_threshold?.toFixed(6) ?? '—'}
            {row.threshold_basis === 'historical_descriptive_infeasible' ? ' · descriptive' :
              row.validation_result?.jointly_feasible === false ? ' · research only, target infeasible' : ''}</td>
        </tr>)}</tbody>
      </table></div>
    </Panel>}
  </>
}

export function Predictions({items}: {items: Prediction[]}) {
  if (!items.length) return <p className="empty">No predictions are stored for this selection.</p>
  return <div className="live-table" tabIndex={0} role="region" aria-label="Analysis results"><table>
    <thead><tr><th>Flow</th><th>Classification</th><th>Attack score</th><th>Threshold</th><th>Model</th><th>Latency</th></tr></thead>
    <tbody>{items.map(row => <tr key={row.id}><td><code title={row.flow_id}>{row.flow_id.slice(0, 8)}</code></td>
      <td>{row.predicted_class}</td><td>{score(row.attack_score ?? (row.task === 'binary' ? row.output_score : null))}</td>
      <td>{score(row.decision_threshold)}</td><td title={row.model_sha256}>{row.model ?? row.model_version_id} {row.version}</td>
      <td>{row.latency_ms == null ? '—' : `${row.latency_ms.toFixed(2)} ms`}</td></tr>)}</tbody>
  </table></div>
}

export function AnalysisControls({ selected, flowId, batchId, revision, refresh }: {
  selected: string[]; flowId: string; batchId: string; revision: number; refresh: () => void
}) {
  const inventory = useInventory(revision)
  const active = inventory.data?.items.filter(entry => entry.available) ?? []
  const [modelId, setModelId] = useState('')
  const id = active.find(row => row.model.id === modelId)?.model.id ?? active[0]?.model.id
  const [result, setResult] = useState<Prediction[]>([])
  const [progress, setProgress] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function analyze(kind: 'single' | 'selected' | 'batch') {
    if (!id) return
    setBusy(true); setError(''); setResult([]); setProgress('Submitting analysis…')
    try {
      if (kind === 'batch') {
        let offset: number | null = 0
        let done = 0
        while (offset !== null) {
          const out: Analysis = await api(`/models/${id}/analyze-import/${batchId}?offset=${offset}`, json('POST', {}))
          done += out.items.length
          offset = out.next_offset ?? null
          setResult(previous => [...previous, ...out.items].slice(-100))
          setProgress(`${done} of ${out.total} flows processed. Showing the latest 100 results.`)
        }
      } else {
        const out = await api<Analysis>(`/models/${id}/predict-batch`, json('POST', {
          flow_ids: kind === 'single' ? [flowId] : selected,
        }))
        setResult(out.items)
        setProgress(`${out.created} new predictions · ${out.reused} reused`)
      }
      refresh()
    } catch (failure) {
      setError(errorText(failure) + (kind === 'batch' ? ' Completed windows remain saved. Retrying reuses them.' : ''))
    } finally {
      setBusy(false)
    }
  }

  return <Panel title="Flow analysis" description="Attack scores are model outputs. Calibration has not been validated.">
    <div className="live-controls">
      {active.length > 1 && <label>Active model<select value={id} onChange={event => setModelId(event.target.value)}>
        {active.map(row => <option key={row.model.id} value={row.model.id}>{row.model.name}</option>)}
      </select></label>}
      <button className="button secondary compact" disabled={!id || busy || !flowId} onClick={() => void analyze('single')}>Analyze inspected flow</button>
      <button className="button primary compact" disabled={!id || busy || selected.length === 0} onClick={() => void analyze('selected')}>Analyze selected flows ({selected.length})</button>
      <button className="button secondary compact" disabled={!id || busy || !batchId} onClick={() => void analyze('batch')}>Analyze imported batch</button>
    </div>
    {inventory.error && <p role="alert">{inventory.error}</p>}
    {!id && !inventory.error && <p role="status" className="empty">{inventory.loading ? 'Checking model readiness…' : 'Model unavailable. Registering historical metadata does not activate inference.'}</p>}
    {progress && <p role="status">{progress}</p>}
    {error && <p role="alert">{error}</p>}
    {!!result.length && <Predictions items={result}/>}
  </Panel>
}

function Waterfall({ explanation }: {explanation: NonNullable<ExplanationView['explanation']>}) {
  const base = explanation.base_value
  if (base == null || explanation.output_value == null) return <p className="empty">Output-space metadata is unavailable for this explanation.</p>
  const all = [...explanation.attributions].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
  const top = all.slice(0, 10)
  const remaining = all.slice(10)
  const rows = remaining.length ? [...top, {
    feature: 'Other features', original_feature: 'Aggregate', contribution: remaining.reduce((sum, value) => sum + value.contribution, 0),
  }] : top
  const steps = rows.map((row, index) => {
    const start = base + rows.slice(0, index).reduce((total, previous) => total + previous.contribution, 0)
    return { ...row, start, end: start + row.contribution }
  })
  const lower = Math.min(base, ...steps.map(row => row.end))
  const upper = Math.max(base, ...steps.map(row => row.end))
  const span = upper - lower || 1
  const peak = Math.max(...rows.map(row => Math.abs(row.contribution)), Number.EPSILON)
  return <>
    <p>Base <strong>{base.toFixed(6)}</strong> · Output <strong>{explanation.output_value.toFixed(6)}</strong> · {explanation.output_space?.replaceAll('_', ' ')} · Target {explanation.target_class}</p>
    <ul className="xai-bars" aria-label="Attribution waterfall">
      {steps.map(row => <li key={row.feature}>
        <span>{row.feature}</span><div className="xai-track" aria-hidden="true"><i className={row.contribution >= 0 ? 'plus' : 'minus'}
          style={{left: `${(Math.min(row.start, row.end) - lower) / span * 100}%`, width: `${Math.abs(row.contribution) / span * 100}%`}}/></div>
        <code>{row.end.toFixed(5)}</code>
      </li>)}
    </ul>
    <h3>Signed contributions</h3>
    <ul className="xai-bars" aria-label="Signed feature attribution">
      {rows.map(row => <li key={row.feature}><span title={row.original_feature}>{row.feature}</span>
        <div className="xai-track xai-signed" aria-hidden="true"><i className={row.contribution >= 0 ? 'plus' : 'minus'}
          style={{left: `${row.contribution < 0 ? 50 - Math.abs(row.contribution) / peak * 50 : 50}%`,
                  width: `${Math.abs(row.contribution) / peak * 50}%`}}/></div><code>{row.contribution.toFixed(5)}</code></li>)}
    </ul>
  </>
}

export function ConnectedExplainability() {
  const [selected, setSelected] = useState('')
  const [revision, setRevision] = useState(0)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const predictions = useApi<Page<Prediction>>('/predictions?limit=100', revision)
  const detail = useApi<ExplanationView>(selected ? `/predictions/${selected}/explanation-view` : null, revision)
  const content = detail.data
  async function generate() {
    if (!content?.prediction.service_model_id) return
    setBusy(true); setError('')
    try {
      await api(`/models/${content.prediction.service_model_id}/predictions/${selected}/explanation`, json('POST', {}))
      setRevision(revision + 1)
    } catch (failure) { setError(errorText(failure)) }
    finally { setBusy(false) }
  }
  return <>
    <PageHeader tag="AI operations" title="Explainability Center" description="Inspect validated contributions for stored model predictions."/>
    <Panel title="Prediction evidence">
      {predictions.loading && <p role="status">Loading predictions…</p>}
      {predictions.error && <p role="alert">{predictions.error}</p>}
      {predictions.data?.items.length === 0 && <p className="empty">No real predictions are available to explain.</p>}
      {!!predictions.data?.items.length && <div className="live-controls"><label>Prediction<select aria-label="Prediction" value={selected}
        onChange={event => {setSelected(event.target.value); setError('')}}>
        <option value="">Choose a prediction</option>{predictions.data.items.map(row =>
          <option key={row.id} value={row.id}>{row.predicted_class} · {row.id.slice(0, 8)}</option>)}
      </select></label></div>}
      {detail.loading && <p role="status">Loading evidence…</p>}
      {(error || detail.error) && <p role="alert">{error || detail.error}</p>}
      {content && <>
        <p className="muted digest">Model {content.prediction.model ?? content.prediction.model_version_id} · {content.prediction.model_sha256}</p>
        {!content.explanation && <><p className="empty">No validated explanation has been saved for this prediction.</p>
          <button className="button primary compact" disabled={busy || !content.prediction.explanation_available}
            onClick={() => void generate()}>Generate explanation</button></>}
        {content.explanation && <>
          <h3>Local attribution waterfall</h3>
          <Waterfall explanation={content.explanation}/>
          <p className="muted digest">{content.explanation.method} {content.explanation.version} · background identity {content.explanation.background_sha256}</p>
        </>}
        {content.global && <><h3>Observed cohort importance</h3><p>Mean absolute attribution across {content.global.sample_count} saved explanations for this target and output space.</p>
          <ul className="bar-list">{content.global.items.slice(0, 10).map(row => <li key={row.feature}>
            <div><span>{row.feature}</span><strong>{row.mean_absolute_contribution.toFixed(6)}</strong></div>
            <progress aria-label={row.feature} value={row.mean_absolute_contribution}
              max={content.global!.items[0].mean_absolute_contribution || 1}/>
          </li>)}</ul></>}
      </>}
    </Panel>
  </>
}

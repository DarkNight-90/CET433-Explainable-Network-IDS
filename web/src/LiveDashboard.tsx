import { useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { Activity as ActivityIcon, Database, Download, RefreshCw, Upload } from 'lucide-react'
import { api, download, json, params, useApi } from './api'
import type { Activity, Alert, AlertStats, AlertStatus, Batch, CaseStatus, Flow, FlowDetail, Investigation, InvestigationDetail, Page, Report, Severity, Summary, System, Traffic } from './api'
import { AnalysisControls, Predictions } from './AI'
import { number, percent } from './data'
import { Badge, PageHeader, Panel } from './ui'

const tabNames = ['Overview', 'Network flows', 'Alerts & investigations', 'Reports'] as const
const severities = ['low', 'medium', 'high', 'critical'] as const
const alertNext: Record<AlertStatus, AlertStatus> = {new: 'acknowledged', acknowledged: 'under_investigation', under_investigation: 'reviewed', reviewed: 'under_investigation'}
const caseNext: Record<CaseStatus, CaseStatus> = {open: 'in_progress', in_progress: 'closed', closed: 'in_progress'}
const text = (value: string) => value.replaceAll('_', ' ').replace(/^\w/, character => character.toUpperCase())
const date = (value: string) => new Date(value).toLocaleString()
const message = (error: unknown) => error instanceof Error ? error.message : 'The operation could not be completed.'

function Resource<T>({ state, children }: { state: ReturnType<typeof useApi<T>>; children: (data: T) => ReactNode }) {
  if (state.loading) return <p role="status" className="muted">Loading…</p>
  if (state.error) return <p role="alert" className="empty">{state.error}</p>
  return state.data === undefined ? null : children(state.data)
}

function Pager<T>({ page, setOffset }: {page: Page<T>; setOffset: (offset: number) => void}) {
  if (page.total <= page.limit) return null
  return <div className="live-controls" aria-label="Pagination">
    <button className="button secondary compact" disabled={!page.offset} onClick={() => setOffset(Math.max(0, page.offset - page.limit))}>Previous</button>
    <span>{page.offset + 1}–{Math.min(page.total, page.offset + page.limit)} of {page.total}</span>
    <button className="button secondary compact" disabled={page.offset + page.limit >= page.total} onClick={() => setOffset(page.offset + page.limit)}>Next</button>
  </div>
}

function useActions(refresh: () => void) {
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  async function run<T>(operation: () => Promise<T>, changed = true): Promise<T | undefined> {
    setPending(true)
    setError('')
    try {
      const result = await operation()
      if (changed) refresh()
      return result
    } catch (failure) { setError(message(failure)); return undefined }
    finally { setPending(false) }
  }
  return { error, pending, run }
}

function Overview({ revision, refresh }: { revision: number; refresh: () => void }) {
  const summary = useApi<Summary>('/dashboard/summary', revision)
  const activity = useApi<Page<Activity>>('/dashboard/activity?limit=8', revision)
  const traffic = useApi<Traffic[]>('/dashboard/traffic', revision)
  const queue = useApi<AlertStats>('/dashboard/alerts', revision)
  const { pending, error, run } = useActions(refresh)
  return <>
    <Resource state={summary}>{data => <div className="stats-grid live-stats">
      {([[data.imported_flows, 'Imported flows'], [data.imported_batches, 'Imported batches'],
        [data.predictions, 'Real predictions'], [data.available_models, 'Available models'],
        [data.alerts, 'Alerts'], [data.investigations, 'Investigations'], [data.attack_predictions ?? 0, 'Attack classifications'], [data.normal_predictions ?? 0, 'Normal classifications']] as const).map(([value, title]) =>
        <div className="panel counter" key={title}><span>{title}</span><strong>{number(value)}</strong></div>)}
    </div>}</Resource>
    <div className="dashboard-charts live-grid">
      <Panel title="Import activity" description="Flow counts grouped by batch creation day (UTC).">
        <Resource state={traffic}>{data => data.length ? <ul className="timeline">{data.map(row => <li key={row.day + row.source_kind}>
          <Database size={15} aria-hidden="true"/><div><strong>{row.day.slice(0, 10)}</strong><span>{number(row.flows)} {row.source_kind === 'synthetic' ? 'synthetic' : 'imported'} flows</span></div>
        </li>)}</ul> : <p className="empty">No flows are recorded yet.</p>}</Resource>
      </Panel>
      <Panel title="Alert distribution" accessory={<ActivityIcon size={19} aria-hidden="true"/>}>
        <Resource state={queue}>{data => <>
          <p>{data.synthetic} synthetic · {data.model_generated} model-generated</p>
          <dl className="attributes">{severities.map(value => <div key={value}><dt>{text(value)}</dt><dd>{data.by_severity[value] ?? 0}</dd></div>)}</dl>
          {Object.keys(data.by_status).length > 0 && <p className="muted">{Object.entries(data.by_status).map(([key,value]) => `${value} ${text(key).toLowerCase()}`).join(' · ')}</p>}
        </>}</Resource>
        <Resource state={summary}>{data => <p className="muted">Cases · {data.case_status.open ?? 0} open · {data.case_status.in_progress ?? 0} in progress · {data.case_status.closed ?? 0} closed</p>}</Resource>
        <Resource state={summary}>{data => {
          const counts = data.labeled_decisions
          if (!counts || !Object.values(counts).some(Boolean)) return <p className="muted">No labeled binary predictions to compare.</p>
          return <><p className="muted">Labeled binary decisions · TP {counts.tp} · FP {counts.fp} · TN {counts.tn} · FN {counts.fn}</p>
            <p className="muted">{Object.entries(data.labeled_rates ?? {}).map(([key, value]) =>
              `${text(key)} ${value === null ? 'unavailable' : percent(value, 2)}`).join(' · ')}</p></>
        }}</Resource>
        <button className="button secondary compact" disabled={pending} onClick={() => void run(() => api<Batch>('/demo/seed', json('POST', {})))}>Load synthetic scenarios</button>
        {error && <p role="alert">{error}</p>}
      </Panel>
    </div>
    <Panel title="Recent activity">
      <Resource state={activity}>{data => data.items.length ? <ul className="timeline">{data.items.map(entry => <li key={entry.id}>
        <ActivityIcon size={16} aria-hidden="true"/><div><strong>{text(entry.action.replace('.', ' · '))}</strong><span>{date(entry.created_at)} · local operator</span></div>
      </li>)}</ul> : <p className="empty">No operational activity yet.</p>}</Resource>
    </Panel>
  </>
}

function Flows({ revision, refresh }: { revision: number; refresh: () => void }) {
  const [file, setFile] = useState<File>()
  const [dataset, setDataset] = useState('local-flows')
  const [filter, setFilter] = useState('')
  const [protocol, setProtocol] = useState('')
  const [offset, setOffset] = useState(0)
  const [batchId, setBatchId] = useState('')
  const [flowId, setFlowId] = useState('')
  const [selected, setSelected] = useState<string[]>([])
  const [imported, setImported] = useState<Batch>()
  const query = { q: filter.trim(), protocol: protocol.trim(), batch_id: batchId }
  const flows = useApi<Page<Flow>>('/flows' + params({...query, limit: 10, offset}), revision)
  const batches = useApi<Page<Batch>>('/batches?limit=100', revision)
  const detail = useApi<FlowDetail>(flowId ? '/flows/' + flowId : null, revision)
  const batch = useApi<Batch>(batchId ? '/batches/' + batchId : null, revision)
  const { run, error, pending } = useActions(refresh)
  async function upload(event: FormEvent) {
    event.preventDefault()
    if (!file) return
    const data = await run(() => api<Batch>('/flows/import' + params({ filename: file.name, dataset }),
      { method: 'POST', headers: { 'Content-Type': 'text/csv' }, body: file }))
    if (data) { setImported(data); setBatchId(data.id); setOffset(0); setFilter(''); setProtocol('') }
  }
  return <>
    <Panel title="Import network flows" description="CSV with the 42 UNSW-NB15 feature headers. Upload an authorized local or synthetic sample."
      accessory={<button className="button secondary compact" disabled={pending}
        onClick={() => void run(() => download('/flows/template', 'cet433-synthetic-example.csv'), false)}>Download synthetic CSV</button>}>
      <form onSubmit={upload} className="live-controls">
        <label>Dataset key<input required maxLength={120} pattern="[a-zA-Z0-9][a-zA-Z0-9_.\-]*" value={dataset} onChange={event => setDataset(event.target.value)}/></label>
        <label>CSV file<input type="file" accept=".csv,text/csv" required onChange={event => setFile(event.target.files?.[0])}/></label>
        <button className="button primary" disabled={pending || !file}><Upload size={16} aria-hidden="true"/> Import CSV</button>
      </form>
      {imported && <p role="status">Imported {number(imported.row_count)} flows from {imported.source_name}.</p>}
      {error && <p role="alert">{error}</p>}
    </Panel>
    <Panel title="Flow inventory" accessory={<button className="button secondary compact" disabled={pending}
      onClick={() => void run(() => download('/flows/export' + params(query), 'network-flows.csv'), false)}><Download size={15} aria-hidden="true"/> CSV export</button>}>
      <div className="live-controls">
        <label>Search flows<input value={filter} onChange={event => { setFilter(event.target.value); setOffset(0) }} placeholder="Protocol, service, dataset"/></label>
        <label>Protocol<input value={protocol} onChange={event => { setProtocol(event.target.value); setOffset(0) }} placeholder="e.g. tcp"/></label>
        <Resource state={batches}>{data => <label>Batch<select value={batchId} onChange={event => { setBatchId(event.target.value); setOffset(0) }}>
          <option value="">All batches</option>{data.items.map(item => <option key={item.id} value={item.id}>{item.dataset_key} · {item.source_name}</option>)}
        </select></label>}</Resource>
      </div>
      <Resource state={batch}>{row => <p className="muted digest">Batch · {row.source_kind} · {row.row_count} rows · SHA-256 {row.source_sha256}</p>}</Resource>
      <Resource state={flows}>{data => data.items.length ? <>
        <div className="live-table" tabIndex={0} role="region" aria-label="Network flow results"><table>
          <thead><tr><th>Select</th><th>Row</th><th>Protocol</th><th>Service</th><th>State</th><th>Duration (s)</th><th>Ground truth</th><th>Details</th></tr></thead>
          <tbody>{data.items.map(row => <tr key={row.id}><td><input type="checkbox" aria-label={`Select flow ${row.row_number} ${row.id.slice(0, 8)}`}
            checked={selected.includes(row.id)} disabled={selected.length >= 100 && !selected.includes(row.id)}
            onChange={event => setSelected(event.target.checked ? [...selected, row.id] : selected.filter(id => id !== row.id))}/></td><td>{row.row_number}</td><td>{row.proto ?? '—'}</td><td>{row.service ?? '—'}</td><td>{row.state ?? '—'}</td><td>{row.dur ?? '—'}</td><td>{row.ground_truth_family ?? 'Unlabeled'}</td>
            <td><button className="button secondary compact" onClick={() => setFlowId(row.id)}>Inspect row {row.row_number}</button></td>
          </tr>)}</tbody>
        </table></div><Pager page={data} setOffset={setOffset}/>
      </> : <p className="empty">No flows match these filters.</p>}</Resource>
    </Panel>
    <AnalysisControls flowId={flowId} batchId={batch.data?.source_kind === 'import' ? batchId : ''} selected={selected} revision={revision} refresh={refresh}/>
    {flowId && <Panel title="Flow details" accessory={<button className="button secondary compact" onClick={() => setFlowId('')}>Close flow</button>}>
      <Resource state={detail}>{row => <><p>Row {row.row_number} · Ground truth: {row.ground_truth_family ?? 'Unlabeled'}</p>
        <dl className="attributes feature-grid">{row.feature_order.map(key => <div key={key}><dt>{key}</dt><dd>{row.features[key] ?? 'Missing'}</dd></div>)}</dl><Predictions items={row.predictions ?? []}/></>}</Resource>
    </Panel>}
  </>
}

function AlertInspector({ selected, revision, pending, update, open }: {
  selected: Alert; revision: number; pending: boolean; update: (patch: Partial<Alert>) => void; open: (id: string | null) => void
}) {
  const flow = useApi<FlowDetail>('/flows/' + selected.flow_id, revision)
  return <Panel title={selected.title} description={selected.context ?? undefined}>
    <div className="live-controls">
      <Badge tone={selected.origin === 'synthetic_demo' ? 'amber' : 'blue'}>{selected.origin === 'synthetic_demo' ? 'Synthetic scenario · no AI prediction' : 'Model-generated'}</Badge>
      <label>Alert severity<select aria-label="Alert severity" value={selected.severity} disabled={pending} onChange={event => update({severity: event.target.value as Severity})}>
        {severities.map(item => <option key={item} value={item}>{text(item)}</option>)}
      </select></label>
      <span>{text(selected.status)}</span>
      <button className="button secondary compact" disabled={pending} onClick={() => update({status: alertNext[selected.status]})}>Set alert {text(alertNext[selected.status]).toLowerCase()}</button>
      <button className="button primary compact" disabled={pending} onClick={() => open(selected.investigation_id)}>{selected.investigation_id ? 'Open investigation' : 'Create investigation'}</button>
    </div>
    <Resource state={flow}>{row => <p className="muted">Flow {row.row_number} · {row.proto ?? 'unknown protocol'} / {row.service ?? 'unknown service'} · {row.dur ?? '—'} s · {row.spkts ?? '—'} source packets</p>}</Resource>
  </Panel>
}

function CaseEditor({ row, revision, refresh }: {row: InvestigationDetail; revision: number; refresh: () => void}) {
  const [note, setNote] = useState('')
  const [findings, setFindings] = useState(row.findings ?? '')
  const [report, setReport] = useState<Report>()
  const { run, pending, error } = useActions(refresh)
  const reports = useApi<Page<Report>>('/reports' + params({ case_id: row.id }), revision)
  const url = '/investigations/' + row.id
  return <Panel title="Investigation details" description={row.title}>
    <div className="live-controls">
      <Badge tone={row.status === 'closed' ? 'green' : 'blue'}>{text(row.status)}</Badge>
      <button className="button secondary compact" disabled={pending} onClick={() => void run(() => api(url, json('PATCH', {status: caseNext[row.status]})))}>Set case {text(caseNext[row.status]).toLowerCase()}</button>
      <button className="button secondary compact" disabled={pending} onClick={async () => {
        const created = await run(() => api<Report>('/reports', json('POST', {investigation_id: row.id})))
        if (created) setReport(created)
      }}>Generate report</button>
      {report && <button className="button secondary compact" disabled={pending} onClick={() => void run(() => download('/reports/' + report.id + '/export', 'investigation-' + report.id + '.json'), false)}>Export generated report</button>}
    </div>
    {error && <p role="alert">{error}</p>}
    <form className="note-form" onSubmit={event => { event.preventDefault(); void run(() => api(url, json('PATCH', { findings: findings.trim() || null }))) }}>
      <label htmlFor="case-findings">Analyst findings</label>
      <textarea id="case-findings" rows={3} maxLength={8000} value={findings} onChange={event => setFindings(event.target.value)}/>
      <button className="button secondary compact" disabled={pending}>Save findings</button>
    </form>
    <form className="note-form" onSubmit={async event => {
      event.preventDefault()
      const result = await run(() => api(url + '/notes', json('POST', {body: note})))
      if (result) setNote('')
    }}>
      <label htmlFor="case-note">Investigation note</label>
      <textarea id="case-note" rows={2} maxLength={8000} value={note} onChange={event => setNote(event.target.value)} disabled={row.status === 'closed'}/>
      <button className="button secondary compact" disabled={pending || !note.trim() || row.status === 'closed'}>Add note</button>
    </form>
    <ul className="timeline">{row.notes.map(entry => <li key={entry.id}><div><strong>{date(entry.created_at)} · local operator</strong><p>{entry.body}</p></div></li>)}</ul>
    <Resource state={reports}>{data => <p className="muted">{data.total} report snapshots</p>}</Resource>
  </Panel>
}

function Operations({ revision, refresh }: {revision: number; refresh: () => void}) {
  const [query, setQuery] = useState('')
  const [severity, setSeverity] = useState('')
  const [status, setStatus] = useState('')
  const [offset, setOffset] = useState(0)
  const [caseOffset, setCaseOffset] = useState(0)
  const [caseStatus, setCaseStatus] = useState('')
  const [alertId, setAlertId] = useState('')
  const [caseId, setCaseId] = useState('')
  const list = useApi<Page<Alert>>('/alerts' + params({ q: query, severity, status, offset, limit: 10 }), revision)
  const selected = useApi<Alert>(alertId ? '/alerts/' + alertId : null, revision)
  const cases = useApi<Page<Investigation>>('/investigations' + params({offset: caseOffset, status: caseStatus, limit: 10}), revision)
  const active = useApi<InvestigationDetail>(caseId ? '/investigations/' + caseId : null, revision)
  const {run, error, pending} = useActions(refresh)
  return <>
    <Panel title="Alert queue">
      <div className="live-controls">
        <label>Search alerts<input value={query} onChange={event => {setQuery(event.target.value); setOffset(0)}}/></label>
        <label>Filter alert severity<select value={severity} onChange={event => {setSeverity(event.target.value); setOffset(0)}}>
          <option value="">All severities</option>{severities.map(item => <option key={item} value={item}>{text(item)}</option>)}
        </select></label>
        <label>Filter alert status<select value={status} onChange={event => {setStatus(event.target.value); setOffset(0)}}>
          <option value="">All statuses</option>{Object.keys(alertNext).map(item => <option key={item} value={item}>{text(item)}</option>)}
        </select></label>
      </div>
      <Resource state={list}>{data => data.items.length ? <>
        <ul className="live-list">{data.items.map(row => <li key={row.id}><button className="button secondary compact" aria-pressed={row.id === alertId} onClick={() => setAlertId(row.id)}>{row.title}</button><Badge tone={row.origin === 'synthetic_demo' ? 'amber' : 'blue'}>{row.origin === 'synthetic_demo' ? 'Synthetic' : 'Model-generated'}</Badge><span>{text(row.status)} · {text(row.severity)}</span></li>)}</ul>
        <Pager page={data} setOffset={setOffset}/>
      </> : <p className="empty">No alerts match these filters. Synthetic scenarios are available on Overview.</p>}</Resource>
      {error && <p role="alert">{error}</p>}
    </Panel>
    <Resource state={selected}>{row => <AlertInspector selected={row} pending={pending} revision={revision}
      update={patch => void run(() => api('/alerts/' + row.id, json('PATCH', patch)))} open={async id => {
        if (id) {setCaseId(id); return}
        const created = await run(() => api<Investigation>('/investigations', json('POST', {alert_id: row.id})))
        if (created) setCaseId(created.id)
      }}/>}</Resource>
    <Panel title="Investigations">
      <div className="live-controls"><label>Filter case status<select value={caseStatus} onChange={event => {setCaseStatus(event.target.value); setCaseOffset(0)}}>
        <option value="">All case statuses</option>{Object.keys(caseNext).map(item => <option key={item} value={item}>{text(item)}</option>)}
      </select></label></div>
      <Resource state={cases}>{data => data.items.length ? <>
        <ul className="live-list">{data.items.map(row => <li key={row.id}><button className="button secondary compact" aria-pressed={row.id === caseId} onClick={() => setCaseId(row.id)}>{row.title} case</button><span>{text(row.status)}</span></li>)}</ul>
        <Pager page={data} setOffset={setCaseOffset}/>
      </> : <p className="empty">No investigations match these filters.</p>}</Resource>
    </Panel>
    <Resource state={active}>{row => <CaseEditor key={row.id} row={row} revision={revision} refresh={refresh}/>}</Resource>
  </>
}

function Reports({ revision }: {revision: number}) {
  const [offset, setOffset] = useState(0)
  const reports = useApi<Page<Report>>('/reports' + params({offset, limit: 10}), revision)
  const {run, error, pending} = useActions(() => undefined)
  return <Panel title="Investigation reports" description="Reports are snapshots of the investigation and its saved notes.">
    <Resource state={reports}>{data => data.items.length ? <>
      <ul className="live-list">{data.items.map(item => <li key={item.id}><span>{date(item.created_at)} · {text(item.kind)}</span>
        <button className="button secondary compact" disabled={pending} onClick={() => void run(() => download('/reports/' + item.id + '/export', 'investigation-' + item.id + '.json'), false)}>Export report</button></li>)}</ul>
      <Pager page={data} setOffset={setOffset}/>
    </> : <p className="empty">Generate a report from an investigation to export it here.</p>}</Resource>
    {error && <p role="alert">{error}</p>}
  </Panel>
}

export default function LiveDashboard() {
  const [tab, setTab] = useState<typeof tabNames[number]>('Overview')
  const [revision, setRevision] = useState(0)
  const system = useApi<System>('/dashboard/system', revision)
  const refresh = () => setRevision(value => value + 1)
  return <>
    <PageHeader tag="Operations" title="SOC Dashboard" description="Import network flows, manage alerts and record investigations in the local workspace.">
      <Badge tone="cyan">Local demonstration</Badge>
    </PageHeader>
    <div className="live-controls system-indicators" aria-label="Service connectivity">
      <Resource state={system}>{data => <><Badge tone="green">Backend connected</Badge>
        <Badge tone={data.database === 'ready' ? 'green' : 'red'}>Database {data.database === 'ready' ? 'connected' : 'unavailable'}</Badge>
        <Badge tone={data.ml_service === 'ready' ? 'green' : 'amber'}>ML service {data.ml_service ?? 'unconfigured'}</Badge>
        <Badge tone={data.model === 'ready' ? 'green' : 'amber'}>Model {data.model}</Badge></>}</Resource>
      {system.error && <Badge tone="red">Backend unavailable</Badge>}
      <button className="button secondary compact" onClick={refresh}><RefreshCw size={15} aria-hidden="true"/> Refresh</button>
    </div>
    <nav className="live-tabs" aria-label="Dashboard views">{tabNames.map(name => <button className="button secondary compact" key={name} aria-pressed={tab === name} onClick={() => setTab(name)}>{name}</button>)}</nav>
    <div className="live-stack">
      {tab === 'Overview' && <div><Overview revision={revision} refresh={refresh}/></div>}
      {tab === 'Network flows' && <Flows revision={revision} refresh={refresh}/>}
      {tab === 'Alerts & investigations' && <Operations revision={revision} refresh={refresh}/>}
      {tab === 'Reports' && <Reports revision={revision}/>}
    </div>
  </>
}

import { useEffect, useState } from 'react'
import type { Matrix, Result } from './data'

export type Page<T> = { items: T[]; total: number; offset: number; limit: number }
export type Item = { id: string; created_at: string }
export type Batch = Item & { dataset_key: string; source_name: string; source_kind: string; source_sha256: string; row_count: number; status: string }
export type Flow = Item & { batch_id: string; row_number: number; proto: string | null; service: string | null; state: string | null; dur: number | null; spkts: number | null; dpkts: number | null; ground_truth_family: string | null; ground_truth_label: number | null }
export type FlowDetail = Flow & { features: Record<string, number | string | null>; feature_order: string[]; predictions?: Prediction[] }
export type Severity = 'low' | 'medium' | 'high' | 'critical'
export type AlertStatus = 'new' | 'acknowledged' | 'under_investigation' | 'reviewed'
export type CaseStatus = 'open' | 'in_progress' | 'closed'
export type Alert = Item & { title: string; severity: Severity; status: AlertStatus; flow_id: string; investigation_id: string | null; origin: 'synthetic_demo' | 'model_prediction'; context: string | null }
export type Investigation = Item & { title: string; alert_id: string; status: CaseStatus; findings: string | null }
export type InvestigationDetail = Investigation & { alert: Alert; notes: (Item & { body: string })[] }
export type Report = Item & { investigation_id: string; kind: string; content_sha256: string }
export type Activity = Item & { action: string; resource_type: string; outcome: string }
export type System = { backend: 'live'; database: 'ready' | 'unavailable'; model: 'ready' | 'unavailable'; available_models: number; ml_service?: string }
export type Summary = { imported_flows: number; imported_batches: number; synthetic_flows: number; alerts: number; investigations: number; predictions: number; available_models: number; case_status: Record<string, number>; attack_predictions?: number; normal_predictions?: number; labeled_decisions?: Record<string, number>; labeled_rates?: Record<string, number | null> }
export type Traffic = { day: string; source_kind: string; flows: number }
export type AlertStats = { by_severity: Record<string, number>; by_status: Record<string, number>; synthetic: number; model_generated: number }
export type Historical = { id: string; model: string; stage: 'A' | 'B'; metrics: Record<'f1' | 'recall' | 'precision' | 'auc' | 'fpr' | 'cost_minutes', number>; matrix: Matrix; experiment: string; manifest_sha256: string; operating_point: { status: string; threshold: number; cost_minutes: number }; support: { rows: number; normal: number; attack: number } }
export type HistoricalResult = Result & Pick<Historical, 'matrix' | 'operating_point' | 'manifest_sha256' | 'experiment'>

const origin = (import.meta.env.VITE_API_ORIGIN ?? '').replace(/\/$/, '')
export const apiUrl = (path: string) => origin + '/api/v1' + path

export const params = (values: Record<string, string | number | undefined>) =>
  '?' + new URLSearchParams(Object.entries(values).filter(([, value]) => value !== '' && value !== undefined)
    .map(([key, value]) => [key, String(value)])).toString()

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) { super(message) }
}

async function check(response: Response) {
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new ApiError(response.status, payload?.error?.code ?? 'HTTP_ERROR',
      payload?.error?.message ?? (response.status === 413 ? 'The upload exceeds the permitted size.' : `Request failed (${response.status}).`))
  }
  return response
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await check(await fetch(apiUrl(path), { cache: 'no-store', ...options }))
  if (!response.headers.get('content-type')?.includes('application/json')) throw new Error('The dashboard API is unavailable.')
  return response.json()
}

export async function download(path: string, filename: string) {
  const response = await check(await fetch(apiUrl(path)))
  const url = URL.createObjectURL(await response.blob())
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export const json = (method: string, data: object): RequestInit =>
  ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) })

type Resource<T> = { data?: T; error?: string; loading: boolean }
export function useApi<T>(path: string | null, version = 0): Resource<T> {
  const [result, setResult] = useState<{ path: string; key: string; value: Resource<T> }>()
  const key = path + ':' + version
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    api<T>(path, { signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setResult({ path, key, value: { data, loading: false } }) })
      .catch((error: Error) => { if (!controller.signal.aborted) setResult({ path, key, value: { error: error.message, loading: false } }) })
    return () => controller.abort()
  }, [key, path])
  if (!path) return { loading: false }
  if (result?.key === key || (result?.path === path && result.value.data !== undefined)) return result.value
  return { loading: true }
}

export type RegistryModel = {
  model: { id: string; name: string; version: string; artifact_sha256: string; task: string; decision_threshold: number | null }
  family: string; source_run: string; custody: string; artifact_verified: boolean; available: boolean
  historical_metrics: Record<string, number>; threshold_basis: string
  validation_result?: { f1: number; metric: string; jointly_feasible: boolean | null }
}
export type Prediction = Item & {
  flow_id: string; model_version_id: string; service_model_id: string | null; model_sha256: string
  task: string; predicted_class: string; output_score: number; attack_score?: number | null
  decision_threshold: number | null; model?: string; version?: string; latency_ms?: number | null
  provenance?: string; explanation_available?: boolean
}
export type Analysis = { items: Prediction[]; created: number; reused: number; total?: number; next_offset?: number | null }
export type ExplanationView = {
  prediction: Prediction
  explanation: null | {method: string; version: string; target_class: string; background_sha256: string
    output_space?: 'raw_margin' | 'probability'; base_value?: number; output_value?: number; additivity_error?: number
    attributions: {feature: string; original_feature?: string; contribution: number}[]}
  global: null | {sample_count: number; items: {feature: string; mean_absolute_contribution: number}[]}
}

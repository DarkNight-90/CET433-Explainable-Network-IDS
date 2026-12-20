import assert from 'node:assert/strict'
import {mkdir, readFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {chromium} from 'playwright-core'

const base = process.env.SOC_DEMO_URL ?? 'http://127.0.0.1:8080'
assert.equal(base, 'http://127.0.0.1:8080')
const root = resolve('artifacts/generated/final-native-001/evidence_runs/verified')
const output = resolve(process.env.SOC_SCREENSHOTS ?? 'artifacts/generated/final-native-001/tests/live-browser')
const state = JSON.parse(await readFile(process.env.CET433_LIVE_DEMO_STATE ?? resolve(root, 'live_demo.json'), 'utf8'))
await mkdir(output, {recursive: true})
const browser = await chromium.launch({executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
  headless: true, args: ['--disable-background-networking']})
try {
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}})
  const errors = []
  page.on('pageerror', error => errors.push(String(error)))
  await page.goto(base)
  await page.getByText('Backend connected', {exact: true}).waitFor()
  await page.getByText('Database connected', {exact: true}).waitFor()
  await page.getByRole('heading', {name: 'SOC Dashboard'}).waitFor()
  await page.screenshot({path: resolve(output, 'live-dashboard-desktop.png'), fullPage: true})

  await page.goto(base + '/#models')
  await page.getByText('Worker: ready · 2 active').waitFor()
  await page.getByText('Final Native LightGBM Binary', {exact: true}).waitFor()
  await page.getByText('Final Native LightGBM Multiclass', {exact: true}).waitFor()
  await page.getByText('Verified for execution', {exact: true}).first().waitFor()
  await page.screenshot({path: resolve(output, 'live-model-registry.png'), fullPage: true})

  await page.goto(base + '/#soc')
  await page.getByRole('button', {name: 'Network flows', exact: true}).click()
  await page.getByLabel('Batch').selectOption(state.batch_id)
  await page.getByRole('region', {name: 'Network flow results'}).waitFor()
  await page.getByRole('region', {name: 'Network flow results'}).getByRole('checkbox').first().check()
  await page.getByLabel('Active model').selectOption(state.binary_model_id)
  await page.getByRole('button', {name: 'Analyze selected flows (1)', exact: true}).click()
  await page.getByText(/1 new predictions · 0 reused|0 new predictions · 1 reused/).waitFor()
  await page.getByRole('region', {name: 'Analysis results'}).waitFor()
  await page.screenshot({path: resolve(output, 'live-flow-analysis.png'), fullPage: true})

  await page.goto(base + '/#explainability')
  const selector = page.getByRole('combobox', {name: 'Prediction'})
  await selector.waitFor()
  await selector.selectOption(state.shap[0].prediction_id)
  await page.getByRole('heading', {name: 'Local attribution waterfall'}).waitFor()
  await page.getByRole('heading', {name: 'Observed cohort importance'}).waitFor()
  await page.getByText(/raw margin/).waitFor()
  await page.screenshot({path: resolve(output, 'live-explainability-desktop.png'), fullPage: true})

  for (const width of [390, 320]) {
    await page.setViewportSize({width, height: 900})
    assert.equal(await page.evaluate(() => globalThis.document.documentElement.scrollWidth > globalThis.innerWidth), false)
    if (width === 390) await page.screenshot({path: resolve(output, 'live-explainability-mobile.png'), fullPage: true})
  }
  assert.deepEqual(errors, [])
  console.log(JSON.stringify({browser: 'passed', predictions: state.binary_predictions + state.multiclass_predictions,
    screenshots: ['live-dashboard-desktop.png', 'live-model-registry.png', 'live-flow-analysis.png',
      'live-explainability-desktop.png', 'live-explainability-mobile.png'], pageErrors: errors.length}))
} finally {
  await browser.close()
}

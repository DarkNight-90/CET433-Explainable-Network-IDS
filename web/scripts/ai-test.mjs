import assert from 'node:assert/strict'
import {mkdir, readFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {chromium} from 'playwright-core'
import axe from 'axe-core'

const base = process.env.SOC_DEMO_URL ?? 'http://127.0.0.1:18080'
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/)
const directory = resolve(process.env.SOC_SCREENSHOTS ?? '../artifacts/generated/b08-b09')
await mkdir(directory, {recursive: true})
const browser = await chromium.launch({executablePath: process.env.CHROME_PATH ?? '/usr/bin/google-chrome',
  headless: true, args: ['--disable-background-networking']})
try {
  const page = await browser.newPage({viewport: {width: 1440, height: 950}})
  const errors = []
  page.on('pageerror', error => errors.push(String(error)))
  await page.goto(base)
  await page.getByText('ML service ready', {exact: true}).waitFor()
  await page.getByText('Model unavailable', {exact: true}).waitFor()
  await page.getByRole('button', {name: 'Network flows', exact: true}).click()
  assert(await page.getByRole('button', {name: 'Analyze selected flows (0)', exact: true}).isDisabled())
  await page.getByRole('link', {name: 'Model Management'}).click()
  await page.getByText('Tuned Random Forest', {exact: true}).waitFor()
  assert.equal(await page.getByRole('row').count(), 6)
  await page.screenshot({path: resolve(directory, 'model-registry.png'), fullPage: true})
  await page.getByRole('link', {name: 'Explainability Center', exact: true}).click()
  await page.getByText('No real predictions are available to explain.').waitFor()
  await page.screenshot({path: resolve(directory, 'explainability-unavailable.png'), fullPage: true})

  // This is a test-only network interception using output emitted by the synthetic worker fixture.
  const fixture = JSON.parse(await readFile(resolve(directory, 'test-owned-fixture.json'), 'utf8'))
  const row = fixture.prediction
  const sample = await (await fetch(base + '/api/v1/flows/template')).text()
  const imported = await fetch(base + '/api/v1/flows/import?filename=ai-fixture.csv&dataset=ai-browser-' + row.id,
    {method: 'POST', headers: {'Content-Type': 'text/csv'}, body: sample})
  assert.ok(imported.status === 201 || imported.status === 409)
  const flowResults = await (await fetch(base + '/api/v1/flows?q=ai-browser-' + row.id)).json()
  const flow = flowResults.items[0]
  assert.ok(flow)
  let submitted = false
  await page.route('**/api/v1/model-inventory', route => route.fulfill({json: {
    service: 'ready', items: [{model: fixture.model, available: true}],
  }}))
  await page.route('**/api/v1/models/*/predict-batch', route => {
    assert.deepEqual(route.request().postDataJSON(), {flow_ids: [flow.id]})
    submitted = true
    return route.fulfill({json: {items: [{...row, flow_id: flow.id}], created: 1, reused: 0}})
  })
  await page.goto(base)
  await page.getByRole('button', {name: 'Network flows', exact: true}).click()
  await page.getByRole('textbox', {name: 'Search flows'}).fill('ai-browser-' + row.id)
  await page.getByRole('checkbox', {name: new RegExp(flow.id.slice(0, 8))}).check()
  await page.getByRole('button', {name: 'Analyze selected flows (1)', exact: true}).click()
  await page.getByText('1 new predictions · 0 reused').waitFor()
  assert(submitted)
  await page.unroute('**/api/v1/model-inventory')
  await page.unroute('**/api/v1/models/*/predict-batch')
  await page.route('**/api/v1/predictions?*', route => route.fulfill({json: {items: [row], total: 1}}))
  await page.route('**/api/v1/predictions/*/explanation-view', route => route.fulfill({json: fixture}))
  await page.goto(base + '/#explainability')
  await page.getByRole('combobox', {name: 'Prediction'}).selectOption(row.id)
  await page.getByRole('heading', {name: 'Local attribution waterfall'}).waitFor()
  await page.getByRole('heading', {name: 'Observed cohort importance'}).waitFor()
  await page.getByText(/test-owned synthetic tree/).waitFor()
  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({width, height: 950})
    assert.equal(await page.evaluate(() => globalThis.document.documentElement.scrollWidth > globalThis.innerWidth), false)
    await page.evaluate(axe.source)
    const violations = await page.evaluate(async () => (await globalThis.axe.run({
      runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa']},
    })).violations.map(({id}) => id))
    assert.deepEqual(violations, [])
    if (width !== 320) await page.screenshot({path: resolve(directory, `explainability-fixture-${width}.png`), fullPage: true})
  }
  assert.deepEqual(errors, [])
  console.log('Passed live worker health and unavailable AI views, five registry rows, and responsive charts using measured test-owned fixture output.')
} finally {
  await browser.close()
}

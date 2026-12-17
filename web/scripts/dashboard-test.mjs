import assert from 'node:assert/strict'
import {randomUUID, createHash} from 'node:crypto'
import {mkdir, readFile, writeFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {chromium} from 'playwright-core'
import axe from 'axe-core'

const base = process.env.SOC_DEMO_URL ?? 'http://127.0.0.1:18080'
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/)
const output = resolve(process.env.SOC_SCREENSHOTS ?? '../artifacts/generated/b04-b07')
const statePath = resolve(output, 'browser-state.json')
const api = path => fetch(base + '/api/v1' + path)
await mkdir(output, {recursive: true})

if (process.argv.includes('--verify-persistence')) {
  const state = JSON.parse(await readFile(statePath, 'utf8'))
  assert.equal((await (await api('/batches/' + state.batchId)).json()).source_sha256, state.fileHash)
  const investigation = await (await api('/investigations/' + state.caseId)).json()
  assert.equal(investigation.findings, state.findings)
  assert(investigation.notes.some(row => row.body === state.note))
  const report = await api('/reports/' + state.reportId + '/export')
  assert.equal(report.status, 200)
  assert.equal(createHash('sha256').update(await report.text()).digest('hex'), state.reportHash)
  console.log('Post-restart checks passed for CSV, case findings, notes, and report hash.')
  process.exit(0)
}

const fields = JSON.parse(await readFile(new URL('../../backend/tests/unsw_feature_contract.json', import.meta.url)))
const marker = randomUUID()
const dataset = 'browser-' + marker
const csv = Buffer.from(fields.join(',') + '\n' + Array.from({length: 13}, (_, index) => fields.map(name =>
  ({proto: index % 2 ? 'udp' : 'tcp', service: 'http', state: 'FIN', dur: '1.25'})[name] ?? '0'
).join(',')).join('\n') + '\n')
const binaryBatch = await fetch(base + '/api/v1/models/' + randomUUID() + '/predict-batch', {
  method: 'POST', headers: {'Content-Type': 'application/json', Origin: base},
  body: JSON.stringify({flow_ids: [randomUUID()]}),
})
assert.equal(binaryBatch.status, 503)
assert.equal((await binaryBatch.json()).error.code, 'MODEL_UNAVAILABLE')
const health = await api('/dashboard/system')
assert.equal((await health.json()).database, 'ready')
const evil = await fetch(base + '/api/v1/demo/seed', {method: 'POST', headers: {Origin: 'http://another-origin.invalid'}})
assert.equal(evil.status, 403)

const browser = await chromium.launch({executablePath: process.env.CHROME_PATH || '/usr/bin/google-chrome',
  headless: true, args: ['--disable-background-networking']})
try {
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}})
  const pageErrors = []
  page.on('pageerror', error => pageErrors.push(String(error)))
  await page.goto(base, {waitUntil: 'networkidle'})
  await page.getByRole('heading', {level: 1, name: 'SOC Dashboard'}).waitFor()
  assert.equal(await page.getByRole('textbox', {name: /password/i}).count(), 0)
  await page.getByText('Database connected', {exact: true}).waitFor()
  await page.getByText('Model unavailable', {exact: true}).waitFor()
  const seeded = page.waitForResponse(response => response.url().endsWith('/demo/seed'))
  await page.getByRole('button', {name: 'Load synthetic scenarios'}).click()
  assert.equal((await seeded).status(), 200)
  await page.getByText(/3 synthetic · 0 model-generated/).waitFor()

  await page.getByRole('button', {name: 'Network flows', exact: true}).click()
  await page.getByLabel('Dataset key').fill(dataset)
  await page.getByLabel('CSV file').setInputFiles({name: 'browser-fixture.csv', mimeType: 'text/csv', buffer: csv})
  const uploaded = page.waitForResponse(response => response.url().includes('/flows/import?'))
  await page.getByRole('button', {name: 'Import CSV'}).click()
  const importResponse = await uploaded
  assert.equal(importResponse.status(), 201, await importResponse.text())
  const batch = await importResponse.json()
  await page.getByText('Imported 13 flows from browser-fixture.csv.').waitFor()
  await page.getByRole('button', {name: 'Next', exact: true}).click()
  await page.getByText('11–13 of 13').waitFor()
  await page.getByRole('textbox', {name: 'Protocol', exact: true}).fill('udp')
  await page.getByRole('button', {name: 'Inspect row 2', exact: true}).click()
  await page.getByRole('heading', {name: 'Flow details'}).waitFor()
  await page.getByText('Row 2 · Ground truth: Unlabeled').waitFor()
  const flowsDownload = page.waitForEvent('download')
  await page.getByRole('button', {name: 'CSV export'}).click()
  const exported = await flowsDownload
  assert.equal(exported.suggestedFilename(), 'network-flows.csv')
  assert.equal((await readFile(await exported.path(), 'utf8')).trim().split(/\r?\n/).length, 7)

  await page.getByRole('button', {name: 'Alerts & investigations'}).click()
  await page.getByRole('button', {name: 'Unusual outbound transfer', exact: true}).click()
  await page.getByText('Synthetic scenario · no AI prediction').waitFor()
  const ack = page.getByRole('button', {name: 'Set alert acknowledged', exact: true})
  if (await ack.isVisible()) {
    await ack.click()
    await page.getByRole('button', {name: 'Set alert under investigation', exact: true}).waitFor()
  }
  await page.getByLabel('Alert severity', {exact: true}).selectOption('critical')
  await page.getByText(/Acknowledged · Critical|New · Critical|Under investigation · Critical|Reviewed · Critical/).waitFor()
  const open = page.getByRole('button', {name: /^(Create|Open) investigation$/})
  await open.click()
  await page.getByRole('heading', {name: 'Investigation details'}).waitFor()
  const progress = page.getByRole('button', {name: 'Set case in progress', exact: true})
  if (await progress.isVisible()) {
    await progress.click()
    await page.getByRole('button', {name: 'Set case closed', exact: true}).waitFor()
  }
  const findings = 'Synthetic review ' + marker
  const note = 'Persisted browser note ' + marker
  const patched = page.waitForResponse(response => response.request().method() === 'PATCH' && /\/investigations\/[^/]+$/.test(response.url()))
  await page.getByLabel('Analyst findings').fill(findings)
  await page.getByRole('button', {name: 'Save findings'}).click()
  assert.equal((await patched).status(), 200)
  await page.getByLabel('Investigation note').fill(note)
  await page.getByRole('button', {name: 'Add note'}).click()
  await page.getByText(note, {exact: true}).waitFor()
  const generated = page.waitForResponse(response => response.request().method() === 'POST' && response.url().endsWith('/reports'))
  await page.getByRole('button', {name: 'Generate report'}).click()
  const report = await (await generated).json()
  const reportDownload = page.waitForEvent('download')
  await page.getByRole('button', {name: 'Export generated report'}).click()
  const snapshot = await readFile(await (await reportDownload).path(), 'utf8')
  assert.equal(createHash('sha256').update(snapshot).digest('hex'), report.content_sha256)
  assert(snapshot.includes(note))
  await page.screenshot({path: resolve(output, 'cet433-investigation-desktop.png'), fullPage: true})
  await page.getByRole('button', {name: 'Reports', exact: true}).click()
  await page.getByRole('button', {name: 'Export report', exact: true}).first().waitFor()

  await page.goto(base + '/#research')
  await page.getByRole('heading', {name: 'ML Research Lab'}).waitFor()
  await page.getByRole('button', {name: /Tuned Random Forest/}).click()
  await page.getByText('23,183', {exact: true}).waitFor()
  await page.getByText('INFEASIBLE', {exact: true}).waitFor()
  await page.screenshot({path: resolve(output, 'cet433-research-desktop.png'), fullPage: true})

  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({width, height: 900})
    await page.goto(base, {waitUntil: 'networkidle'})
    await page.getByText('Backend connected', {exact: true}).waitFor()
    assert.equal(await page.evaluate(() => globalThis.document.documentElement.scrollWidth > globalThis.innerWidth), false)
    if (width !== 320) {
      await page.evaluate(axe.source)
      const violations = await page.evaluate(async () => (await globalThis.axe.run({
        runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa']},
      })).violations.map(issue => ({id: issue.id, nodes: issue.nodes.map(node => node.target)})))
      assert.deepEqual(violations, [], `Accessibility issues at ${width}px`)
      await page.screenshot({path: resolve(output, `cet433-dashboard-${width}.png`), fullPage: true})
    }
  }

  await page.route('**/api/v1/dashboard/system', route => route.fulfill({status: 503, json: {error: {message: 'Synthetic connectivity error'}}}))
  await page.getByRole('button', {name: 'Refresh', exact: true}).click()
  await page.getByText('Backend unavailable', {exact: true}).waitFor()
  await page.unroute('**/api/v1/dashboard/system')
  await page.getByRole('button', {name: 'Refresh', exact: true}).click()
  await page.getByText('Backend connected', {exact: true}).waitFor()
  assert.deepEqual(pageErrors, [])
  await writeFile(statePath, JSON.stringify({batchId: batch.id, fileHash: batch.source_sha256, caseId: report.investigation_id,
    reportId: report.id, reportHash: report.content_sha256, findings, note}, null, 2))
  console.log('Passed Chrome dashboard, imports, filter/pagination, alert and case workflows, notes, exports, research, responsive layout and error recovery.')
} finally {
  await browser.close()
}

import assert from 'node:assert/strict'
import fs from 'node:fs'
import { chromium } from 'playwright'

const paths = [
  chromium.executablePath(),
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
]
const executablePath = paths.find((p) => fs.existsSync(p))
const browser = await chromium.launch({ executablePath, headless: true })
const site = process.env.SITE || 'http://127.0.0.1:8000/'
const errors = []
async function open(url) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  page.setDefaultTimeout(30000)
  page.on('console', (m) => {
    if (['error', 'warning'].includes(m.type())) console.log(m.text())
    if (m.type() === 'error') errors.push(m.text())
  })
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto(url)
  return page
}

try {
  const page = await open(site)
  async function shot(name, width, height) {
    await page.setViewportSize({ width, height })
    await page.evaluate(() => document.fonts.ready)
    await page.waitForTimeout(400)
    const size = await page.evaluate(() => [
      document.documentElement.scrollWidth,
      document.documentElement.scrollHeight,
    ])
    assert.ok(size[0] <= width, 'Overflow on ' + name)
    console.log(name, size)
    await page.screenshot({ path: '.review/' + name + '.jpg', quality: 88, fullPage: true })
  }
  const button = (name, p = page) => p.getByRole('button', { name, exact: true })
  const placePair = async (p) => {
    await p.locator('.target').first().press('Enter')
    await p.getByText('Connect a road').waitFor()
    await p.locator('.target').first().click()
    await p.getByText('Connect a road').waitFor({ state: 'hidden' })
  }
  const lobby = async () => {
    await page.goto(site)
    await page.locator('.setup').waitFor()
    await button('2 players').click()
  }
  await page.locator('.island').waitFor()
  await shot('lobby', 1440, 900)
  await shot('tablet', 768, 1024)
  await shot('phone', 390, 844)
  await button('Start game').click()
  await page.locator('.target').first().waitFor()
  await shot('setup', 1440, 900)
  await placePair(page)
  await page.reload()
  await placePair(page)
  await button('Roll dice').click()
  await page.locator('.roll').waitFor()
  await shot('rolled', 1280, 800)
  await shot('small', 768, 1024)

  await lobby()
  await page.getByLabel('Seat 2 player').selectOption('local')
  await button('Start game').click()
  await button('Show my hand').click()
  await placePair(page)
  await page.getByText('Pass to Blue').waitFor()
  assert.equal(await page.getByText('My hand', { exact: true }).count(), 0)
  await button('Show my hand').click()
  await page.locator('.target').first().waitFor()
  console.log('Hot-seat handoff passed')

  await lobby()
  await page.getByLabel('Seat 2 player').selectOption('remote')
  await button('Start game').click()
  const guest = await open(await page.getByLabel('Invitation link').inputValue())
  await button('Join game', guest.getByRole('dialog')).click()
  await guest.locator('.game').waitFor()
  assert.equal(await guest.locator('.target').count(), 0)
  await button('Close').click()
  await placePair(page)
  await guest.locator('.target').first().waitFor()
  assert.equal(await page.locator('.target').count(), 0)
  await guest.close()
  console.log('Separate browser invitation passed')

  if (process.env.MODEL) {
    await lobby()
    await button('4 players').click()
    await page.getByLabel('Seat 2 player').selectOption('neural')
    await page.getByLabel('Hard AI model').selectOption(process.env.MODEL)
    await shot('model', 1440, 900)
    await button('Start game').click()
    await placePair(page)
    await page.locator('.piece').nth(3).waitFor()
    await page.locator('.roster').getByText(/^Hard .*PyTorch/).first().waitFor()
    console.log('Neural opponent made setup moves')
  }

  await lobby()
  await button('Watch AI').click()
  await button('Watch game').click()
  await button('Step').click()
  await page.locator('.piece').first().waitFor()
  await button('Play').click()
  await button('Pause').click()
  await page.getByRole('slider').press('End')
  await page.getByText('Speed · 0.00s per move').waitFor()
  await button('Play').click()
  await button('Play again').waitFor({ timeout: 90000 })
  await shot('final', 1440, 900)
  await button('Change setup').click()
  await page.locator('.setup').waitFor()
  assert.deepEqual(errors, [])
  console.log('Playback and final scores passed. No console errors.')
} finally {
  await browser.close()
}

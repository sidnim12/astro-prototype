import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
const ordersCSV = readFileSync('../outputs/demo/orders.csv', 'utf8').trim().split(/\r?\n/);
const orderColumns = ordersCSV[0].split(',');
function savedOrder(sku, column) {
  const row = ordersCSV.slice(1).find(line => line.startsWith(`${sku},`)).split(',');
  return Number(row[orderColumns.indexOf(column)]).toLocaleString('en-US');
}
async function open(page, path = '/') {
  await page.goto(path);
  await expect(page.locator('.zenith-app')).toBeVisible();
}

test('landing, local font, theme persistence, reduced motion, and scroll reveals', async ({ page }) => {
  const errors = []; page.on('pageerror', e => errors.push(e.message));
  await open(page);
  await expect(page.getByRole('heading', { name: /New products/ })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.fonts.check('14px "Zenith Inter"'))).toBe(true);
  await page.getByRole('button', { name: 'Switch to dark mode' }).click();
  await expect(page.locator('.zenith-app')).toHaveAttribute('data-theme', 'dark');
  await page.reload();
  await expect(page.locator('.zenith-app')).toHaveAttribute('data-theme', 'dark');
  await page.getByRole('button', { name: 'Reduce motion' }).click();
  await expect(page.locator('.zenith-app')).toHaveAttribute('data-motion', 'off');
  await page.getByRole('button', { name: 'See how it works' }).click();
  await expect(page.getByRole('heading', { name: 'Find the right parallels.' })).toBeVisible();
  await expect(page.locator('.feature-card').first()).toBeInViewport();
  await page.getByRole('button', { name: 'Enable animations' }).click();
  await page.getByRole('heading', { name: /Good decisions/ }).scrollIntoViewIfNeeded();
  await expect(page.locator('.comparison-stack').locator('..')).toHaveCSS('opacity', '1');
  expect(errors).toEqual([]);
});

test('product search, category filter, download, and clear empty state', async ({ page }) => {
  await open(page, '/?view=forecasts');
  await expect(page.getByRole('heading', { name: 'Every launch, in focus.' })).toBeVisible();
  await page.getByRole('textbox', { name: 'Search products' }).fill('N150');
  await expect(page.getByRole('button', { name: 'Open N150' })).toBeVisible();
  await page.getByRole('textbox', { name: 'Search products' }).fill('no-such-product');
  await expect(page.getByRole('heading', { name: 'No matching products' })).toBeVisible();
  await page.getByRole('textbox', { name: 'Search products' }).fill('');
  await page.getByRole('combobox', { name: 'Filter category' }).selectOption('Basics');
  await expect(page.getByRole('region', { name: 'Batch forecast and initial orders' }).getByRole('cell', { name: 'Basics', exact: true }).first()).toBeVisible();
  await page.getByText('Download outputs', { exact: true }).click();
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'orders.csv', exact: true }).click()]);
  expect(download.suggestedFilename()).toBe('orders.csv');
  const stream = await download.createReadStream(); const chunks = []; for await (const chunk of stream) chunks.push(chunk);
  expect(Buffer.concat(chunks).toString('utf8').replaceAll('\r\n', '\n')).toBe(readFileSync('../outputs/demo/orders.csv', 'utf8').replaceAll('\r\n', '\n'));
});

test('live Python order calculation, replacement, zero costs, and SKU change', async ({ page }) => {
  const errors = []; page.on('pageerror', e => errors.push(e.message));
  await open(page, '/?view=forecasts&sku=N001');
  await expect(page.getByTestId('recommended-order')).toHaveText(`${savedOrder('N001', 'recommended_order')}units`);
  await expect(page.getByTestId('forecast-chart')).toBeVisible();
  await page.getByRole('spinbutton', { name: 'Shortage penalty per unit' }).fill('3');
  await expect(page.getByTestId('recommended-order')).toHaveText(`${savedOrder('N001', 'order_3_to_1')}units`);
  await page.getByRole('spinbutton', { name: 'Shortage penalty per unit' }).fill('1');
  await expect(page.getByTestId('recommended-order')).toHaveText(`${savedOrder('N001', 'recommended_order')}units`);
  await page.getByRole('switch', { name: 'Use replacement comparable' }).check();
  await expect(page.getByTestId('recommended-order')).toHaveText(`${savedOrder('N001', 'replacement_order')}units`);
  await page.getByRole('switch', { name: 'Use replacement comparable' }).uncheck();
  await page.getByRole('spinbutton', { name: 'Shortage penalty per unit' }).fill('0');
  await page.getByRole('spinbutton', { name: 'Leftover penalty per unit' }).fill('0');
  await expect(page.getByTestId('recommended-order')).toHaveText('0units');
  await page.getByRole('spinbutton', { name: 'Shortage penalty per unit' }).fill('-1');
  await expect(page.getByRole('alert')).toContainText('Enter penalties');
  await page.getByRole('spinbutton', { name: 'Shortage penalty per unit' }).fill('1');
  await page.getByRole('spinbutton', { name: 'Leftover penalty per unit' }).fill('1');
  await page.getByRole('combobox', { name: 'Choose SKU' }).selectOption('N150');
  await expect(page.getByTestId('recommended-order')).toHaveText(`${savedOrder('N150', 'recommended_order')}units`);
  await expect(page).toHaveURL(/sku=N150/);
  await page.getByRole('button', { name: 'Switch to dark mode' }).click();
  await expect(page.getByRole('combobox', { name: 'Choose SKU' })).toHaveValue('N150');
  expect(errors).toEqual([]);
});

test('contextual SKU and KNN explanations, history, review, and About destination', async ({ page }) => {
  await open(page);
  await page.getByRole('button', { name: 'Explain What is a SKU?' }).click();
  await expect(page.getByRole('heading', { name: 'SKU', exact: true })).toBeVisible();
  await expect(page.getByText(/SKU means/)).toBeVisible();
  await page.goBack();
  await page.getByRole('button', { name: 'Explain How does KNN work?' }).click();
  await expect(page.getByRole('heading', { name: 'Weighted KNN', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Inspect a forecast', exact: true }).click();
  await expect(page.getByTestId('product-studio')).toBeVisible();
  await page.getByRole('navigation').getByRole('button', { name: 'Buyer review', exact: true }).click();
  await expect(page.locator('.review-card')).toHaveCount(10);
  await page.getByRole('button', { name: 'Inspect', exact: true }).first().click();
  await expect(page.getByRole('combobox', { name: 'Choose SKU' })).toHaveValue('N069');
  await page.getByRole('navigation').getByRole('button', { name: 'About', exact: true }).click();
  await expect(page.getByRole('link', { name: 'View GitHub repository' })).toHaveAttribute('href', 'https://github.com/sidnim12/astro-prototype');
  await expect(page.getByRole('link', { name: 'View GitHub repository' })).toHaveAttribute('target', '_blank');
});

test('results show provenance, both model comparisons, and alternate penalties', async ({ page }) => {
  await open(page, '/?view=evaluation');
  await expect(page.getByRole('heading', { name: 'The numbers. In context.' })).toBeVisible();
  await expect(page.getByText('41.37%', { exact: true }).first()).toBeVisible();
  await page.getByRole('combobox', { name: 'Order cost ratio' }).selectOption('3:1');
  await expect(page.getByText('143,618', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Explain WAPE', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Forecast error · WAPE' })).toBeVisible();
});

test('mobile menu, no page overflow, deep links, and reduced-motion preference', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await open(page);
  await expect(page.locator('.zenith-app')).toHaveAttribute('data-motion', 'off');
  for (const [nav, heading] of [['Forecasts', 'Every launch, in focus.'], ['Buyer review', 'A closer look starts here.'], ['Results', 'The numbers. In context.'], ['Quick guide', 'Clear words. Better decisions.'], ['About', 'A clearer first step for retail.']]) {
    await page.getByRole('button', { name: 'Open menu', exact: true }).click();
    await page.getByRole('navigation').getByRole('button', { name: nav, exact: true }).click();
    await expect(page.getByRole('heading', { name: heading, exact: true })).toBeVisible();
    const widths = await page.locator('.zenith-app').evaluate(el => ({ scroll: el.scrollWidth, client: el.clientWidth }));
    expect(widths.scroll).toBeLessThanOrEqual(widths.client + 1);
  }
  await page.goto('/?view=learn&topic=interval');
  await expect(page.getByRole('heading', { name: 'Prediction range', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Look at the weekly ranges' }).click();
  await expect(page.getByTestId('recommended-order')).toHaveText(`${savedOrder('N001', 'recommended_order')}units`);
  await expect(page.getByRole('combobox', { name: 'Choose SKU' })).toHaveValue('N001');
});

test('every quick-guide topic opens a useful explanation and a working next step', async ({ page }) => {
  await open(page, '/?view=learn');
  const cards = await page.locator('.learning-card h2').allTextContents();
  expect(cards.length).toBe(12);
  for (const title of cards) {
    await page.locator('.learning-card').filter({ has: page.getByRole('heading', { name: title, exact: true }) }).click();
    await expect(page.locator('.lesson')).toBeVisible();
    await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
    await expect(page.locator('.lesson-example')).toContainText('illustrative');
    await page.locator('.lesson-actions .button').click();
    await expect(page).not.toHaveURL(/view=learn/);
    await page.getByRole('navigation').getByRole('button', { name: 'Quick guide', exact: true }).click();
  }
});

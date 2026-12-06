import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Boxes, Check, ChevronDown, CircleHelp, Download, Fingerprint, RefreshCw, Search, ShieldCheck, SlidersHorizontal, TrendingUp } from 'lucide-react';
import { Badge, Button, ChartLegend, DataTable, DownloadButton, ForecastChart, Metric, PageHeading, Panel, Reveal, Term, number, percent, reviewExplanation } from './components';

export function Downloads({ downloads }) {
  return <details className="download-menu"><summary><Download size={16}/>Download outputs<ChevronDown size={14}/></summary><div className="download-popover">{Object.entries(downloads).map(([name, contents]) => <DownloadButton key={name} name={name} contents={contents} compact/>)}</div></details>;
}

export function ForecastsPage({ data, sku, setSku, send, penalties, setPenalties, startInStudio, navigate }) {
  const { tables, metrics } = data;
  const [studio, setStudio] = useState(startInStudio);
  const [category, setCategory] = useState('All categories');
  const rows = useMemo(() => tables.orders.map(order => ({ ...order, ...tables.new_skus.find(item => item.sku_id === order.sku_id) })), [tables]);
  const select = id => { setSku(id); setStudio(true); };
  useEffect(() => { setStudio(startInStudio); }, [startInStudio, sku]);
  return <div className="workspace content-width">
    <PageHeading eyebrow="BUYER WORKSPACE" title="Every launch, in focus." description="Explore the batch or get closer to a single product's first buy."><Downloads downloads={data.downloads}/></PageHeading>
    <div className="inline-help"><strong>Start here:</strong> each <Term topic="sku">SKU</Term> is one product code. <Term topic="forecast">Expected sales</Term> estimates demand; the <Term topic="order">initial buy</Term> is how much stock the calculator recommends ordering. Open a product to see why.</div>
    <div className="workspace-tabs" role="tablist" aria-label="Forecast view"><button role="tab" aria-selected={!studio} onClick={() => { setStudio(false); navigate('forecasts'); }}><Boxes size={16}/>All products<span>{tables.orders.length}</span></button><button role="tab" aria-selected={studio} onClick={() => { setStudio(true); setSku(sku); }}><SlidersHorizontal size={16}/>Product studio</button></div>
    {!studio ? <>
      <div className="metrics-grid"><Metric label="New products" value={tables.orders.length} detail="Complete forecast coverage" icon={Boxes}/><Metric label="Expected eight-week sales" value={number(tables.orders.reduce((n, r) => n + r.forecast_total, 0))} detail="Units · separate from the order" icon={TrendingUp}/><Metric label="Recommended initial buy" value={number(tables.orders.reduce((n, r) => n + r.recommended_order, 0))} detail="Units · saved batch penalties" icon={Check}/></div>
      <Panel title="The launch collection" subtitle="Select a product to explore its forecast and challenge the first buy." action={<label className="select-field"><span className="sr-only">Filter category</span><select aria-label="Filter category" value={category} onChange={e => setCategory(e.target.value)}>{['All categories', ...new Set(rows.map(r => r.category))].map(c => <option key={c}>{c}</option>)}</select></label>}>
        <DataTable rows={category === 'All categories' ? rows : rows.filter(r => r.category === category)} search onSelect={select} caption="Batch forecast and initial orders" columns={[
          { key: 'sku_id', label: 'Product', render: (v, row) => <button className="product-link" onClick={() => select(v)}><span className="mini-product"><Boxes size={17}/></span><span><strong>{v}</strong><small>{row.subcategory}</small></span></button> },
          { key: 'category', label: 'Category' }, { key: 'launch_date', label: 'Launch date' },
          { key: 'forecast_total', label: 'Expected units', render: v => number(v, 1) },
          { key: 'recommended_order', label: 'Initial buy', render: v => <strong>{number(v)}</strong> },
          { key: 'replacement_change', label: 'Replacement impact', render: v => <Badge tone={Math.abs(v) > 50 ? 'amber' : 'green'}>{v > 0 ? '+' : ''}{number(v)} units</Badge> },
        ]}/>
      </Panel><p className="page-note"><CircleHelp size={15}/>One initial order covers eight weeks. Penalties are illustrative points per unit; these are observed-sales forecasts.</p>
    </> : <ProductStudio data={data} sku={sku} setSku={select} send={send} penalties={penalties} setPenalties={setPenalties}/>}
  </div>;
}

function ProductStudio({ data, sku, setSku, send, penalties, setPenalties }) {
  const { tables, metrics } = data;
  const [replace, setReplace] = useState(false);
  const [retry, setRetry] = useState(0);
  const [timedOut, setTimedOut] = useState(false);
  const sendRef = useRef(send); sendRef.current = send;
  const [s, l] = penalties;
  const valid = s !== '' && l !== '' && [s, l].every(v => Number.isFinite(Number(v)) && Number(v) >= 0 && Number(v) <= 1_000_000);
  const requestId = `${sku}:${s}:${l}:${retry}`;
  const matched = valid && data.result?.request_id === requestId;
  const result = matched && !data.result.error ? data.result : null;
  useEffect(() => {
    setTimedOut(false);
    if (!valid) return;
    const debounce = setTimeout(() => sendRef.current('order_request', { request_id: requestId, sku_id: sku, shortage_cost: Number(s), leftover_cost: Number(l) }), 200);
    const timeout = setTimeout(() => setTimedOut(true), 12000);
    return () => { clearTimeout(debounce); clearTimeout(timeout); };
  }, [requestId, valid, sku, s, l]);
  const attrs = tables.new_skus.find(r => r.sku_id === sku);
  const saved = tables.orders.find(r => r.sku_id === sku);
  const forecasts = tables.forecasts.filter(r => r.sku_id === sku);
  const comparables = tables.comparables.filter(r => r.target_sku_id === sku);
  const review = tables.review_all.find(r => r.sku_id === sku);
  const chosen = result ? (replace ? result.replacement : result.original) : null;
  const scenarios = tables[replace ? 'replacement_scenarios' : 'scenarios'].filter(r => r.sku_id === sku);
  return <div className="studio" data-testid="product-studio">
    <div className="product-header"><div className="product-title"><span className="product-symbol"><Boxes size={24}/></span><div><h2>{attrs.category} <span>/ {sku}</span></h2><p>{attrs.subcategory} · {attrs.material || 'Unknown material'} · {attrs.brand_tier} · Launch {attrs.launch_date}</p></div></div><label className="select-field"><span>Choose product</span><select aria-label="Choose SKU" value={sku} onChange={e => setSku(e.target.value)}>{tables.new_skus.map(r => <option value={r.sku_id} key={r.sku_id}>{r.sku_id} · {r.category}</option>)}</select></label></div>
    <div className="studio-main">
      <Panel title="The first eight weeks" subtitle="Expected sales and the uncertainty around each week." action={<Badge tone="green">Forecast ready</Badge>}>
        <div className="forecast-total"><span>Expected demand</span><strong>{number(saved.forecast_total, 1)}<small> units</small></strong></div>
        <ForecastChart rows={forecasts} coverage={metrics.settings.nominal_coverage}/><ChartLegend coverage={metrics.settings.nominal_coverage}/>
        <p className="chart-note">The line is expected sales; the shaded band shows uncertainty. W1–W8 means weeks since launch, and the vertical axis is units sold. <Term topic="interval">What does the range mean?</Term></p>
      </Panel>
      <section className="buy-panel"><div className="eyebrow"><SlidersHorizontal size={14}/>YOUR FIRST BUY</div><h2>Set your trade-off.</h2><p>What matters more: a missed sale or a unit left over?</p>
        <div className="penalty-inputs"><label>Shortage penalty<input aria-label="Shortage penalty per unit" type="number" min="0" max="1000000" step="0.5" value={s} onChange={e => setPenalties([e.target.value, l])}/></label><label>Leftover penalty<input aria-label="Leftover penalty per unit" type="number" min="0" max="1000000" step="0.5" value={l} onChange={e => setPenalties([s, e.target.value])}/></label></div>
        <span className="muted small">Illustrative points per missed sale or leftover unit. <Term topic="penalties">How should I set these?</Term></span>
        {!valid && <p role="alert" className="input-error">Enter penalties from 0 to 1,000,000.</p>}
        {matched && data.result.error && <p role="alert" className="input-error">{data.result.error}</p>}
        <div className="buy-answer" aria-live="polite" aria-busy={valid && !matched}><span>Recommended initial order</span><strong data-testid="recommended-order">{chosen ? number(chosen.recommended_order) : '—'}<small>units</small></strong><p>{chosen ? `${number(chosen.scenario_expected_cost, 1)} expected penalty points` : valid ? 'Recalculating your recommendation…' : 'Check the penalties above.'}</p></div>
        {timedOut && !matched && valid && <div role="alert" className="retry-box"><p>The calculation is taking longer than expected.</p><Button variant="secondary" onClick={() => setRetry(r => r + 1)}><RefreshCw size={15}/>Retry calculation</Button></div>}
        <div className="sensitivity"><span>Other priorities, other buys</span><div><span>Missed sales cost 3× more (3:1)</span><b>{chosen ? number(chosen.order_3_to_1) : '—'}</b></div><div><span>Leftovers cost 3× more (1:3)</span><b>{chosen ? number(chosen.order_1_to_3) : '—'}</b></div></div>
        <p className="small muted">These are suggested order quantities, not extra costs. The saved sales forecast does not change when you adjust penalties.</p>
        {Number(s) === 0 && Number(l) === 0 && valid && <p className="small muted">Both penalties are zero. Every quantity ties; the policy selects zero.</p>}
      </section>
    </div>
    <Panel className="challenge-panel" title="Challenge the recommendation" subtitle="Replace the nearest comparable with the next eligible match and see how the order responds." action={<label className="toggle-label"><span>Use replacement</span><input type="checkbox" role="switch" aria-label="Use replacement comparable" checked={replace} onChange={e => setReplace(e.target.checked)}/><span className="toggle-track"/></label>}>
      <div className="challenge-body"><div><Badge tone="neutral">Remove {review.removed_comparable}</Badge><ArrowRight size={17}/><Badge tone="green">Add {review.added_comparable}</Badge></div><div className="challenge-quantities"><span>Original <b data-testid="original-order">{result ? number(result.original.recommended_order) : '—'}</b></span><ArrowRight size={18}/><span>With replacement <b data-testid="replacement-order">{result ? number(result.replacement.recommended_order) : '—'}</b></span></div></div>
      <p className="small muted">{reviewExplanation(review)} Replacement expected demand: {result ? number(result.replacement.forecast_total, 1) : '—'} units. The chart retains the saved forecast. <Term topic="scenarios">How are possible demand outcomes used?</Term></p>
    </Panel>
    <Panel title="The products behind the forecast" subtitle="Historical products whose sales support this estimate. A lower distance is a closer match; weight is each product's share of influence." action={<Badge>{comparables.length} comparables</Badge>}>
      <p className="table-explainer">The <Term topic="knn">KNN model</Term> selects these <Term topic="comparables">comparable products</Term> from completed earlier launches. Weights add to 100%. “Stockout flagged” means limited availability may have reduced observed sales.</p>
      <DataTable rows={comparables} pageSize={6} caption="Historical comparables supporting the saved forecast" columns={[
        { key: 'historical_sku_id', label: 'Comparable', render: v => <strong className="mono">{v}</strong> },
        { key: 'distance', label: 'Distance', render: v => v.toFixed(3) },
        { key: 'weight', label: 'Weight', render: v => <div className="weight-cell"><span>{percent(v)}</span><i style={{ width: `${Math.max(2, v * 100)}%` }}/></div> },
        { key: 'window_end', label: 'History complete' },
        { key: 'stockout_censored', label: 'Availability', render: v => <Badge tone={v ? 'amber' : 'neutral'}>{v ? 'Stockout flagged' : 'No known censoring'}</Badge> },
      ]}/>
      <details className="disclosure"><summary>Why these products? Attribute contributions <ChevronDown size={16}/></summary><p className="small muted">Each value is a feature's weighted contribution to distance. Lower means more similar. This describes similarity, not causality.</p><DataTable rows={comparables.map(r => ({ historical_sku_id: r.historical_sku_id, ...r.matching_evidence.contributions }))} pageSize={6} caption="Weighted contributions to comparable distances" columns={[{ key: 'historical_sku_id', label: 'SKU' }, ...Object.keys(comparables[0]?.matching_evidence.contributions || {}).map(key => ({ key, label: key.replaceAll('_', ' '), render: v => number(v, 3) }))]}/></details>
      <details className="disclosure"><summary>Complete eight-week demand scenarios <ChevronDown size={16}/></summary><p className="small muted">{replace ? 'Replacement' : 'Original'} scenarios used by the order calculator. Each launch's complete curve stays together.</p><DataTable rows={scenarios} pageSize={6} caption="Full demand scenarios" columns={[{ key: 'historical_sku_id', label: 'SKU' }, { key: 'weight', label: 'Weight', render: v => percent(v) }, ...Array.from({ length: 8 }, (_, i) => ({ key: `week_${i + 1}`, label: `W${i + 1}` })), { key: 'total_demand', label: 'Total' }]}/></details>
    </Panel>
    <details className="disclosure weekly-values"><summary>Accessible forecast values <ChevronDown size={16}/></summary><DataTable rows={forecasts} pageSize={8} caption="Weekly forecast values" columns={[{ key: 'launch_week', label: 'Launch week' }, ...['point_forecast', 'lower', 'upper'].map(key => ({ key, label: key.replaceAll('_', ' '), render: v => number(v, 1) }))]}/></details>
  </div>;
}

export function ReviewPage({ data, navigate }) {
  const rows = data.tables.review_queue;
  return <div className="workspace content-width"><PageHeading eyebrow="BUYER REVIEW" title="A closer look starts here." description="Ten products where a second look can make the biggest difference."><DownloadButton name="review_queue.csv" contents={data.downloads['review_queue.csv']} label="Download review list"/></PageHeading>
    <div className="review-intro"><Fingerprint size={22}/><div><strong>Review signals, not automatic rejections.</strong><p>These orders have weaker evidence or change more when a match is replaced. Click Inspect to check the product before deciding. <Term topic="review">How is priority calculated?</Term></p></div><Badge tone="amber">{rows.length} priority reviews</Badge></div>
    <div className="review-list">{rows.map((row, i) => <Reveal key={row.sku_id} delay={Math.min(i * .03, .15)}><article className="review-card"><span className="review-rank">{String(row.rank).padStart(2, '0')}</span><div className="review-content"><div className="review-title"><h2>{row.sku_id}</h2><Badge>{row.category}</Badge><span className="muted small">Review score {number(row.review_score, 2)}</span></div><p>{reviewExplanation(row)}</p><div className="review-matches">{row.removed_comparable} <ArrowRight size={13}/> {row.added_comparable}<span>Comparable replacement</span></div></div><div className="review-order"><span>Buy after replacement</span><strong>{number(row.original_order)}<ArrowRight size={17}/>{number(row.revised_order)}</strong><small>units · saved penalties</small></div><Button variant="secondary" onClick={() => navigate('forecasts', row.sku_id)}>Inspect <ArrowRight size={15}/></Button></article></Reveal>)}</div>
    <details className="disclosure"><summary>How the review ranking works <ChevronDown size={16}/></summary><p>Score = 2 × any fallback or missing-data flag + weighted distance + mean weekly band width / mean weekly forecast + 3 × relative order change on replacement. Ties use SKU ID. The width ratio is a review diagnostic, not an eight-week interval.</p></details>
  </div>;
}

export function EvaluationPage({ data }) {
  const m = data.metrics, test = m.internal_backtest;
  const [ratio, setRatio] = useState('configured');
  const costs = test.order_policy_total_cost[ratio];
  const weekly = test.knn.weekly_coverage.map((value, i) => ({ week: i + 1, coverage: value, width: test.knn.weekly_mean_interval_width[i], baseline: test.category_average.weekly_coverage[i] }));
  return <div className="workspace content-width"><PageHeading eyebrow="EVALUATION & PROVENANCE" title="The numbers. In context." description="Measured performance, clear assumptions, and the limits of the demo."><DownloadButton name="metrics.json" contents={data.downloads['metrics.json']} label="Download metrics"/></PageHeading>
    <div className="provenance-banner"><ShieldCheck size={21}/><div><strong>{m.data_source.data_source}</strong><p>Official evaluation: {m.official_evaluation.status}. {m.official_evaluation.reason}.</p></div></div>
    <div className="inline-help"><strong>How to read this page:</strong> lower <Term topic="wape">forecast error</Term> is better. <Term topic="coverage">Coverage</Term> tells how often actual sales fell inside the range. Wider ranges show less precision. The <Term topic="baseline">category baseline</Term> is our simple comparison.</div>
    <div className="metrics-grid"><Metric label={<span><Term topic="knn">KNN</Term> forecast error · <Term topic="wape">WAPE</Term></span>} value={percent(test.knn.wape, 2)} detail={`Category baseline: ${percent(test.category_average.wape, 2)}`} icon={TrendingUp}/><Metric label={<Term topic="coverage">Observed weekly coverage</Term>} value={percent(test.knn.overall_week_coverage, 2)} detail={`${percent(m.settings.nominal_coverage, 0)} nominal target`} icon={ShieldCheck}/><Metric label={<Term topic="interval">Mean weekly interval width</Term>} value={`${number(test.knn.mean_interval_width, 2)}`} detail={`Units · ${test.knn.sku_count} held-out historical products`} icon={Boxes}/></div>
    <div className="evaluation-grid"><Panel title="Forecast quality" subtitle="Same historical targets. Same chronological eligibility."><DataTable rows={['knn', 'category_average'].map(key => ({ model: key === 'knn' ? 'Weighted KNN' : 'Category average', ...test[key] }))} caption="Forecast quality comparison" columns={[{ key: 'model', label: 'Model', render: v => <strong>{v}</strong> }, { key: 'wape', label: 'WAPE', render: v => percent(v, 2) }, { key: 'overall_week_coverage', label: 'Coverage', render: v => percent(v, 2) }, { key: 'mean_interval_width', label: 'Mean width', render: v => number(v, 2) }]}/><p className="chart-note">WAPE = total absolute error / total actual units. Lower is better. A zero actual total produces null, not a score.</p></Panel>
      <Panel title="Coverage through the launch" subtitle="Each week's observed coverage against the nominal target."><div className="coverage-bars">{weekly.map(row => <div key={row.week}><span>W{row.week}</span><div className="coverage-track"><i style={{ width: percent(row.coverage, 2) }}/><b style={{ left: percent(m.settings.nominal_coverage, 2) }}/></div><strong>{percent(row.coverage)}</strong></div>)}</div><p className="chart-note">Vertical markers show the {percent(m.settings.nominal_coverage, 0)} target. Weekly bands are not a joint interval.</p></Panel></div>
    <Panel title="What did the orders cost?" subtitle="Realized penalty points across identical historical launches." action={<label className="select-field"><span className="sr-only">Order cost ratio</span><select aria-label="Order cost ratio" value={ratio} onChange={e => setRatio(e.target.value)}><option value="configured">Configured ({m.settings.shortage_cost}:{m.settings.leftover_cost})</option><option value="3:1">3:1 shortage / leftover</option><option value="1:3">1:3 shortage / leftover</option></select></label>}>
      <div className="cost-comparison">{[['knn_optimized', 'Optimized first buy'], ['knn_rounded_forecast', 'Rounded KNN forecast'], ['category_average_rounded_forecast', 'Rounded category forecast']].map(([key, label], i) => <div className={i === 0 ? 'preferred' : ''} key={key}><span>{label}</span><strong>{number(costs[key])}</strong><small>penalty points</small></div>)}</div>
      <p className="chart-note">Optimal for the saved demand scenarios does not guarantee the lowest realized cost. Penalties are illustrative, not financial estimates.</p>
    </Panel>
    {m.new_batch_evaluation && <Panel title="The separate new-product check" subtitle="New-SKU actuals were opened only after forecasts were saved and validated."><div className="metrics-grid plain"><Metric label="New products" value={m.new_batch_evaluation.sku_count}/><Metric label="New-batch WAPE" value={percent(m.new_batch_evaluation.wape, 2)}/><Metric label="Weekly coverage" value={percent(m.new_batch_evaluation.overall_week_coverage, 2)}/></div><DataTable caption="New-batch order policy costs" rows={Object.entries(m.new_batch_evaluation.order_policy_total_cost).map(([ratio, costs]) => ({ ratio: ratio === 'configured' ? `${m.settings.shortage_cost}:${m.settings.leftover_cost}` : ratio, ...costs }))} columns={[{ key: 'ratio', label: 'Shortage : leftover' }, { key: 'knn_optimized', label: 'Optimized buy cost', render: v => number(v) }, { key: 'knn_rounded_forecast', label: 'Rounded forecast cost', render: v => number(v) }]}/></Panel>}
    <Panel title="Time stays in the right order" subtitle="Training, tuning, calibration, then a final chronological test."><div className="timeline">{Object.entries(m.splits.counts).map(([stage, count], i) => <div key={stage}><span className="timeline-step">0{i + 1}</span><strong>{stage === 'initial' ? 'Initial history' : stage[0].toUpperCase() + stage.slice(1)}</strong><span>{count} launches</span></div>)}</div><p className="chart-note">{m.rolling_policy}</p><details className="disclosure"><summary>Data, settings, split boundaries and calibration <ChevronDown size={16}/></summary><pre>{JSON.stringify({ source: m.data_source, splits: m.splits, calibration: m.calibration, settings: m.settings, audit: m.data_audit, acceptance: m.acceptance }, null, 2)}</pre></details></Panel>
    <div className="limitations"><CircleHelp size={21}/><div><h3>A prototype with visible limits.</h3><p>Forecasts learn observed sales, including flagged stockout histories. Wide bands and material errors remain. Official data and an organizer evaluation contract are still required before any official score or operational validation.</p></div></div>
  </div>;
}

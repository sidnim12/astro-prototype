import React, { useContext, useRef } from 'react';
import { motion, useScroll, useTransform } from 'motion/react';
import { ArrowDown, ArrowRight, Boxes, Check, ChevronRight, Fingerprint, Layers3, ShieldCheck, Sparkles, TrendingUp, Waves } from 'lucide-react';
import { Badge, Button, ChartLegend, ForecastChart, MotionContext, Reveal, ScrollContext, Term, number, percent } from './components';

export default function Landing({ data, navigate }) {
  const { tables, metrics } = data;
  const first = tables.orders[0];
  const product = tables.new_skus.find(row => row.sku_id === first.sku_id);
  const forecasts = tables.forecasts.filter(row => row.sku_id === first.sku_id);
  const methodRef = useRef(null);
  const root = useContext(ScrollContext);
  const enabled = useContext(MotionContext);
  const { scrollY } = useScroll({ container: root });
  const drift = useTransform(scrollY, [0, 700], [0, 75]);
  const examples = metrics.internal_backtest.buyer_examples;
  return <div className="landing">
    <section className="hero">
      <div className="hero-grid" aria-hidden="true"/><div className="ambient ambient-one" aria-hidden="true"/><div className="ambient ambient-two" aria-hidden="true"/>
      <div className="hero-inner content-width">
        <Reveal direction="left" className="hero-copy">
          <div className="eyebrow"><span className="status-dot"/>A CLEARER FIRST BUY</div>
          <h1>New products.<br/>A smarter<br/><span className="accent-text">starting point.</span></h1>
          <p>Ordering a product with no sales history? Use similar past launches to estimate eight weeks of sales and decide how much stock to buy.</p>
          <div className="hero-actions"><Button onClick={() => navigate('forecasts')}>Explore the forecasts <ArrowRight size={18}/></Button><Button variant="ghost" onClick={() => methodRef.current?.scrollIntoView({ behavior: enabled ? 'smooth' : 'instant', block: 'start' })}>See how it works <ArrowDown size={16}/></Button></div>
          <div className="hero-footnote"><ShieldCheck size={15}/>Every recommendation comes with its evidence.</div>
          <div className="hero-glossary">New to this? <Term topic="sku">What is a SKU?</Term><span>·</span><Term topic="knn">How does KNN work?</Term></div>
        </Reveal>
        <motion.div className="hero-visual" style={{ y: enabled ? drift : 0 }}>
          <Reveal direction="right" delay={.15}>
            <div className="preview-orbit" aria-hidden="true"/>
            <div className="forecast-preview">
              <div className="preview-top"><div className="product-symbol"><Boxes size={23}/></div><div><span className="eyebrow">LAUNCH PREVIEW</span><h3>{product.category} <span>/ {first.sku_id}</span></h3></div><Badge tone="green">Synthetic</Badge></div>
              <div className="preview-demand"><span className="muted small">Expected sales · eight weeks</span><strong>{number(first.forecast_total)}<span> units</span></strong></div>
              <ForecastChart rows={forecasts} compact/><ChartLegend coverage={metrics.settings.nominal_coverage}/>
              <div className="preview-footer"><span><span className="status-dot"/>Matched to earlier launches</span><button aria-label={`Inspect ${first.sku_id}`} onClick={() => navigate('forecasts', first.sku_id)}><ArrowRight size={18}/></button></div>
            </div>
            <div className="floating-buy"><div className="round-icon"><Check size={18}/></div><div><span>Suggested first buy</span><strong>{number(first.recommended_order)} units</strong></div><span className="tiny-pill">1:1 penalties</span></div>
            <div className="floating-evidence"><Fingerprint size={17}/><span>Traceable by design</span></div>
          </Reveal>
        </motion.div>
      </div>
      <div className="hero-bottom content-width"><span>BUILT FOR RETAIL BUYERS</span><span>Forecast. Compare. Challenge. Decide.</span><span className="scroll-cue"><ArrowDown size={14}/>Scroll to discover</span></div>
    </section>
    <section className="stats-section content-width" aria-label="Demo scope">
      {[[number(metrics.data_audit.input_sku_count), 'historical launches'], [number(tables.orders.length), 'new products'], ['08', 'weeks of visibility'], [number(tables.review_queue.length), 'priority reviews']].map(([value, label], i) => <Reveal key={label} delay={i * .07}><div className="landing-stat"><strong>{value}</strong><span>{label}</span></div></Reveal>)}
    </section>
    <section className="method-section content-width" ref={methodRef} id="method">
      <Reveal><div className="section-heading"><div className="eyebrow">FROM COLD START TO CLEAR NEXT STEP</div><h2>A forecast you can<br/>actually look inside.</h2><p>No sales history? Start with what you do know.</p></div></Reveal>
      <div className="feature-grid">
        {[
          { icon: Layers3, num: '01', title: 'Find the right parallels.', text: 'Match new products to completed launches using attributes, price and season. See exactly which products carry the weight.', direction: 'left' },
          { icon: Waves, num: '02', title: 'See beyond one number.', text: 'Explore eight weekly forecasts with calibrated ranges. Know where the model is more uncertain before committing stock.', direction: 'up' },
          { icon: TrendingUp, num: '03', title: 'Make the trade-off yours.', text: 'Balance the cost of missed sales against leftover stock. Change the penalties and challenge a comparable to see the buy respond.', direction: 'right' },
        ].map((item, i) => <Reveal key={item.num} direction={item.direction} delay={i * .08}><article className="feature-card"><div className="feature-top"><div className="feature-icon"><item.icon size={24}/></div><span>{item.num}</span></div><h3>{item.title}</h3><p>{item.text}</p></article></Reveal>)}
      </div>
    </section>
    <section className="evidence-section content-width">
      <Reveal direction="left"><div className="eyebrow">THE BUYER STAYS IN CONTROL</div><h2>Good decisions<br/>invite a second look.</h2><p className="section-copy">Replace a comparable. Adjust a penalty. See what changes before you place the order. Zenith brings the most sensitive recommendations to the top of your review list.</p><Button variant="secondary" onClick={() => navigate('review')}>Open the review queue <ArrowRight size={17}/></Button><p className="small muted evidence-note">Examples below come from held-out synthetic launches. Stability does not imply accuracy.</p></Reveal>
      <Reveal direction="right"><div className="comparison-stack">{[['stable', 'Stable recommendation', 'Same order after replacement'], ['fragile', 'Worth a closer look', 'Order changes after replacement']].map(([key, title, sub]) => { const e = examples[key]; return <article className={`example-card ${key}`} key={key}><div className="example-card-head"><span className="example-icon">{key === 'stable' ? <ShieldCheck size={20}/> : <Fingerprint size={20}/>}</span><div><strong>{title}</strong><span>{e.sku_id} · {e.category}</span></div><Badge tone={key === 'stable' ? 'green' : 'amber'}>{key === 'stable' ? 'Stable' : 'Sensitive'}</Badge></div><div className="order-comparison"><div><span>Original buy</span><strong>{number(e.recommended_order)}</strong></div><ArrowRight size={24}/><div><span>With replacement</span><strong>{number(e.replacement_order)}</strong></div></div><div className="example-caption">{sub}</div></article>; })}</div></Reveal>
    </section>
    <section className="results-strip content-width"><Reveal><div className="results-inner"><div><div className="eyebrow">TESTED, WITH CONTEXT</div><h2>Evidence before confidence.</h2><p>Synthetic historical test · {metrics.internal_backtest.knn.sku_count} launches · lower error is better</p></div><div className="result-compare"><div><strong>{percent(metrics.internal_backtest.knn.wape)}</strong><span><Term topic="knn">KNN</Term> forecast error</span></div><div><strong>{percent(metrics.internal_backtest.category_average.wape)}</strong><span><Term topic="baseline">Category baseline</Term> error</span></div></div><Button variant="secondary" onClick={() => navigate('evaluation')}>View evaluation <ArrowRight size={17}/></Button></div></Reveal></section>
    <Reveal className="content-width"><section className="final-cta"><div><Sparkles size={24}/><h2>Your next launch,<br/>with a little more clarity.</h2><p>The complete 150-product demo is ready to explore.</p></div><Button onClick={() => navigate('forecasts')}>Enter the workspace <ArrowRight size={18}/></Button></section></Reveal>
    <footer className="landing-footer content-width"><span className="wordmark">ZENITH<span> / RT-04</span></span><span>Synthetic demonstration · No official evaluation claimed</span><button onClick={() => navigate('evaluation')}>Data &amp; methodology <ChevronRight size={14}/></button></footer>
  </div>;
}

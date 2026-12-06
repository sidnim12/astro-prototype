import React, { createContext, useContext, useEffect, useMemo, useState } from 'react';
import { motion } from 'motion/react';
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ArrowDown, ArrowRight, ArrowUpDown, Check, ChevronLeft, ChevronRight, Download, Search } from 'lucide-react';

export const ScrollContext = createContext(null);
export const MotionContext = createContext(true);
export const NavigationContext = createContext(() => {});
export function Term({ topic, children }) {
  const navigate = useContext(NavigationContext);
  return <button className="term-link" onClick={() => navigate('learn', undefined, topic)} aria-label={`Explain ${children}`}>{children}</button>;
}
export const number = (value, decimals = 0) => value == null || !Number.isFinite(Number(value)) ? '—' : Number(value).toLocaleString('en-US', { maximumFractionDigits: decimals });
export const percent = (value, decimals = 1) => value == null || !Number.isFinite(Number(value)) ? 'Not defined' : `${(Number(value) * 100).toFixed(decimals)}%`;
export function reviewExplanation(row) {
  const notes = [];
  if (String(row.reasons).includes('wider fallback')) notes.push('Few close matches were available, so the model used a wider group of past products.');
  if (String(row.reasons).includes('missing pre-launch')) notes.push('Some product details were missing before launch.');
  if (row.weighted_distance > .25) notes.push('The supporting past launches are less similar to this product.');
  if (row.weekly_width_ratio > 1) notes.push('Weekly prediction ranges are wide compared with expected sales.');
  const change = Math.abs(row.revised_order - row.original_order);
  if (change / Math.max(row.original_order, 1) >= .1) notes.push(`Replacing one comparable changes the order by ${number(change)} units.`);
  return notes.join(' ') || 'This product has one of the next-highest uncertainty scores in the batch.';
}

export function Reveal({ children, direction = 'up', delay = 0, className = '' }) {
  const root = useContext(ScrollContext);
  const enabled = useContext(MotionContext);
  return <motion.div className={className} data-reveal={direction}
    initial={enabled ? { opacity: 0, x: direction === 'left' ? -36 : direction === 'right' ? 36 : 0, y: direction === 'up' ? 24 : 0 } : false}
    whileInView={{ opacity: 1, x: 0, y: 0 }} viewport={{ once: true, root, amount: .12 }}
    transition={{ duration: enabled ? .65 : 0, delay: enabled ? delay : 0, ease: [.22, 1, .36, 1] }}>{children}</motion.div>;
}

export function Button({ children, variant = 'primary', className = '', ...props }) {
  return <button className={`button ${variant} ${className}`} {...props}>{children}</button>;
}
export function Badge({ children, tone = 'neutral' }) { return <span className={`badge ${tone}`}>{children}</span>; }
export function PageHeading({ eyebrow, title, description, children }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{children}</div>;
}
export function Metric({ label, value, detail, icon: Icon, tone = '' }) {
  return <div className={`metric-card ${tone}`}><div className="metric-label">{label}{Icon && <Icon size={17}/>}</div><strong>{value}</strong>{detail && <span className="muted small">{detail}</span>}</div>;
}
export function Panel({ title, subtitle, children, action, className = '' }) {
  return <section className={`panel ${className}`}><div className="panel-heading"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{action}</div>{children}</section>;
}
export function DownloadButton({ name, contents, label, compact = false }) {
  const download = () => {
    const blob = new Blob([contents], { type: name.endsWith('.json') ? 'application/json;charset=utf-8' : 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = name; anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return <Button variant="secondary" className={compact ? 'compact' : ''} onClick={download}><Download size={15}/>{label || name}</Button>;
}

export function DataTable({ rows, columns, pageSize = 10, search = false, searchLabel = 'Search products', onSelect, caption = 'Data table' }) {
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);
  const [sort, setSort] = useState({ key: null, ascending: true });
  const filtered = useMemo(() => {
    let values = rows.filter(row => !query || Object.values(row).some(value => String(value ?? '').toLowerCase().includes(query.toLowerCase())));
    if (sort.key) values = [...values].sort((a, b) => {
      const x = a[sort.key] ?? '', y = b[sort.key] ?? '';
      const result = typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y));
      return sort.ascending ? result : -result;
    });
    return values;
  }, [rows, query, sort]);
  useEffect(() => setPage(0), [query, rows.length, sort]);
  const maxPage = Math.max(0, Math.ceil(filtered.length / pageSize) - 1);
  const currentPage = Math.min(page, maxPage);
  const visible = filtered.slice(currentPage * pageSize, (currentPage + 1) * pageSize);
  return <div className="data-table">
    {search && <div className="table-tools"><label className="search-input"><Search size={17}/><input aria-label={searchLabel} placeholder="Search SKU, category, or launch date…" value={query} onChange={e => setQuery(e.target.value)}/></label><span className="muted small">{filtered.length} products</span></div>}
    <div className="table-scroll" tabIndex={0} role="region" aria-label={caption}><table><caption className="sr-only">{caption}</caption><thead><tr>{columns.map(col => <th key={col.key} aria-sort={sort.key === col.key ? (sort.ascending ? 'ascending' : 'descending') : 'none'}><button onClick={() => setSort({ key: col.key, ascending: sort.key !== col.key || !sort.ascending })}>{col.label}<ArrowUpDown size={12}/></button></th>)}{onSelect && <th><span className="sr-only">Open product</span></th>}</tr></thead>
      <tbody>{visible.map((row, i) => <tr key={row.sku_id || row.historical_sku_id || i}>{columns.map(col => <td key={col.key} className={col.className || ''}>{col.render ? col.render(row[col.key], row) : row[col.key] ?? '—'}</td>)}{onSelect && <td><button className="icon-button" aria-label={`Open ${row.sku_id}`} onClick={() => onSelect(row.sku_id)}><ArrowRight size={17}/></button></td>}</tr>)}</tbody></table>
      {!visible.length && <div className="empty-state"><Search size={26}/><h3>No matching products</h3><p>Try another SKU or category.</p></div>}
    </div>
    {filtered.length > pageSize && <div className="table-pagination"><span>Showing {currentPage * pageSize + 1}–{Math.min((currentPage + 1) * pageSize, filtered.length)} of {filtered.length}</span><div><button className="icon-button" aria-label="Previous page" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}><ChevronLeft size={17}/></button><span>{currentPage + 1} / {maxPage + 1}</span><button className="icon-button" aria-label="Next page" disabled={currentPage === maxPage} onClick={() => setPage(currentPage + 1)}><ChevronRight size={17}/></button></div></div>}
  </div>;
}

function ForecastTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return <div className="chart-tooltip"><strong>Launch week {label}</strong><span>Expected sales <b>{number(row.point_forecast, 1)} units</b></span><span>Weekly range <b>{number(row.lower, 1)}–{number(row.upper, 1)}</b></span></div>;
}
export function ForecastChart({ rows, compact = false, coverage = .9 }) {
  const data = rows.map(row => ({ ...row, band: [row.lower, row.upper] }));
  return <div className={`forecast-chart ${compact ? 'chart-compact' : ''}`} data-testid="forecast-chart" role="img" aria-label="Eight-week sales forecast with a weekly prediction band">
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <ComposedChart data={data} margin={{ top: 15, right: 18, left: 0, bottom: 0 }} accessibilityLayer>
        <CartesianGrid vertical={false} stroke="var(--border)" strokeDasharray="3 5"/>
        <XAxis dataKey="launch_week" tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 11 }} tickFormatter={v => `W${v}`} dy={8}/>
        <YAxis width={compact ? 55 : 50} tickLine={false} axisLine={false} tick={{ fill: 'var(--muted)', fontSize: 11 }}/>
        <Tooltip content={<ForecastTooltip/>} cursor={{ stroke: 'var(--muted)', strokeDasharray: '4 4' }}/>
        <Area type="monotone" dataKey="band" stroke="none" fill="var(--accent)" fillOpacity={.12} isAnimationActive={false} name={`${percent(coverage, 0)} weekly range`}/>
        <Line type="monotone" dataKey="point_forecast" stroke="var(--accent)" strokeWidth={2.8} dot={compact ? false : { r: 3, fill: 'var(--surface)', strokeWidth: 2 }} activeDot={{ r: 5 }} isAnimationActive={false} name="Expected sales"/>
      </ComposedChart>
    </ResponsiveContainer>
  </div>;
}
export function ChartLegend({ coverage }) { return <div className="chart-legend"><span><i/><Term topic="forecast">Expected sales</Term></span><span><i className="range"/><Term topic="interval">{`${percent(coverage, 0)} weekly prediction range`}</Term></span></div>; }

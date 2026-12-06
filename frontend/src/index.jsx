import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { AnimatePresence, MotionConfig, motion, useReducedMotion, useScroll } from 'motion/react';
import { ArrowUpRight, BookOpen, ChevronRight, Github, Menu, Moon, Pause, Play, Sun, X } from 'lucide-react';
import { MotionContext, NavigationContext, ScrollContext } from './components';
import Landing from './Landing';
import { ForecastsPage, ReviewPage, EvaluationPage } from './Workspace';
import { AboutPage, LearnPage, TOPICS } from './Learn';

const pages = [['overview', 'Overview'], ['forecasts', 'Forecasts'], ['review', 'Buyer review'], ['evaluation', 'Results'], ['learn', 'Quick guide'], ['about', 'About']];
const readPreference = (name, fallback) => { try { return localStorage.getItem(`zenith-${name}`) ?? fallback; } catch { return fallback; } };
const savePreference = (name, value) => { try { localStorage.setItem(`zenith-${name}`, value); } catch { /* Storage can be disabled without blocking the app. */ } };

function App({ data, send }) {
  const initialURL = useRef(new URL(window.location.href));
  const [page, setPage] = useState(() => pages.some(([id]) => id === initialURL.current.searchParams.get('view')) ? initialURL.current.searchParams.get('view') : 'overview');
  const [topic, setTopic] = useState(() => initialURL.current.searchParams.get('topic') || '');
  const [sku, updateSku] = useState(() => data.tables.orders.some(r => r.sku_id === initialURL.current.searchParams.get('sku')) ? initialURL.current.searchParams.get('sku') : data.tables.orders[0].sku_id);
  const [startInStudio, setStartInStudio] = useState(initialURL.current.searchParams.has('sku'));
  const [theme, setTheme] = useState(() => readPreference('theme', window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
  const [animate, setAnimate] = useState(() => readPreference('motion', 'on') !== 'off');
  const [menuOpen, setMenuOpen] = useState(false);
  const [penalties, setPenalties] = useState([String(data.metrics.settings.shortage_cost), String(data.metrics.settings.leftover_cost)]);
  const systemReduced = useReducedMotion();
  const motionEnabled = animate && !systemReduced;
  const scroller = useRef(null);
  const main = useRef(null);
  const { scrollYProgress } = useScroll({ container: scroller });
  const setURL = useCallback((view, product, term, push = true) => {
    const url = new URL(window.location.href);
    for (const key of ['view', 'sku', 'topic']) url.searchParams.delete(key);
    if (view !== 'overview') url.searchParams.set('view', view);
    if (product && view === 'forecasts') url.searchParams.set('sku', product);
    if (term && view === 'learn') url.searchParams.set('topic', term);
    if (url.href !== window.location.href) window.history[push ? 'pushState' : 'replaceState']({}, '', url);
  }, []);
  const navigate = useCallback((view, product, term = '') => {
    if (!pages.some(([id]) => id === view)) return;
    const id = product === '__first__' ? data.tables.orders[0].sku_id : product;
    if (id && data.tables.orders.some(r => r.sku_id === id)) updateSku(id);
    setPage(view); setTopic(term); setStartInStudio(Boolean(id)); setMenuOpen(false); setURL(view, id, term);
    scroller.current?.scrollTo({ top: 0, behavior: 'instant' });
    requestAnimationFrame(() => main.current?.focus({ preventScroll: true }));
  }, [data.tables.orders, setURL]);
  const setSku = id => { updateSku(id); setStartInStudio(true); setURL('forecasts', id, '', false); };
  useEffect(() => {
    const handler = () => {
      const query = new URL(window.location.href).searchParams;
      const view = query.get('view') || 'overview';
      setPage(pages.some(([id]) => id === view) ? view : 'overview'); setTopic(query.get('topic') || '');
      if (data.tables.orders.some(r => r.sku_id === query.get('sku'))) updateSku(query.get('sku'));
      setStartInStudio(query.has('sku')); setMenuOpen(false); scroller.current?.scrollTo({ top: 0 });
    };
    window.addEventListener('popstate', handler);
    return () => window.removeEventListener('popstate', handler);
  }, [data.tables.orders]);
  useEffect(() => { savePreference('theme', theme); }, [theme]);
  useEffect(() => { savePreference('motion', animate ? 'on' : 'off'); }, [animate]);
  useEffect(() => { document.title = `${topic && TOPICS[topic] ? TOPICS[topic].title : pages.find(([id]) => id === page)?.[1]} · Zenith`; }, [page, topic]);
  const synthetic = String(data.metrics.data_source.data_source).toLowerCase().includes('synthetic');
  return <MotionConfig reducedMotion={motionEnabled ? 'user' : 'always'}><MotionContext.Provider value={motionEnabled}><ScrollContext.Provider value={scroller}><NavigationContext.Provider value={navigate}>
    <div className="zenith-app" data-theme={theme} data-motion={motionEnabled ? 'on' : 'off'} ref={scroller} onKeyDown={e => { if (e.key === 'Escape') setMenuOpen(false); }}>
      <a className="skip-link" href="#zenith-main" onClick={e => { e.preventDefault(); main.current?.focus(); }}>Skip to content</a>
      <header className="topbar"><div className="topbar-inner"><button className="brand" onClick={() => navigate('overview')} aria-label="Zenith overview"><svg width="29" height="32" viewBox="0 0 29 32" fill="none" aria-hidden="true"><path d="M2 24L14.5 3L27 24H19L14.5 16L10 24H2Z" fill="currentColor"/><path d="M10 29H19" stroke="currentColor" strokeWidth="3" strokeLinecap="round"/></svg><span>ZENITH<small>LAUNCH INTELLIGENCE</small></span></button>
        <nav aria-label="Main navigation" className={`navigation ${menuOpen ? 'open' : ''}`} id="primary-menu">{pages.map(([id, label]) => <button key={id} className={page === id ? 'active' : ''} aria-current={page === id ? 'page' : undefined} onClick={() => navigate(id)}>{page === id && <motion.span className="nav-active" layoutId="nav-highlight" transition={{ duration: motionEnabled ? .25 : 0 }}/>}<span>{label}</span></button>)}</nav>
        <div className="header-actions"><button className="icon-button" title={animate ? 'Reduce motion' : 'Enable animations'} aria-label={animate ? 'Reduce motion' : 'Enable animations'} aria-pressed={!animate} onClick={() => setAnimate(v => !v)}>{animate ? <Pause size={17}/> : <Play size={17}/>}</button><button className="icon-button theme-button" aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`} title={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`} onClick={() => setTheme(t => t === 'light' ? 'dark' : 'light')}>{theme === 'light' ? <Moon size={19}/> : <Sun size={19}/>}</button><span className="header-divider"/><span className="environment-badge"><span/>{synthetic ? 'Demo' : 'User data'}</span><button className="icon-button mobile-menu" aria-label={menuOpen ? 'Close menu' : 'Open menu'} aria-controls="primary-menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(v => !v)}>{menuOpen ? <X size={21}/> : <Menu size={21}/>}</button></div>
      </div><motion.div className="scroll-progress" style={{ scaleX: scrollYProgress }}/></header>
      <div className="data-status"><span className="status-dot"/>{synthetic ? 'Synthetic demo' : 'User-supplied data'}<span className="status-separator">/</span>{data.tables.orders.length} new products · eight-week outlook<button onClick={() => navigate('about')}>What is this? <ChevronRight size={13}/></button></div>
      <main id="zenith-main" tabIndex={-1} ref={main}>
        <AnimatePresence mode="wait" initial={false}><motion.div key={`${page}-${page === 'learn' ? topic : ''}`} initial={motionEnabled ? { opacity: 0, y: 8 } : false} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: motionEnabled ? .18 : 0 }}>
          {page === 'overview' && <Landing data={data} navigate={navigate}/>}
          {page === 'forecasts' && <ForecastsPage data={data} sku={sku} setSku={setSku} send={send} penalties={penalties} setPenalties={setPenalties} startInStudio={startInStudio} navigate={navigate}/>}
          {page === 'review' && <ReviewPage data={data} navigate={navigate}/>}
          {page === 'evaluation' && <EvaluationPage data={data}/>}
          {page === 'learn' && <LearnPage topic={topic} navigate={navigate}/>}
          {page === 'about' && <AboutPage navigate={navigate}/>}
        </motion.div></AnimatePresence>
      </main>
      {page !== 'overview' && <footer className="workspace-footer content-width"><button className="wordmark" onClick={() => navigate('overview')}>ZENITH<span> / RT-04</span></button><button onClick={() => navigate('learn')}><BookOpen size={14}/>Need a term explained?</button><a href="https://github.com/sidnim12/astro-prototype" target="_blank" rel="noopener noreferrer"><Github size={15}/>Source on GitHub<ArrowUpRight size={13}/></a></footer>}
    </div>
  </NavigationContext.Provider></ScrollContext.Provider></MotionContext.Provider></MotionConfig>;
}

const roots = new WeakMap();
export default function render(component) {
  const { parentElement, data, setTriggerValue } = component;
  let root = roots.get(parentElement);
  if (!root) { root = createRoot(parentElement.querySelector('.react-root')); roots.set(parentElement, root); }
  root.render(<App data={data} send={setTriggerValue}/>);
  return () => { roots.get(parentElement)?.unmount(); roots.delete(parentElement); };
}

import { useEffect, useState } from 'react'
import { ArrowUpRight, Check, CirclePause, CirclePlay, Headphones, RotateCcw, Sparkles, TimerReset } from 'lucide-react'

const STORAGE_KEY = 'nexthire-focus-session'
const MODES = { '25': { label: 'Deep focus', seconds: 25 * 60 }, '50': { label: 'Long focus', seconds: 50 * 60 }, break: { label: 'Short break', seconds: 5 * 60 }, 'long-break': { label: 'Long break', seconds: 10 * 60 } }
const MUSIC = [
  { name: 'Madhuram melody', query: 'Madhuram song peaceful instrumental study' },
  { name: 'Cortisol calm music', query: 'cortisol calming peaceful music study' },
  { name: 'Soft piano and rain', query: 'peaceful piano rain focus music' },
]

function readSaved() {
  try { const stored = JSON.parse(localStorage.getItem(STORAGE_KEY)); if (stored?.mode && MODES[stored.mode]) return stored } catch {}
  return { mode: '25', status: 'idle', remaining: MODES['25'].seconds, endsAt: null, cycles: 0 }
}

export default function FocusTimer({ initialTopic = 'your priority skill' }) {
  const [timer, setTimer] = useState(readSaved)
  const [now, setNow] = useState(Date.now())
  const mode = MODES[timer.mode] || MODES['25']
  const remaining = timer.status === 'running' ? Math.max(0, Math.ceil((timer.endsAt - now) / 1000)) : timer.remaining

  useEffect(() => { localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...timer, remaining })) }, [timer, remaining])
  useEffect(() => {
    if (timer.status !== 'running') return undefined
    const id = window.setInterval(() => setNow(Date.now()), 500)
    return () => window.clearInterval(id)
  }, [timer.status])
  useEffect(() => {
    if (timer.status !== 'running' || remaining > 0) return
    const isFocus = timer.mode === '25' || timer.mode === '50'
    const nextMode = isFocus ? (timer.cycles > 0 && (timer.cycles + 1) % 4 === 0 ? 'long-break' : 'break') : '25'
    setTimer((previous) => ({ ...previous, mode: nextMode, status: 'idle', remaining: MODES[nextMode].seconds, endsAt: null, cycles: isFocus ? previous.cycles + 1 : previous.cycles }))
  }, [remaining, timer.status, timer.mode, timer.cycles])

  function selectMode(nextMode) { setTimer({ ...timer, mode: nextMode, status: 'idle', remaining: MODES[nextMode].seconds, endsAt: null }) }
  function toggle() {
    if (timer.status === 'running') setTimer({ ...timer, status: 'paused', remaining, endsAt: null })
    else setTimer({ ...timer, status: 'running', remaining, endsAt: Date.now() + remaining * 1000 })
  }
  function reset() { setTimer({ ...timer, status: 'idle', remaining: mode.seconds, endsAt: null }) }

  const minutes = String(Math.floor(remaining / 60)).padStart(2, '0')
  const seconds = String(remaining % 60).padStart(2, '0')
  const progress = Math.max(0, Math.min(100, (1 - remaining / mode.seconds) * 100))
  const isFocus = timer.mode === '25' || timer.mode === '50'
  return <><PageTitle eyebrow="A CALMER WORK RHYTHM" title="Make space to focus." detail={`One session at a time. Start with ${initialTopic} and give your attention room to settle.`} action={<span className="step-count">{timer.cycles} FOCUS SESSIONS</span>} />
    <div className="focus-layout"><section className="panel timer-panel"><div className="timer-top"><div><div className="eyebrow">YOUR FOCUS SESSION</div><h3>{mode.label}</h3></div><span className={`timer-status ${timer.status}`}><i />{timer.status === 'running' ? 'IN SESSION' : timer.status === 'paused' ? 'PAUSED' : 'READY'}</span></div>
      <div className="timer-modes">{[['25', '25 min'], ['50', '50 min'], ['break', '5 min break'], ['long-break', '10 min break']].map(([key, label]) => <button key={key} className={timer.mode === key ? 'selected' : ''} onClick={() => selectMode(key)}>{label}</button>)}</div>
      <div className="timer-face"><svg viewBox="0 0 240 240" aria-hidden="true"><circle className="timer-track" cx="120" cy="120" r="104" /><circle className="timer-progress" cx="120" cy="120" r="104" style={{ strokeDasharray: 653.45, strokeDashoffset: 653.45 * (1 - progress / 100) }} /></svg><div className="timer-time"><span>{minutes}<i>:</i>{seconds}</span><small>{isFocus ? `Focus on ${initialTopic}` : 'Take a gentle reset'}</small></div></div>
      <div className="timer-controls"><button className="button button-lime" onClick={toggle}>{timer.status === 'running' ? <><CirclePause size={17} /> Pause session</> : <><CirclePlay size={17} /> {timer.status === 'paused' ? 'Resume focus' : 'Begin focus'}</>}</button><button className="timer-reset" onClick={reset} aria-label="Reset timer"><RotateCcw size={17} /></button></div>
      <div className="timer-tip"><Sparkles size={15} /><span>{isFocus ? 'Silence notifications, keep one task in view, and take your break when the timer ends.' : 'Stand, stretch, drink some water, and let your attention recover.'}</span></div>
    </section><aside className="focus-side"><section className="panel focus-guide"><div className="eyebrow">THE POMODORO RHYTHM</div><h3>Focus. Rest. Repeat.</h3><div className="focus-steps"><div><b>01</b><span><strong>Choose one task</strong><small>Use your current skill gap or a practice problem.</small></span><Check size={14} /></div><div><b>02</b><span><strong>Work with care</strong><small>25 or 50 minutes of uninterrupted attention.</small></span><Check size={14} /></div><div><b>03</b><span><strong>Take a real break</strong><small>Reset your mind before the next round.</small></span><Check size={14} /></div></div></section>
      <section className="panel music-panel"><div className="music-heading"><span><Headphones size={16} /></span><div><div className="eyebrow">OPTIONAL BACKGROUND MUSIC</div><h3>Find a quieter mood</h3></div></div><p>Open a YouTube search in a new tab and choose a track that feels comfortable to you.</p>{MUSIC.map((item) => <a className="music-link" key={item.name} href={`https://www.youtube.com/results?search_query=${encodeURIComponent(item.query)}`} target="_blank" rel="noreferrer"><span>{item.name}</span><ArrowUpRight size={14} /></a>)}<div className="music-foot"><TimerReset size={13} /> Music opens separately so your focus timer keeps running.</div></section></aside></div>
  </>
}

function PageTitle({ eyebrow, title, detail, action }) {
  return <div className="page-title-row"><div><div className="eyebrow"><span />{eyebrow}</div><h1>{title}</h1>{detail && <p className="page-subtitle">{detail}</p>}</div>{action}</div>
}

import { useEffect, useMemo, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import AuthScreen from './AuthScreen.jsx'
import FocusTimer from './FocusTimer.jsx'
import {
  Activity, ArrowDownRight, ArrowLeft, ArrowRight, ArrowUpRight, BookOpen, BriefcaseBusiness,
  Building2, Check, ChevronDown, CircleHelp, Code2, Command, FileText, GraduationCap,
  LayoutDashboard, LoaderCircle, LogOut, Menu, MessageCircle, Mic2, MoreHorizontal,
  Search, Send, Sparkles, Target, Upload, UserRound, Video, X, Zap,
} from 'lucide-react'

const API = '/backend'
const views = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, group: 'Workspace' },
  { id: 'resume', label: 'Resume studio', icon: FileText, group: 'Workspace' },
  { id: 'job', label: 'Role match', icon: BriefcaseBusiness, group: 'Workspace' },
  { id: 'learning', label: 'Learning path', icon: Code2, group: 'Prepare' },
  { id: 'focus', label: 'Focus studio', icon: Activity, group: 'Prepare' },
  { id: 'interview', label: 'Mock interview', icon: Video, group: 'Prepare' },
  { id: 'coach', label: 'Career coach', icon: MessageCircle, group: 'Prepare' },
  { id: 'company', label: 'Company intel', icon: Building2, group: 'Explore' },
]
const validViews = new Set(views.map((item) => item.id))
const readViewFromLocation = () => {
  const hashView = window.location.hash.replace(/^#\/?/, '')
  return validViews.has(hashView) ? hashView : null
}

async function request(path, options = {}) {
  const response = await fetch(`${API}${path}`, { credentials: 'include', ...options })
  const type = response.headers.get('content-type') || ''
  const payload = type.includes('application/json') ? await response.json() : { error: await response.text() }
  if (!response.ok) throw new Error(payload.error || payload.detail || `Request failed (${response.status})`)
  return payload
}

function IconButton({ children, className = '', ...props }) {
  return <button className={`icon-button ${className}`} {...props}>{children}</button>
}

function Markdown({ children }) {
  return <div className="markdown"><ReactMarkdown>{String(children || '')}</ReactMarkdown></div>
}

function Ring({ value = 0, color = 'mint', size = 64 }) {
  const radius = (size - 8) / 2
  const circumference = 2 * Math.PI * radius
  const normalized = Math.max(0, Math.min(100, Number(value) || 0))
  return <div className={`ring ring-${color}`} style={{ width: size, height: size }}>
    <svg viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
      <circle className="ring-track" cx={size / 2} cy={size / 2} r={radius} />
      <circle className="ring-fill" cx={size / 2} cy={size / 2} r={radius} style={{ strokeDasharray: circumference, strokeDashoffset: circumference * (1 - normalized / 100) }} />
    </svg>
    <span>{Math.round(normalized)}<small>%</small></span>
  </div>
}

function App() {
  const [view, setView] = useState(() => readViewFromLocation() || localStorage.getItem('nexthire-view') || 'overview')
  const [session, setSession] = useState(null)
  const [authStatus, setAuthStatus] = useState('loading')
  const [user, setUser] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [toast, setToast] = useState('')
  const [mobileMenu, setMobileMenu] = useState(false)
  const [sidebarExpanded, setSidebarExpanded] = useState(true)
  const [file, setFile] = useState(null)
  const [analysis, setAnalysis] = useState(null)
  const [gaps, setGaps] = useState({})
  const [jobText, setJobText] = useState(() => localStorage.getItem('nexthire-job') || '')
  const [roleTitle, setRoleTitle] = useState(() => localStorage.getItem('nexthire-role') || 'Software Engineer')
  const [jobResult, setJobResult] = useState('')
  const [rolePlan, setRolePlan] = useState(null)
  const [videoResults, setVideoResults] = useState({ videos: [], channel_searches: [], configured: false })
  const [company, setCompany] = useState('')
  const [companyResult, setCompanyResult] = useState('')
  const [messages, setMessages] = useState([{ role: 'assistant', content: 'Hi! I’m your career coach. Ask me about your resume, a role you’re targeting, or what to work on next.' }])
  const [draft, setDraft] = useState('')
  const [configOptions, setConfigOptions] = useState(null)
  const [interviewConfig, setInterviewConfig] = useState({ mode: 'Mixed', personality: 'Standard', difficulty: 'Mixed', company: 'Generic', question_count: 5 })
  const [interview, setInterview] = useState(null)
  const [answer, setAnswer] = useState('')
  const [evaluation, setEvaluation] = useState(null)
  const [dragging, setDragging] = useState(false)
  const fileRef = useRef(null)
  const chatEndRef = useRef(null)

  const currentView = views.find((item) => item.id === view) || views[0]
  const weakSkills = useMemo(() => (rolePlan?.weak_skills || gaps?.gaps || []).filter((item) => item.gap > 0).slice(0, 8), [gaps, rolePlan])

  useEffect(() => {
    localStorage.setItem('nexthire-view', view)
    localStorage.setItem('nexthire-job', jobText)
    localStorage.setItem('nexthire-role', roleTitle)
  }, [view, jobText, roleTitle])

  useEffect(() => {
    const onHistory = () => {
      const next = readViewFromLocation()
      setView(next || 'overview')
    }
    window.addEventListener('popstate', onHistory)
    return () => window.removeEventListener('popstate', onHistory)
  }, [])

  useEffect(() => {
    const onShortcut = (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        navigate('coach')
      }
    }
    window.addEventListener('keydown', onShortcut)
    return () => window.removeEventListener('keydown', onShortcut)
  })

  useEffect(() => {
    let alive = true
    request('/api/auth/me').then((result) => {
      if (!alive) return
      setUser(result.user || null)
      setAuthStatus(result.authenticated ? 'authenticated' : 'anonymous')
    }).catch((cause) => { if (alive) { setAuthStatus('anonymous'); setError(cause.message) } })
    return () => { alive = false }
  }, [])

  useEffect(() => {
    if (authStatus !== 'authenticated') return undefined
    let alive = true
    Promise.all([request('/api/session'), request('/api/interview-coach/config-options')])
      .then(([stored, options]) => {
        if (!alive) return
        setSession(stored)
        setAnalysis(stored.resume?.analysis || null)
        setGaps(stored.resume?.skill_gap_analysis || {})
        setRolePlan(stored.role_plan || null)
        setConfigOptions(options)
        if (stored.interview?.active) setInterview(stored.interview)
      }).catch((cause) => alive && setError(cause.message))
    return () => { alive = false }
  }, [authStatus])

  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages])
  useEffect(() => {
    if (!toast) return undefined
    const timer = window.setTimeout(() => setToast(''), 3200)
    return () => window.clearTimeout(timer)
  }, [toast])

  function navigate(id) {
    if (validViews.has(id) && readViewFromLocation() !== id) window.history.pushState({ view: id }, '', `#${id}`)
    setView(id)
    setError('')
    setMobileMenu(false)
  }

  function toggleNavigation() {
    if (window.innerWidth <= 900) setMobileMenu(true)
    else setSidebarExpanded((expanded) => !expanded)
  }

  function closeNavigation() {
    if (window.innerWidth <= 900) setMobileMenu(false)
    else setSidebarExpanded(false)
  }

  function acceptFile(candidate) {
    if (!candidate) return
    if (candidate.type !== 'application/pdf' && !candidate.name.toLowerCase().endsWith('.pdf')) {
      setError('Please choose a PDF resume.')
      return
    }
    if (candidate.size > 10 * 1024 * 1024) {
      setError('Your PDF needs to be smaller than 10 MB.')
      return
    }
    setFile(candidate)
    setError('')
  }

  async function uploadResume(event) {
    event?.preventDefault()
    if (!file) return setError('Choose a PDF resume to continue.')
    setBusy(true); setError('')
    try {
      const data = new FormData()
      data.append('file', file)
      const result = await request('/api/upload', { method: 'POST', body: data, headers: { Accept: 'application/json' } })
      setAnalysis(result.resume_analysis)
      setGaps(result.skill_gap_analysis || {})
      setSession((previous) => ({ ...previous, resume: { uploaded: true, filename: result.filename, analysis: result.resume_analysis, skill_gap_analysis: result.skill_gap_analysis || {} } }))
      setToast('Resume analyzed and added to your workspace.')
      setFile(null); navigate('resume')
      request('/api/session').then(setSession).catch(() => {})
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function retrySavedAnalysis() {
    setBusy(true); setError('')
    try {
      const result = await request('/api/reanalyze', { method: 'POST' })
      setAnalysis(result.resume_analysis)
      setGaps(result.skill_gap_analysis || {})
      setSession((previous) => ({ ...previous, resume: { ...previous?.resume, uploaded: true, filename: result.filename, analysis: result.resume_analysis, skill_gap_analysis: result.skill_gap_analysis || {} } }))
      setToast('Resume analysis completed and saved.')
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function matchRole(event) {
    event.preventDefault(); setBusy(true); setError(''); setJobResult(''); setRolePlan(null)
    try {
      const plan = await request('/api/role-plan', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ role_title: roleTitle, job_description: jobText }) })
      setRolePlan(plan)
      setGaps((previous) => ({ ...previous, gaps: plan.weak_skills, skills_with_gaps: plan.skills_with_gaps }))
      setSession((previous) => ({ ...previous, role_plan: plan }))
      if (jobText.trim()) {
        const body = new URLSearchParams({ job_description: jobText })
        try {
          const result = await request('/job', { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded', Accept: 'application/json' }, body })
          setJobResult(result.job_match_result)
        } catch { setJobResult('Your role-aligned preparation plan is ready. The detailed match notes are temporarily unavailable.') }
      } else setJobResult('Your role-aligned preparation plan is ready. Add a job description whenever you want a more specific comparison.')
      setToast(`Preparation plan updated for ${roleTitle}.`)
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function logout() {
    try { await request('/api/auth/logout', { method: 'POST' }) } catch {}
    setUser(null); setSession(null); setAuthStatus('anonymous'); setAnalysis(null); setRolePlan(null); setGaps({}); setInterview(null)
  }

  useEffect(() => {
    if (authStatus !== 'authenticated' || view !== 'learning') return undefined
    const topic = rolePlan?.learning_topics?.[0]?.skill || rolePlan?.weak_skills?.[0]?.skill || weakSkills[0]?.skill || 'operating systems'
    let alive = true
    request(`/api/youtube?topic=${encodeURIComponent(topic)}`).then((result) => alive && setVideoResults(result)).catch(() => {})
    return () => { alive = false }
  }, [authStatus, view, rolePlan, weakSkills])

  async function researchCompany(event) {
    event.preventDefault(); setBusy(true); setError(''); setCompanyResult('')
    try {
      const result = await request('/api/company-research', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ company_name: company }) })
      setCompanyResult(result.report)
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function sendCoachMessage(event) {
    event.preventDefault()
    const question = draft.trim()
    if (!question) return
    setMessages((items) => [...items, { role: 'user', content: question }]); setDraft(''); setBusy(true); setError('')
    try {
      const body = new URLSearchParams({ query: question })
      const result = await request('/ask', { method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded', Accept: 'application/json' }, body })
      setMessages((items) => [...items, { role: 'assistant', content: result.result }])
    } catch (cause) { setError(cause.message); setMessages((items) => [...items, { role: 'assistant', content: `I couldn't complete that request. ${cause.message}` }]) }
    finally { setBusy(false) }
  }

  async function startInterview(event) {
    event.preventDefault(); setBusy(true); setError(''); setEvaluation(null)
    try {
      const result = await request('/api/interview-coach/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(interviewConfig) })
      setInterview({ active: true, complete: false, current_question: result.current_question, current_index: 0, total_questions: result.total_questions, history: [], adaptive_state: { current_difficulty: interviewConfig.difficulty.toLowerCase(), trend: 'stable' } })
      setToast('Your interview room is ready.')
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function submitAnswer(event) {
    event.preventDefault(); if (!answer.trim()) return
    setBusy(true); setError('')
    try {
      const result = await request('/api/interview-coach/answer', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ answer_text: answer }) })
      setEvaluation(result.evaluation)
      setInterview((previous) => ({ ...previous, current_question: result.next_question, current_index: result.current_index, total_questions: result.total_questions, complete: result.interview_complete, history: [...(previous?.history || []), { question: result.current_question, answer, evaluation_data: result.evaluation }], adaptive_state: result.adaptive_state, final_report: result.final_report }))
      setAnswer('')
      request('/api/session').then(setSession).catch(() => {})
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function resetInterview() {
    setBusy(true); setError('')
    try { await request('/api/interview-coach/reset', { method: 'POST' }); setInterview(null); setEvaluation(null); setToast('Interview session cleared.') }
    catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  const nav = <>
    <div className="sidebar-brand"><div className="brand-mark"><Sparkles size={18} /></div><div><strong>nexthire<span>.</span></strong><small>CAREER INTELLIGENCE</small></div><IconButton className="mobile-close" onClick={closeNavigation} aria-label="Close navigation" title="Close navigation"><X size={17} /></IconButton></div>
    {['Workspace', 'Prepare', 'Explore'].map((group) => <div className="nav-group" key={group}><div className="nav-label">{group}</div>{views.filter((item) => item.group === group).map((item) => {
      const Icon = item.icon
      return <button key={item.id} className={`nav-item ${view === item.id ? 'active' : ''}`} onClick={() => navigate(item.id)}><Icon size={17} strokeWidth={1.8} /><span>{item.label}</span>{item.id === 'resume' && session?.resume?.uploaded && <i className="nav-dot" />}</button>
    })}</div>)}
    <div className="sidebar-bottom"><div className="focus-card"><div className="focus-top"><span className="focus-orb"><Zap size={14} /></span><span className="focus-kicker">YOUR NEXT MOVE</span><ArrowUpRight size={15} /></div><p>{session?.resume?.uploaded ? 'Turn your skill gaps into a focused plan.' : 'Upload your resume to create your plan.'}</p><button onClick={() => navigate(session?.resume?.uploaded ? 'learning' : 'resume')}>Open your plan <ArrowRight size={14} /></button></div><div className="profile-row"><div className="avatar">{(user?.email || 'NH').slice(0, 2).toUpperCase()}</div><div className="profile-label"><b>{user?.email || 'My workspace'}</b><small>Private account</small></div><button className="logout-button" onClick={logout} aria-label="Sign out" title="Sign out"><LogOut size={15} /></button></div></div>
  </>

  return <div className="app-shell">
    <div className={`sidebar-overlay ${mobileMenu ? 'shown' : ''}`} onClick={() => setMobileMenu(false)} />
    <aside className={`sidebar ${sidebarExpanded ? '' : 'sidebar-collapsed'} ${mobileMenu ? 'mobile-open' : ''}`}>{nav}</aside>
    <main className="main-shell">
      <header className="topbar"><div className="topbar-left"><IconButton className="menu-trigger" onClick={toggleNavigation} aria-label="Toggle navigation" title="Toggle navigation"><Menu size={19} /></IconButton><span className="crumb">Workspace</span><span className="crumb-slash">/</span><span className="crumb-current">{currentView.label}</span></div><div className="topbar-right"><div className="api-status"><i /> All systems ready</div><div className="topbar-separator" /><button className="shortcuts" onClick={() => navigate('coach')}><Command size={13} /> <span>Ask coach</span><kbd>⌘ K</kbd></button><button className="user-chip" onClick={logout} title={`Sign out ${user?.email || ''}`}><span>{(user?.email || 'NH').slice(0, 2).toUpperCase()}</span><LogOut size={13} /></button></div></header>
      <div className="page-scroll"><div className="page-content">
        {error && <div className="alert error-alert"><CircleHelp size={17} /><span>{error}</span><button onClick={() => setError('')}><X size={15} /></button></div>}
        {view === 'overview' && <Overview session={session} gaps={weakSkills} onNavigate={navigate} />}
        {view === 'resume' && <ResumeStudio session={session} analysis={analysis} gaps={gaps} file={file} busy={busy} fileRef={fileRef} dragging={dragging} setDragging={setDragging} acceptFile={acceptFile} setFile={setFile} uploadResume={uploadResume} retryAnalysis={retrySavedAnalysis} navigate={navigate} />}
        {view === 'job' && <RoleMatch roleTitle={roleTitle} setRoleTitle={setRoleTitle} value={jobText} setValue={setJobText} result={jobResult} plan={rolePlan} busy={busy} onSubmit={matchRole} />}
        {view === 'learning' && <LearningPath gaps={weakSkills} uploaded={session?.resume?.uploaded} rolePlan={rolePlan} videos={videoResults} navigate={navigate} />}
        {view === 'focus' && <FocusTimer initialTopic={rolePlan?.learning_topics?.[0]?.skill || rolePlan?.weak_skills?.[0]?.skill || weakSkills[0]?.skill || 'your priority skill'} />}
        {view === 'interview' && <InterviewRoom configOptions={configOptions} uploaded={session?.resume?.uploaded} config={interviewConfig} setConfig={setInterviewConfig} interview={interview} answer={answer} setAnswer={setAnswer} evaluation={evaluation} busy={busy} start={startInterview} submit={submitAnswer} reset={resetInterview} />}
        {view === 'coach' && <Coach messages={messages} draft={draft} setDraft={setDraft} busy={busy} onSubmit={sendCoachMessage} chatEndRef={chatEndRef} />}
        {view === 'company' && <CompanyIntel company={company} setCompany={setCompany} result={companyResult} busy={busy} onSubmit={researchCompany} />}
      </div><footer className="page-footer"><span>NextHire <span className="footer-dot">·</span> Your career, in motion.</span><span>AI generated guidance · Always verify key details</span></footer></div>
    </main>
    {toast && <div className="toast"><span><Check size={15} /></span>{toast}</div>}
    {busy && <div className="global-loading"><span /><span /><span /></div>}
    {authStatus === 'loading' && <div className="auth-loading"><span className="brand-mark"><Sparkles size={18} /></span>Opening your private workspace…</div>}
    {authStatus === 'anonymous' && <AuthScreen onAuthenticated={(signedInUser) => { setUser(signedInUser); setAuthStatus('authenticated') }} />}
  </div>
}

function PageTitle({ eyebrow, title, detail, action }) {
  return <div className="page-title-row"><div><div className="eyebrow"><span />{eyebrow}</div><h1>{title}</h1>{detail && <p className="page-subtitle">{detail}</p>}</div>{action}</div>
}

function Overview({ session, gaps, onNavigate }) {
  const hasResume = session?.resume?.uploaded
  const completed = session?.interview?.history?.length || 0
  return <>
    <section className="hero-banner"><div className="hero-copy"><div className="hero-pill"><span className="live-dot" /> YOUR PLACEMENT COMMAND CENTER</div><h1>Make your next move<br /><em>your best one.</em></h1><p>One clear view of your strengths, your gaps, and the next step that gets you closer.</p><button className="button button-lime" onClick={() => onNavigate(hasResume ? 'learning' : 'resume')}>{hasResume ? 'Continue your plan' : 'Build your career profile'} <ArrowRight size={16} /></button></div><div className="hero-art" aria-hidden="true"><div className="orbit orbit-one" /><div className="orbit orbit-two" /><div className="orbit orbit-three" /><div className="orbit-center"><div className="orbit-star"><Sparkles size={26} /></div></div><div className="float-tag tag-top"><Target size={13} /> Focus <b>01</b></div><div className="float-tag tag-bottom"><Activity size={13} /> Your momentum <i /></div><div className="spark spark-a" /><div className="spark spark-b" /><div className="spark spark-c" /></div><div className="hero-index">01 <span>/ 04</span></div></section>
    <div className="section-heading"><div><div className="eyebrow">THE SIGNALS</div><h2>Your preparation, at a glance</h2></div><button className="quiet-link" onClick={() => onNavigate('resume')}>View profile <ArrowRight size={14} /></button></div>
    <section className="stats-grid"><button className="stat-card stat-readiness" onClick={() => onNavigate('learning')}><div className="stat-top"><span className="stat-label">Priority skill gaps</span><span className="stat-icon mint-icon"><Zap size={16} /></span></div><div className="stat-main"><div><strong>{hasResume ? String(gaps.length).padStart(2, '0') : '—'}</strong><p>{hasResume ? 'Areas identified for practice' : 'Upload resume to begin'}</p></div><span className="status-stamp good"><Target size={16} /></span></div><div className="stat-foot">Based on current profile evidence <ArrowUpRight size={13} /></div></button>
      <button className="stat-card" onClick={() => onNavigate('resume')}><div className="stat-top"><span className="stat-label">Profile status</span><span className="stat-icon lavender-icon"><UserRound size={16} /></span></div><div className="stat-main"><div><strong className="stat-word">{hasResume ? 'Ready' : 'Start'}</strong><p>{session?.resume?.filename || 'No resume attached yet'}</p></div><span className={`status-stamp ${hasResume ? 'good' : ''}`}>{hasResume ? <Check size={16} /> : <Upload size={16} />}</span></div><div className="stat-foot">{hasResume ? 'Resume reviewed and indexed' : 'A strong profile starts here'} <ArrowUpRight size={13} /></div></button>
      <button className="stat-card" onClick={() => onNavigate('interview')}><div className="stat-top"><span className="stat-label">Answers evaluated</span><span className="stat-icon peach-icon"><Mic2 size={16} /></span></div><div className="stat-main"><div><strong>{completed.toString().padStart(2, '0')}</strong><p>{completed ? 'In your active interview session' : 'Room for your first rep'}</p></div><div className="spark-bars"><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /></div></div><div className="stat-foot">Practice makes progress visible <ArrowUpRight size={13} /></div></button></section>
    <div className="lower-grid"><section className="panel next-panel"><div className="panel-heading"><div><div className="eyebrow">A GOOD PLACE TO START</div><h3>Your next steps</h3></div><span className="step-count">{hasResume ? '03 STEPS' : '01 STEP'}</span></div>{hasResume ? <div className="step-list"><button onClick={() => onNavigate('learning')}><span className="step-number">01</span><span><b>Strengthen a high-priority skill</b><small>{gaps[0]?.skill ? `${titleCase(gaps[0].skill)} is one of your current focus areas.` : 'Explore a topic and build a steady practice rhythm.'}</small></span><ArrowRight size={16} /></button><button onClick={() => onNavigate('job')}><span className="step-number">02</span><span><b>Choose a target role</b><small>Compare your profile with a real job description.</small></span><ArrowRight size={16} /></button><button onClick={() => onNavigate('interview')}><span className="step-number">03</span><span><b>Get one interview rep in</b><small>Practice out loud and get structured feedback.</small></span><ArrowRight size={16} /></button></div> : <div className="empty-step"><div className="empty-step-icon"><FileText size={20} /></div><div><b>Start with your resume</b><p>We’ll build a private profile, highlight your strengths, and give you a starting point.</p></div><button className="round-arrow" onClick={() => onNavigate('resume')}><ArrowRight size={16} /></button></div>}</section>
      <section className="panel focus-panel"><div className="panel-heading"><div><div className="eyebrow">YOUR LEARNING RADAR</div><h3>Where to focus</h3></div><button className="icon-button" onClick={() => onNavigate('learning')}><ArrowUpRight size={16} /></button></div>{gaps.length ? <div className="gap-list">{gaps.slice(0, 4).map((gap, index) => <button key={gap.skill} className="gap-row" onClick={() => onNavigate('learning')}><span className={`gap-rank rank-${index + 1}`}>0{index + 1}</span><span className="gap-name">{titleCase(gap.skill)}</span><span className="gap-level">Gap {gap.gap}</span><span className="gap-meter"><i style={{ width: `${Math.max(16, (gap.priority || gap.gap / 4) * 100)}%` }} /></span></button>)}</div> : <div className="focus-empty"><div className="focus-empty-rings"><div /><div /><div /></div><p>{hasResume ? 'Your learning priorities will show up here.' : 'Your learning radar lights up once you add a resume.'}</p><button className="text-link" onClick={() => onNavigate(hasResume ? 'learning' : 'resume')}>{hasResume ? 'Explore learning path' : 'Add your resume'} <ArrowRight size={14} /></button></div>}</section></div>
    <section className="quote-strip"><div className="quote-symbol">“</div><p>Your career doesn’t move in a straight line.<br /><b>Good preparation makes it feel like one.</b></p><div className="quote-line" /><span>THE NEXTHIRE METHOD</span><Sparkles size={19} /></section>
  </>
}

function ResumeStudio({ session, analysis, gaps, file, busy, fileRef, dragging, setDragging, acceptFile, setFile, uploadResume, retryAnalysis, navigate }) {
  const uploaded = session?.resume?.uploaded
  return <><PageTitle eyebrow="YOUR PROFILE" title="Resume studio" detail="A considered look at what your resume already says — and where your story can get stronger." action={uploaded && <span className="session-badge"><span className="live-dot" /> Profile indexed</span>} />
    <div className="resume-layout"><section className="panel upload-panel"><div className="upload-head"><div className="upload-icon"><Upload size={20} /></div><div><h3>{uploaded ? 'Refresh your profile' : 'Bring your experience into focus'}</h3><p>PDF resume · up to 10 MB</p></div></div><form onSubmit={uploadResume}><input ref={fileRef} type="file" accept="application/pdf,.pdf" hidden onChange={(event) => acceptFile(event.target.files?.[0])} /><div className={`dropzone ${dragging ? 'is-dragging' : ''} ${file ? 'has-file' : ''}`} onClick={() => fileRef.current?.click()} onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files?.[0]) }}><div className="drop-icon">{file ? <FileText size={22} /> : <Upload size={22} />}</div><b>{file ? file.name : 'Drop your resume here'}</b><span>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB · Ready to analyze` : <>or <u>browse files</u> from your device</>}</span>{file && <button type="button" className="remove-file" onClick={(event) => { event.stopPropagation(); setFile(null) }}><X size={14} /></button>}</div><button className="button button-lime button-full" type="submit" disabled={!file || busy}>{busy ? <><LoaderCircle className="spin" size={16} /> Analyzing your profile…</> : <>Analyze resume <ArrowRight size={16} /></>}</button></form><div className="privacy-note"><span><Check size={12} /></span> Your profile stays in this workspace session.</div></section>
      <section className="panel profile-side"><div className="panel-heading"><div><div className="eyebrow">PROFILE HEALTH</div><h3>{uploaded ? analysis ? 'Your story is in the room.' : 'Your resume is here.' : 'Your next chapter starts here.'}</h3></div><div className="status-stamp good"><Sparkles size={16} /></div></div><p className="profile-intro">{uploaded ? analysis ? `We’ve indexed ${session.resume.filename}. Your review and suggested focus areas are ready.` : `We’ve saved ${session.resume.filename}. Finish the interrupted analysis to see your review and suggested focus areas.` : 'Add a resume to surface your strengths, spot gaps, and unlock a more personal preparation plan.'}</p><div className="profile-checks"><div><span className={uploaded ? 'check-ready' : ''}>{uploaded ? <Check size={13} /> : '01'}</span><b>Experience profile</b><small>{uploaded ? 'Imported' : 'Waiting for resume'}</small></div><div><span className={gaps?.gaps?.length ? 'check-ready' : ''}>{gaps?.gaps?.length ? <Check size={13} /> : '02'}</span><b>Skill gap signals</b><small>{gaps?.gaps?.length ? `${gaps.skills_with_gaps || 0} areas to explore` : 'Added after analysis'}</small></div><div><span>03</span><b>Career direction</b><small>Pick a role to personalize</small></div></div><button className="text-link" onClick={() => navigate('job')}>Compare against a role <ArrowRight size={14} /></button></section></div>
    {uploaded && !analysis && <div className="inline-note retry-note"><span>Your PDF is saved, but its analysis was interrupted. Retry to finish building your profile.</span><button className="button button-lime" onClick={retryAnalysis} disabled={busy}>{busy ? <><LoaderCircle className="spin" size={14} /> Retrying…</> : <>Retry analysis <ArrowRight size={14} /></>}</button></div>}
    {analysis && <section className="panel analysis-panel"><div className="panel-heading"><div><div className="eyebrow">AI PROFILE REVIEW</div><h3>What your resume communicates</h3></div><span className="ai-badge"><Sparkles size={13} /> AI GENERATED</span></div><Markdown>{analysis}</Markdown></section>}
  </>
}

function RoleMatch({ roleTitle, setRoleTitle, value, setValue, result, plan, busy, onSubmit }) {
  return <><PageTitle eyebrow="TARGET A ROLE" title="Find your fit." detail="Your target role shapes the gap analysis and the preparation plan. Add the job details for a closer match." />
    <div className="split-layout"><section className="panel form-panel"><form onSubmit={onSubmit}><label className="field role-field"><span>TARGET JOB ROLE</span><input value={roleTitle} onChange={(event) => setRoleTitle(event.target.value)} placeholder="e.g. Backend Software Engineer" list="role-suggestions" required /><datalist id="role-suggestions">{['Software Engineer', 'Backend Developer', 'Frontend Developer', 'Data Scientist', 'DevOps Engineer', 'Cloud Engineer'].map((name) => <option key={name} value={name} />)}</datalist></label><div className="input-label"><span>JOB DESCRIPTION</span><span>{value.length.toLocaleString()} characters</span></div><textarea value={value} onChange={(event) => setValue(event.target.value)} placeholder="Paste the job description here…&#10;&#10;Include the requirements and responsibilities. The role title alone can still create a core preparation plan." rows={10} /><div className="form-actions"><span className="field-hint"><CircleHelp size={14} /> Gap estimates use resume evidence and role requirements.</span><button className="button button-lime" disabled={busy} type="submit">{busy ? 'Building your plan…' : 'Build role preparation plan'} <ArrowRight size={16} /></button></div></form></section>
      <section className="panel result-panel"><div className="panel-heading"><div><div className="eyebrow">ROLE INTELLIGENCE</div><h3>{plan ? plan.role_title : 'Your comparison will appear here'}</h3></div><BriefcaseBusiness size={18} className="muted-icon" /></div>{plan ? <><div className="role-plan-summary"><b>{plan.skills_with_gaps} focus areas</b><span>from {plan.skills_checked} role skills</span></div><div className="role-gap-list">{plan.skills?.map((skill) => <div className={`role-gap-item ${skill.gap ? 'has-gap' : ''}`} key={skill.skill}><span className="role-gap-dot" /><div><b>{titleCase(skill.skill)}</b><small>{skill.required_by_role ? 'Named in role description' : 'Core to this role'} · resume evidence: {skill.student_level}/4</small></div><strong>{skill.gap ? `Gap ${skill.gap}` : 'Aligned'}</strong></div>)}</div><p className="assessment-note">{plan.assessment_note}</p>{result && <div className="role-match-notes"><div className="eyebrow">PROFILE MATCH NOTES</div><Markdown>{result}</Markdown></div>}</> : <div className="result-empty"><div className="empty-orbit"><Search size={20} /></div><p>Choose a target role to see required skills, resume evidence gaps, and the next preparation topics.</p><div className="result-tags"><span>Role alignment</span><span>Skill gaps</span><span>Preparation plan</span></div></div>}</section></div>
  </>
}

function LearningPath({ gaps, uploaded, rolePlan, videos, navigate }) {
  const [selected, setSelected] = useState('')
  const topics = rolePlan?.learning_topics?.length ? rolePlan.learning_topics : rolePlan?.weak_skills?.length ? rolePlan.weak_skills : gaps.length ? gaps : [
    { skill: 'data structures and algorithms', category: 'dsa', gap: 1, priority: 0.5, student_level: 1 },
    { skill: 'operating systems', category: 'theory', gap: 1, priority: 0.4, student_level: 1 },
    { skill: 'sql', category: 'database', gap: 1, priority: 0.3, student_level: 1 },
  ]
  const topic = topics.find((item) => item.skill === selected)?.skill || topics[0]?.skill || 'data structures and algorithms'
  const topicInfo = topics.find((item) => item.skill === topic) || {}
  const slug = encodeURIComponent(topic)
  const dsa = topicInfo.category === 'dsa' || /array|search|tree|graph|linked|sorting|dynamic|stack|queue|recursion|algorithm|dsa/i.test(topic)
  const directDsa = {
    'binary search': [
      { provider: 'LeetCode', title: '704 · Binary Search', href: 'https://leetcode.com/problems/binary-search/', tone: 'violet' },
      { provider: 'LeetCode', title: '35 · Search Insert Position', href: 'https://leetcode.com/problems/search-insert-position/', tone: 'violet' },
      { provider: 'LeetCode', title: '33 · Search in Rotated Sorted Array', href: 'https://leetcode.com/problems/search-in-rotated-sorted-array/', tone: 'violet' },
      { provider: 'GeeksforGeeks', title: 'Binary Search practice', href: 'https://www.geeksforgeeks.org/problems/binary-search-1587115620/1', tone: 'green' },
      { provider: 'CodeChef', title: 'Binary Search practice problems', href: 'https://www.codechef.com/practice?search=binary%20search', tone: 'orange' },
    ],
  }
  const practice = directDsa[topic.toLowerCase()] || [
    { provider: 'LeetCode', title: `${titleCase(topic)} problems`, href: `https://leetcode.com/tag/${topic.toLowerCase().replaceAll(' ', '-')}/`, tone: 'violet' },
    { provider: 'GeeksforGeeks', title: `${titleCase(topic)} practice`, href: `https://www.geeksforgeeks.org/?s=${slug}`, tone: 'green' },
    { provider: 'CodeChef', title: `${titleCase(topic)} practice problems`, href: `https://www.codechef.com/practice?search=${slug}`, tone: 'orange' },
  ]
  const theoryLinks = {
    'operating systems': [['GeeksforGeeks', 'Operating Systems tutorials', 'https://www.geeksforgeeks.org/operating-systems/'], ['TutorialsPoint', 'Operating System concepts', 'https://www.tutorialspoint.com/operating_system/index.htm']],
    'computer networks': [['GeeksforGeeks', 'Computer Networks tutorials', 'https://www.geeksforgeeks.org/computer-network-tutorials/'], ['TutorialsPoint', 'Computer Network basics', 'https://www.tutorialspoint.com/data_communication_computer_network/index.htm']],
    dbms: [['GeeksforGeeks', 'DBMS tutorials', 'https://www.geeksforgeeks.org/dbms/'], ['TutorialsPoint', 'DBMS concepts', 'https://www.tutorialspoint.com/dbms/index.htm']],
    oop: [['GeeksforGeeks', 'Object Oriented Programming', 'https://www.geeksforgeeks.org/object-oriented-programming-oops-concept-in-java/'], ['TutorialsPoint', 'OOP concepts', 'https://www.tutorialspoint.com/object_oriented_analysis_design/index.htm']],
  }
  const theory = (theoryLinks[topic.toLowerCase()] || [
    ['GeeksforGeeks', `${titleCase(topic)} guide`, `https://www.geeksforgeeks.org/?s=${slug}`],
    ['TutorialsPoint', `${titleCase(topic)} fundamentals`, `https://www.tutorialspoint.com/search?q=${slug}`],
  ]).map(([provider, title, href], index) => ({ provider, title, href, tone: index ? 'blue' : 'green' }))
  const channelSearches = videos.channel_searches || []
  const lessonVideos = videos.videos || []
  const query = encodeURIComponent(`${topic} ${dsa ? 'problem solving' : 'tutorial'} placement preparation`)
  const focusHref = `#focus`
  return <><PageTitle eyebrow="PERSONALIZED PREPARATION" title="Build your learning path." detail={rolePlan ? `Planned for ${rolePlan.role_title}. Start with the highest priority gap, then complete the short study cycle.` : uploaded ? 'Choose a target role to tailor these topics, or use this starter path while you explore.' : 'Choose a topic to begin, then add your resume and target role for a tailored preparation plan.'} action={<span className="step-count">{rolePlan ? rolePlan.role_title.toUpperCase() : 'ROLE READY'}</span>} />
    <div className="learning-layout"><aside className="panel topic-panel"><div className="eyebrow">YOUR FOCUS AREAS</div><h3>Choose a topic</h3><div className="topic-list">{topics.map((item, index) => <button className={`topic-item ${topic === item.skill ? 'selected' : ''}`} key={item.skill} onClick={() => setSelected(item.skill)}><span className="topic-index">{String(index + 1).padStart(2, '0')}</span><span className="topic-title">{titleCase(item.skill)}<small>{item.gap ? `Role gap · ${item.gap} levels` : 'Explore topic'}</small></span><ArrowRight size={15} /></button>)}</div><button className="add-role" onClick={() => navigate(uploaded ? 'job' : 'resume')}><span>+</span> {uploaded ? 'Change target role' : 'Personalize with your resume'}</button></aside>
      <section className="learning-main"><div className="learning-hero"><div><div className="hero-pill"><span className="live-dot" /> YOUR CURRENT FOCUS</div><h2>{titleCase(topic)}</h2><p>{dsa ? 'Build the pattern, trace it by hand, then solve a few problems from trusted practice sites.' : 'Understand the concept, connect it to a real example, and practice explaining it clearly.'}</p></div><div className="learning-hero-art"><div className="learning-donut"><span><BookOpen size={23} /></span></div><div className="learning-spark ls-1" /><div className="learning-spark ls-2" /></div></div>
        <section className="study-plan"><div className="study-plan-heading"><div><div className="eyebrow">A SMALL PLAN FOR TODAY</div><h3>Three steps, one focused session.</h3></div><a href={focusHref} className="button button-lime">Open focus timer <ArrowRight size={14} /></a></div><div className="study-plan-steps"><div><span>01</span><b>{dsa ? 'Review the pattern' : 'Learn the core idea'}</b><small>25 min · lesson or concept notes</small></div><div><span>02</span><b>{dsa ? 'Solve two problems' : 'Work through an example'}</b><small>25 min · practice with no distractions</small></div><div><span>03</span><b>Recall from memory</b><small>5 min · write down what you learned</small></div></div></section>
        <div className="resource-heading"><div><div className="eyebrow">CURATED NEXT STEPS</div><h3>{dsa ? 'Go learn by doing.' : 'Build a strong foundation.'}</h3></div><span className="external-label">TRUSTED EXTERNAL SOURCES</span></div>
        <div className="resource-grid">{(dsa ? practice : theory).map((resource) => <a key={resource.provider + resource.title} className="resource-card" href={resource.href} target="_blank" rel="noreferrer"><div className={`resource-logo ${resource.tone}`}>{resource.provider === 'LeetCode' ? 'LC' : resource.provider === 'CodeChef' ? 'CC' : resource.provider === 'TutorialsPoint' ? 'TP' : 'G'}</div><div className="resource-copy"><span>{resource.provider}</span><b>{resource.title}</b><small>{dsa ? 'Practice problem · opens in a new tab' : 'Concept guide · examples'}</small></div><ArrowUpRight size={16} className="resource-open" /></a>)}</div>
        <section className="video-section"><div className="resource-heading"><div><div className="eyebrow">VIDEO LESSONS</div><h3>Learn from channels you trust.</h3></div><span className="external-label">{videos.configured ? 'YOUTUBE DATA API' : 'CHANNEL SEARCH LINKS'}</span></div>{lessonVideos.length > 0 && <div className="video-grid">{lessonVideos.slice(0, 4).map((video) => <a key={video.video_id} className="video-result" href={video.url} target="_blank" rel="noreferrer">{video.thumbnail && <img src={video.thumbnail} alt="" loading="lazy" />}<span className="video-result-copy"><b>{video.title}</b><small>{video.channel}{video.preferred ? ' · Preferred channel' : ''}</small></span><ArrowUpRight size={14} /></a>)}</div>}<div className="channel-grid">{channelSearches.slice(0, 8).map((channel) => <a className="channel-link" key={channel.channel} href={`https://www.youtube.com/results?search_query=${encodeURIComponent(`${topic} ${channel.channel}`)}`} target="_blank" rel="noreferrer"><Video size={14} /><span>{channel.channel}<small>{titleCase(topic)} lessons</small></span><ArrowUpRight size={13} /></a>)}</div>{!videos.configured && <p className="api-key-note">Add YOUTUBE_API_KEY to the backend environment to show live video results here. Channel search links are available now.</p>}</section>
        <div className="learning-note"><Sparkles size={15} /><span>Skill levels are estimates based on resume evidence. Update your plan as you practice and add stronger examples to your profile.</span></div>
      </section></div>
  </>
}

function InterviewRoom({ configOptions, uploaded, config, setConfig, interview, answer, setAnswer, evaluation, busy, start, submit, reset }) {
  const active = interview?.active && !interview?.complete
  const completed = interview?.complete
  const options = configOptions || { modes: ['HR', 'Technical', 'Project', 'Resume', 'System Design', 'Mixed'], personalities: ['Friendly', 'Standard', 'Strict', 'FAANG', 'Startup'], difficulties: ['Easy', 'Medium', 'Hard', 'Mixed'], companies: ['Google', 'Amazon', 'Microsoft', 'Meta', 'Generic'] }
  return <><PageTitle eyebrow="PRACTICE WITH PURPOSE" title="Your interview room." detail="A low-stakes place to think out loud, get specific feedback, and try again." action={active && <button className="quiet-link" onClick={reset}>End session <X size={14} /></button>} />
    {!active && !completed ? <div className="interview-setup"><section className="panel interview-intro"><div className="interview-orb"><Mic2 size={25} /></div><div className="eyebrow">PRACTICE OUT LOUD</div><h2>Prepare for the<br /><em>moment that matters.</em></h2><p>Get role-aware questions, follow-ups, and feedback that shows you how to improve an answer.</p><div className="interview-points"><span><Check size={13} /> Adaptive question flow</span><span><Check size={13} /> Clear answer feedback</span><span><Check size={13} /> Progress saved in session</span></div><div className="interview-lines" /></section><form className="panel config-panel" onSubmit={start}><div className="panel-heading"><div><div className="eyebrow">SET THE SCENE</div><h3>Make it yours</h3></div><span className="step-count">01 / 01</span></div>{!uploaded && <div className="inline-note">For personalized questions, upload your resume first.</div>}<div className="config-grid">{[['mode', 'Interview type', options.modes], ['difficulty', 'Difficulty', options.difficulties], ['personality', 'Interviewer style', options.personalities], ['company', 'Target company', options.companies]].map(([key, label, values]) => <label className="field" key={key}><span>{label}</span><select value={config[key]} onChange={(event) => setConfig((previous) => ({ ...previous, [key]: event.target.value }))}>{values.map((value) => <option key={value}>{value}</option>)}</select><ChevronDown size={14} /></label>)}</div><label className="field question-count"><span>Questions in this session</span><select value={config.question_count} onChange={(event) => setConfig((previous) => ({ ...previous, question_count: Number(event.target.value) }))}>{[5, 7, 10, 15, 20].map((count) => <option key={count} value={count}>{count} questions</option>)}</select><ChevronDown size={14} /></label><button className="button button-lime button-full" disabled={busy || !uploaded}>{busy ? 'Setting up your interview…' : 'Start mock interview'} <ArrowRight size={16} /></button></form></div> : completed ? <section className="panel interview-complete"><div className="complete-icon"><Check size={25} /></div><div className="eyebrow">SESSION COMPLETE</div><h2>That’s a strong rep.</h2><p>You answered {interview.total_questions || interview.history?.length || 0} questions. Your feedback is ready to review.</p>{interview.final_report && <pre className="report-block">{JSON.stringify(interview.final_report, null, 2)}</pre>}<div className="complete-actions"><button className="button button-lime" onClick={reset}>Start another session <ArrowRight size={16} /></button><button className="button button-quiet" onClick={() => window.print()}>Save report <ArrowUpRight size={15} /></button></div></section> : <div className="session-layout"><section className="panel question-panel"><div className="session-top"><span className="live-pill"><i /> SESSION LIVE</span><span className="session-count">QUESTION {(interview.current_index || 0) + 1} <i>/</i> {interview.total_questions}</span></div><div className="question-progress"><i style={{ width: `${Math.max(7, ((interview.current_index || 0) / (interview.total_questions || 1)) * 100)}%` }} /></div><div className="question-content"><div className="question-category"><span><GraduationCap size={14} /></span>{interview.current_question?.category || 'INTERVIEW QUESTION'}</div><h2>{interview.current_question?.question || 'Your next question is loading…'}</h2><p>Take a breath. Structure your answer, then support it with a clear example.</p></div>{evaluation && <div className="evaluation-box"><div className="evaluation-score"><Ring value={evaluation.overall_score || evaluation.score || 0} size={58} color="lime" /><div><b>Your answer review</b><small>Use this feedback in your next attempt.</small></div></div><Markdown>{evaluation.feedback || evaluation.overall_feedback || Object.entries(evaluation).filter(([key, val]) => typeof val === 'string' && !['follow_up_warranted'].includes(key)).map(([key, val]) => `**${titleCase(key.replaceAll('_', ' '))}:** ${val}`).join('\n\n')}</Markdown></div>}<form onSubmit={submit} className="answer-form"><label htmlFor="answer">YOUR RESPONSE</label><textarea id="answer" rows={5} value={answer} onChange={(event) => setAnswer(event.target.value)} placeholder="Type your answer as you’d say it in the room…" /><div className="answer-foot"><span>{answer.trim().split(/\s+/).filter(Boolean).length} words · Be clear, be specific</span><button className="button button-lime" disabled={busy || !answer.trim()}>{busy ? 'Evaluating…' : 'Submit answer'} <Send size={15} /></button></div></form></section><aside className="panel session-aside"><div className="eyebrow">SESSION PULSE</div><h3>Keep your rhythm.</h3><div className="session-progress"><Ring value={Math.round(((interview.current_index || 0) / (interview.total_questions || 1)) * 100)} size={82} color="lime" /><span><b>{interview.current_index || 0}</b><small>of {interview.total_questions || 0} answered</small></span></div><div className="pulse-divider" /><div className="pulse-stat"><span>Adaptive difficulty</span><b>{interview.adaptive_state?.current_difficulty || 'Mixed'}</b></div><div className="pulse-stat"><span>Answer trend</span><b>{interview.adaptive_state?.trend || 'Warming up'}</b></div><div className="coach-tip"><Sparkles size={15} /><p>Try a clear structure: <b>context, action, result.</b> A real example makes the answer memorable.</p></div></aside></div>}
  </>
}

function Coach({ messages, draft, setDraft, busy, onSubmit, chatEndRef }) {
  const suggestions = ['Which skills should I focus on?', 'Help me prepare for an interview', 'How can I improve my resume?']
  return <><PageTitle eyebrow="A CLEARER NEXT STEP" title="Talk it through." detail="A thoughtful sounding board for your profile, your goals, and the questions in between." action={<span className="session-badge"><span className="live-dot" /> Coach is here</span>} />
    <div className="coach-layout"><section className="panel chat-panel"><div className="chat-header"><div className="coach-avatar"><Sparkles size={17} /></div><div><b>NextHire coach</b><small><i /> Ready when you are</small></div><span className="ai-badge"><Sparkles size={12} /> AI ASSISTANT</span></div><div className="chat-messages">{messages.map((message, index) => <div className={`message-row ${message.role}`} key={`${message.role}-${index}`}><div className={`message-avatar ${message.role}`}>{message.role === 'assistant' ? <Sparkles size={14} /> : 'NH'}</div><div className="message-content"><span>{message.role === 'assistant' ? 'NEXTHIRE COACH' : 'YOU'}</span><div className="message-bubble">{message.role === 'assistant' ? <Markdown>{message.content}</Markdown> : <p>{message.content}</p>}</div></div></div>)}{busy && <div className="typing"><i /><i /><i /><span>Thinking through it…</span></div>}<div ref={chatEndRef} /></div><div className="suggestion-row">{suggestions.map((suggestion) => <button key={suggestion} onClick={() => setDraft(suggestion)}>{suggestion} <ArrowUpRight size={12} /></button>)}</div><form className="chat-composer" onSubmit={onSubmit}><textarea rows={1} value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="Ask about your next move…" onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); event.currentTarget.form.requestSubmit() } }} /><button disabled={busy || !draft.trim()} aria-label="Send message"><Send size={17} /></button><small>ENTER TO SEND <span>·</span> SHIFT + ENTER FOR A NEW LINE</small></form></section><aside className="coach-aside"><div className="panel coach-context"><div className="eyebrow">CONTEXT HELPS</div><h3>A more useful answer starts with a little context.</h3><p>Ask about a specific role, skill, project, or interview situation to get focused guidance.</p><div className="context-tags"><span>Resume</span><span>Role fit</span><span>Interview</span><span>Learning plan</span></div></div><div className="coach-side-quote"><Sparkles size={16} /><p>“Start with the question that’s been sitting at the back of your mind.”</p></div></aside></div>
  </>
}

function CompanyIntel({ company, setCompany, result, busy, onSubmit }) {
  return <><PageTitle eyebrow="EXPLORE WITH CONTEXT" title="Know the room." detail="Build a sharper picture of a company before you apply, interview, or walk into a conversation." />
    <section className="company-hero"><div className="company-copy"><div className="hero-pill"><Building2 size={13} /> COMPANY INTELLIGENCE</div><h2>Go beyond the<br /><em>company homepage.</em></h2><p>Get a useful starting brief to guide your research and shape better questions.</p><form className="company-search" onSubmit={onSubmit}><Search size={17} /><input value={company} onChange={(event) => setCompany(event.target.value)} placeholder="Search a company…" required /><button disabled={busy}>{busy ? <LoaderCircle className="spin" size={16} /> : <ArrowRight size={16} />}</button></form><small className="company-disclaimer">Use this brief as a starting point. Verify current hiring details with primary sources.</small></div><div className="building-visual"><div className="building-sun" /><div className="building-block block-one" /><div className="building-block block-two" /><div className="building-block block-three" /><div className="building-grid" /><div className="building-caption"><span>01</span> RESEARCH WITH INTENT</div></div></section>
    {result && <section className="panel company-result"><div className="panel-heading"><div><div className="eyebrow">YOUR RESEARCH BRIEF</div><h3>{company}</h3></div><span className="ai-badge"><Sparkles size={12} /> AI GENERATED</span></div><Markdown>{result}</Markdown></section>}
  </>
}

function titleCase(value = '') { return String(value).replace(/\b\w/g, (letter) => letter.toUpperCase()) }

export default App

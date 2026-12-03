import { useState } from 'react'
import { ArrowRight, KeyRound, LoaderCircle, Mail, ShieldCheck, Sparkles } from 'lucide-react'

const API = '/backend'

export default function AuthScreen({ onAuthenticated }) {
  const [mode, setMode] = useState('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [otp, setOtp] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')

  async function submit(event) {
    event.preventDefault(); setBusy(true); setError(''); setMessage('')
    if (mode === 'register' && password !== confirmPassword) { setError('Your passwords do not match.'); setBusy(false); return }
    const payload = mode === 'reset' ? { email, otp } : mode === 'verify' ? { email, otp } : { email, password }
    const route = { login: 'login', register: 'register', verify: 'verify-email', reset: 'reset-password' }[mode]
    try {
      const response = await fetch(`${API}/api/auth/${route}`, { method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) })
      const result = await response.json()
      if (!response.ok) throw new Error(result.error || 'Could not complete this request.')
      if (result.authenticated) onAuthenticated(result.user)
      else if (result.verification_required) { setMode('verify'); setOtp(''); setPassword(''); setConfirmPassword(''); setMessage(result.message) }
      else { setMode('login'); setPassword(''); setConfirmPassword(''); setMessage(result.message) }
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function sendCode() {
    setBusy(true); setError(''); setMessage('')
    try {
      const response = await fetch(`${API}/api/auth/forgot-password`, { method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email, password }) })
      const result = await response.json()
      if (!response.ok) throw new Error(result.error || 'Could not send a reset code.')
      setMessage(result.message); setOtp(''); setMode('reset')
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  async function resendVerificationCode() {
    setBusy(true); setError(''); setMessage('')
    try {
      const response = await fetch(`${API}/api/auth/resend-registration-code`, { method: 'POST', credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email }) })
      const result = await response.json()
      if (!response.ok) throw new Error(result.error || 'Could not resend the verification code.')
      setMessage(result.message)
    } catch (cause) { setError(cause.message) }
    finally { setBusy(false) }
  }

  const title = mode === 'register' ? 'Create your account' : mode === 'verify' ? 'Verify your email' : mode === 'forgot' || mode === 'reset' ? 'Reset your password' : 'Welcome back'
  return <main className="auth-screen"><div className="auth-glow auth-glow-one" /><div className="auth-glow auth-glow-two" /><section className="auth-card">
    <div className="auth-brand"><span><Sparkles size={18} /></span><div><b>nexthire<span>.</span></b><small>CAREER INTELLIGENCE</small></div></div>
    <div className="auth-eyebrow"><ShieldCheck size={14} /> YOUR PRIVATE PLACEMENT SPACE</div><h1>{title}</h1>
    <p className="auth-description">{mode === 'register' ? 'Create your account with your email and a secure password.' : mode === 'verify' ? `Enter the 6-digit code we sent to ${email}. Your account will be created after verification.` : mode === 'forgot' ? 'Enter your account email and choose a new password. We’ll email a code to confirm the change.' : mode === 'reset' ? `Enter the 6-digit code we sent to ${email} to confirm your new password.` : 'Pick up your preparation plan and keep building momentum.'}</p>
    <form className="auth-form" onSubmit={submit}>
      <label><span>Email address</span><div className="auth-input"><Mail size={16} /><input type="email" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} required placeholder="you@example.com" /></div></label>
      {(mode === 'login' || mode === 'register' || mode === 'forgot') && <label><span>{mode === 'login' ? 'Password' : mode === 'forgot' ? 'New password' : 'Password'}</span><div className="auth-input"><KeyRound size={16} /><input type="password" autoComplete={mode === 'login' ? 'current-password' : 'new-password'} value={password} onChange={(event) => setPassword(event.target.value)} required minLength={mode === 'login' ? 1 : 10} placeholder={mode === 'login' ? 'Your password' : 'At least 10 characters'} /></div>{mode !== 'login' && <small className="auth-hint">Use at least 10 characters, including a letter and a number.</small>}</label>}
      {mode === 'register' && <label><span>Confirm password</span><div className="auth-input"><KeyRound size={16} /><input type="password" autoComplete="new-password" value={confirmPassword} onChange={(event) => setConfirmPassword(event.target.value)} required minLength={10} placeholder="Re-enter your password" /></div></label>}
      {(mode === 'verify' || mode === 'reset') && <label><span>6-digit {mode === 'verify' ? 'verification' : 'reset'} code</span><div className="auth-input auth-code-input"><ShieldCheck size={16} /><input inputMode="numeric" autoComplete="one-time-code" maxLength={6} value={otp} onChange={(event) => setOtp(event.target.value.replace(/\D/g, ''))} required placeholder="000000" /></div></label>}
      {error && <div className="auth-error" role="alert">{error}</div>}{message && <div className="auth-message" role="status">{message}</div>}
      {mode === 'forgot' ? <button className="button button-lime auth-submit" type="button" disabled={busy || !email.trim() || password.length < 10} onClick={sendCode}>{busy ? <LoaderCircle className="spin" size={16} /> : <>Send verification code <ArrowRight size={16} /></>}</button> : <button className="button button-lime auth-submit" disabled={busy}>{busy ? <LoaderCircle className="spin" size={16} /> : <>{mode === 'register' ? 'Sign up' : mode === 'verify' ? 'Verify code and create account' : mode === 'reset' ? 'Verify code and reset password' : 'Sign in'} <ArrowRight size={16} /></>}</button>}
    </form>
    <div className="auth-links">{mode === 'login' && <><button onClick={() => { setMode('forgot'); setPassword(''); setError(''); setMessage('') }}>Forgot password?</button><span>New here? <button onClick={() => { setMode('register'); setPassword(''); setConfirmPassword(''); setError(''); setMessage('') }}>Create an account</button></span></>}{mode === 'verify' && <><button disabled={busy} onClick={resendVerificationCode}>Resend verification code</button><button onClick={() => { setMode('login'); setError(''); setMessage(''); setPassword(''); setConfirmPassword(''); setOtp('') }}>Back to sign in</button></>}{(mode === 'forgot' || mode === 'reset') && <button onClick={() => { setMode('login'); setError(''); setMessage(''); setPassword(''); setOtp('') }}>Back to sign in</button>}</div>
    <div className="auth-foot"><span /> Your account is protected with an HttpOnly signed token</div>
  </section><aside className="auth-aside"><div className="auth-aside-mark"><div><Sparkles size={28} /></div><span className="auth-orbit ao-one" /><span className="auth-orbit ao-two" /></div><div className="eyebrow">ANALYZE · PREPARE · IMPROVE</div><h2>Make every study session count.</h2><p>See how your skills line up with the role you want. Turn the gaps into a preparation plan you can actually follow.</p><div className="auth-pill-row"><span>Role-aware learning</span><span>Focused practice</span><span>Steady progress</span></div></aside></main>
}

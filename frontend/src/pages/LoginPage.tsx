import React, { useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { BookOpen, Eye, EyeOff, LogIn, Volume2 } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useAccessibility } from '../context/AccessibilityContext';
import { ApiError } from '../services/apiClient';

export const LoginPage: React.FC = () => {
  const { login } = useAuth();
  const { speak, announce } = useAccessibility();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      const user = await login(email, password);
      announce(`Signed in as ${user.full_name}`);
      speak(`Welcome back, ${user.full_name}.`);
      const nextPath = searchParams.get('next');
      navigate(nextPath && nextPath.startsWith('/') ? nextPath : '/dashboard');
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Unable to sign in. Check your credentials.';
      setError(msg);
      announce(`Sign in failed: ${msg}`);
    } finally {
      setSubmitting(false);
    }
  };

  const fillDemo = (demoEmail: string, demoPass: string) => {
    setEmail(demoEmail);
    setPassword(demoPass);
    announce(`Filled demo credentials for ${demoEmail}`);
  };

  return (
    <div className="min-h-screen bg-[#FAF8F2] flex items-center justify-center px-4 py-12">
      <div className="vm-card w-full max-w-md rounded-3xl border border-slate-200 bg-white p-8 shadow-lg space-y-6">
        <div className="flex items-center justify-between">
          <Link to="/" className="flex items-center gap-2 font-bold text-xl text-[#0F1E36]">
            <BookOpen className="h-6 w-6 text-[#0D9488]" aria-hidden="true" />
            <span>VoiceMate AI</span>
          </Link>
          <button
            type="button"
            onClick={() => speak('Sign in page. Enter your email and password, or select a demo role below.')}
            className="rounded-lg border border-slate-300 p-2 hover:bg-slate-100 cursor-pointer"
            aria-label="Read login instructions aloud"
          >
            <Volume2 className="h-4 w-4 text-[#0D9488]" aria-hidden="true" />
          </button>
        </div>

        <div>
          <h1 className="text-2xl font-extrabold">Sign in to your account</h1>
          <p className="vm-muted text-sm text-slate-600 mt-1">
            Keyboard-accessible login with JWT security.
          </p>
        </div>

        {error && (
          <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm font-medium text-rose-800">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="login-email" className="block text-sm font-semibold mb-1">
              Email address
            </label>
            <input
              id="login-email"
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-base"
              placeholder="student@voicemate.ai"
            />
          </div>

          <div>
            <label htmlFor="login-password" className="block text-sm font-semibold mb-1">
              Password
            </label>
            <div className="relative">
              <input
                id="login-password"
                type={showPassword ? 'text' : 'password'}
                required
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 pr-11 text-base"
                placeholder="Enter password"
              />
              <button
                type="button"
                onClick={() => setShowPassword((v) => !v)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                aria-pressed={showPassword}
                className="absolute inset-y-0 right-2 flex items-center px-2 text-slate-500 hover:text-[#0F1E36] cursor-pointer"
              >
                {showPassword ? <EyeOff className="h-4 w-4" aria-hidden="true" /> : <Eye className="h-4 w-4" aria-hidden="true" />}
              </button>
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[#0F1E36] px-4 py-3 text-base font-bold text-white hover:bg-[#1B365D] disabled:opacity-60 cursor-pointer"
          >
            <LogIn className="h-5 w-5" aria-hidden="true" />
            <span>{submitting ? 'Signing in...' : 'Sign In'}</span>
          </button>
        </form>

        <div className="border-t border-slate-200 pt-4 space-y-2">
          <p className="vm-muted text-xs font-semibold uppercase tracking-wider text-slate-500">
            Seeded Demo Logins (via .env)
          </p>
          <div className="grid grid-cols-3 gap-2">
            <button
              type="button"
              onClick={() => fillDemo('student@voicemate.ai', 'Student@123!')}
              className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs font-semibold hover:bg-slate-100 cursor-pointer"
            >
              Student
            </button>
            <button
              type="button"
              onClick={() => fillDemo('mentor@voicemate.ai', 'Mentor@123!')}
              className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs font-semibold hover:bg-slate-100 cursor-pointer"
            >
              Mentor
            </button>
            <button
              type="button"
              onClick={() => fillDemo('admin@voicemate.ai', 'Admin@123!')}
              className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs font-semibold hover:bg-slate-100 cursor-pointer"
            >
              Admin
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between text-sm">
          <span>
            New to VoiceMate AI?{' '}
            <Link to="/register" className="font-bold text-[#0D9488] underline">
              Create an account
            </Link>
          </span>
          <Link to="/forgot-password" className="font-semibold text-[#0F1E36] underline">
            Forgot password?
          </Link>
        </div>
      </div>
    </div>
  );
};

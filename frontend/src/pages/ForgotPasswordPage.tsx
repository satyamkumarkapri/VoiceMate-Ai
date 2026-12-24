import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { BookOpen, KeyRound } from 'lucide-react';
import { apiFetch, ApiError } from '../services/apiClient';
import { useAccessibility } from '../context/AccessibilityContext';

export const ForgotPasswordPage: React.FC = () => {
  const { announce, speak } = useAccessibility();
  const [email, setEmail] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [statusMsg, setStatusMsg] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setStatusMsg('');
    setSubmitting(true);
    try {
      const res = await apiFetch<{ message: string }>('/auth/forgot-password', {
        method: 'POST',
        body: JSON.stringify({ email, new_password: newPassword }),
      });
      setStatusMsg(res.message);
      announce(res.message);
      speak(res.message);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Unable to reset password.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#FAF8F2] flex items-center justify-center px-4 py-12">
      <div className="vm-card w-full max-w-md rounded-3xl border border-slate-200 bg-white p-8 shadow-lg space-y-6">
        <Link to="/" className="flex items-center gap-2 font-bold text-xl text-[#0F1E36]">
          <BookOpen className="h-6 w-6 text-[#0D9488]" aria-hidden="true" />
          <span>VoiceMate AI</span>
        </Link>
        <div>
          <h1 className="text-2xl font-extrabold">Reset your password</h1>
          <p className="vm-muted text-sm text-slate-600 mt-1">
            Enter your account email and choose a new password (min 8 characters).
          </p>
        </div>
        {statusMsg && <div role="status" className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-sm text-emerald-800">{statusMsg}</div>}
        {error && <div role="alert" className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800">{error}</div>}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="fp-email" className="block text-sm font-semibold mb-1">Email address</label>
            <input id="fp-email" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5" />
          </div>
          <div>
            <label htmlFor="fp-pass" className="block text-sm font-semibold mb-1">New Password</label>
            <input id="fp-pass" type="password" required minLength={8} value={newPassword} onChange={(e) => setNewPassword(e.target.value)} className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5" />
          </div>
          <button type="submit" disabled={submitting} className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[#0F1E36] px-4 py-3 font-bold text-white cursor-pointer">
            <KeyRound className="h-4 w-4" />
            <span>{submitting ? 'Updating...' : 'Update Password'}</span>
          </button>
        </form>
        <p className="text-center text-sm">
          Remembered your password? <Link to="/login" className="font-bold text-[#0D9488] underline">Back to Sign In</Link>
        </p>
      </div>
    </div>
  );
};

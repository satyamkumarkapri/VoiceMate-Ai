import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { BookOpen, UserPlus } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useAccessibility } from '../context/AccessibilityContext';
import { ApiError } from '../services/apiClient';
import { UserRole } from '../types/api';

export const RegisterPage: React.FC = () => {
  const { register } = useAuth();
  const { announce, speak } = useAccessibility();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState<UserRole>('student');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      const user = await register(email, password, fullName, role);
      announce(`Account created for ${user.full_name}`);
      speak(`Account created. Welcome to VoiceMate AI, ${user.full_name}.`);
      navigate('/dashboard');
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Registration failed.';
      setError(msg);
      announce(`Registration failed: ${msg}`);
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
          <h1 className="text-2xl font-extrabold">Create your account</h1>
          <p className="vm-muted text-sm text-slate-600 mt-1">
            Start learning with voice-first AI tools.
          </p>
        </div>

        {error && (
          <div role="alert" className="rounded-xl border border-rose-300 bg-rose-50 p-3 text-sm font-medium text-rose-800">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="reg-name" className="block text-sm font-semibold mb-1">
              Full Name
            </label>
            <input
              id="reg-name"
              type="text"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-base"
              placeholder="Aarav Sharma"
            />
          </div>

          <div>
            <label htmlFor="reg-email" className="block text-sm font-semibold mb-1">
              Email address
            </label>
            <input
              id="reg-email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-base"
              placeholder="you@example.com"
            />
          </div>

          <div>
            <label htmlFor="reg-password" className="block text-sm font-semibold mb-1">
              Password (min 8 characters)
            </label>
            <input
              id="reg-password"
              type="password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-base"
              placeholder="Create a strong password"
            />
          </div>

          <div>
            <label htmlFor="reg-role" className="block text-sm font-semibold mb-1">
              Account Role
            </label>
            <select
              id="reg-role"
              value={role}
              onChange={(e) => setRole(e.target.value as UserRole)}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-base bg-white"
            >
              <option value="student">Student</option>
              <option value="mentor">Mentor</option>
              <option value="admin">Admin</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[#0D9488] px-4 py-3 text-base font-bold text-white hover:bg-[#0F766E] disabled:opacity-60 cursor-pointer"
          >
            <UserPlus className="h-5 w-5" aria-hidden="true" />
            <span>{submitting ? 'Creating account...' : 'Create Account'}</span>
          </button>
        </form>

        <p className="text-center text-sm">
          Already have an account?{' '}
          <Link to="/login" className="font-bold text-[#0D9488] underline">
            Sign in
          </Link>
        </p>
      </div>
    </div>
  );
};

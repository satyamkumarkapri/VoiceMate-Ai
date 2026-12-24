import React, { useState } from 'react';
import { Save, User } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { useAuth } from '../context/AuthContext';
import { useAccessibility } from '../context/AccessibilityContext';
import { apiFetch, ApiError } from '../services/apiClient';

export const StudentProfilePage: React.FC = () => {
  const { user, refreshProfile } = useAuth();
  const { announce } = useAccessibility();
  const [fullName, setFullName] = useState(user?.full_name || '');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setMessage('');
    setError('');
    try {
      await apiFetch('/auth/profile', {
        method: 'PUT',
        body: JSON.stringify({ full_name: fullName }),
      });
      await refreshProfile();
      setMessage('Profile updated successfully.');
      announce('Profile updated.');
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to update profile.');
    }
  };

  return (
    <AppLayout title="Student Profile">
      <div className="vm-card max-w-xl rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
        <h2 className="text-lg font-bold flex items-center gap-2">
          <User className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
          Account Details
        </h2>
        {message && <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-sm text-emerald-800">{message}</div>}
        {error && <div className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800">{error}</div>}
        <form onSubmit={handleSave} className="space-y-4">
          <div>
            <label htmlFor="profile-email" className="block text-sm font-semibold mb-1">Email</label>
            <input id="profile-email" type="text" disabled value={user?.email || ''} className="w-full rounded-xl border border-slate-200 bg-slate-100 px-3.5 py-2.5" />
          </div>
          <div>
            <label htmlFor="profile-role" className="block text-sm font-semibold mb-1">Role</label>
            <input id="profile-role" type="text" disabled value={user?.role || ''} className="w-full rounded-xl border border-slate-200 bg-slate-100 px-3.5 py-2.5 uppercase" />
          </div>
          <div>
            <label htmlFor="profile-name" className="block text-sm font-semibold mb-1">Full Name</label>
            <input id="profile-name" type="text" value={fullName} onChange={(e) => setFullName(e.target.value)} className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5" />
          </div>
          <button type="submit" className="inline-flex items-center gap-2 rounded-xl bg-[#0F1E36] px-5 py-2.5 font-bold text-white cursor-pointer">
            <Save className="h-4 w-4" /> Save Profile
          </button>
        </form>
      </div>
    </AppLayout>
  );
};

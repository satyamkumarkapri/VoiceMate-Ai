import React from 'react';
import { Link } from 'react-router-dom';
import { Settings } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { API_BASE } from '../services/apiClient';
import { useAuth } from '../context/AuthContext';

export const SettingsPage: React.FC = () => {
  const { user } = useAuth();

  return (
    <AppLayout title="Settings">
      <div className="vm-card max-w-2xl rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
        <h2 className="text-lg font-bold flex items-center gap-2">
          <Settings className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
          Platform Configuration
        </h2>
        <div className="space-y-2 text-sm">
          <p><strong>Signed-in Account:</strong> {user?.email} ({user?.role})</p>
          <p><strong>API Gateway Endpoint:</strong> <code>{API_BASE}</code></p>
        </div>
        <div className="flex flex-wrap gap-3 pt-2">
          <Link to="/accessibility" className="rounded-xl bg-[#0D9488] px-4 py-2.5 text-sm font-bold text-white">
            Accessibility & Voice Settings
          </Link>
          <Link to="/profile" className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-bold">
            Edit Profile
          </Link>
        </div>
      </div>
    </AppLayout>
  );
};

import React, { useEffect, useState } from 'react';
import { Check, Database, Shield } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { StatusBadge } from '../components/ui';
import { apiFetch, ApiError } from '../services/apiClient';
import { HealthResponse, ModelRegistryItem, UserPublic, UserRole } from '../types/api';

export const AdminDashboard: React.FC = () => {
  const [users, setUsers] = useState<UserPublic[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [dbHealth, setDbHealth] = useState<{ status: string; database: string; collections_count: number; latency_ms: number } | null>(null);
  const [analytics, setAnalytics] = useState<Record<string, number> | null>(null);
  const [models, setModels] = useState<ModelRegistryItem[]>([]);
  const [feedback, setFeedback] = useState<{ id: string; question: string; expected_label: string; status: string }[]>([]);
  const [error, setError] = useState('');

  const loadData = async () => {
    try {
      const [uRes, hRes, dbRes, aRes, mRes, fRes] = await Promise.allSettled([
        apiFetch<{ users: UserPublic[] }>('/auth/admin/users'),
        apiFetch<HealthResponse>('/health'),
        apiFetch<{ status: string; database: string; collections_count: number; latency_ms: number }>('/health/database'),
        apiFetch<Record<string, number>>('/admin/analytics'),
        apiFetch<{ models: ModelRegistryItem[] }>('/models/registry'),
        apiFetch<{ items: { id: string; question: string; expected_label: string; status: string }[] }>('/module2/feedback'),
      ]);
      if (uRes.status === 'fulfilled') setUsers(uRes.value.users || []);
      if (hRes.status === 'fulfilled') setHealth(hRes.value);
      if (dbRes.status === 'fulfilled') setDbHealth(dbRes.value);
      if (aRes.status === 'fulfilled') setAnalytics(aRes.value);
      if (mRes.status === 'fulfilled') setModels(mRes.value.models || []);
      if (fRes.status === 'fulfilled') setFeedback(fRes.value.items || []);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load admin data.');
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const changeRole = async (userId: string, role: UserRole) => {
    try {
      await apiFetch(`/auth/admin/users/${userId}`, { method: 'PATCH', body: JSON.stringify({ role }) });
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Role update failed.');
    }
  };

  const approveFeedbackItem = async (id: string) => {
    try {
      await apiFetch(`/module2/feedback/${id}/approve`, { method: 'POST' });
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Approval failed.');
    }
  };

  return (
    <AppLayout title="Admin Dashboard">
      <div className="space-y-6">
        {error && <div role="alert" className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800">{error}</div>}

        {/* Usage Analytics */}
        {analytics && (
          <section className="grid gap-4 sm:grid-cols-3 lg:grid-cols-6">
            {Object.entries(analytics).map(([k, v]) => (
              <div key={k} className="vm-card rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
                <p className="vm-muted text-xs font-bold uppercase text-slate-500">{k.replace(/_/g, ' ')}</p>
                <p className="text-2xl font-extrabold text-[#0F1E36] mt-1">{v}</p>
              </div>
            ))}
          </section>
        )}

        {/* Database & Microservices Health */}
        <div className="grid gap-6 lg:grid-cols-2">
          <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Database className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              MongoDB Atlas Health
            </h2>
            {dbHealth ? (
              <div className="text-sm space-y-1">
                <p><strong>Status:</strong> <StatusBadge label={dbHealth.status} tone={dbHealth.status === 'healthy' ? 'olive' : 'rose'} /></p>
                <p><strong>Database:</strong> {dbHealth.database} ({dbHealth.collections_count} collections)</p>
                <p><strong>Latency:</strong> {dbHealth.latency_ms} ms</p>
              </div>
            ) : <p className="text-sm">Checking database...</p>}
          </section>

          <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Shield className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
              Microservices Health
            </h2>
            {health && (
              <div className="grid gap-2 sm:grid-cols-5 text-xs">
                {Object.entries(health.dependencies).map(([k, v]) => (
                  <div key={k} className="rounded-xl border border-slate-200 p-2.5">
                    <p className="font-bold uppercase">{k}</p>
                    <p className="mt-1">{v}</p>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>

        {/* Model Registry */}
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h2 className="text-lg font-bold">Model Registry ({models.length})</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200">
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Version</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Last Evaluation</th>
                  <th className="py-2">Checkpoint</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.name} className="border-b border-slate-100">
                    <td className="py-2 pr-3 font-semibold">{m.name}</td>
                    <td className="py-2 pr-3">{m.version}</td>
                    <td className="py-2 pr-3"><StatusBadge label={m.status} tone={m.available ? 'olive' : 'rose'} /></td>
                    <td className="py-2 pr-3 text-xs">{m.last_evaluation}</td>
                    <td className="py-2 text-xs font-mono">{m.checkpoint}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Feedback Management */}
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h2 className="text-lg font-bold">Feedback Review Queue ({feedback.length})</h2>
          {feedback.length === 0 ? (
            <p className="vm-muted text-sm text-slate-600">No feedback items yet.</p>
          ) : (
            <ul className="space-y-2 text-sm">
              {feedback.map((f) => (
                <li key={f.id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 p-3">
                  <div>
                    <p className="font-semibold">{f.question}</p>
                    <p className="text-xs text-slate-500">Expected: {f.expected_label} • Status: {f.status}</p>
                  </div>
                  {f.status === 'pending_review' && (
                    <button type="button" onClick={() => approveFeedbackItem(f.id)} className="inline-flex items-center gap-1 rounded-lg bg-[#4D7C0F] px-3 py-1.5 text-xs font-bold text-white cursor-pointer">
                      <Check className="h-3.5 w-3.5" /> Approve
                    </button>
                  )}
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* User Management */}
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold">User & Role Management ({users.length})</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200">
                  <th className="py-2 pr-4">Name</th>
                  <th className="py-2 pr-4">Email</th>
                  <th className="py-2 pr-4">Role</th>
                  <th className="py-2">Change Role</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.id} className="border-b border-slate-100">
                    <td className="py-2.5 pr-4 font-semibold">{u.full_name}</td>
                    <td className="py-2.5 pr-4">{u.email}</td>
                    <td className="py-2.5 pr-4 uppercase font-bold">{u.role}</td>
                    <td className="py-2.5">
                      <select value={u.role} onChange={(e) => changeRole(u.id, e.target.value as UserRole)} aria-label={`Change role for ${u.email}`} className="rounded-lg border border-slate-300 px-2 py-1 bg-white">
                        <option value="student">Student</option>
                        <option value="mentor">Mentor</option>
                        <option value="admin">Admin</option>
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </AppLayout>
  );
};

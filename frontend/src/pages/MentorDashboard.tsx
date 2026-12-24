import React, { useEffect, useState } from 'react';
import { Users } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch, ApiError } from '../services/apiClient';

interface StudentRow {
  id: string;
  email: string;
  full_name: string;
  activity_count: number;
}

export const MentorDashboard: React.FC = () => {
  const [students, setStudents] = useState<StudentRow[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    apiFetch<{ students: StudentRow[] }>('/auth/mentor/students')
      .then((res) => setStudents(res.students || []))
      .catch((err) => setError(err instanceof ApiError ? err.message : 'Unable to load students.'));
  }, []);

  return (
    <AppLayout title="Mentor Dashboard">
      <div className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <h2 className="text-lg font-bold flex items-center gap-2">
          <Users className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
          Enrolled Students ({students.length})
        </h2>
        {error && <div role="alert" className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-sm text-rose-800">{error}</div>}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200">
                <th className="py-2 pr-4">Name</th>
                <th className="py-2 pr-4">Email</th>
                <th className="py-2">Study Activities</th>
              </tr>
            </thead>
            <tbody>
              {students.map((s) => (
                <tr key={s.id} className="border-b border-slate-100">
                  <td className="py-2.5 pr-4 font-semibold">{s.full_name}</td>
                  <td className="py-2.5 pr-4">{s.email}</td>
                  <td className="py-2.5">{s.activity_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </AppLayout>
  );
};

import React, { useEffect, useState } from 'react';
import { Activity } from 'lucide-react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch } from '../services/apiClient';

export const ModelTrainingDashboard: React.FC = () => {
  const [m2Data, setM2Data] = useState<Record<string, any> | null>(null);
  const [m4Data, setM4Data] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    apiFetch<Record<string, any>>('/module2/metrics').then(setM2Data).catch(() => null);
    apiFetch<Record<string, any>>('/module4/metrics').then(setM4Data).catch(() => null);
  }, []);

  return (
    <AppLayout title="Model Training Dashboard">
      <div className="space-y-6">
        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <Activity className="h-5 w-5 text-[#0D9488]" aria-hidden="true" />
            Module 2: Custom PyTorch Transformers Training History
          </h2>
          {!m2Data ? (
            <p className="vm-muted text-sm text-slate-600">No training metrics available yet or Module 2 service is offline.</p>
          ) : (
            <div className="grid gap-4 md:grid-cols-3">
              {['encoder_only', 'decoder_only', 'encoder_decoder'].map((key) => {
                const m = m2Data[key];
                return (
                  <div key={key} className="rounded-xl border border-slate-200 p-4 text-sm space-y-2">
                    <h3 className="font-bold uppercase text-[#0D9488]">{key.replace('_', ' ')}</h3>
                    {m ? (
                      <>
                        <p>Epochs: {m.epochs}</p>
                        <p>Final Train Loss: {m.final_train_loss?.toFixed?.(4) ?? m.final_train_loss}</p>
                        <p>Final Val Loss: {m.final_val_loss?.toFixed?.(4) ?? m.final_val_loss}</p>
                      </>
                    ) : (
                      <p className="vm-muted text-slate-500">Not trained yet</p>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <section className="vm-card rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-3">
          <h2 className="text-lg font-bold">Module 4: LoRA Fine-Tuning Training Curve</h2>
          {!m4Data ? (
            <p className="vm-muted text-sm text-slate-600">No Module 4 fine-tuning metrics found yet.</p>
          ) : (
            <pre className="rounded-xl bg-[#FAF8F2] p-4 text-xs overflow-x-auto border border-slate-200">
              {JSON.stringify(m4Data, null, 2)}
            </pre>
          )}
        </section>
      </div>
    </AppLayout>
  );
};

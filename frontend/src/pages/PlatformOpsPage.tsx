import React, { useEffect, useState } from 'react';
import { AppLayout } from '../components/AppLayout';
import { useAuth } from '../context/AuthContext';
import { apiFetch } from '../services/apiClient';

export const PlatformOpsPage: React.FC = () => {
  const { user } = useAuth();
  const [status, setStatus] = useState<any>(null);
  const [obs, setObs] = useState<any>(null);
  const [task, setTask] = useState('classification');
  const [language, setLanguage] = useState('english');
  const [privacy, setPrivacy] = useState(true);
  const [policyRes, setPolicyRes] = useState<any>(null);
  const [mcpPayload, setMcpPayload] = useState(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} }, null, 2));
  const [mcpRes, setMcpRes] = useState<any>(null);
  const [hitlSummary, setHitlSummary] = useState('Verify diagram description ambiguity on circuit schematic');
  const [hitlMsg, setHitlMsg] = useState('');

  const refresh = () => {
    apiFetch<any>('/platform/status').then(setStatus).catch(() => {});
    apiFetch<any>('/platform/observability?limit=20').then(setObs).catch(() => {});
  };

  useEffect(() => {
    refresh();
  }, []);

  const runPolicy = async () => {
    const r = await apiFetch<any>('/platform/select-model', {
      method: 'POST',
      body: JSON.stringify({ task, language, privacy_required: privacy, context_tokens_needed: 512, prefer_low_cost: true }),
    });
    setPolicyRes(r);
  };

  const runMcp = async () => {
    try {
      const parsed = JSON.parse(mcpPayload);
      const r = await apiFetch<any>('/platform/mcp', { method: 'POST', body: JSON.stringify(parsed) });
      setMcpRes(r);
    } catch (e) {
      setMcpRes({ error: (e as Error).message });
    }
  };

  const toggleKillSwitch = async () => {
    const next = !(obs?.kill_switch?.enabled);
    await apiFetch('/platform/kill-switch', {
      method: 'POST',
      body: JSON.stringify({ enabled: next, reason: next ? 'Operator pause via Platform Ops' : 'Resumed by admin' }),
    });
    refresh();
  };

  const submitHitl = async () => {
    await apiFetch('/platform/hitl', {
      method: 'POST',
      body: JSON.stringify({ item_type: 'safety_check', summary: hitlSummary, risk_reason: 'Ambiguous educational visual content' }),
    });
    setHitlMsg('Submitted to Human-in-the-Loop review queue.');
  };

  return (
    <AppLayout
      title="Module VI · AI Platform Engineering & MCP"
      subtitle="Policy-based model selection, privacy-first observability, reliability controls, kill switch, HITL queue, MCP JSON-RPC 2.0, Docker, CI/CD, and Terraform."
    >
      {status && (
        <div className="grid gap-3 sm:grid-cols-4 text-xs">
          <div className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-3">
            <p className="text-[#4A5568]">Environment</p>
            <p className="text-base font-extrabold">{status.app_env}</p>
          </div>
          <div className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-3">
            <p className="text-[#4A5568]">Tracked Requests</p>
            <p className="text-base font-extrabold">{obs?.summary?.total_requests ?? 0} (err {obs?.summary?.error_rate_pct ?? 0}%)</p>
          </div>
          <div className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-3">
            <p className="text-[#4A5568]">Kill Switch</p>
            <p className={`text-base font-extrabold ${status.kill_switch.enabled ? 'text-red-700' : 'text-[#3F5E36]'}`}>
              {status.kill_switch.enabled ? 'PAUSED' : 'ACTIVE'}
            </p>
          </div>
          <div className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-3">
            <p className="text-[#4A5568]">IaC / CI Files</p>
            <p className="text-base font-extrabold text-[#0F766E]">
              {Object.values(status.infrastructure_files).filter(Boolean).length}/4 Ready
            </p>
          </div>
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3 text-xs">
          <h2 className="font-bold text-sm">Policy-Based Model Selector</h2>
          <div className="flex flex-wrap gap-2 items-center">
            <select value={task} onChange={(e) => setTask(e.target.value)} className="rounded border border-[#D4CEC2] px-2 py-1.5">
              <option value="classification">Classification</option>
              <option value="simplification">Simplification</option>
              <option value="next_token_demo">Next-Token Demo</option>
              <option value="deep_research">Deep Research</option>
              <option value="multimodal">Multimodal</option>
            </select>
            <select value={language} onChange={(e) => setLanguage(e.target.value)} className="rounded border border-[#D4CEC2] px-2 py-1.5">
              <option value="english">English</option>
              <option value="telugu">Telugu</option>
              <option value="hindi">Hindi</option>
            </select>
            <label className="inline-flex items-center gap-1 font-semibold"><input type="checkbox" checked={privacy} onChange={(e) => setPrivacy(e.target.checked)} /> Privacy Required</label>
            <button type="button" onClick={runPolicy} className="rounded bg-[#0F766E] text-white px-3 py-1.5 font-semibold cursor-pointer">Select Model</button>
          </div>
          {policyRes?.recommended && (
            <div className="vm-surface rounded-xl bg-[#E9EFE6] p-3 space-y-1">
              <p className="font-bold text-[#3F5E36]">Recommended: {policyRes.recommended.name} (score {policyRes.recommended.score})</p>
              <ul className="list-disc list-inside text-[11px]">{policyRes.recommended.reasons.map((r: string) => <li key={r}>{r}</li>)}</ul>
            </div>
          )}
        </div>

        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3 text-xs">
          <h2 className="font-bold text-sm">Reliability, Kill Switch & HITL Queue</h2>
          <div className="flex flex-wrap gap-2">
            {user?.role === 'admin' ? (
              <button type="button" onClick={toggleKillSwitch} className={`rounded px-3 py-1.5 font-semibold text-white cursor-pointer ${obs?.kill_switch?.enabled ? 'bg-[#3F5E36]' : 'bg-red-700'}`}>
                {obs?.kill_switch?.enabled ? 'Disable Kill Switch' : 'Activate Emergency Kill Switch'}
              </button>
            ) : (
              <span className="text-[#4A5568]">Admin role required to toggle kill switch.</span>
            )}
          </div>
          <div className="flex gap-2">
            <input value={hitlSummary} onChange={(e) => setHitlSummary(e.target.value)} className="flex-1 rounded border border-[#D4CEC2] px-2.5 py-1.5" />
            <button type="button" onClick={submitHitl} className="rounded bg-[#4A6B41] text-white px-3 py-1.5 font-semibold cursor-pointer">Queue Review</button>
          </div>
          {hitlMsg && <p className="text-[#3F5E36]">{hitlMsg}</p>}
        </div>
      </div>

      <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3 text-xs">
        <div className="flex flex-wrap justify-between items-center gap-2">
          <h2 className="font-bold text-sm">Safe MCP (Model Context Protocol) JSON-RPC 2.0 Explorer</h2>
          <div className="flex gap-1.5">
            <button type="button" onClick={() => setMcpPayload(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: {} }, null, 2))} className="rounded bg-[#F1ECE1] px-2.5 py-1 cursor-pointer">initialize</button>
            <button type="button" onClick={() => setMcpPayload(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }, null, 2))} className="rounded bg-[#F1ECE1] px-2.5 py-1 cursor-pointer">tools/list</button>
            <button type="button" onClick={() => setMcpPayload(JSON.stringify({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'calculator', arguments: { expression: '2**10 + 24' } } }, null, 2))} className="rounded bg-[#F1ECE1] px-2.5 py-1 cursor-pointer">tools/call</button>
          </div>
        </div>
        <textarea rows={4} value={mcpPayload} onChange={(e) => setMcpPayload(e.target.value)} className="w-full rounded-lg border border-[#D4CEC2] p-2.5 font-mono text-xs" />
        <button type="button" onClick={runMcp} className="rounded bg-[#0F1E36] text-white px-4 py-1.5 font-semibold cursor-pointer">Send MCP Request</button>
        {mcpRes && <pre className="rounded-xl bg-[#FAF8F2] border border-[#E2DDD2] p-3 text-[11px] overflow-x-auto">{JSON.stringify(mcpRes, null, 2)}</pre>}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-2 text-xs">
          <h2 className="font-bold text-sm">External Providers & Observability Exporters</h2>
          {status && (
            <div className="grid grid-cols-2 gap-1.5 font-mono">
              {Object.entries(status.external_providers).map(([k, v]) => (
                <div key={k} className="flex justify-between rounded bg-[#FAF8F2] px-2.5 py-1">
                  <span>{k.replace('_configured', '')}</span>
                  <span className={v ? 'text-[#3F5E36] font-bold' : 'text-[#4A5568]'}>{v ? 'configured' : 'unconfigured'}</span>
                </div>
              ))}
            </div>
          )}
          <p className="text-[#4A5568] pt-1">Raw prompt contents are redacted/not stored by default (`STORE_PROMPT_CONTENT_IN_LOGS=false`).</p>
        </div>

        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-2 text-xs">
          <h2 className="font-bold text-sm">Recent Privacy-Safe Request Traces</h2>
          <div className="space-y-1 max-h-48 overflow-y-auto font-mono">
            {(obs?.recent_traces || []).map((t: any, i: number) => (
              <div key={i} className="flex justify-between rounded bg-[#FAF8F2] border border-[#E2DDD2] px-2 py-1">
                <span className="truncate">{t.route} ({t.provider})</span>
                <span className="shrink-0 ml-2">{t.duration_ms} ms · {t.status}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </AppLayout>
  );
};

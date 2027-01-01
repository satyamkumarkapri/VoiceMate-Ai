import React, { useEffect, useState } from 'react';
import { AppLayout } from '../components/AppLayout';
import { apiFetch } from '../services/apiClient';

export const FineTuningLabPage: React.FC = () => {
  const [approaches, setApproaches] = useState<any[]>([]);
  const [alignments, setAlignments] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any>(null);
  const [comparison, setComparison] = useState<any>(null);

  const [paramsB, setParamsB] = useState(0.5);
  const [method, setMethod] = useState<'inference' | 'full' | 'lora' | 'qlora' | 'adapters'>('lora');
  const [precision, setPrecision] = useState<'fp32' | 'fp16' | 'bf16' | 'int8' | 'int4'>('fp16');
  const [memRes, setMemRes] = useState<any>(null);

  const [logpW, setLogpW] = useState(-12.5);
  const [logpL, setLogpL] = useState(-15.0);
  const [refW, setRefW] = useState(-13.0);
  const [refL, setRefL] = useState(-14.2);
  const [beta, setBeta] = useState(0.1);
  const [dpoRes, setDpoRes] = useState<any>(null);

  const [smokeRes, setSmokeRes] = useState<any>(null);

  useEffect(() => {
    apiFetch<any>('/module5-lab/approaches').then((d) => { setApproaches(d.approaches); setAlignments(d.alignment_concepts); }).catch(() => {});
    apiFetch<any>('/module5-lab/datasets').then(setDatasets).catch(() => {});
    apiFetch<any>('/module5-lab/comparison').then(setComparison).catch(() => {});
    calcMem();
    calcDpo();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const calcMem = async () => {
    const r = await apiFetch<any>('/module5-lab/memory-estimate', {
      method: 'POST',
      body: JSON.stringify({ params_billions: paramsB, method, precision, lora_rank: 8, batch_size: 1, seq_len: 256 }),
    });
    setMemRes(r);
  };

  const calcDpo = async () => {
    const r = await apiFetch<any>('/module5-lab/dpo-loss', {
      method: 'POST',
      body: JSON.stringify({ logp_chosen: logpW, logp_rejected: logpL, ref_logp_chosen: refW, ref_logp_rejected: refL, beta }),
    });
    setDpoRes(r);
  };

  const runSmoke = async (resume: boolean) => {
    const r = await apiFetch<any>(`/module5-lab/lora-smoke-run?steps=6&resume=${resume}`, { method: 'POST' });
    setSmokeRes(r);
  };

  return (
    <AppLayout
      title="Module V · Fine-Tuning, Adaptation & Alignment Lab"
      subtitle="CPU-aware RAM/VRAM planning, OpenFrontier-10K audit, resumable PyTorch LoRA checkpoint proof, DPO math, and base-vs-fine-tuned comparison."
    >
      <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3 text-xs">
        <h2 className="font-bold text-sm">Memory / VRAM Feasibility Estimator (16 GB CPU Laptop vs Colab GPU)</h2>
        <div className="flex flex-wrap gap-3 items-end">
          <label>Model Params (B) <input type="number" step={0.1} min={0.1} max={70} value={paramsB} onChange={(e) => setParamsB(Number(e.target.value))} className="block mt-1 w-24 rounded border border-[#D4CEC2] px-2 py-1" /></label>
          <label>Method
            <select value={method} onChange={(e) => setMethod(e.target.value as any)} className="block mt-1 rounded border border-[#D4CEC2] px-2 py-1">
              <option value="inference">Inference</option>
              <option value="lora">LoRA</option>
              <option value="qlora">QLoRA (4-bit CUDA)</option>
              <option value="adapters">Adapters</option>
              <option value="full">Full Fine-Tuning</option>
            </select>
          </label>
          <label>Precision
            <select value={precision} onChange={(e) => setPrecision(e.target.value as any)} className="block mt-1 rounded border border-[#D4CEC2] px-2 py-1">
              <option value="fp32">FP32</option>
              <option value="fp16">FP16</option>
              <option value="int8">INT8</option>
              <option value="int4">INT4</option>
            </select>
          </label>
          <button type="button" onClick={calcMem} className="rounded bg-[#0F766E] text-white px-4 py-1.5 font-semibold cursor-pointer">Estimate</button>
        </div>
        {memRes && (
          <div className="vm-surface rounded-xl bg-[#FAF8F2] border border-[#E2DDD2] p-3 flex flex-wrap justify-between gap-2">
            <span className="font-mono">Weights {memRes.weights_gb} GB + Grads {memRes.gradients_gb} GB + Opt {memRes.optimizer_states_gb} GB + Act {memRes.estimated_activations_gb} GB = <strong>{memRes.total_estimated_gb} GB</strong> ({memRes.trainable_pct}% trainable)</span>
            <span className={`font-bold ${memRes.fits_16gb_cpu_laptop ? 'text-[#3F5E36]' : 'text-amber-800'}`}>{memRes.recommendation}</span>
          </div>
        )}
      </div>

      <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3 text-xs">
        <div className="flex flex-wrap justify-between items-center gap-2">
          <div>
            <h2 className="font-bold text-sm">Real Resumable PyTorch LoRA Checkpoint Smoke Proof</h2>
            <p className="text-[#4A5568]">Runs genuine LoRA low-rank forward/backward updates and saves/resumes optimizer + model state on disk in milliseconds.</p>
          </div>
          <div className="flex gap-2">
            <button type="button" onClick={() => runSmoke(false)} className="rounded border border-[#D4CEC2] px-3 py-1.5 font-semibold cursor-pointer">Fresh Run (+6 steps)</button>
            <button type="button" onClick={() => runSmoke(true)} className="rounded bg-[#0F766E] text-white px-3 py-1.5 font-semibold cursor-pointer">Resume Checkpoint (+6 steps)</button>
          </div>
        </div>
        {smokeRes && (
          <div className="space-y-2">
            <p className="font-mono text-[#3F5E36]">Resumed: {String(smokeRes.resumed_from_checkpoint)} · Steps {smokeRes.start_step}→{smokeRes.end_step} · Trainable: {smokeRes.trainable_lora_params}/{smokeRes.total_params} ({smokeRes.trainable_pct}%) · {smokeRes.elapsed_ms} ms</p>
            <div className="flex flex-wrap gap-1.5 font-mono">
              {smokeRes.history.slice(-8).map((h: any) => (
                <span key={h.step} className="rounded bg-[#F1ECE1] px-2 py-0.5">s{h.step}: L={h.loss} acc={(h.train_acc * 100).toFixed(0)}%</span>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-2 text-xs">
          <h2 className="font-bold text-sm">Dataset Provenance & OpenFrontier-10K Audit</h2>
          {datasets?.openfrontier_audit ? (
            <div className="space-y-1">
              <p><strong>OpenFrontier-10K (MIT):</strong> {datasets.openfrontier_audit.total_records || 10051} raw → {datasets.openfrontier_audit.valid_records || 8624} clean (removed {datasets.openfrontier_audit.removed_records || 1427})</p>
              <p className="text-[#4A5568]">CUDA available: <strong>{String(datasets.hardware_status.cuda_available)}</strong> · Raw JSONL local: <strong>{String(datasets.hardware_status.openfrontier_raw_jsonl_present)}</strong> · Local LoRA adapter: <strong>{String(datasets.hardware_status.existing_lora_adapter_present)}</strong></p>
              <p className="text-[#4A5568]">Local CPU config: <code>{datasets.training_configs.local_cpu}</code><br />Colab GPU QLoRA config: <code>{datasets.training_configs.colab_gpu_optional}</code></p>
            </div>
          ) : <p className="text-[#4A5568]">Loading dataset audit...</p>}
          <div className="grid gap-1 pt-2">
            {Object.entries(datasets?.local_splits || {}).map(([k, v]: [string, any]) => (
              <div key={k} className="flex justify-between rounded bg-[#FAF8F2] px-2.5 py-1 font-mono">
                <span>{k}</span>
                <span>{v.exists ? `${v.record_count ?? '—'} rows (dup=${v.exact_duplicates ?? 0}, miss=${v.missing_text_fields ?? 0})` : 'missing'}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white p-5 space-y-3 text-xs">
          <h2 className="font-bold text-sm">Base vs Fine-Tuned Results (Disk Artifacts)</h2>
          {comparison?.module4_comparison?.module4_offline ? (
            <div className="grid grid-cols-2 gap-2 font-mono">
              <div className="rounded bg-[#FAF8F2] p-3">
                <p className="font-bold text-[#4A5568]">Base Qwen2.5-0.5B</p>
                <p>ROUGE-1: {comparison.module4_comparison.module4_offline.base.rouge1_accuracy}</p>
                <p>Meaning: {comparison.module4_comparison.module4_offline.base.meaning_preservation}</p>
                <p>Latency: {comparison.module4_comparison.module4_offline.base.avg_latency_ms} ms</p>
              </div>
              <div className="rounded bg-[#E9EFE6] p-3">
                <p className="font-bold text-[#3F5E36]">LoRA Fine-Tuned</p>
                <p>ROUGE-1: {comparison.module4_comparison.module4_offline.finetuned.rouge1_accuracy}</p>
                <p>Meaning: {comparison.module4_comparison.module4_offline.finetuned.meaning_preservation}</p>
                <p>Latency: {comparison.module4_comparison.module4_offline.finetuned.avg_latency_ms} ms</p>
              </div>
            </div>
          ) : null}
          <p className="text-[#4A5568]">{comparison?.tradeoffs_note}</p>

          <div className="border-t border-[#E2DDD2] pt-3 space-y-2">
            <h3 className="font-bold">Interactive DPO Loss Calculator (Conceptual Alignment Math)</h3>
            <div className="grid grid-cols-5 gap-1.5">
              <label>logπ(w)<input type="number" step={0.5} value={logpW} onChange={(e) => setLogpW(Number(e.target.value))} className="w-full rounded border px-1.5 py-1" /></label>
              <label>logπ(l)<input type="number" step={0.5} value={logpL} onChange={(e) => setLogpL(Number(e.target.value))} className="w-full rounded border px-1.5 py-1" /></label>
              <label>ref(w)<input type="number" step={0.5} value={refW} onChange={(e) => setRefW(Number(e.target.value))} className="w-full rounded border px-1.5 py-1" /></label>
              <label>ref(l)<input type="number" step={0.5} value={refL} onChange={(e) => setRefL(Number(e.target.value))} className="w-full rounded border px-1.5 py-1" /></label>
              <label>β<input type="number" step={0.05} value={beta} onChange={(e) => setBeta(Number(e.target.value))} className="w-full rounded border px-1.5 py-1" /></label>
            </div>
            <button type="button" onClick={calcDpo} className="rounded bg-[#4A6B41] text-white px-3 py-1 font-semibold cursor-pointer">Compute DPO Loss</button>
            {dpoRes && <p className="font-mono">Loss: <strong>{dpoRes.dpo_loss}</strong> · Margin: {dpoRes.reward_margin} · P(chosen &gt; rejected): {(dpoRes.chosen_preference_prob * 100).toFixed(1)}%</p>}
          </div>
        </div>
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        {alignments.map((al) => (
          <div key={al.id} className="vm-card rounded-xl border border-[#E2DDD2] bg-white p-4 text-xs space-y-1">
            <h3 className="font-bold text-sm">{al.name}</h3>
            <p>{al.summary}</p>
            <p className="text-amber-800 font-semibold">{al.status_in_voicemate}</p>
          </div>
        ))}
      </div>

      <div className="vm-card rounded-2xl border border-[#E2DDD2] bg-white overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="bg-[#F1ECE1] border-b border-[#E2DDD2]">
            <tr><th className="p-2.5">Approach</th><th className="p-2.5">Params Updated</th><th className="p-2.5">Memory</th><th className="p-2.5">16GB CPU OK?</th><th className="p-2.5">Best For</th></tr>
          </thead>
          <tbody className="divide-y divide-[#E2DDD2]">
            {approaches.map((a) => (
              <tr key={a.method}><td className="p-2.5 font-semibold">{a.method}</td><td className="p-2.5">{a.params_updated}</td><td className="p-2.5">{a.memory}</td><td className="p-2.5">{a.cpu_laptop_feasible ? 'Yes' : 'GPU Recommended'}</td><td className="p-2.5">{a.best_for}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </AppLayout>
  );
};

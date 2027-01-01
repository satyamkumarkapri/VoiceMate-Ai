# VoiceMate AI — Known Limitations

1. **MacBook Air M3 16 GB Unified Memory**: Full `6,899`-example OpenFrontier-10K SFT training at `max_seq_len=1024` is scoped to `198` train / `37` val examples (`max_seq_len=256`) locally on Apple Silicon `mps`. Full-scale QLoRA config is provided in `training/configs/openfrontier_colab_gpu.yaml`.
2. **External Cloud Services**:
   - **MongoDB Atlas**: Current outbound IP requires whitelisting in Atlas Network Access (`ServerSelectionTimeoutError` otherwise); local `mongod` (`127.0.0.1:27017`) and explicit SQLite dev fallback are active for local operation.
   - **Supabase `pgvector` & AWS Terraform**: Adapters and IaC are implemented and gated (`enable_ec2=false`) to prevent accidental paid provisioning.
3. **Browser Speech Recognition**: Web Speech API (`SpeechRecognition`) availability varies across browsers; editable text input and `/api/v1/module1/audio` (Whisper) provide cross-browser fallbacks.
4. **Free-Tier Quotas**: Gemini API and Firecrawl v2 are subject to free-tier rate/credit limits; TTL caching (`300s`), retries, and local fallbacks are enabled.

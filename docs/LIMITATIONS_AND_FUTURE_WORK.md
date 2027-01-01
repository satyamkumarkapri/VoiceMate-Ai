# VoiceMate AI — Limitations and Future Work

## 1. Hardware & Training Constraints
- **MacBook Air M3 (16 GB Unified Memory, Fanless)**: Full-dataset LLM fine-tuning on all `6,899` OpenFrontier-10K SFT examples at `max_seq_len=1024` exceeds comfortable local unified memory limits. Local MPS training was scoped to `198` train / `37` validation examples at `max_seq_len=256`, achieving a `14.4%` validation loss reduction (`2.2579 → 1.9325`). A separate `training/configs/openfrontier_colab_gpu.yaml` configuration is provided for optional GPU runs.
- **Small Custom Transformers (Module II)**: The custom PyTorch encoder, decoder, and seq2seq models are educational architectures trained on compact datasets and are not intended to match frontier commercial LLMs.

## 2. External Cloud Dependencies
- **MongoDB Atlas**: Atlas TLS connections from the local test IP returned `ServerSelectionTimeoutError` (`TLSV1_ALERT_INTERNAL_ERROR`) until the IP is whitelisted in Atlas Network Access. Local development uses `mongod` (`127.0.0.1:27017`) or the explicit SQLite dev fallback in tests.
- **Supabase `pgvector` & AWS Terraform**: Adapters and IaC modules (`terraform/`) are implemented and gated (`enable_ec2=false`) to prevent accidental paid provisioning.

## 3. Future Improvements
- Run full `8,000`-example QLoRA training on an external GPU using `training/configs/openfrontier_colab_gpu.yaml` and re-evaluate on all `863` held-out OpenFrontier-10K test cases.
- Enable MongoDB Atlas Vector Search and Supabase `pgvector` once cloud credentials and IP allow-lists are finalized for production deployment.

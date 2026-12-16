# ClaimGuard AI — Security & Privacy Architecture

## 1. Controls Implemented

1. **API Key Protection:**
   - Secrets (`GOOGLE_API_KEY`) are read only from environment variables (`.env` is gitignored and excluded by `.dockerignore`).
   - `_SecretRedactingFilter` in [config/settings.py](file:///c:/Lest's%20Code/raghallucination%20project/config/settings.py) and `sanitize_error_message` in [generation/gemini_client.py](file:///c:/Lest's%20Code/raghallucination%20project/generation/gemini_client.py) scrub `AIza...` keys and literal env secrets from logs, UI banners, and JSON/PDF exports.
   - Model Settings exposes boolean configuration readiness only (`Configured` vs `Not Set`), never raw credentials.
2. **Upload Path & Content Validation:**
   - `_sanitize_upload_filename` in [ui/pages/ai_chat.py](file:///c:/Lest's%20Code/raghallucination%20project/ui/pages/ai_chat.py) blocks directory separators (`/` and `\`), `..` traversal, and NUL bytes.
   - `validate_file_content` in [ingestion/loaders.py](file:///c:/Lest's%20Code/raghallucination%20project/ingestion/loaders.py) verifies actual magic bytes / content signatures (`%PDF-` for `.pdf`, `PK\x03\x04` for `.docx`, zero binary NUL bytes for `.txt`/`.md`/`.csv`) before saving to disk or parsing.
   - Strict extension allowlist (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`) and configurable size limit (`MAX_FILE_SIZE_MB=50`). Uploaded files are parsed passively and never executed.
3. **Database & Deletion Safety:**
   - All SQLite queries in [ui/conversation_store.py](file:///c:/Lest's%20Code/raghallucination%20project/ui/conversation_store.py) use parameterized bindings (`?`) and WAL transactions with `busy_timeout=5000`.
   - `RAGPipeline.delete_document(...)` verifies path containment and clears both in-memory chunks, SQLite `documents_metadata`, and persisted `data/indexes/` files so deleted documents never remain searchable.
4. **Export Isolation:**
   - Exports (`export_analysis_json`, `export_claims_csv`, `export_conversation_markdown`, `export_analysis_pdf` in [ui/sharing.py](file:///c:/Lest's%20Code/raghallucination%20project/ui/sharing.py)) scope strictly to the selected conversation/analysis and run recursive secret sanitization.

## 2. Residual Deployment Risk Assessment

- **No Multi-User Authentication Built In:** ClaimGuard assumes single-operator local deployment or deployment behind an external reverse proxy providing TLS termination and authentication. Do not expose raw port `8501` directly to the public internet without external authentication.
- **Unauthenticated Data Volume Encryption:** `conversations.db` and `data/documents/` store plain files on disk; rely on OS disk encryption (BitLocker / LUKS) when handling confidential corpora.
- **No Compliance Certifications Claimed:** No HIPAA, SOC 2, or ISO 27001 certification is claimed or implied.

# `alex` CLI Wrapper

**One command to sign in with Automagik ID, get an Alex token, pair your favorite coding harness (`alex-harness`, `omp`, `claude`, `dsh`, `automagik`, `codex`, `agy`, `gemini`), and start building on `https://llm.automagik.si/v1`.**

Zero external Python dependencies (pure Python 3.10+ standard library).

## Install & Quick Start

Install into `~/.local/bin/alex` via `install.sh`:

```bash
# From a local clone
./tools/alex-cli/install.sh          # or ./install.sh from repo root
./tools/alex-cli/install.sh --symlink

# Remote one-liner
curl -fsSL https://raw.githubusercontent.com/automagik-si/alexandria/dev/install.sh | bash
```

Or run zero-install via `uvx` or directly from checkout:

```bash
uvx --from "git+https://github.com/automagik-si/alexandria.git#subdirectory=tools/alex-cli" alex
./tools/alex-cli/alex
```

## How It Works

1. **Zero-Friction Sign-In (`alex login` — works locally AND over SSH):**
   - Uses `llm-auth-gate`'s **Device Authorization Flow** (`POST https://llm.automagik.si/oidc/cli/device` → browser Automagik ID SSO on `https://id.automagik.si` with `openid profile offline_access`, **no email required by design** and **zero `client_secret` on the CLI** → `POST /oidc/cli/device/poll` receives your server-provisioned personal Alex API key).
   - Works immediately today via `https://llm.automagik.si` too: 1 sign-in with Automagik ID auto-provisions your `default-api-key` in the dashboard (`alex login --api-key <key>`).
   - Starts immediately on zero-waste **`alex-free`** (`$0.00`) and the full **`alex-*`** roster.
   - Credentials are stored locally at `~/.config/alex/credentials.json` (`chmod 0600`) — **never written into harness YAML configs**.
2. **Pair Any Supported Harness (Realism Mark Parity):**
   - Auto-detects installed harnesses on `PATH`: **`alex-harness` (Automagik-native Rust harness)**, **`omp` (Oh-My-Pi)**, **`claude` (Claude Code)**, **`dsh` (Automagik DSH)**, **`automagik`**, plus `codex`, `agy`, and `gemini`.
   - Wires every harness automatically:
     - `alex-harness`: passes `ALEX_BASE_URL=https://llm.automagik.si/v1`, `AUTOMAGIK_LLM_API_KEY`, `--model`, and `--thinking` (Full-Think Qwen4 + native lossless PNG + Visual QC).
     - `omp`: generates a secret-free `~/.omp/profiles/alex/agent/models.yml` pointing at `https://llm.automagik.si/v1` and passes `AUTOMAGIK_LLM_API_KEY` via environment (`OMP_NO_WEBP=1`).
     - `claude`: wires `ANTHROPIC_BASE_URL=https://llm.automagik.si`, `ANTHROPIC_AUTH_TOKEN`, and `ANTHROPIC_MODEL`.
     - `dsh` / `automagik`: wires `OPENAI_BASE_URL=https://llm.automagik.si/v1`, `OPENAI_API_KEY`, and `ALEX_*`.
   - Preview exact arguments and redacted environment without launching:
     ```bash
     alex --harness alex-harness --model alex-swarm --effort high --dry-run
     alex --harness omp --model alex-free --dry-run
     alex --harness claude --model alex-code --dry-run
     alex --harness dsh --model alex --dry-run
     ```
3. **Progressive, User-Owned Living Profile (`alex profile`):**
   - **Stage 0 (`minimal`):** Asks for nothing — just sign in and build.
   - **Stage 1 (`identity`):** Optional display name, avatar (emoji or URL), and preferred language (`alex profile set --name ... --avatar ... --lang pt-BR`).
   - **Stage 2 (`living`):** As you talk naturally with Alex via Automagik, Alex can gently remember details you share (`alex profile learn --key primary_stack --value "Rust + TS"`), with full transparency (`alex profile show`), instant editing/deletion (`alex profile forget`, `alex profile clear`), and pause toggle (`alex profile auto-learn off`).
   - **Hard Privacy Invariant:** `commons_sharing` is permanently `false` (*"No; never shared"*). See [`../../commons/profile/README.md`](../../commons/profile/README.md).

## Commands

```bash
alex                                           # Auto-login if needed -> pick harness -> launch!
alex login [--create]                          # Sign in via Automagik ID (or --api-key <key>)
alex code [--model alex]                       # Launch coding shortcut wired to https://llm.automagik.si/v1
alex cyber list                                # List built-in security audit playbooks (store=false)
alex cyber run find-vulnerabilities -H alex-harness --dry-run
alex harnesses                                 # Detect installed coding harnesses (alex-harness, omp, claude, dsh, ...)
alex models [--live]                           # List alex-* models
alex whoami                                    # Show auth status, harness default, and profile stage
alex profile show                              # Inspect your private progressive profile
alex profile set --name ...                    # Set optional name / avatar / language
alex profile auto-learn off                    # Pause conversational profile updates anytime
alex logout                                    # Remove local credentials
```

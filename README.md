## Setup

### 1. Install Dependencies

Install [uv](https://docs.astral.sh/uv/) if you haven't already.

From the project root, run:

```bash
uv sync
```

On Windows, if you encounter symlink-related issues, use:

```powershell
uv sync --link-mode=copy
```

### 2. Configure the LLM Provider

Copy `.env.template` and modify it.
```bash
cp .env.template .env
```
Example configuration:

```dotenv
# Comma-separated "<provider>/<model>" specs, tried in order.
# Providers: ollama | mistral | omnirouter
LLM_MODELS=ollama/qwen3:8b,ollama/llama3.1:8b

# Shared
LLM_TEMPERATURE=0.2

# Ollama - only needed if the host isn't the default
# OLLAMA_BASE_URL=http://localhost:11434

# Mistral - only needed if LLM_MODELS contains mistral/*
# MISTRAL_API_KEY=
# MISTRAL_BASE_URL=https://api.mistral.ai/v1

# OmniRoute - only needed if LLM_MODELS contains omnirouter/*
# Gateway auto-starts on first call; leave the key commented out for the
# default local setup.
# OMNIROUTER_API_KEY=
# OMNIROUTER_BASE_URL=http://localhost:20128/v1
```

You only need to configure the settings required by your chosen provider.

#### Mistral

1. Get an API key from [Mistral AI](https://mistral.ai/).
2. Set `LLM_MODELS=mistral/<model>` in `.env`.
3. Add your key to `MISTRAL_API_KEY`.

#### Ollama

1. Install [Ollama](https://ollama.com/).
2. Pull the model:

   ```bash
   ollama pull qwen3:8b
   ```

3. Set `LLM_MODELS=ollama/<model>` in `.env`.


#### OmniRouter

OmniRouter runs locally on port 20128 and proxies multiple providers, including free ones.

1. Install [Node.js](https://nodejs.org/) (provides `npm`).

2. Install and start OmniRouter. **This happens automatically** - the first time a program needs a model and `LLM_MODELS` contains an `omnirouter/*` spec, the setup script runs `npm install -g omniroute` (if needed) and launches the gateway. You can also run set-up manuallyS:

   ```bash
   uv run python src/agentic_registrar/llm_config/setup_omniroute.py
   ```

3. Open the dashboard at `http://localhost:20128`, and create an **API Key**
4. Set `LLM_MODELS=omnirouter/<model>` and add the key to `OMNIROUTER_API_KEY` in `.env`.

## Run the Application

### Run the Rule Extraction Pipeline

From the project root, run:

```bash
uv run scripts/run_extraction_pipeline.py --ext my_rules
```

### Run the Gold vs. Candidiate Rules Test
After generating the LLM-derived rules in `artifacts/my_experiment/`, run:
```bash
uv run src/robo_tsa/extract_asp/compare_rules.py\
 --gold input/golden_rules/asp/rules.lp\
 --cand draft=artifacts/my_rules/rules_draft.json+artifacts/my_rules/rules_unconditional.json\
 --cand validated=artifacts/my_rules/rules_validated.json
```

### Call NeSy in Interactive Mode
```bash
uv run src/robo_tsa/answer_questions/run_ask_nesy.py 
```

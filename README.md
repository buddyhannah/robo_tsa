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
   # For local Gemma QA evaluation:
   ollama pull gemma3:27b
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

### Run QA Evaluation Locally with Gemma 3 27B

The Gemma 3 27B experiments were conducted locally on an Ubuntu
Linux workstation equipped with an NVIDIA RTX PRO 6000 Blackwell
GPU with 96 GB of VRAM.

Run the following commands from the repository root in Bash on Linux.
Use `uv sync --locked` to install the locked dependencies.

#### Configure the Local Models

Make sure Ollama is running and both required models are available:

```bash
ollama list
```

Configure the following settings in the `.env` file:

```dotenv
LLM_MODELS=ollama/gemma3:27b
LLM_TEMPERATURE=0.2
OLLAMA_BASE_URL=http://localhost:11434
```

The models used for the evaluation are:

- Answer generation: Gemma 3 27B
- LLM judge: Qwen3-8B
- Structured verdict conversion: Gemma 3 27B

The model IDs used in our experiments were:

| Model | Model ID |
|---|---|
| gemma3:27b | 6be2e2ba6843 |
| qwen3:8b | 500a1f067a9f |

For the local Qwen3-8B model, reasoning is disabled and the
generation limit is set to 512 tokens in
`src/robo_tsa/llm_config/config.py`.

#### Build the RAG Index

The final RAG experiments use the
`Alibaba-NLP/gte-base-en-v1.5` embedding model.

From the project root, run:

```bash
uv run --locked python -m robo_tsa.rag.combined_index --rebuild
```

#### Run the QA Evaluation

The evaluation dataset contains 60 questions and 183 items.
The following command is intended to rerun all four approaches
using the updated evaluation framework. This combined command has not
been execution-tested as a single run on the final code.

```bash
uv run --locked python scripts/run_qa_eval.py \
  --questions test/eval_set_60.json \
  --model ollama/gemma3:27b \
  --judge-model ollama/qwen3:8b \
  --convert-model ollama/gemma3:27b \
  --baselines llm llm_kb chunk_retrieval nesy \
  --context-token-limit 4000 \
  --explain deletion \
  --asp-dir input/golden_rules/asp \
  --runs 3 \
  --out artifacts/eval/gemma27b_rerun
```

The evaluation measures the LLM judge score, question accuracy,
and item accuracy across three runs. The expected aggregate output is
`artifacts/eval/gemma27b_rerun/summary_runs.json`.

#### Final GTE RAG Experiment

The final Gemma 3 27B RAG results reported in the paper were
obtained separately using the following command:

```bash
set -o pipefail
mkdir -p artifacts/eval

uv run --locked python scripts/run_qa_eval.py \
  --questions test/eval_set_60.json \
  --model ollama/gemma3:27b \
  --judge-model ollama/qwen3:8b \
  --convert-model ollama/gemma3:27b \
  --baselines chunk_retrieval \
  --runs 3 \
  --out artifacts/eval/gemma27b_gte_rag \
  2>&1 | tee artifacts/eval/gemma27b_gte_rag.log
```

This experiment uses a default retrieval context limit of
4,000 tokens and three seeded runs.

The aggregated results are saved in:

`artifacts/eval/gemma27b_gte_rag/summary_runs.json`

Individual results are stored in the `seed1`, `seed2`, and
`seed3` subdirectories.

The LLM Alone, LLM+KB, and NeSy results reported in the paper
were obtained from earlier experiments following the parser
improvements. The final GTE RAG experiment was conducted separately
using three seeded runs. Rerunning all four approaches using the updated
evaluation framework may produce different results.

Since the Gemma 3 27B experiments were conducted locally,
no paid LLM API costs were incurred.

#### Parser Regression Tests

To verify the parser improvements for duplicate item identifiers
and item name normalization, run:

```bash
uv run --locked python -m unittest discover \
  -s test \
  -p "test_parser_reliability.py" \
  -v
```

All 18 regression tests passed during our experiments.

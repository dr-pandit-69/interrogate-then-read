# Interrogate, Then Read (ITR)

Code for *Interrogate, Then Read: Selective Observation Access for LLM Agents*.

ITR shows the agent an **affordance card** for each long observation instead of the full text. A card holds:
- a handle;
- the observation's actionable items, quoted verbatim;
- typed answers, with probabilities, from a small System-1 reader model.

A logistic-regression **read gate**, trained on paired decisions made with and without the full text, decides which observations the agent reads in full. Every observation stays one `read(N)` call away. A **repair ladder** fixes commands that are not admissible.

## Layout

```
src/itr/
  cards/        card construction and typed questions; Self-Reader
  gate/         gate model and features, training on paired decisions, read-rate selection on development episodes
  episodes/     agent loops: base (Full, Mask, Summary), cards (ITR and the card baselines), extended (MedAgentBench)
  repair/       command-repair ladder
  prompts/      agent prompts and exemplars
  benchmarks/   WebShop (text and raw HTML), ScienceWorld, MedAgentBench
  run/          job runner and launcher
  analysis/     statistics, tables, latency, gate audit, follow-up rows
servers/        reader server (System-1 readers) and local WebShop server
scripts/        environment, installation, model download, server start
configs/
  frozen/       prompts, exemplars, typed questions, card definitions
  main/         WebShop-HTML and ScienceWorld: run queue, episode sets, frozen gates (controller_*.pkl) and thresholds (FROZEN.json)
  extended/     MedAgentBench: run queue, splits, one frozen gate per reader, FROZEN.json, FROZEN_MEDAGENT.json;
                WebShop-HTML follow-up goal subset; latency plans
  base/         settings of the closed-loop variant
  model_params.json   parameter counts used for cost accounting
```

## Installation

- Linux.
- One or two NVIDIA GPUs with 40 GB each. Agent and reader share one GPU.
- Python 3.12.
- vLLM 0.31.0, PyTorch 2.13.0 (CUDA 12.9), Transformers 5.17.0, scikit-learn 1.9.1, numpy, scipy, requests.

```bash
export HF_TOKEN=...              # only for the gated Llama and Gemma models
source scripts/env.sh
bash scripts/install_serve.sh    # envs/serve: vLLM and the reader server
bash scripts/install_harness.sh  # envs/harness: agent client, benchmarks, analysis
python scripts/download_models.py
export PYTHONPATH=$PWD/src
```

**Models (Hugging Face).**

| Role | Models |
|---|---|
| Agent | `Qwen/Qwen3.5-9B` (main), `Qwen/Qwen3.5-4B`, `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-3-12b-it`, `microsoft/Phi-4-mini-instruct` |
| Reader | `Mapika/decider-2b` (main), `Mapika/decider-4b`, `convaiinnovations/laya`, `internlm/Intern-Decision-4B`, `jaredpalmer/kev-0.8b` |
| Summariser | `Qwen/Qwen3.5-2B` |

**Benchmarks (not included).**
- **WebShop** (`princeton-nlp/WebShop`): run `bash scripts/install_webshop.sh`, then `bash scripts/webshop_download.sh`, then `bash scripts/webshop_index.sh`.
- **ScienceWorld:** `pip install scienceworld` (Java required).
- **MedAgentBench:**
  - Clone the official repository and start its FHIR server locally.
  - The grader's reference solution `refsol.py` must be obtained from the benchmark's authors. Place it at `data/medagent/private/refsol.py`.

## Running

**1. Start the servers.**
```bash
bash scripts/serve_agent.sh <path to Qwen/Qwen3.5-9B> 28000 <gpu memory fraction> agent
bash scripts/serve_reader.sh 28100 --reader decider-2b=<path to Mapika/decider-2b>
bash scripts/serve_webshop.sh 28300 full
bash scripts/serve_agent.sh <path to Qwen/Qwen3.5-2B> 28002 0.25 summarizer   # summary rows only
```

**2. Run a row.**
- Every run of the paper is a row in `configs/main/queue.json` (WebShop-HTML, ScienceWorld) or `configs/extended/queue.json` (MedAgentBench). Each row gives its method configuration, episodes and seed.
- Run one row by its id:
```bash
python -m itr.run.launch webhtml_test_itr3_s0                # ITR, WebShop-HTML, test, seed 0
python -m itr.run.launch sciw_test_itr3_s0 --limit 5         # first 5 episodes only
python -m itr.run.launch medagent_test_itr4_s0 --dry         # print the job without running it
```
- Outputs go to `runs/main/<run_id>/` or `runs/extended/<run_id>/`: one file per episode, plus per-step records.
- `--agent`, `--reader NAME=URL`, `--summarizer` and `--webshop` set the server URLs.

**3. Gates and read rates** (development data only). The frozen gates used in the paper are in `configs/main/` and `configs/extended/`. To retrain them:
```bash
python -m itr.gate.train                        # WebShop-HTML and ScienceWorld, from the paired-decision runs
python -m itr.gate.train_extended               # MedAgentBench, one gate per reader
python -m itr.gate.select_read_rate '<repair map JSON>'
python -m itr.gate.select_medagent gate medagent
```

**4. Results.**
```bash
python -m itr.analysis.main_results      # success, CIs, costs, paired tests vs Full; results table
python -m itr.analysis.ablations         # every row vs ITR on the same episodes
python -m itr.analysis.observations      # savings by observation length, repair precision, rescued / harmed episodes
python -m itr.analysis.latency           # batch-1 latency
python -m itr.analysis.seed_tests        # all-seed paired tests, non-inferiority, latency CIs
python -m itr.analysis.gate_audit        # gate audit
python -m itr.analysis.followups         # follow-up rows on the WebShop-HTML goal subset
```

| Paper | Produced by |
|---|---|
| Table 2, Figure 2 | `main_results` |
| Table 3 (costs) | `main_results` |
| Table 4 (readers, agents) | `main_results` |
| Figure 3 | `observations`, `main_results` |
| Appendix tables | `main_results`, `ablations`, `observations`, `latency`, `seed_tests`, `gate_audit`, `followups` |

# Multimodal EHR-based Diagnosis Prediction via Knowledge Graph & Neuro-Symbolic Reasoning

Master's thesis code: fine-tuned LLMs predict ICD-9-CM diagnosis codes from MIMIC-IV hospital records, and paths retrieved from a UMLS knowledge graph are added to the prompt. Generating diagnosis text and grounding it to codes beats generating codes directly by about +0.20 micro-F1, and knowledge-graph augmentation lifts Llama-3.1-8B from 0.459 to 0.503 micro-F1 (+9.7%), with the largest gains on rare codes.

M.Sc. Computational Modeling and Simulation, TU Dresden, Faculty of Computer Science, ScaDS.AI. Thesis grade 1.3. Referees: Prof. Dr. Michael Färber, Prof. Dr. Simon Razniewski. Supervisor: M.Sc. Zhan Qu. Full report: [MT-Report](https://github.com/Arjun-Sivasankar/MT-Report).

## Results

| Comparison | Result |
|---|---|
| TextGen (generate diagnosis text, then ground to codes) vs CodeGen (generate codes directly) | TextGen ahead by about +0.20 micro-F1 |
| KG-augmented fine-tuning vs plain fine-tuning, Llama-3.1-8B, Task 1 | micro-F1 0.459 to 0.503 (+9.7%) |
| KG augmentation on the 50 rarest codes (Tail-50 F1) | +26% to +46% |
| KG augmentation on Task 2 (next-visit prediction) | marginal, best +1.7% |

Tasks:

- Task 1, current-visit coding: 53,561 admissions.
- Task 2, next-visit prediction within 12 months: 26,522 admissions from 10,740 patients.

Evaluation is flat, hierarchical (ICD-9 parent categories) and head/tail (frequent vs rare codes), with 3 backbones and 4 pipelines compared under a fixed top-12 retrieval budget.

## Pipeline

```mermaid
flowchart LR
    A[MIMIC-IV EHR] --> B[Cohort features<br/>structured events + clinical notes]
    B --> C[UMLS knowledge graph<br/>1-hop / 2-hop path retrieval]
    C --> D[LoRA-fine-tuned LLM<br/>Llama-3.2-1B, Llama-3.1-8B, Meditron-8B]
    D --> E[TextGen output<br/>SapBERT + FAISS grounding]
    E --> F[ICD-9 codes]
```

1. Cohorts: admissions from MIMIC-IV combine structured events (diagnoses, procedures, labs mapped to LOINC, medications) with discharge notes, split under strict leakage control.
2. Knowledge graph: UMLS concepts and relations (MRCONSO, MRREL, MRSTY) mapped to ICD-9, built with NetworkX. For each admission, 1-hop and 2-hop paths are retrieved from the patient's concepts, with optional relation weighting, and the top 12 go into the prompt.
3. Fine-tuning: LoRA adapters (Hugging Face PEFT) on Llama-3.2-1B, Llama-3.1-8B and Meditron-8B.
4. Grounding: in TextGen the model writes diagnosis descriptions, which are embedded with SapBERT and matched to ICD-9 codes through a FAISS index.

## Training setup

- PyTorch Distributed Data Parallel, launched with `torchrun` (NCCL backend, single node, 3 NVIDIA H100 GPUs).
- SLURM batch jobs on the TU Dresden HPC GPU cluster.
- Hyperparameter search (`gen/hpo/`) and Weights & Biases tracking in the experiment runs.

## Repository map

| Path | Content |
|---|---|
| `dataset/` | MIMIC-IV cohort building: structured and note features, lab-to-LOINC mapping, merging, splits, history-aware (Task 2) dataset |
| `KG/` | UMLS knowledge-graph construction, ICD-9/UMLS mappings, relation canonicalisation, subgraph viewer |
| `analysis/` | Code frequency and head/tail bucket analysis for Tasks 1 and 2 |
| `gen/pipeline/` | CodeGen and TextGen baselines: training, testing, SapBERT/FAISS ICD index |
| `gen/withKG/` | KG-augmented retrieval (fact index, path retrieval), preprocessing, training and testing |
| `gen/withKG/history_aware/` | Task 2 next-visit pipeline with and without KG paths |
| `gen/hpo/` | Hyperparameter search |
| `gen/old_experiments/` | Earlier CodeGen and TextGen experiments, kept for reference |
| `notebooks/` | Exploration of MIMIC-IV, notes and KG building (outputs stripped) |
| `scripts/` | SLURM launchers for analysis, training and evaluation runs |

## How to run

Data access: MIMIC-IV (hosp and note modules) requires credentialed access through [PhysioNet](https://physionet.org/content/mimiciv/) and is not included here. UMLS (2025AA: MRCONSO.RRF, MRREL.RRF, MRSTY.RRF) needs a UMLS licence. Also needed: the [GAMENet](https://github.com/sjy1203/GAMENet) repository and the [LOINC concept map](https://pages.doit.wisc.edu/JLMARTIN22/mimic-code/-/tree/lab_results/mimic-iv/concepts/concept_map).

Paths come from environment variables (defaults in brackets):

```bash
export PROJECT_ROOT=/path/to/MasterThesis   # [current directory]
export DATA_ROOT=/path/to/data              # MIMIC-IV, UMLS, GAMENet [parent of PROJECT_ROOT]
export VENV_DIR=/path/to/venv               # [PROJECT_ROOT/.venv]
```

The shell scripts are SLURM jobs; submit them with `sbatch` from the repository root (or run them with `bash`). Model choice and run settings are set at the top of each script.

1. Data: in `dataset/`, run `run_codes.sh`, `run_data_preproc_str.sh`, `run_data_preproc_unstr.sh`, `run_merged_data.sh`, `run_labtestloincmap.sh`, `run_split_data.sh`.
2. Knowledge graph: `KG/generate_umls_mappings.py`, then `KG/buildKG.sh`, `KG/canonicalize_rel.py` and `KG/graph_from_canon_edges.py`.
3. Analysis: `scripts/analysis.sh` (head/tail buckets for evaluation).
4. CodeGen: `gen/pipeline/train_codegen.sh`, then `gen/pipeline/test_codegen.sh`.
5. ICD index for grounding: `gen/pipeline/build_icd_index.sh`.
6. TextGen baseline: `gen/pipeline/preprocess_baseline.sh`, `train_textgen_baseline.sh`, `test_textgen_baseline.sh`.
7. KG-augmented TextGen: `gen/withKG/build_medical_fact_index.sh`, `preprocess_data_rag.sh`, `train_textgen_ragKG.sh`, `test_textgen_ragKG.sh`.
8. Task 2 (history-aware): `dataset/history_aware_dataset.sh` and `scripts/analysis_HA.sh`, then in `gen/withKG/history_aware/` build the index, create the JSONL splits, retrieve weighted and unweighted paths, build prompts, and train and test with `train_textgen_history_aware.sh` and `test_textgen_history_aware.sh`.

## Data protection

No MIMIC-IV data, derived files or row-level identifiers are stored in this repository. Notebook outputs are never committed: strip them before every commit, for example with [nbstripout](https://github.com/kynan/nbstripout) (`pip install nbstripout && nbstripout --install`).

## License

MIT, see [LICENSE](LICENSE). MIMIC-IV and UMLS remain under their own data use agreements.

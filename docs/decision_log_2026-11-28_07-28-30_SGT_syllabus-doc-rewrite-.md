# Decision log — 2027H1 syllabus documentation

## Objective and constraints

Align the entry points for P0–P11 with the revised project-first curriculum. Cover the applied ML theory, implementation reading, project milestones, and evidence to collect at outline depth. The roadmap supplies the assignments, schedule, dependencies, and definitions of done. [Curriculum and tracker](../2027h1_ds_mle_mastery_roadmap.md#project-per-skill-curriculum--tracker) · [Theory mapping](../2027h1_ds_mle_mastery_roadmap.md#master-theory-to-project-mapping-matrix)

## Options and decisions

| Decision | Options considered and evaluation |
| --- | --- |
| Wiki scope | Reworking all technical chapters would duplicate the later detail pass. Rewriting the index provides the revised study sequence and keeps four established engineering topics accessible per project. |
| Theory assignments | Copying full cases, quizzes, and answer keys would create a second syllabus to maintain. Each index summarizes assignments and links to the roadmap, with prompts that connect the reading to the build. |
| Working notes | The project repositories had no `a.md` files. Created the requested files as learner worksheets because each project needs a place for case hypotheses, results, and follow-up questions. The capstone worksheet gathers evidence for its one-page risk audit. |
| Time budgets | The former wiki indexes assigned the full theory block to implementation chapters. Used the revised node budgets and grouped engineering reading under the implementation allocation. Across the program this gives 40.5h applied theory and synthesis, 55.5h implementation reading, and 264h build and integration. |
| Acceptance checks | Retained the roadmap’s artifact and evaluation targets and carried forward useful checks from the project scaffolds. For P8, recorded the zero-schema-error check and the 95%+ valid-call target as separate measurements. |

## Review notes

- The `a.md` worksheet format is an interpretation of the requested filename. The P3 files show how a hypothesis connects to an ablation and then to the recorded evidence.
- Roadmap and sibling-project links are relative to the shared workspace layout. They require that layout when followed from a project checkout.
- The reading assignments reflect the supplied roadmap. The detailed chapters and the eventual project results are outside this outline pass.

## Verification

Checked 36 project documents and 373 local links, including roadmap heading targets. Compared the README and wiki allocations to the syllabus and confirmed the 360-hour total. Ran `git diff --check` in all 12 project repositories and confirmed that each contained only the README, worksheet, and wiki index changes.

## Project files

| Project | Build overview | Learner worksheet | Study outline |
| --- | --- | --- | --- |
| Project 0: Reusable Colab-to-GCS PyTorch Training Template | [README](../p00-colab-gcs-pytorch-template/README.md) | [a.md](../p00-colab-gcs-pytorch-template/a.md) | [Wiki index](../p00-colab-gcs-pytorch-template/wiki/00-index.md) |
| Project 1: From-Scratch Multivariate Linear Kalman Filter Engine | [README](../p01-linear-kalman-filter-engine/README.md) | [a.md](../p01-linear-kalman-filter-engine/a.md) | [Wiki index](../p01-linear-kalman-filter-engine/wiki/00-index.md) |
| Project 2: Non-Linear Regime-Shift Tracking Benchmark (EKF vs. UKF vs. PF) | [README](../p02-nonlinear-regime-shift-filters/README.md) | [a.md](../p02-nonlinear-regime-shift-filters/a.md) | [Wiki index](../p02-nonlinear-regime-shift-filters/wiki/00-index.md) |
| Project 3: From-Scratch PyTorch TSMixer + Multivariate Ablation Suite | [README](../p03-scratch-pytorch-tsmixer/README.md) | [a.md](../p03-scratch-pytorch-tsmixer/a.md) | [Wiki index](../p03-scratch-pytorch-tsmixer/wiki/00-index.md) |
| Project 4: Hybrid Kalman + TSMixerx Forecasting API on Google Cloud | [README](../p04-hybrid-kalman-tsmixerx-gcp/README.md) | [a.md](../p04-hybrid-kalman-tsmixerx-gcp/a.md) | [Wiki index](../p04-hybrid-kalman-tsmixerx-gcp/wiki/00-index.md) |
| Project 5: Domain Tokenizer & Hybrid Embedding Retrieval Benchmark | [README](../p05-domain-tokenizer-retrieval-bench/README.md) | [a.md](../p05-domain-tokenizer-retrieval-bench/a.md) | [Wiki index](../p05-domain-tokenizer-retrieval-bench/wiki/00-index.md) |
| Project 6: LoRA Fine-Tuned Structured Information Extractor on Colab GPU | [README](../p06-lora-structured-extractor/README.md) | [a.md](../p06-lora-structured-extractor/a.md) | [Wiki index](../p06-lora-structured-extractor/wiki/00-index.md) |
| Project 7: Grounded Vertex AI RAG Pipeline with Automated Eval Harness | [README](../p07-grounded-vertex-ai-rag-evals/README.md) | [a.md](../p07-grounded-vertex-ai-rag-evals/a.md) | [Wiki index](../p07-grounded-vertex-ai-rag-evals/wiki/00-index.md) |
| Project 8: Poka-Yoke Forecasting MCP Server | [README](../p08-poka-yoke-forecasting-mcp/README.md) | [a.md](../p08-poka-yoke-forecasting-mcp/a.md) | [Wiki index](../p08-poka-yoke-forecasting-mcp/wiki/00-index.md) |
| Project 9: Dual-Framework Stateful Research Agent (LangGraph & Google ADK) | [README](../p09-stateful-multi-agent-langgraph-adk/README.md) | [a.md](../p09-stateful-multi-agent-langgraph-adk/a.md) | [Wiki index](../p09-stateful-multi-agent-langgraph-adk/wiki/00-index.md) |
| Project 10: Agent Telemetry, Guardrails & Regression Eval Suite | [README](../p10-agent-telemetry-guardrails-evals/README.md) | [a.md](../p10-agent-telemetry-guardrails-evals/a.md) | [Wiki index](../p10-agent-telemetry-guardrails-evals/wiki/00-index.md) |
| Project 11 (Capstone): Production Agentic Forecasting System on Vertex AI | [README](../p11-capstone-agentic-forecasting-system/README.md) | [a.md](../p11-capstone-agentic-forecasting-system/a.md) | [Wiki index](../p11-capstone-agentic-forecasting-system/wiki/00-index.md) |

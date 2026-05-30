# LLM4Rec Paper List

A curated paper list for the tutorial **"Navigating Large Language Models for Recommendation: From Architecture to Learning Paradigms and Deployment"** presented at SIGIR 2025.

**Tutorial Website:** https://generative-rec.github.io/tutorial-sigir25/

**Organizers:** Xinyu Lin, Keqin Bao, Jizhi Zhang, Sunhao Dai, Yang Zhang, Wenjie Wang, Fuli Feng, Xiangnan He, Tat-Seng Chua

---

## Table of Contents

- [Background: Development of LLMs](#-background-development-of-llms)
- [1. Model Architecture](#1-model-architecture)
  - [1.1 Item Tokenizer](#11-item-tokenizer)
  - [1.2 Memory Mechanisms](#12-memory-mechanisms)
- [2. Post-training for Accuracy](#2-post-training-for-accuracy)
  - [2.1 In-Context Learning (ICL)](#21-in-context-learning-icl)
  - [2.2 Task Alignment](#22-task-alignment)
  - [2.3 Collaborative Filtering (CF) Alignment](#23-collaborative-filtering-cf-alignment)
  - [2.4 Reasoning-enhanced Alignment](#24-reasoning-enhanced-alignment)
- [3. Post-training for Efficiency](#3-post-training-for-efficiency)
- [4. Post-training for Trustworthiness](#4-post-training-for-trustworthiness)
  - [4.1 Fairness](#41-fairness)
  - [4.2 Privacy & Unlearning](#42-privacy--unlearning)
  - [4.3 Safety](#43-safety)
  - [4.4 Explainability](#44-explainability)
- [5. Decoding for Recommendation](#5-decoding-for-recommendation)
- [6. Deployment](#6-deployment)
  - [6.1 LLM as Agent](#61-llm-as-agent)
  - [6.2 Multi-Agent Systems](#62-multi-agent-systems)
- [7. Open Problems](#7-open-problems)
  - [7.1 Heterogeneous User Modeling](#71-heterogeneous-user-modeling)
  - [7.2 Lifelong Modeling](#72-lifelong-modeling)
  - [7.3 Evaluation](#73-evaluation)
- [8. Future Directions](#8-future-directions)

---

## 📚 Background: Development of LLMs

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Attention is All You Need | Vaswani et al. | NeurIPS | 2017 | [PDF](https://arxiv.org/abs/1706.03762) |
| Language Models are Unsupervised Multitask Learners (GPT-2) | Radford et al. | OpenAI Blog | 2019 | [PDF](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) |
| Training language models to follow instructions with human feedback (InstructGPT) | Ouyang et al. | NeurIPS | 2022 | [PDF](https://arxiv.org/abs/2203.02155) |
| Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) | Rafailov et al. | NeurIPS | 2023 | [PDF](https://arxiv.org/abs/2305.18290) |
| Scaling Laws for Neural Language Models | Kaplan et al. | arXiv | 2020 | [PDF](https://arxiv.org/abs/2001.08361) |

---

## 1. Model Architecture

### 1.1 Item Tokenizer

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer | Sun et al. | CIKM | 2019 | [PDF](https://arxiv.org/abs/1904.06690) |
| How to Index Item IDs for Recommendation Foundation Models | Hua et al. | SIGIR-AP | 2023 | [PDF](https://arxiv.org/abs/2305.06569) |
| Text Is All You Need: Learning Language Representations for Sequential Recommendation (Recformer) | Li et al. | KDD | 2023 | [PDF](https://arxiv.org/abs/2305.13731) |
| A Bi-Step Grounding Paradigm for Large Language Models in Recommendation Systems (BIGRec) | Bao et al. | ACM TORS | 2024 | [PDF](https://arxiv.org/abs/2308.08434) |
| IDGenRec: LLM-RecSys Alignment with Textual ID Learning | Tan et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2403.19021) |
| Recommender Systems with Generative Retrieval (TIGER) | Rajput et al. | NeurIPS | 2023 | [PDF](https://arxiv.org/abs/2305.05065) |
| Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation (LC-Rec) | Zheng et al. | ICDE | 2024 | [PDF](https://arxiv.org/abs/2311.09049) |
| LETTER: Learnable Item Tokenization for Generative Recommendation | Wang et al. | CIKM | 2024 | [PDF](https://arxiv.org/abs/2405.07314) |
| A Multi-facet Paradigm to Bridge Large Language Model and Recommendation (TransRec) | Lin et al. | KDD | 2024 | [PDF](https://arxiv.org/abs/2310.06491) |
| Order-agnostic Identifier for Large Language Model-based Generative Recommendation (SETRec) | Lin et al. | SIGIR | 2025 | [PDF](https://arxiv.org/abs/2502.10833) |
| Generating Long Semantic IDs in Parallel for Recommendation (RPG) | Hou et al. | KDD | 2025 | [PDF](https://arxiv.org/abs/2506.05781) |

### 1.2 Memory Mechanisms

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| ReLLa: Retrieval-enhanced Large Language Models for Lifelong Sequential Behavior Comprehension in Recommendation | Li et al. | WWW | 2024 | [PDF](https://arxiv.org/abs/2308.11131) |
| LIBER: Lifelong User Behavior Modeling Based on Large Language Models | Zhu et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2411.14713) |
| Measuring What Makes You Unique: Difference-Aware User Modeling for Enhancing LLM Personalization | Qiu et al. | ACL Findings | 2025 | [PDF](https://arxiv.org/abs/2503.02450) |

---

## 2. Post-training for Accuracy

### 2.1 In-Context Learning (ICL)

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Uncovering ChatGPT's Capabilities in Recommender Systems | Dai et al. | RecSys | 2023 | [PDF](https://arxiv.org/abs/2305.02182) |
| Large Language Models are Zero-Shot Rankers for Recommender Systems (LLMRank) | Hou et al. | ECIR | 2024 | [PDF](https://arxiv.org/abs/2305.08845) |
| Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models (KAR) | Xi et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2306.10933) |
| Enhancing Recommender Systems with Large Language Model Reasoning Graphs (LLMRG) | Wang et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2308.10835) |

### 2.2 Task Alignment

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation | Bao et al. | RecSys | 2023 | [PDF](https://arxiv.org/abs/2305.00447) |
| A Bi-Step Grounding Paradigm for Large Language Models in Recommendation Systems (BIGRec) | Bao et al. | ACM TORS | 2024 | [PDF](https://arxiv.org/abs/2308.08434) |
| Recommendation as Instruction Following: A Large Language Model Empowered Recommendation Approach (InstructRec) | Zhang et al. | ACM TOIS | 2024 | [PDF](https://arxiv.org/abs/2305.07001) |
| A Multi-facet Paradigm to Bridge Large Language Model and Recommendation (TransRec) | Lin et al. | KDD | 2024 | [PDF](https://arxiv.org/abs/2310.06491) |
| Harnessing Large Language Models for Text-Rich Sequential Recommendation (TRSR) | Zheng et al. | WWW | 2024 | [PDF](https://arxiv.org/abs/2403.13325) |
| IGD: Token Decisiveness Modeling via Information Gain in LLMs for Personalized Recommendation | Lin et al. | arXiv | 2025 | [PDF](https://arxiv.org/abs/2506.13229) |
| Customizing In-context Learning for Dynamic Interest Adaption in LLM-based Recommendation (RecICL) | Bao et al. | ACL Findings | 2025 | [PDF](https://arxiv.org/abs/2410.23136) |

### 2.3 Collaborative Filtering (CF) Alignment

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| CoLLM: Integrating Collaborative Embeddings into Large Language Models for Recommendation | Zhang et al. | ACM TKDE | 2024 | [PDF](https://arxiv.org/abs/2310.19488) |
| Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation (LC-Rec) | Zheng et al. | ICDE | 2024 | [PDF](https://arxiv.org/abs/2311.09049) |
| Text-like Encoding of Collaborative Information in Large Language Models for Recommendation (BinLLM) | Zhang et al. | ACL | 2024 | [PDF](https://arxiv.org/abs/2406.03210) |
| CoRA: Collaborative Information Perception by Large Language Model's Weights for Recommendation | Liu et al. | AAAI | 2025 | [PDF](https://arxiv.org/abs/2408.10645) |
| LLaRA: Large Language-Recommendation Assistant | Liao et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2312.02445) |
| Large Language Model Can Interpret Latent Space of Sequential Recommender | Yang et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2310.20487) |

### 2.4 Reasoning-enhanced Alignment

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Leveraging LLM Reasoning Enhances Personalized Recommender Systems (RecSAVER) | Tsai et al. | ACL Findings | 2024 | [PDF](https://arxiv.org/abs/2408.00802) |
| Reason4Rec: Large Language Models for Recommendation with Deliberative User Preference Alignment | Fang et al. | arXiv | 2025 | [PDF](https://arxiv.org/abs/2502.02061) |
| R²ec: Towards Large Recommender Models with Reasoning | You et al. | arXiv | 2025 | [PDF](https://arxiv.org/abs/2505.16994) |
| Think Before Recommend: Unleashing the Latent Reasoning Power for Sequential Recommendation (ReaRec) | Tang et al. | arXiv | 2025 | [PDF](https://arxiv.org/abs/2503.22675) |
| Reinforced Latent Reasoning for LLM-based Recommendation (LatentR3) | Zhang et al. | arXiv | 2025 | [PDF](https://arxiv.org/abs/2505.19092) |

---

## 3. Post-training for Efficiency

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Data-efficient Fine-tuning for LLM-based Recommendation | Lin et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2401.17197) |
| Distillation Matters: Empowering Sequential Recommenders to Match the Performance of Large Language Model | Cui et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2405.00338) |
| SLMRec: Empowering Small Language Models for Sequential Recommendation | Xu et al. | ICLR | 2025 | [PDF](https://arxiv.org/abs/2405.17890) |
| Efficient Inference for Large Language Model-based Generative Recommendation | Lin et al. | ICLR | 2025 | [PDF](https://arxiv.org/abs/2410.05165) |
| EARN: Efficient Inference Acceleration for LLM-based Generative Recommendation by Register Tokens | Yang et al. | KDD | 2025 | [PDF](https://arxiv.org/abs/2507.00715) |

---

## 4. Post-training for Trustworthiness

### 4.1 Fairness

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Is ChatGPT Fair for Recommendation? Evaluating Fairness in Large Language Model Recommendation (FaiRLLM) | Zhang et al. | RecSys | 2023 | [PDF](https://arxiv.org/abs/2305.07609) |
| Do LLMs Implicitly Exhibit User Discrimination in Recommendation? An Empirical Study | Chen et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2311.07054) |
| Item-side Fairness of Large Language Model-based Recommendation System | Jiang et al. | WWW | 2024 | [PDF](https://arxiv.org/abs/2402.15215) |
| Understanding Biases in ChatGPT-based Recommender Systems: Provider Fairness, Temporal Stability, and Recency | Deldjoo | arXiv | 2024 | [PDF](https://arxiv.org/abs/2401.10545) |
| SPRec: Self-Play to Debias LLM-based Recommendations | Gao et al. | WWW | 2025 | [PDF](https://arxiv.org/abs/2412.09243) |
| Process-Supervised LLM Recommenders via Flow-guided Tuning (Flower) | Gao et al. | SIGIR | 2025 | [PDF](https://arxiv.org/abs/2503.07377) |

### 4.2 Privacy & Unlearning

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Exact and Efficient Unlearning for Large Language Model-based Recommendation | Hu et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2404.10327) |
| Towards Efficient and Effective Unlearning of Large Language Models for Recommendation (E2URec) | Wang et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2403.03536) |
| LLM-based Federated Recommendation | Zhao et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2402.09959) |

### 4.3 Safety

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Stealthy Attack on Large Language Model based Recommendation | Zhang et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2402.14836) |

### 4.4 Explainability

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| RecExplainer: Aligning Large Language Models for Recommendation Model Interpretability | Lei et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2311.10947) |

---

## 5. Decoding for Recommendation

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Decoding Matters: Addressing Amplification Bias and Homogeneity Issue for LLM-based Recommendation | Bao et al. | EMNLP | 2024 | [PDF](https://arxiv.org/abs/2406.14900) |
| Order-agnostic Identifier for Large Language Model-based Generative Recommendation (SETRec) | Lin et al. | SIGIR | 2025 | [PDF](https://arxiv.org/abs/2502.10833) |
| Generating Long Semantic IDs in Parallel for Recommendation (RPG) | Hou et al. | KDD | 2025 | [PDF](https://arxiv.org/abs/2506.05781) |
| Inductive Generative Recommendation via Retrieval-based Speculation (SpecGR) | Ding et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2410.02939) |

---

## 6. Deployment

### 6.1 LLM as Agent

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| User Behavior Simulation with Large Language Model based Agents (RecAgent) | Wang et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2306.02552) |
| On Generative Agents in Recommendation (Agent4Rec) | Zhang et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2310.10108) |
| Reinforcement Learning-based Recommender Systems with Large Language Models for State Reward and Action Modeling | Wang et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2403.16948) |
| RecMind: Large Language Model Powered Agent For Recommendation | Wang et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2308.14296) |
| Recommender AI Agent: Integrating Large Language Models for Interactive Recommendations (InteRecAgent) | Huang et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2308.16505) |
| Let Me Do It For You: Towards LLM Empowered Recommendation via Tool Learning (ToolRec) | Wang et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2405.15114) |
| AgentCF: Collaborative Learning with Autonomous Language Agents for Recommender Systems | Zhang et al. | WWW | 2024 | [PDF](https://arxiv.org/abs/2310.09233) |
| Large Language Models are Learnable Planners for Long-Term Recommendation (BiLLP) | Shi et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2403.00843) |
| Proactive Recommendation with Iterative Preference Guidance | Bi et al. | WWW | 2024 | [PDF](https://arxiv.org/abs/2403.07571) |
| Tunable LLM-based Proactive Recommendation Agent (T-PRA) | Wang et al. | ACL | 2025 | PDF |

### 6.2 Multi-Agent Systems

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| A Multi-Agent Conversational Recommender System | Fang et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2402.01135) |
| Multi-Agent Collaboration Framework for Recommender Systems | Wang et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2402.15235) |

---

## 7. Open Problems

### 7.1 Heterogeneous User Modeling

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Heterogeneous User Modeling for LLM-based Recommendation | Bao et al. | RecSys | 2025 | [PDF](https://arxiv.org/abs/2507.04626) |

### 7.2 Lifelong Modeling

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Practice on Long Sequential User Behavior Modeling for Click-Through Rate Prediction | Pi et al. | KDD | 2019 | [PDF](https://arxiv.org/abs/1905.09248) |
| ReLLa: Retrieval-enhanced Large Language Models for Lifelong Sequential Behavior Comprehension in Recommendation | Li et al. | WWW | 2024 | [PDF](https://arxiv.org/abs/2308.11131) |
| Preliminary Study on Incremental Learning for Large Language Model-based Recommender Systems | Shi et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2312.15599) |

### 7.3 Evaluation

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Rethinking the Evaluation for Conversational Recommendation in the Era of Large Language Models | Wang et al. | EMNLP | 2023 | [PDF](https://arxiv.org/abs/2305.13112) |
| OpenP5: An Open-Source Platform for Developing, Training, and Evaluating LLM-based Recommender Systems | Xu et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2306.11134) |
| Large Language Models as Evaluators for Recommendation Explanations | Zhang et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2406.03248) |

---

## 8. Future Directions

| Title | Authors | Venue | Year | PDF |
|-------|---------|-------|------|-----|
| Generative Recommendation: Towards Next-generation Recommender Paradigm | Wang et al. | arXiv | 2023 | [PDF](https://arxiv.org/abs/2304.03516) |
| Diffusion Models for Generative Outfit Recommendation | Xu et al. | SIGIR | 2024 | [PDF](https://arxiv.org/abs/2402.17279) |
| Prospect Personalized Recommendation on Large Language Model-based Agent Platform (Rec4Agentverse) | Zhang et al. | arXiv | 2024 | [PDF](https://arxiv.org/abs/2402.18240) |
| OneRec Technical Report | Kuaishou OneRec Team | arXiv | 2025 | [PDF](https://arxiv.org/abs/2506.13695) |

---

## Citation

If you find this paper list helpful, please consider citing our tutorial:

```
@inproceedings{lin2025llm4rec,
  title={Navigating Large Language Models for Recommendation: From Architecture to Learning Paradigms and Deployment},
  author={Lin, Xinyu and Bao, Keqin and Zhang, Jizhi and Dai, Sunhao and Zhang, Yang and Wang, Wenjie and Feng, Fuli and He, Xiangnan},
  booktitle={Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year={2025}
}
```

---

> **Note:** This list is organized according to the structure of the SIGIR 2025 tutorial. Papers marked as `arXiv` may have been published at venues after the tutorial date.

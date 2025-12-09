# 🔪 Concept-Siever: Towards Controllable Erasure of Concepts from Diffusion Models without Side-effect

[![Project Status: Active](https://img.shields.io/badge/Status-Active-brightgreen)](https://github.com/rupaiyabhaiya/Concept-Siever-Code)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) 
[![Python 3.11.8](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)

## 📝 Abstract

This repository contains the official code implementation for **Concept-Siever**, an end-to-end framework designed for **targeted concept removal within pre-trained text-to-image diffusion models**.

While large-scale pretraining drives the success of modern diffusion models, the necessity of forgetting specific concepts (for regulatory or copyright compliance) remains a critical challenge. Existing forgetting approaches often fail to preserve generation quality or require extensive domain expertise. Concept-Siever alleviates these issues by providing an accurate, side-effect-free, and controllable forgetting mechanism.

### The Foundation of Concept-Siever Rests on Two Key Innovations:

1.  **Automatic Paired Dataset Generation:**
    We introduce an automatic technique to create a paired dataset of the target concept and its negations by utilizing the diffusion model’s **latent space**. A key property of these pairs is that they differ **only in the target concept**, enabling forgetting with **minimal side effects** and **without requiring domain expertise**.

2.  **Concept Sieve Localization:**
    We present **Concept Sieve**, a novel localization method for identifying and isolating the specific model components most responsible for encoding the target concept. By **retraining only these localized components** on our paired dataset, Concept-Siever accurately removes the concept with **negligible side-effects, preserving neighboring and unrelated concepts**.

### Key Advantages:

* **Minimal Side Effects:** Achieved through the use of carefully constructed concept/negation pairs.
* **Domain Agnostic:** Requires no expert knowledge to identify the forgetting data.
* **Fine-Grained Control:** Concept Sieve provides **fine-grained control over the forgetting strength at inference time**, catering to diverse deployment needs without any need for finetuning.

## 🏆 State-of-the-Art Performance

Concept-Siever reports **state-of-the-art performance** on the **I2P benchmark**, surpassing previous domain-agnostic methods by **over [Insert the percentage value here]** while showing superior structure preservation.

## 🛠️ Getting Started

To replicate our results, follow the steps below. We assume you have a pre-trained text-to-image diffusion model available (e.g., Stable Diffusion 1.5).

### Prerequisites

* Python 3.11.8
* A pre-trained text-to-image diffusion model checkpoint.

## Installation
### Clone the repository and install the dependencies:

```Bash

git clone [https://github.com/rupaiyabhaiya/Concept-Siever-Code.git](https://github.com/rupaiyabhaiya/Concept-Siever-Code.git)
cd Concept-Siever-Code

# Install required packages (e.g., PyTorch, Transformers, Diffusers)
pip install -r requirements.txt
```

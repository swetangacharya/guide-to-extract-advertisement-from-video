---
layout: default
title: "Extract Advert"
description: "Extracting Advertisement Details from full episode video using Hugging face Qwen"
---

# Project Overview

Provide a brief introduction explaining the problem your code solves, the dataset used, and the final goal of this notebook. 

[![Open In Colab](https://google.com)](https://google.com)

> **Note:** Click the badge above to run the interactive version of this code directly in Google Colab.

---

## Table of Contents
* [1. Environment Setup](#1-environment-setup)
* [2. Data Loading & Preprocessing](#2-data-loading--preprocessing)
* [3. Core Model / Pipeline Execution](#3-core-model--pipeline-execution)
* [4. Results & Visualizations](#4-results--visualizations)
* [5. Key Takeaways](#5-key-takeaways)


## 1. Environment Setup
  you need to install
  -> **transformers>=4.49.0**: HuggingFace(HF) transformer library for loading various models.   
  -> **qwen-vl-utils**:  Qwen's Python helper library for image and video preprocessing with vision-language models. we're going to use Qwen2VLForConditionalGeneration and AutoProcessor for multimodal data.  we are using "Qwen/Qwen2.5-VL-7B-Instruct" model. for more info about it, visit https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct  
  
  -> **accelerate**: To run or fine-tune Qwen models (including Qwen-v1 / Qwen-VL and newer vision-language versions) using Hugging Face accelerate and qwen-vl-utils, you combine accelerate for multi-GPU device mapping or distributed training with qwen-vl-utils for preprocessing image and video inputs.   
  
  -> **bitsandbytes>=0.46.1**- A PyTorch‑compatible library that provides 8‑bit and 4‑bit quantization and memory‑efficient optimizers, enabling large language models to run and train with dramatically reduced GPU memory usage.   
   -> **scenedetect[opencv]** PySceneDetect identifies scene boundaries (fast cuts, fades, or other transitions) in a video and can:
    * Detect scene changes using multiple algorithms (Adaptive, Content, Threshold, Histogram, Perceptual Hash)
    * Split videos automatically at detected cuts using ffmpeg or mkvmerge  
    * Export scene lists, still frames, HTML reports, EDL, XML, and other formats  
    * Analyze video datasets (e.g., average shot length) 

  

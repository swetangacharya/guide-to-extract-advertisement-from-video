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


  **Impementation Logic**
  - sometimes the response from LLM are not consistent. for ex. sometimes it returns number in string. To make the response compatible with our retuirement we use pydantic schema and instruct LLM Model to strictly follow the schema in response.
- As we are extracting info only about Advertisement from the entire episode video. we tell LLM the list of channel names to exclude wihen it prepares json object.

- now we will extract the pts from the I frames using ffprobe command of ffmpeg
- now we use another ffmpeg command that 1.Finds audio silence dips via FFmpeg. 2. Inside each silence dip, finds the EXACT frame where an instant visual cut occurs. 3. Splits the video into exact frame-accurate segments.

- once the segments are ready, the get the 4 frames or these four percentages (0.10, 0.35, 0.65, 0.90) are chosen deliberately to capture the full narrative arc of a TV segment in just 4 images without hitting transition artifacts:
- now using these selected 4 frames from each segment boundary
   - for ex. {'seg_id': 3, 'start_frame': 1217, 'end_frame': 2216, 'start_pts_90khz': 4381200, 'start_pts_time': 48.68, 'end_pts_90khz': 7977600, 'end_pts_time': 88.64, 'duration': 40.0}

for 'start_frame': 1217, 'end_frame': 2216 below line will give you 
```python
>>> sf,ef=1217,2216
>>> sample_indices = [sf + int((ef - sf) * r) for r in [0.10, 0.35, 0.65, 0.90]]
>>> sample_indices
[1316, 1566, 1866, 2116]
```
-  pass these 4 frames to Qwen with prompt. it classifies the images with brand, product, summary, etc., between start and end frame. if Qwen is not able to detect the brand and/or product, we'll try to detect from the summary.
-  we will drop element from json if category is not Advertisement and merge elements if there are consecutive advertisement of similar brand or product and/or their duration is less than 5 seconds.  Drop all that are not belongs to advertisement category.
```python
!pip install -U "transformers>=4.49.0"
!pip install -q qwen-vl-utils accelerate
!pip install -U bitsandbytes>=0.46.1
!pip install -q "scenedetect[opencv]"
```

```python
#-------- Cell 2--------------
import gc
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

# Clear any cached memory first
gc.collect()
torch.cuda.empty_cache()

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# Force entire 4-bit model (~5.8 GB) strictly onto GPU 0
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map={"": 0},
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)

processor = AutoProcessor.from_pretrained(model_id)
print(f"Model loaded! VRAM used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")


```


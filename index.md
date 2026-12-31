---
layout: default
title: "Extracting Advert details from episode"
description: "Extracting Advertisement Details from full episode video using Hugging Face Qwen Model"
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
## 2. Data Loading & Preprocessing

```python
#-------- Cell 2--------------
import gc
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

#--Clear any cached memory first--
gc.collect()
torch.cuda.empty_cache()

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

#--Force entire 4-bit model (~5.8 GB) strictly onto GPU 0--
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

```python
#--- PYDANTIC schema cell 3---------
import json
import re
from typing import Literal, Optional
import cv2
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
import torch

# ==========================================
# 1. UPDATED PYDANTIC SCHEMA (3 CATEGORIES)
# ==========================================
class QwenSegmentClassification(BaseModel):
  """Schema enforced on Qwen2.5-VL's JSON output."""

  type: Literal["episode", "channel_promo", "advertisement"] = Field(
      description=(
          "'episode' if main TV show content (even with a corner channel"
          " logo); 'channel_promo' if a TV network bumper, ident, or promo for"
          " another show on the same channel (e.g. Nickelodeon); 'advertisement'"
          " ONLY if a paid third-party commercial product or service."
      )
  )
  brand: Optional[str] = Field(
      default=None,
      description=(
          "The third-party commercial brand advertised (MUST be null if"
          " 'episode' or 'channel_promo', and NEVER the TV channel name like"
          " Nickelodeon)."
      ),
  )
  product: Optional[str] = Field(
      default=None,
      description=(
          "The specific commercial product or service advertised (null if not"
          " 'advertisement')."
      ),
  )
  summary: Optional[str] = Field(
      default=None,
      description=(
          "A concise 1-sentence summary of the segment (null if 'episode')."
      ),
  )
#QWEN_SCHEMA_STR = json.dumps(QwenSegmentClassification.model_json_schema(), indent=2)


# Common TV channels/networks to exclude if ever mislabeled as a commercial brand
CHANNEL_NETWORK_BLOCKLIST = {"nickelodeon","nick","nick jr","nicktoons","cartoon network","disney channel",
    "disney junior", "cbbc", "cbeebies", "itv", "itv1", "itv2", "itv3", "itv4", "channel 4", "e4", "more4", 
    "channel 5", "milkshake","sky", "sky one", "sky kids","bbc","bbc one","bbc two",
}

def is_broadcast_channel(brand: str) -> bool:
  if not brand:
    return False
  norm = re.sub(r"[^a-z0-9\s]", "", brand.lower()).strip()
  return norm in CHANNEL_NETWORK_BLOCKLIST


class ExtractedAdvertisement(BaseModel):
  """Final validated schema for the exported JSON file."""

  brand: str
  product: str
  summary: str
  duration_sec: float
  start_frame: int
  start_pts_90khz: int
  start_pts_time: float
  end_frame: int
  end_pts_90khz: int
  end_pts_time: float


# Generate JSON schema string to inject into the prompt
QWEN_SCHEMA_STR = json.dumps(QwenSegmentClassification.model_json_schema(), indent=2)
```

```python
#--- new cell 3 to remove overlap of pts merge cell if it is less than 5 seconds--------
# with pydantic

import gc
import json
import re
import subprocess
import cv2
import numpy as np
from PIL import Image
import torch
from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError

VIDEO_PATH = VIDEO_PATH1  # <-- Set your MP4 filename

### 1. This function extract the PTS information of the 'I' frame from the stream. this is what output looks like.
```python
>>> output[0:4]
[{'frame_idx': 0, 'pts_time': 0.0, 'pts_90khz': 0, 'is_keyframe': True}, {'frame_idx': 1, 'pts_time': 0.04, 'pts_90khz': 3600, 'is_keyframe': False}, {'frame_idx': 2, 'pts_time': 0.08, 'pts_90khz': 7200, 'is_keyframe': False}, {'frame_idx': 3, 'pts_time': 0.12, 'pts_90khz': 10800, 'is_keyframe': False}]

'''

def get_frame_pts_map(video_path):
  cmd = [ "ffprobe","-v", "error","-select_streams","v:0","-show_entries","frame=pts,pts_time,pict_type","-of","json",video_path,]
  result = subprocess.run(cmd, capture_output=True, text=True, check=True)
  frames = json.loads(result.stdout).get("frames", [])
  return [
      {
          "frame_idx": idx,
          "pts_time": float(f["pts_time"]),
          "pts_90khz": round(float(f["pts_time"]) * 90000),
          "is_keyframe": f.get("pict_type") == "I",
      }
      for idx, f in enumerate(frames)
      if "pts_time" in f
  ]
```

### 2. This function finds the silences in the video file. ffmepg will detect the silence with given noise_db level and min_silence duration.

### 3. Finding exact audio-silence + instant-cut boundaries... below are the output of them at various stages.
**silences are** =  [(7.38558, 7.53221), (9.15071, 9.32221), (9.885, 10.0408), (10.1725, 10.3705), (10.4148, 10.5674), (12.5035, 12.7276), (28.6046, 28.7334), (48.6901, 49.192), (88.0888, 89.1884), ...]

**cut frames are** = [0, 185, 717, 1217, 2217, 2967, 3467, 4217, 4365, 4462, 4578, 4804, 4967, 5042, 5592, 5717, 5842, 6549, 6729]

**segments are**   
[{'seg_id': 0, 'start_frame': 0, 'end_frame': 184, 'start_pts_90khz': 0, 'start_pts_time': 0.0, 'end_pts_90khz': 662400, 'end_pts_time': 7.36, 'duration': 7.4},   

{'seg_id': 1, 'start_frame': 185, 'end_frame': 716, 'start_pts_90khz': 666000, 'start_pts_time': 7.4, 'end_pts_90khz': 2577600, 'end_pts_time': 28.64, 'duration': 21.2},  
 
{'seg_id': 2, 'start_frame': 717, 'end_frame': 1216, 'start_pts_90khz': 2581200, 'start_pts_time': 28.68, 'end_pts_90khz': 4377600, 'end_pts_time': 48.64, 'duration': 20.0},  

{'seg_id': 3, 'start_frame': 1217, 'end_frame': 2216, 'start_pts_90khz': 4381200, 'start_pts_time': 48.68, 'end_pts_90khz': 7977600, 'end_pts_time': 88.64, 'duration': 40.0},



```python
def find_silence_cut_boundaries(
    video_path, pts_map, noise_db="-45dB", min_silence=0.12, min_seg_sec=2.0
):
  """1. Finds audio silence dips via FFmpeg.

    2. Inside each silence dip, finds the EXACT frame where an instant visual
    cut occurs.
    3. Splits the video into exact frame-accurate segments.
    """
  cmd = [
      "ffmpeg",
      "-i",
      video_path,
      "-af",
      f"silencedetect=n={noise_db}:d={min_silence}",
      "-f",
      "null",
      "-",
  ]
  output = subprocess.run(cmd, capture_output=True, text=True).stderr
  starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", output)]
  ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", output)]

  silences = []
  for i, s in enumerate(starts):
    e = ends[i] if i < len(ends) else s + min_silence
    silences.append((s, e))

  cap = cv2.VideoCapture(video_path)
  cut_frames = [0]

  for s_start, s_end in silences:
    # Search tightly around the silence window (+/- 0.2s) for the instant visual cut
    win_start = max(0.0, s_start - 0.2)
    win_end = min(pts_map[-1]["pts_time"], s_end + 0.2)
    cand_frames = [f["frame_idx"] for f in pts_map if win_start <= f["pts_time"] <= win_end]

    if len(cand_frames) < 2:
      continue

    best_f = None
    best_diff = -1.0
    prev_gray = None

    for f_idx in range(max(0, cand_frames[0] - 1), min(len(pts_map), cand_frames[-1] + 2)):
      cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
      ret, frame = cap.read()
      if not ret:
        break
      gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)  # imp
      if prev_gray is not None:
        diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
        if diff > best_diff:
          best_diff = diff
          best_f = f_idx  # f_idx is the FIRST frame after the cut
      prev_gray = gray

    # Only keep cuts that have a genuine visual jump and aren't too close to the last cut
    if best_f is not None and best_diff > 5.0:
      if (pts_map[best_f]["pts_time"] - pts_map[cut_frames[-1]]["pts_time"]>= min_seg_sec):
        cut_frames.append(best_f)

  print('silences is ', silences)  #--------print-------
  print('cut frames are', cut_frames)
  cap.release()
```

## 3. Core Model / Pipeline Execution
```python
# ==========================================
# 2. QWEN CLASSIFICATION WITH PYDANTIC PROMPT
# ==========================================
### 3. Classifying each complete segment with Qwen2.5-VL with pydantic schema...
#Seg 0 (0.00s -> 7.36s): EPISODE - None  
#Seg 1 (7.40s -> 28.64s): ADVERTISEMENT - Nicktoons  
#Seg 2 (28.68s -> 48.64s): ADVERTISEMENT - Nicktoons  
#Seg 3 (48.68s -> 88.64s): ADVERTISEMENT - Sky  
#Seg 4 (88.68s -> 118.64s): ADVERTISEMENT - vertbaudet.co.uk 

#results are =  [{'seg_id': 0, 'start_frame': 0, 'end_frame': 184, 'start_pts_90khz': 0, 'start_pts_time': 0.0, 'end_pts_90khz': 662400, 'end_pts_time': 7.36, 'duration': 7.4, 'type': 'episode', 'brand': None, 'product': None, 'summary': None},  
 {'seg_id': 1, 'start_frame': 185, 'end_frame': 716, 'start_pts_90khz': 666000, 'start_pts_time': 7.4, 'end_pts_90khz': 2577600, 'end_pts_time': 28.64, 'duration': 21.2, 'type': 'advertisement', 'brand': 'Nicktoons', 'product': 'Power Rangers Super Samurai', 'summary': 'Advertisement promoting Power Rangers Super Samurai airing on Nicktoons.'},  
 {'seg_id': 2, 'start_frame': 717, 'end_frame': 1216, 'start_pts_90khz': 2581200, 'start_pts_time': 28.68, 'end_pts_90khz': 4377600, 'end_pts_time': 48.64, 'duration': 20.0, 'type': 'advertisement', 'brand': 'Nicktoons', 'product': 'New episodes', 'summary': 'Promoting new content airing on Tuesday.'},  
 {'seg_id': 3, 'start_frame': 1217, 'end_frame': 2216, 'start_pts_90khz': 4381200, 'start_pts_time': 48.68, 'end_pts_90khz': 7977600, 'end_pts_time': 88.64, 'duration': 40.0, 'type': 'advertisement', 'brand': 'Sky', 'product': 'Broadband Unlimited', 'summary': "Advertisement promoting Sky's broadband unlimited offer with free service for six months."}
# ==========================================

def classify_segments_with_pydantic(video_path, segments):
  cap = cv2.VideoCapture(video_path)
  results = []

  for seg in segments:
    sf, ef = seg["start_frame"], seg["end_frame"]
    sample_indices = [sf + int((ef - sf) * r) for r in [0.10, 0.35, 0.65, 0.90]]


    imgs = []
    for f_idx in sample_indices:
      cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
      ret, frame = cap.read()
      if ret:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imgs.append(Image.fromarray(rgb).resize((448, 252)))

    prompt = (
        f"These 4 frames are from a single continuous {seg['duration']}s"
        " segment in a TV broadcast.\nClassify this segment into one of three"
        " types:\n1. 'episode': Part of the main TV show/cartoon. NOTE: A"
        " persistent TV channel logo/watermark in the corner (like Nickelodeon,"
        " ITV, Disney) does NOT make it an advertisement.\n2. 'channel_promo':"
        " A TV channel ident, bumper ('We'll be right back' / 'Up next'), or"
        " trailer for a show on the same TV network (like Nickelodeon).\n3."
        " 'advertisement': A paid third-party commercial for a consumer"
        " product, toy, food, retailer, or service (look at frames 3 and 4 for"
        " product packaging, prices, or commercial URLs).\n\nCRITICAL: Never"
        " list the TV broadcaster/channel name (e.g., Nickelodeon) as a"
        " commercial 'brand'.\n\nOutput ONLY a valid JSON object matching this"
        f" schema:\n{QWEN_SCHEMA_STR}"
    )

    content = [{"type": "image", "image": img} for img in imgs]
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=imgs, padding=True, return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
      generated_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)

    out_text = processor.batch_decode([generated_ids[0][len(inputs.input_ids[0]) :]], skip_special_tokens=True)[0]

    del inputs, generated_ids
    torch.cuda.empty_cache()

    match = re.search(r"\{.*\}", out_text, re.DOTALL)
    try:
      if not match:
        raise ValueError("No JSON object found")
      validated = QwenSegmentClassification.model_validate_json(match.group())
    except (ValidationError, ValueError) as e:
      print(f"Schema fallback on Seg {seg['seg_id']}: {e}")
      validated = QwenSegmentClassification(type="episode")

    # Safety override: if model still flagged a TV channel as an ad, downgrade it to channel_promo
    if validated.type == "advertisement" and is_broadcast_channel(
        validated.brand
    ):
      validated.type = "channel_promo"

    seg_result = {**seg, **validated.model_dump()}
    results.append(seg_result)
    print(
        f"Seg {seg['seg_id']} ({seg['start_pts_time']:.2f}s ->"
        f" {seg['end_pts_time']:.2f}s): {validated.type.upper()} -"
        f" {validated.brand}"
    )

  cap.release()
  return results

```


```python
def extract_brand_product_fallback(brand, product, summary):
  """If brand or product is missing/Unknown, infer it from the summary text."""
  clean_brand = (
      brand if brand and str(brand).lower() not in ["unknown", "null", "none"] else None
  )
  clean_product = (
      product
      if product and str(product).lower() not in ["unknown", "null", "none"]
      else None
  )

  if (not clean_brand or not clean_product) and summary:
    # Look for "Advertisement for <Brand/Product> ..." or capitalized proper nouns
    for_match = re.search(
        r"(?:for|by|from|promoting|featuring)\s+([A-Z][A-Za-z0-9&'\-]+(?:\s+[A-Z][A-Za-z0-9&'\-]+){0,2})",
        summary,
    )
    if for_match:
      extracted = for_match.group(1).strip()
      if not clean_brand:
        clean_brand = extracted
      if not clean_product:
        clean_product = extracted
    else:
      # Fallback to first capitalized multi-word or single proper noun (excluding common sentence starters)
      ignore_words = {
          "Advertisement",
          "Commercial",
          "Promo",
          "The",
          "A",
          "An",
          "This",
          "People",
          "Two",
      }
      caps = [
          w
          for w in re.findall(r"\b[A-Z][a-zA-Z0-9&'\-]+\b", summary)
          if w not in ignore_words
      ]
      if caps:
        if not clean_brand:
          clean_brand = caps[0]
        if not clean_product:
          clean_product = " ".join(caps[:2])

  return clean_brand or "Unknown", clean_product or "Unknown"


# ===================================================
# newly added to merge the same brandname if it is continuous
# =====================================================
def normalize_brand_name(brand: str) -> str:
  """Normalizes brand names so 'Gladstone Brookes' and 'Gladstone Brookes Ltd' match."""
  if not brand:
    return "unknown"
  b = brand.lower().strip()
  # Remove common corporate suffixes and punctuation
  b = re.sub(
      r"\b(ltd|limited|plc|inc|corp|co|uk|group|company)\b\.?", "", b
  )
  b = re.sub(r"[^a-z0-9\s]", "", b)
  return re.sub(r"\s+", " ", b).strip()

def is_standard_ad_duration(dur_sec: float, tolerance: float = 0.08) -> bool:
  """Returns True if duration is an exact multiple of 5 seconds (5, 10, 15, 20, 25, 30, 45, 60)."""
  if dur_sec < 4.9:
    return False
  remainder = dur_sec % 5.0
  return remainder <= tolerance or abs(5.0 - remainder) <= tolerance
```
## 4. Results & Visualizations
```python
# ==========================================
# 3. VALIDATE & EXPORT FINAL ADS
# ==========================================
# ---------This is how it looks in the final json-----------
# {
    "brand": "vertbaudet.co.uk",
    "product": "Childrenswear",
    "summary": "Advertisement showcasing childrenswear products with prices displayed.",
    "duration_sec": 30.0,
    "start_frame": 2217,
    "start_pts_90khz": 7981200,
    "start_pts_time": 88.68,
    "end_frame": 2966,
    "end_pts_90khz": 10677600,
    "end_pts_time": 118.64
  },
  {
    "brand": "Bosch",
    "product": "Bosch Aquastar Dishwasher",
    "summary": "An advertisement showcasing the efficiency and cost savings of using a Bosch Aquastar Dishwasher.",
    "duration_sec": 20.0,
    "start_frame": 2967,
    "start_pts_90khz": 10681200,
    "start_pts_time": 118.68,
    "end_frame": 3466,
    "end_pts_90khz": 12477600,
    "end_pts_time": 138.64
  },
 #=======================================



def build_final_ads_pydantic(classified_segments, min_ad_duration=5.0, fps=25.0) -> list[ExtractedAdvertisement]:
  """Merges adjacent ad segments when:

    1. They share the same normalized brand (e.g. 'Gladstone Brookes' +
    'Gladstone Brookes Ltd'), OR
    2. Current segment has a fractional (non-5s-multiple) duration (like 5.92s,
    3.88s, 13.68s, 6.52s)
       and merging with subsequent adjacent segments reaches an exact multiple of
       5 seconds (e.g., 30.0s).
    """
  raw_ads = [
      s for s in classified_segments if s.get("type") == "advertisement"
  ]

  for ad in raw_ads:
    b, p = extract_brand_product_fallback(ad.get("brand"), ad.get("product"), ad.get("summary"))

    ad["brand"] = b
    ad["product"] = p
    ad["norm_brand"] = normalize_brand_name(b)
    ad["exact_duration"] = round((ad["end_frame"] - ad["start_frame"] + 1) / fps, 2)


  validated_ads: list[ExtractedAdvertisement] = []
  i = 0

  while i < len(raw_ads):
    group = [raw_ads[i]]
    j = i + 1

    while j < len(raw_ads):
      prev_seg = group[-1]
      curr_seg = raw_ads[j]

      # Must be immediately adjacent in the stream
      is_adjacent = (curr_seg["start_frame"] - prev_seg["end_frame"]) <= 2
      if not is_adjacent:
        break

      group_dur = round(
          (prev_seg["end_frame"] - group[0]["start_frame"] + 1) / fps, 2
      )
      combined_dur = round(
          (curr_seg["end_frame"] - group[0]["start_frame"] + 1) / fps, 2
      )

      # Identify known brands in the current group
      known_brands = {
          g["norm_brand"] for g in group if g["norm_brand"] != "unknown"
      }
      curr_brand = curr_seg["norm_brand"]

      same_brand = (curr_brand != "unknown") and (curr_brand in known_brands)
      unknown_fragment = (curr_brand == "unknown") or (len(known_brands) == 0)

      # Condition A: Same brand (always merge, e.g., Gladstone Brookes across 4 cuts -> 30.0s)
      if same_brand:
        group.append(curr_seg)
        j += 1
        continue

      # Condition B: Current group has a fractional/non-5s duration (e.g., 5.92s + 3.88s)
      # and merging brings it to a valid 5s multiple without crossing into a different known brand's standalone ad
      if not is_standard_ad_duration(group_dur):
        if unknown_fragment or (
            not is_standard_ad_duration(curr_seg["exact_duration"])
            and is_standard_ad_duration(combined_dur)
        ):
          group.append(curr_seg)
          j += 1
          # Stop once we hit an exact 5s multiple unless the next segment is the exact same brand
          if is_standard_ad_duration(combined_dur):
            if j < len(raw_ads) and raw_ads[j]["norm_brand"] in known_brands:
              continue
            break
          continue

      break

    # Pick the best metadata from the longest segment with a known brand in the group
    valid_named = [g for g in group if g["brand"] != "Unknown"]
    best_seg = max(
        valid_named if valid_named else group,
        key=lambda x: x["exact_duration"],
    )

    total_dur = round(
        (group[-1]["end_frame"] - group[0]["start_frame"] + 1) / fps, 2
    )

    validated_ads.append(
        ExtractedAdvertisement(
            brand=best_seg["brand"],
            product=best_seg["product"],
            summary=best_seg.get("summary") or "",
            duration_sec=total_dur,
            start_frame=group[0]["start_frame"],
            start_pts_90khz=group[0]["start_pts_90khz"],
            start_pts_time=group[0]["start_pts_time"],
            end_frame=group[-1]["end_frame"],
            end_pts_90khz=group[-1]["end_pts_90khz"],
            end_pts_time=group[-1]["end_pts_time"],
        )
    )
    i = j
  print('validated adverts', validated_ads)
  return validated_ads

```

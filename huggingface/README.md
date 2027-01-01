---
license: cc-by-nc-4.0
language:
- ur
pipeline_tag: automatic-speech-recognition
library_name: onnx
tags:
- automatic-speech-recognition
- speech
- urdu
- conformer
- ctc
- onnx
- on-device
- distillation
datasets:
- ASLP-lab/UrduSpeech
metrics:
- wer
- cer
model-index:
- name: Tiny Urdu ASR
  results:
  - task:
      type: automatic-speech-recognition
      name: Speech Recognition
    dataset:
      type: urdu-asr/csalt-voice
      name: CSaLT-Voice
    metrics:
    - type: wer
      value: 24.4
      name: WER (with language model)
---

# Tiny Urdu ASR

A very small Urdu speech-to-text model for everyday speech: **4.48M parameters**, runs on a normal CPU, no GPU needed. Built by [UnityAlgo](https://unityalgo.com).

It is a Conformer-CTC network that writes Urdu letters, plus an optional small word 3-gram language model that helps choose likely words.

## Results

Word error rate (WER) is the percentage of words a model gets wrong. Lower is better.

**CSaLT-Voice**, 471 recordings of everyday Urdu conversation, never used for training or tuning:

| Model | Parameters | WER |
|---|---|---|
| Whisper-tiny, tuned for Urdu | 39M | 60.5% |
| Whisper-small, tuned for Urdu | 244M | 31.3% |
| Whisper-medium, tuned for Urdu | 769M | 27.2% |
| **Tiny Urdu ASR + language model** | **4.48M + LM** | **24.4%** |
| Whisper-large-v3 | 1,550M | 16.3% |

All rows were scored with the same text clean-up. The Whisper outputs are the ones published with [WER We Stand](https://arxiv.org/abs/2409.11252) and use no added language model. Tiny Urdu ASR uses its small language model.

**All test sets,** with the language model:

| Test set | WER | CER |
|---|---|---|
| CSaLT-Voice (conversation) | 24.4% | 13.0% |
| UrduSpeech benchmark, 300 clips | 26.4% | 14.4% |
| FLEURS Urdu (formal, read) | 35.8% | 14.8% |
| Common Voice 22 Urdu | 34.6% | 14.2% |

CER is the character error rate, counted without spaces.

These scores were measured with the original PyTorch model and a slightly larger setup of the same language model (beam width 64). The files here use a beam width of 16 to run faster. On 239 clips (200 from FLEURS, 39 from UrduSpeech), they scored within 0.6 WER points of the original.

## Use it

```bash
pip install -U huggingface_hub
hf download zafar205/tiny-urdu-asr --local-dir tiny-urdu-asr
cd tiny-urdu-asr
pip install -r requirements.txt
python tiny_urdu_asr.py sample.wav
```

```python
from tiny_urdu_asr import TinyUrduASR

asr = TinyUrduASR(".")
print(asr.transcribe("audio.wav"))
```

Audio is converted to 16 kHz mono for you, and long recordings are cut at quiet points. This is a custom model, so it does not load with `transformers.pipeline`.

## Limits

- Expect mistakes: about one word in four is wrong in everyday conversation, often by a single letter.
- It is weaker on formal text, names, loud places, and English words mixed into Urdu.
- It writes no punctuation.
- Do not rely on it where a wrong word could cause harm, such as medical or legal use.

## Files

| File | What it is |
|---|---|
| `model.onnx` | The speech model, used by `tiny_urdu_asr.py` |
| `lm.bin`, `lm.json` | The word 3-gram language model (optional) |
| `config.json` | Letters, architecture and audio settings |
| `tiny_urdu_asr.py` | Transcribes audio. Needs only the packages in `requirements.txt` |
| `model.safetensors`, `modeling_tiny_urdu_asr.py` | PyTorch weights and code, for fine-tuning and research |
| `sample.wav` | A test clip from FLEURS |

## Training

- **Audio:** 109 hours (46,273 clips) from [UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech).
- **Labels:** written by [Urdu Sukhan ASR](https://huggingface.co/Loudness-ai/urdu-sukhan-asr-v1), an 809M-parameter model. A clip was kept only when [whisper-large-v3-urdu](https://huggingface.co/kingabzpro/whisper-large-v3-urdu) closely agreed. No human transcripts were used for training.
- **Model:** 8 Conformer layers, width 144, 4 attention heads, 82 output symbols, 80 log-mel features, trained from scratch.
- **Language model:** a Kneser-Ney 3-gram built from the same machine-written labels.

## Licence and credits

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): **non-commercial use only**, because the labels come from Urdu Sukhan ASR, which has that licence.

- [Urdu Sukhan ASR](https://huggingface.co/Loudness-ai/urdu-sukhan-asr-v1) (CC BY-NC 4.0)
- [whisper-large-v3-urdu](https://huggingface.co/kingabzpro/whisper-large-v3-urdu) (Apache 2.0)
- [UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech) (CC BY 4.0)
- [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0), for `sample.wav`

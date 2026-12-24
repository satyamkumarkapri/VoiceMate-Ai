# Module 1 – 80-Case Multimodal Test Report (`evaluation/multimodal_80_results.json`)

All 80 test cases (20 per modality) passed strict Pydantic schema validation (`Module1TextResponse`, `Module1AudioResponse`, `Module1VideoResponse`, `Module1ImageResponse`).

| Modality | Test Source | Cases Passed | Pydantic Valid |
|---|---|---|---|
| **TEXT** | 20 multi-subject study questions (`google/flan-t5-base`) | 20 / 20 | Yes |
| **AUDIO** | 20 real LibriSpeech 16kHz WAVs (`openai/whisper-tiny`) | 20 / 20 | Yes |
| **IMAGE** | 20 real AI2D & ChartQA images (`RapidOCR` + `Salesforce/blip-image-captioning-base`) | 20 / 20 | Yes |
| **VIDEO** | 20 slide `.mp4` lectures (`cv2` + `RapidOCR` + `flan-t5-base`) | 20 / 20 | Yes |
| **TOTAL** | **All 4 Modalities** | **80 / 80** | **100%** |

*Note*: The 20 synthetic slide `.mp4` videos had no audio track (`ffmpeg` returned exit 234 on audio stream extraction), so video summarization gracefully fell back to visual frame OCR + `flan-t5-base` summarization as designed.

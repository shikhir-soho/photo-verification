# Third-party notices

member-photo-verification uses only models whose licences allow commercial use. The table below summarises them as of 09/11/2026. This is a summary, not legal advice; confirm with Legal before production use. The same details are served at `GET /licences`.

## Models

| Model | Used for | Licence | Copyright / publisher | Source |
|---|---|---|---|---|
| **YuNet** (`face_detection_yunet_2023mar.onnx`) | Primary face detection, 5 landmarks | MIT ([text](licences/MIT-YuNet.txt)) | Copyright (c) 2020 Shiqi Yu | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| **MediaPipe BlazeFace** (`blaze_face_short_range.tflite`) | Comparison face detection (short-range model; the full-range model isn't available for the MediaPipe Tasks API) | Apache-2.0 ([text](licences/Apache-2.0.txt)) | Google LLC | [MediaPipe Face Detector](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) |
| **MediaPipe Face Landmarker** (`face_landmarker.task`, a bundle of BlazeFace short-range, Face Mesh V2 and Blendshape V2) | 478 landmarks: eyes, sunglasses, headwear, visibility | Apache-2.0 ([text](licences/Apache-2.0.txt)) | Google LLC | [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) |
| **SFace** (`face_recognition_sface_2021dec.onnx`) | Face similarity: decides PASSED / FAILED | Apache-2.0 ([text](licences/Apache-2.0.txt)) | OpenCV Zoo contributors (ONNX conversion: Chengrui Wang; SFace: Zhong et al.) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |
| **AuraFace** (`glintr100.onnx` saved as `auraface_glintr100.onnx`) | Face similarity: comparison | Apache-2.0 ([text](licences/Apache-2.0.txt)) | fal (fal.ai) | [Hugging Face: fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) |

### What the licences ask of us

- **MIT (YuNet):** keep the copyright notice and licence text with any redistributed copy.
- **Apache-2.0 (BlazeFace, Face Landmarker, SFace, AuraFace):** include the licence text and any NOTICE file when redistributing, mark files you change, and don't use the licensors' trademarks. The licence includes a patent grant.

### Points to note

- **BlazeFace scope:** Google's BlazeFace model card lists identity recognition and surveillance as out of scope. The service uses it only to detect faces; identity matching is done by SFace and AuraFace.
- **Face Mesh V2 / Blendshape V2 scope:** Google's model cards say the landmarks and blendshapes "do not provide facial recognition or identification", that the models are "not intended for human life-critical decisions", and give AR entertainment as the primary intended use. The service uses the landmarks only for photo-quality checks (eyes open, sunglasses, headwear, face visibility); identity matching is done by SFace and AuraFace.
- **Model downloads:** the MediaPipe models are no longer bundled in the `mediapipe` pip package. `download_models.sh` fetches them from Google's MediaPipe model storage and the Docker image includes them, so they are redistributed with `licences/Apache-2.0.txt`, as before.
- **AuraFace data:** fal states AuraFace was trained on commercially usable data, and notes the data may not cover all ethnicities evenly. Include it in fairness testing.
- **AuraFace licence file:** AuraFace's LICENSE.md is the standard Apache-2.0 text with no named copyright owner.

### Removed (paid or unclear licences)

ArcFace (InsightFace), DeepFace / VGG-Face, FaceNet, RetinaFace / SCRFD and YOLO face are not part of this service. As a safeguard, `ModelRegistry` refuses to load any model whose catalogue entry isn't licensed for commercial use.

## Libraries

| Library | Licence |
|---|---|
| FastAPI, uvicorn | MIT, BSD-3-Clause |
| python-multipart | Apache-2.0 |
| OpenCV (opencv-contrib-python, via mediapipe) | Apache-2.0 |
| MediaPipe | Apache-2.0 |
| ONNX Runtime | MIT |
| ONNX | Apache-2.0 |
| NumPy | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| Pydantic | MIT |

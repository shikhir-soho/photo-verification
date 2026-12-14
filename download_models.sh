#!/usr/bin/env bash
# Downloads the commercially licensed model weights used by member-photo-verification.
#   YuNet (MIT) and SFace (Apache-2.0)            - always
#   AuraFace (Apache-2.0, ~261 MB comparison model) - only with --with-auraface
#   MediaPipe Face Landmarker + BlazeFace (Apache-2.0) - always (Tasks API models)
#
# Target folder: $MODELS_DIR, else ./models (git-ignored). Used by the Dockerfile at build time.
set -euo pipefail
cd "$(dirname "$0")"
DIR="${MODELS_DIR:-models}"
mkdir -p "$DIR"

get() { [ -f "$DIR/$1" ] || curl -fsSL -o "$DIR/$1" "$2"; }

ZOO=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
get face_detection_yunet_2023mar.onnx   "$ZOO/face_detection_yunet/face_detection_yunet_2023mar.onnx"
get face_recognition_sface_2021dec.onnx "$ZOO/face_recognition_sface/face_recognition_sface_2021dec.onnx"

# Versioned paths (/1/), not /latest/, so the checksums below stay valid
MP=https://storage.googleapis.com/mediapipe-models
get face_landmarker.task          "$MP/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
get blaze_face_short_range.tflite "$MP/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

# Integrity check (YuNet/SFace hashes recorded 26/10/2026, MediaPipe 09/11/2026)
(cd "$DIR" && printf '%s\n' \
  "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  face_detection_yunet_2023mar.onnx" \
  "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79  face_recognition_sface_2021dec.onnx" \
  "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task" \
  "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f  blaze_face_short_range.tflite" \
  | (sha256sum -c - 2>/dev/null || shasum -a 256 -c -))

if [ "${1:-}" = "--with-auraface" ]; then
  get auraface_glintr100.onnx https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx
  # Integrity check (hash recorded 23/11/2026)
  (cd "$DIR" && printf '%s\n' \
    "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60  auraface_glintr100.onnx" \
    | (sha256sum -c - 2>/dev/null || shasum -a 256 -c -))
fi
echo "Models ready in $DIR"

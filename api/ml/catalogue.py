"""Every model this service uses, with its licence details.

Only models whose licence allows commercial use are included. Summary as of 28/10/2026,
not legal advice - confirm with Legal before production use. Full licence texts are in
licences/, attributions in THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LicenceKind = Literal["free", "paid", "check"]
Task = Literal["detection", "landmarks", "similarity"]

APACHE_2 = ("Apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0")
MIT = ("MIT", "https://opensource.org/license/mit")


@dataclass(frozen=True)
class ModelInfo:
    key: str
    display_name: str
    task: Task
    licence: LicenceKind              # free = commercial use allowed without a paid licence
    licence_name: str
    licence_url: str
    licence_file: str                 # copy shipped in licences/
    copyright: str
    source_url: str
    weights: str                      # where the weights come from
    conditions: str                   # what the licence asks of us
    usage_notes: str = ""

    @property
    def commercial_use(self) -> bool:
        return self.licence == "free"

    @property
    def licence_note(self) -> str:
        return f"Free to use - {self.licence_name}" if self.commercial_use else self.conditions


_APACHE_CONDITIONS = ("Keep the licence text and any NOTICE file with redistributed copies; "
                      "state changes made to the files; no trademark rights granted.")
_MIT_CONDITIONS = "Keep the copyright notice and licence text with redistributed copies."

CATALOGUE: dict[str, ModelInfo] = {m.key: m for m in (
    ModelInfo(
        key="YuNet", display_name="YuNet", task="detection", licence="free",
        licence_name=MIT[0], licence_url=MIT[1], licence_file="licences/MIT-YuNet.txt",
        copyright="Copyright (c) 2020 Shiqi Yu",
        source_url="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
        weights="face_detection_yunet_2023mar.onnx (OpenCV Zoo)",
        conditions=_MIT_CONDITIONS,
        usage_notes="Primary face detector; supplies the 5 landmarks used for alignment."),
    ModelInfo(
        key="MediaPipe", display_name="MediaPipe BlazeFace", task="detection", licence="free",
        licence_name=APACHE_2[0], licence_url=APACHE_2[1], licence_file="licences/Apache-2.0.txt",
        copyright="Copyright Google LLC (MediaPipe)",
        source_url="https://developers.google.com/edge/mediapipe/solutions/vision/face_detector",
        weights="blaze_face_short_range.tflite (MediaPipe Tasks model, downloaded by download_models.sh)",
        conditions=_APACHE_CONDITIONS,
        usage_notes="Comparison detector. Google's model card lists identity recognition and surveillance as "
                    "out of scope; it is used here for face detection only."),
    ModelInfo(
        key="FaceMesh", display_name="MediaPipe Face Landmarker", task="landmarks", licence="free",
        licence_name=APACHE_2[0], licence_url=APACHE_2[1], licence_file="licences/Apache-2.0.txt",
        copyright="Copyright Google LLC (MediaPipe)",
        source_url="https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker",
        weights="face_landmarker.task (478 landmarks, MediaPipe Tasks model, downloaded by download_models.sh)",
        conditions=_APACHE_CONDITIONS,
        usage_notes="Landmarks for eyes-open, sunglasses, headwear and face-visibility checks."),
    ModelInfo(
        key="SFace", display_name="SFace", task="similarity", licence="free",
        licence_name=APACHE_2[0], licence_url=APACHE_2[1], licence_file="licences/Apache-2.0.txt",
        copyright="OpenCV Zoo contributors (ONNX conversion by Chengrui Wang; SFace by Zhong et al.)",
        source_url="https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface",
        weights="face_recognition_sface_2021dec.onnx (OpenCV Zoo)",
        conditions=_APACHE_CONDITIONS,
        usage_notes="Decision model: its confidence decides PASSED / FAILED."),
    ModelInfo(
        key="AuraFace", display_name="AuraFace", task="similarity", licence="free",
        licence_name=APACHE_2[0], licence_url=APACHE_2[1], licence_file="licences/Apache-2.0.txt",
        copyright="fal (fal.ai)",
        source_url="https://huggingface.co/fal/AuraFace-v1",
        weights="glintr100.onnx from fal/AuraFace-v1, saved as auraface_glintr100.onnx",
        conditions=_APACHE_CONDITIONS,
        usage_notes="Comparison model. Publisher states it was trained on commercially usable data and "
                    "may not cover all ethnicities equally - include it in fairness testing."),
)}

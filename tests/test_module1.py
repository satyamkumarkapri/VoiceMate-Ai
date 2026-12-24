import io
import os
import wave
import numpy as np
import cv2
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from services.module1_service.main import app as m1_app
from services.shared.security import create_access_token
from services.shared.schemas import UserRole


def _auth_headers():
    token = create_access_token("test-student", "student@voicemate.ai", UserRole.STUDENT, "Test Student")
    return {"Authorization": f"Bearer {token}"}


def _make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    samples = (0.1 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _make_diagram_png_bytes() -> bytes:
    img = Image.new("RGB", (600, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 220, 110], outline="black", width=3)
    draw.text((60, 65), "Sun Light", fill="black")
    draw.rectangle([340, 40, 540, 110], outline="black", width=3)
    draw.text((360, 65), "Chloroplast", fill="black")
    draw.line([220, 75, 340, 75], fill="black", width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_mp4_bytes(tmp_path) -> bytes:
    video_file = str(tmp_path / "lecture.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_file, fourcc, 5.0, (320, 240))
    for i in range(10):
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.putText(frame, "Photosynthesis Lecture", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        out.write(frame)
    out.release()
    with open(video_file, "rb") as f:
        return f.read()


def test_module1_requires_auth():
    with TestClient(m1_app) as client:
        res = client.post("/api/v1/module1/text", json={"question": "What is osmosis?"})
        assert res.status_code == 401


def test_module1_invalid_file_type_rejected():
    with TestClient(m1_app) as client:
        res = client.post(
            "/api/v1/module1/image",
            headers=_auth_headers(),
            files={"file": ("malware.exe", b"1234", "application/octet-stream")},
        )
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "INVALID_FILE_TYPE"


def test_module1_all_four_modalities(tmp_path):
    headers = _auth_headers()
    with TestClient(m1_app) as client:
        # Health
        h = client.get("/health")
        assert h.status_code == 200

        # 1. Text
        t_res = client.post(
            "/api/v1/module1/text",
            headers=headers,
            json={"question": "What is photosynthesis?"},
        )
        assert t_res.status_code == 200
        t_data = t_res.json()
        assert "answer" in t_data and len(t_data["answer"]) > 0
        assert "structured_for_audio" in t_data
        assert "main_points" in t_data["structured_for_audio"]

        # 2. Image (Diagram)
        img_bytes = _make_diagram_png_bytes()
        i_res = client.post(
            "/api/v1/module1/image",
            headers=headers,
            files={"file": ("diagram.png", img_bytes, "image/png")},
        )
        assert i_res.status_code == 200
        i_data = i_res.json()
        assert "description" in i_data and len(i_data["description"]) > 0
        assert isinstance(i_data["labels"], list)
        assert isinstance(i_data["reading_order"], list) and len(i_data["reading_order"]) >= 1

        # 3. Audio
        wav_bytes = _make_wav_bytes()
        a_res = client.post(
            "/api/v1/module1/audio",
            headers=headers,
            files={"file": ("question.wav", wav_bytes, "audio/wav")},
        )
        assert a_res.status_code == 200
        a_data = a_res.json()
        assert "transcript" in a_data
        assert "answer" in a_data

        # 4. Video
        vid_bytes = _make_mp4_bytes(tmp_path)
        v_res = client.post(
            "/api/v1/module1/video",
            headers=headers,
            files={"file": ("lecture.mp4", vid_bytes, "video/mp4")},
        )
        assert v_res.status_code == 200
        v_data = v_res.json()
        assert "summary" in v_data and len(v_data["summary"]) > 0
        assert isinstance(v_data["key_points"], list)

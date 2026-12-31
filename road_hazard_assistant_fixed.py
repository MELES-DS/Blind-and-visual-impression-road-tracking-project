from pathlib import Path
from threading import Event, Lock, Thread, local
from time import monotonic
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import base64
import colorsys
import json
import os
import socket
import uuid

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

# On a CPU-only machine inference is the bottleneck, so let torch use most
# cores (one stays free for Streamlit and the browser).
_CORES = os.cpu_count() or 2
# Using every logical core can make PyTorch dramatically SLOWER on Windows laptops
# (threads wait on each other while the browser and Streamlit also need the CPU).
# About half the logical cores is the safe default; ROAD_HAZARD_THREADS overrides it.
try:
    TORCH_THREADS = int(os.environ.get("ROAD_HAZARD_THREADS", "0"))
except ValueError:
    TORCH_THREADS = 0
if TORCH_THREADS <= 0:
    TORCH_THREADS = _CORES if _CORES <= 2 else max(2, min(6, _CORES // 2))
torch.set_num_threads(TORCH_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
try:
    torch.set_flush_denormal(True)   # avoids very slow near-zero float math on some CPUs
except Exception:
    pass
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True   # fixed frame shapes: let cuDNN pick the fastest kernels


st.set_page_config(page_title="Road Hazard Assistant", layout="wide")
st.title("Road Hazard Assistant")
st.caption(
    "Prototype only. Distance values are experimental estimates and are not "
    "validated for safety guidance. Matched objects keep their displayed class "
    "stable across brief frame-to-frame prediction changes."
)
st.caption("Color masks and class labels appear on the image and over processed video/camera frames.")

script_folder = Path(__file__).resolve().parent
dataset_folder = script_folder
fallback_dataset_folder = Path(
    r"E:\my projects\image project\Annotated  image datasets extracted and merged"
)
local_checkpoint = (
    script_folder
    / "training_runs"
    / "road_hazard_weather_existing_classes"
    / "weights"
    / "best.pt"
)
if not local_checkpoint.is_file():
    dataset_folder = fallback_dataset_folder
yolo_checkpoint = (
    dataset_folder
    / "training_runs"
    / "road_hazard_weather_existing_classes"
    / "weights"
    / "best.pt"
)
audio_folder = script_folder / "road_hazard_audio"
if not audio_folder.is_dir():
    audio_folder = dataset_folder / "road_hazard_audio"

AMHARIC_NAMES = {
    "person": "ሰው", "pit": "ጉድጓድ", "obstacle": "እንቅፋት",
    "step": "ደረጃ", "stairs": "መወጣጫ ደረጃዎች",
    "damaged_road": "የተበላሸ መንገድ", "pile of stones": "የድንጋይ ክምር",
    "pole": "ምሰሶ", "water and mud": "ውሃና ጭቃ",
    "pithole": "የመንገድ ጉድጓድ", "building": "ሕንፃ",
    "fence": "አጥር", "cable": "ገመድ", "bridge": "ድልድይ",
    "curve": "ጥምዝ መንገድ", "car": "መኪና", "bicycle": "ብስክሌት",
}


class AlertBus:
    def __init__(self):
        self.lock = Lock()
        self.sequence = 0
        self.message = ""
        self.cues = []
        self.rows = []
        self.language = "en-US"
        self.last_batch_at = 0.0
        self.last_signature = ()
        self.enabled = False

    def configure(self, enabled, language):
        with self.lock:
            was_enabled = self.enabled
            self.enabled = bool(enabled)
            self.language = language if language in {"en-US", "am-ET"} else "en-US"
            if self.rows:
                self.message, self.cues = self._format(self.rows, self.language)
            if self.enabled and not was_enabled and self.rows:
                # If a still image or current video frame was already analyzed,
                # enabling speech should announce that current detection now.
                self.last_batch_at = 0.0
                self.sequence += 1

    def settings(self):
        with self.lock:
            return self.enabled, self.language

    def current_rows(self):
        with self.lock:
            return list(self.rows)

    def clear_current(self, language):
        language = language if language in {"en-US", "am-ET"} else "en-US"
        with self.lock:
            self.rows = []
            self.language = language
            self.message = (
                "አሁን የተመረጠ ምስል ወይም ቪዲዮ የለም።" if language == "am-ET"
                else "No current image or video is selected."
            )
            self.cues = []
            self.last_signature = ()
            self.last_batch_at = 0.0

    @staticmethod
    def _format(rows, language):
        if not rows:
            if language == "am-ET":
                return (
                    "በመጨረሻው የተመረመረ ምስል ላይ አደጋ አልተለየም። "
                    "ይህ መንገዱ ደህና ነው ማለት አይደለም፤ በነጭ አገዳ ወይም በአጋዥ ያረጋግጡ።",
                    [],
                )
            return (
                "No hazard was detected in the latest processed frame. "
                "This does not prove the path is clear; verify with a mobility aid or companion.",
                [],
            )

        observations = []
        for row in rows:
            observation = (row["Object"], row["Image position"])
            if observation not in observations:
                observations.append(observation)
        observations = observations[:3]
        signature = tuple(sorted(observations))
        sectors = {"left": 0, "center": 0, "right": 0}
        for row in rows:
            side = row.get("Image position")
            if side in sectors:
                sectors[side] += 1
        if sectors["center"] > 0:
            guidance = (
                "Stop and verify. An object is detected near the center of the "
                "camera image. The camera cannot confirm a safe route."
            )
            guidance_am = (
                "ቆም ብለው ያረጋግጡ። በካሜራው ምስል መሀል አካባቢ ነገር ታይቷል። "
                "ካሜራው ደህና መንገድ መሆኑን ማረጋገጥ አይችልም።"
            )
            guidance_cue = "recommendations/stop"
        else:
            visible_sides = [side for side, count in sectors.items() if count]
            if visible_sides:
                side_names = {"left": "left", "center": "center", "right": "right"}
                side_names_am = {"left": "ግራ", "center": "መሀል", "right": "ቀኝ"}
                visible_text = ", ".join(side_names[s] for s in visible_sides)
                visible_text_am = "፣ ".join(side_names_am[s] for s in visible_sides)
                guidance = (
                    f"Objects are visible in the {visible_text} of the camera image. "
                    "A safe direction cannot be determined from detections alone. "
                    "Stop and verify with a mobility aid or companion."
                )
                guidance_am = (
                    f"በካሜራው ምስል {visible_text_am} ነገሮች ታይተዋል። "
                    "ከእነዚህ ምልክቶች ብቻ ደህና መንገድ መወሰን አይቻልም። "
                    "ቆም ብለው በነጭ አገዳ ወይም በአጋዥ ያረጋግጡ።"
                )
            else:
                guidance = (
                    "Objects were detected, but their image position is unavailable. "
                    "A safe direction cannot be determined; stop and verify with a mobility aid."
                )
                guidance_am = (
                    "ነገሮች ተለይተዋል፣ ግን በምስሉ ያሉበት አቅጣጫ አልታወቀም። "
                    "ደህና መንገድ መወሰን አይቻልም፤ ቆም ብለው በነጭ አገዳ ያረጋግጡ።"
                )
            guidance_cue = "recommendations/verify_path"
        if language == "am-ET":
            parts = []
            for class_name, position in observations:
                label = AMHARIC_NAMES.get(class_name.casefold(), class_name)
                side = {"left": "በግራ", "center": "በመሀል", "right": "በቀኝ"}.get(position, "")
                parts.append(f"{label} {side}")
            message = "ማስጠንቀቂያ። " + "፣ ".join(parts) + " ተገኝቷል። ርቀቱ አልተለካም። " + guidance_am
        else:
            parts = [f"{name} on the {position}" for name, position in observations]
            message = "Warning. " + "; ".join(parts) + ". Distance is unknown. " + guidance
        cues = ["alerts/hazard_detected"]
        for class_name, position in observations:
            object_key = class_name.casefold().replace(" ", "_")
            cues.extend((f"objects/{object_key}", f"positions/{position}"))
        cues.extend((guidance_cue, "recommendations/verify_path"))
        return message, cues

    def publish_batch(self, rows, language, interval_s=1.5):
        language = language if language in {"en-US", "am-ET"} else "en-US"
        message, cues = self._format(rows, language)
        now = monotonic()
        signature = tuple(sorted({
            (row["Object"], row["Image position"]) for row in rows
        }))
        with self.lock:
            self.rows = list(rows)
            self.language = language
            # Always retain the newest processed frame so Say again and Path
            # guidance describe the current upload/video/camera frame, even if
            # automatic alarms are switched off.
            self.message = message
            self.cues = cues
            if not rows or not self.enabled:
                return
            if signature == self.last_signature and now - self.last_batch_at < interval_s:
                return
            if now - self.last_batch_at < 0.75:
                return
            self.last_batch_at = now
            self.last_signature = signature
            self.sequence += 1

    def snapshot(self):
        with self.lock:
            return self.sequence, self.message, list(self.cues)


@st.cache_data(max_entries=200)
def audio_data_uri(language, cue_key):
    """Load only the short clips needed for the current alert/control action."""
    relative = Path(cue_key)
    if relative.is_absolute() or ".." in relative.parts:
        return ""
    for suffix, mime in ((".wav", "audio/wav"), (".mp3", "audio/mpeg")):
        clip = audio_folder / language / relative.with_suffix(suffix)
        if clip.is_file():
            encoded = base64.b64encode(clip.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{encoded}"
    return ""


def audio_data_for(language, cue_keys):
    sources = {}
    for cue_key in dict.fromkeys(cue_keys):
        source = audio_data_uri(language, cue_key)
        if source:
            sources[cue_key] = source
    return sources


if not yolo_checkpoint.is_file():
    st.error(f"YOLO checkpoint not found: {yolo_checkpoint}")
    st.stop()


# Optional (CPU only): set ROAD_HAZARD_OPENVINO=1 in the launcher to run the model through
# OpenVINO, which is usually 2-3x faster on Intel CPUs. The first start exports it once.
USE_OPENVINO = os.environ.get("ROAD_HAZARD_OPENVINO", "").strip() == "1" and not torch.cuda.is_available()
OPENVINO_IMGSZ = 416


@st.cache_resource
def load_yolo():
    if USE_OPENVINO:
        try:
            exported = yolo_checkpoint.with_name(yolo_checkpoint.stem + "_openvino_model")
            if not exported.is_dir():
                print("Exporting the model to OpenVINO (one time only)...")
                YOLO(str(yolo_checkpoint)).export(format="openvino", imgsz=OPENVINO_IMGSZ, half=False)
            fast_model = YOLO(str(exported), task="segment")
            fast_model.predict(
                np.zeros((480, 640, 3), dtype=np.uint8),
                imgsz=OPENVINO_IMGSZ, device="cpu", verbose=False,
            )   # proves it works before it is used
            print("Using the OpenVINO model.")
            return fast_model
        except Exception as error:
            print(f"OpenVINO unavailable; using the normal model: {error}")
    return YOLO(str(yolo_checkpoint))


INFERENCE_DEVICE = "0" if torch.cuda.is_available() else "cpu"
yolo = load_yolo()
INFERENCE_LOCK = Lock()

if "alert_bus" not in st.session_state:
    st.session_state.alert_bus = AlertBus()
if "camera_active" not in st.session_state:
    st.session_state.camera_active = False
if "alarms_enabled" not in st.session_state:
    # Automatic spoken alerts are on from the start; the control remains
    # available to mute them at any time.
    st.session_state.alarms_enabled = True
if "alert_language" not in st.session_state:
    st.session_state.alert_language = "en-US"


def resize_stream_frame(frame_bgr, max_side=640):
    height, width = frame_bgr.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_side:
        return frame_bgr
    scale = max_side / longest_side
    resized = cv2.resize(
        frame_bgr,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return np.ascontiguousarray(resized)


LOW_LIGHT_ENABLED = os.environ.get("ROAD_HAZARD_LOWLIGHT", "1").strip() != "0"
LOW_LIGHT_MEAN = 90      # average brightness (0-255) below which a frame counts as dark


def brighten_if_dark(frame_bgr):
    """Return (frame, boosted). A dark frame (night, evening, dim room) gets its
    brightness and local contrast raised before detection, because the model was
    trained mostly on daylight pictures. The picture shown on screen is not changed,
    so masks stay exactly aligned."""
    if not LOW_LIGHT_ENABLED:
        return frame_bgr, False
    mean = float(frame_bgr[::4, ::4].mean())
    if mean >= LOW_LIGHT_MEAN:
        return frame_bgr, False
    mean = max(mean, 6.0)
    gamma = float(np.clip(np.log(0.42) / np.log(mean / 255.0), 0.35, 1.0))
    table = (np.linspace(0.0, 1.0, 256) ** gamma * 255.0).astype(np.uint8)
    lab = cv2.cvtColor(cv2.LUT(frame_bgr, table), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), True


class FrameClassStabilizer:
    """Keep a matched object's displayed class from flickering frame to frame."""

    def __init__(self, switch_confirmations=2, stale_seconds=1.0):
        self.switch_confirmations = switch_confirmations
        self.stale_seconds = stale_seconds
        self.tracks = {}
        self.next_id = 1
        self.last_ids = []
        self.confirmed = set()

    @staticmethod
    def _iou(first, second):
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union = area_first + area_second - intersection
        return intersection / union if union else 0.0

    def reset(self):
        self.tracks.clear()
        self.next_id = 1
        self.last_ids = []
        self.confirmed.clear()

    def update(self, boxes, class_ids):
        now = monotonic()
        for track_id in [
            track_id for track_id, track in self.tracks.items()
            if now - track["seen"] > self.stale_seconds
        ]:
            del self.tracks[track_id]

        stable_ids = []
        track_ids = []
        used_tracks = set()
        for box, class_id in zip(boxes, class_ids):
            box = [float(value) for value in box]
            best_id, best_score = None, -1.0
            center_x = (box[0] + box[2]) / 2
            center_y = (box[1] + box[3]) / 2
            diagonal = max(1.0, ((box[2] - box[0]) ** 2 + (box[3] - box[1]) ** 2) ** 0.5)

            for track_id, track in self.tracks.items():
                if track_id in used_tracks:
                    continue
                old = track["box"]
                iou = self._iou(box, old)
                old_x = (old[0] + old[2]) / 2
                old_y = (old[1] + old[3]) / 2
                old_diagonal = max(1.0, ((old[2] - old[0]) ** 2 + (old[3] - old[1]) ** 2) ** 0.5)
                center_distance = ((center_x - old_x) ** 2 + (center_y - old_y) ** 2) ** 0.5
                max_distance = max(24.0, 0.35 * max(diagonal, old_diagonal))
                # Require clear spatial continuity. A nearby but different
                # object should not inherit another object's displayed class.
                if iou < 0.05 and center_distance > max_distance:
                    continue
                same_class_bonus = 0.15 if int(class_id) == track["class_id"] else 0.0
                score = iou + same_class_bonus - 0.2 * min(1.0, center_distance / max_distance)
                if score > best_score:
                    best_id, best_score = track_id, score

            observed = int(class_id)
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
                self.tracks[best_id] = {
                    "box": box,
                    "class_id": observed,
                    "candidate_id": None,
                    "candidate_count": 0,
                    "seen": now,
                }
            else:
                track = self.tracks[best_id]
                if observed == track["class_id"]:
                    track["candidate_id"] = None
                    track["candidate_count"] = 0
                elif observed == track["candidate_id"]:
                    track["candidate_count"] += 1
                    if track["candidate_count"] >= self.switch_confirmations:
                        track["class_id"] = observed
                        track["candidate_id"] = None
                        track["candidate_count"] = 0
                else:
                    track["candidate_id"] = observed
                    track["candidate_count"] = 1
                track["box"] = box
                track["seen"] = now

            used_tracks.add(best_id)
            stable_ids.append(self.tracks[best_id]["class_id"])
            track_ids.append(best_id)

        self.last_ids = track_ids
        return stable_ids


# ---------------------------------------------------------------------------
# Detection tuning. Edit these to trade speed against how much is detected.
# ---------------------------------------------------------------------------
DETECTION_CONF_KEEP = 0.12     # an object already being tracked stays while above this
SENSITIVE_CONF_KEEP = 0.08    # "High" sensitivity (the default for the live camera)
SENSITIVE_CONF_NEW = 0.12
DETECTION_CONF_NEW = 0.20      # a brand-new video/camera object must reach this to appear
IMAGE_CONF = 0.15              # still images have no history, so use one lower threshold
DETECTION_IOU = 0.5            # NMS overlap; lower merges duplicates more aggressively
MAX_DETECTIONS = 50            # every detection needs a mask, so fewer is faster
USE_HALF = INFERENCE_DEVICE != "cpu"   # FP16 on GPU is faster
FRAME_MAX_SIDE = 640           # longest side of frames the browser sends
IMAGE_IMGSZ = 640 if USE_HALF else 512   # still images: one frame, so use the largest practical size
# Video/camera detail presets (chosen in the page). Inference time grows roughly
# with the square of the size, so "fast" is about 2.5x quicker than "accurate" on a CPU.
QUALITY_IMGSZ = {
    "fast": 416 if USE_HALF else 320,
    "balanced": 512 if USE_HALF else 416,
    "accurate": IMAGE_IMGSZ,
}
DEFAULT_QUALITY = "auto"
# "auto": the server picks the largest size that keeps one frame near this many seconds.
AUTO_TARGET_S = 0.06 if USE_HALF else 0.12
AUTO_SIZES = list(range(416 if USE_HALF else 384, IMAGE_IMGSZ + 1, 32))   # never so small that objects are missed
if USE_OPENVINO:    # an exported model has one fixed size
    IMAGE_IMGSZ = OPENVINO_IMGSZ
    QUALITY_IMGSZ = {key: OPENVINO_IMGSZ for key in QUALITY_IMGSZ}
    AUTO_SIZES = [OPENVINO_IMGSZ]
# Optional second model so objects outside your 17 trained classes are also
# masked and labeled (any COCO-type segmentation weights, e.g. yolov8n-seg.pt).
# Leave empty to disable. Roughly doubles inference time when enabled.
GENERAL_MODEL_PATH = os.environ.get("ROAD_HAZARD_GENERAL_MODEL", "").strip()
GENERAL_CONF = 0.30


@st.cache_resource
def load_general():
    if not GENERAL_MODEL_PATH:
        return None
    try:
        return YOLO(GENERAL_MODEL_PATH)
    except Exception as error:
        print(f"General model unavailable; using the road-hazard model only: {error}")
        return None


GENERAL_MODEL = load_general()   # resolved once here, not per frame


def object_color_rgb(track_id):
    """A distinct, stable color per tracked object (golden-ratio hue steps)."""
    hue = (int(track_id) * 0.618034) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return [int(r * 255), int(g * 255), int(b * 255)]


def simplify_polygon(points, epsilon=1.2):
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return []
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), epsilon, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = pts
    return np.round(approx).astype(int).tolist()


def source_generation(source_id):
    """Source tokens end in a counter that only grows (e.g. 'video-playing-7')."""
    try:
        return int(str(source_id).rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return 0


_THREAD_STATE = local()


def predict_objects(model, frame_bgr, imgsz, conf, id_offset=0):
    """Run one model; return plain lists (boxes, confidences, class ids, polygons, names)."""
    # torch's thread count is per calling thread; the HTTP handler threads would
    # otherwise ignore the setting made in the main thread.
    if getattr(_THREAD_STATE, "threads", None) != TORCH_THREADS:
        torch.set_num_threads(TORCH_THREADS)
        _THREAD_STATE.threads = TORCH_THREADS
    with INFERENCE_LOCK:
        result = model.predict(
            frame_bgr,
            imgsz=int(imgsz),
            device=INFERENCE_DEVICE,
            conf=conf,
            iou=DETECTION_IOU,
            max_det=MAX_DETECTIONS,
            verbose=False,
            **({"half": True} if USE_HALF else {}),
        )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return [], [], [], [], {}
    boxes = result.boxes.xyxy.cpu().numpy().tolist()
    confidences = result.boxes.conf.cpu().numpy().tolist()
    ids = [int(value) + id_offset for value in result.boxes.cls.cpu().numpy()]
    # Ultralytics un-letterboxes these polygons to the frame's pixel coordinates.
    polygons = list(result.masks.xy) if result.masks is not None else []
    polygons += [[]] * (len(boxes) - len(polygons))
    names = {int(key) + id_offset: str(value) for key, value in result.names.items()}
    return boxes, confidences, ids, polygons, names


def analyze_stream_frame(frame_bgr, stabilizer, imgsz=480, min_new_conf=DETECTION_CONF_NEW, keep_conf=DETECTION_CONF_KEEP):
    """One frame to small vector data (polygons, boxes, labels, track ids).
    Used for images, uploaded video and live camera alike."""
    height, width = frame_bgr.shape[:2]
    boxes, confidences, ids, polygons, names = predict_objects(
        yolo, frame_bgr, imgsz, keep_conf
    )
    general = GENERAL_MODEL
    if general is not None:
        primary_boxes = list(boxes)
        g_boxes, g_conf, g_ids, g_polys, g_names = predict_objects(
            general, frame_bgr, imgsz, GENERAL_CONF, id_offset=1000
        )
        for box, conf, class_id, polygon in zip(g_boxes, g_conf, g_ids, g_polys):
            # Skip things the road-hazard model already found.
            if any(FrameClassStabilizer._iou(box, other) > 0.4 for other in primary_boxes):
                continue
            boxes.append(box)
            confidences.append(conf)
            ids.append(class_id)
            polygons.append(polygon)
        names.update(g_names)

    if not boxes:
        stabilizer.update([], [])
        return [], []
    class_ids = stabilizer.update(boxes, ids)
    track_ids = list(stabilizer.last_ids)
    # Hysteresis: a tracked object stays labeled while its confidence dips (no
    # flicker), but a brand-new object must reach min_new_conf to appear.
    confirmed = stabilizer.confirmed
    confirmed.intersection_update(stabilizer.tracks.keys())
    keep = []
    for index in range(len(boxes)):
        tid = track_ids[index]
        if ids[index] >= 1000 or tid in confirmed or confidences[index] >= min_new_conf:
            confirmed.add(tid)
            keep.append(index)
    if not keep:
        return [], []
    objects, rows = [], []
    for index in keep:
        box = boxes[index]
        class_id = int(class_ids[index])
        name = names.get(class_id, str(class_id))
        polygon = (
            simplify_polygon(polygons[index])
            if index < len(polygons) and len(polygons[index]) else []
        )
        x1, y1, x2, y2 = [float(value) for value in box]
        has_mask = bool(polygon)
        if not has_mask:  # never leave an object unmasked: fall back to its box outline
            polygon = [
                [round(x1), round(y1)], [round(x2), round(y1)],
                [round(x2), round(y2)], [round(x1), round(y2)],
            ]
        center_x = (x1 + x2) / 2 / width
        position = "left" if center_x < 1 / 3 else "right" if center_x > 2 / 3 else "center"
        objects.append({
            "tid": int(track_ids[index]),
            "name": name,
            "conf": round(float(confidences[index]), 3),
            "box": [round(x1), round(y1), round(x2), round(y2)],
            "poly": polygon,
            "box_only": not has_mask,
            "color": object_color_rgb(track_ids[index]),
        })
        rows.append({
            "Object": name,
            "Class ID": class_id,
            "Confidence": round(float(confidences[index]), 3),
            "Box coordinates": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "Frame width": int(width),
            "Frame height": int(height),
            "Segmentation mask returned": has_mask,
            "Image position": position,
            "Distance alert": "not enabled: calibration is insufficient",
        })
    return objects, rows


DIAG = {"started": monotonic(), "ok": 0, "errors": 0, "last_ms": 0.0, "recent_errors": [], "client_msgs": []}
DIAG_LOCK = Lock()
ERROR_LOG = script_folder / "road_hazard_errors.log"


def diag_error(where, message):
    """Remember the error (shown in the Diagnostics panel) and append it to a log file."""
    import time as _time
    import traceback as _tb
    stamp = _time.strftime("%Y-%m-%d %H:%M:%S")
    with DIAG_LOCK:
        DIAG["errors"] += 1
        DIAG["recent_errors"] = (DIAG["recent_errors"] + [f"{stamp} [{where}] {message}"])[-10:]
    try:
        with open(ERROR_LOG, "a", encoding="utf-8") as handle:
            handle.write(f"{stamp} [{where}] {message}\n")
            if where == "server":
                handle.write(_tb.format_exc() + "\n")
    except Exception:
        pass


def diagnose_report(service, client_id=""):
    with DIAG_LOCK:
        report = {
            "uptime_s": round(monotonic() - DIAG["started"]),
            "frames_ok": DIAG["ok"],
            "frames_failed": DIAG["errors"],
            "last_ms": DIAG["last_ms"],
            "recent_errors": list(DIAG["recent_errors"]),
        }
    try:
        names = list(yolo.names.values()) if isinstance(yolo.names, dict) else list(yolo.names)
    except Exception:
        names = []
    report.update({
        "model_file": str(yolo_checkpoint),
        "model_file_exists": Path(str(yolo_checkpoint)).exists(),
        "classes": len(names),
        "device": INFERENCE_DEVICE,
        "torch": getattr(torch, "__version__", "?"),
        "cuda": bool(torch.cuda.is_available()),
        "cpu_cores": os.cpu_count(), "thread_tuning": dict(TUNING), "torch_threads": (torch.get_num_threads() if hasattr(torch, "get_num_threads") else "?"),
        "openvino": bool(USE_OPENVINO),
        "low_light_boost": bool(LOW_LIGHT_ENABLED),
        "sessions": len(service.clients),
        "this_page_registered": client_id in service.clients,
        "error_log": str(ERROR_LOG),
    })
    return report


TUNING = {"state": "not started", "results": {}, "chosen": None}


def tune_cpu_threads():
    """Runs once in the background after start-up: times a few CPU thread counts on this
    computer and keeps the fastest, so the model is not slowed down by a bad setting."""
    global TORCH_THREADS
    if INFERENCE_DEVICE != "cpu" or os.environ.get("ROAD_HAZARD_THREADS", "").strip():
        TUNING["state"] = "skipped"
        return
    try:
        TUNING["state"] = "running"
        probe = np.zeros((480, 640, 3), dtype=np.uint8)
        probe[:, :] = (90, 90, 90)
        candidates = []
        for count in (TORCH_THREADS, 2, 1, 4, 6):
            if 1 <= count <= max(1, _CORES) and count not in candidates:
                candidates.append(count)
        default = TORCH_THREADS
        for count in candidates:
            TORCH_THREADS = count
            times = []
            for _ in range(3):
                started = monotonic()
                predict_objects(yolo, probe, 320, 0.05)
                times.append((monotonic() - started) * 1000)
            TUNING["results"][count] = round(min(times[1:]))
            if times[-1] > 8000:      # the computer is badly overloaded: stop testing
                break
        best = min(TUNING["results"], key=TUNING["results"].get)
        if TUNING["results"][best] > 0.85 * TUNING["results"].get(default, 1e9):
            best = default            # only change when it is clearly faster
        TORCH_THREADS = best
        TUNING["chosen"] = best
        TUNING["state"] = "done"
    except Exception as error:
        TORCH_THREADS = TUNING.get("chosen") or TORCH_THREADS
        TUNING["state"] = f"failed: {error}"
        diag_error("tuning", str(error))


TRACK_SIDE = 224          # motion is measured on a small grey copy of each frame
TRACK_MAX_AGE_S = 3.0     # tracked masks are hidden if the detector has not confirmed them for this long


def track_gray(frame_bgr):
    """Small grey copy of a frame, and its scale relative to the frame."""
    height, width = frame_bgr.shape[:2]
    scale = min(1.0, TRACK_SIDE / float(max(height, width)))
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA)
    return gray, scale


_LK_PARAMS = dict(
    winSize=(21, 21), maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
)


def _feature_points(gray, poly_small, limit=30):
    """Points inside an object that can be followed from frame to frame."""
    mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(poly_small).astype(np.int32)], 255)
    points = cv2.goodFeaturesToTrack(gray, limit, 0.01, 3, mask=mask)
    if points is None or len(points) < 3:
        # Plain surfaces: follow the outline itself.
        step = max(1, len(poly_small) // 16)
        points = poly_small[::step].astype(np.float32).reshape(-1, 1, 2)
    return points.astype(np.float32)


class MotionTracker:
    """Moves the latest detections along with the picture between two detector runs,
    so masks and labels keep up with a video or camera that plays faster than the
    model can analyse (every frame is followed; the model refreshes the masks in the
    background)."""

    def __init__(self):
        self.lock = Lock()
        self._clear("")

    def _clear(self, source):
        self.source = source
        self.meta, self.states, self.rows = [], [], []
        self.gray, self.frame_id, self.scale, self.size = None, -1, 1.0, (0, 0)
        self.imgsz, self.det_ms, self.boosted, self.det_time = 0, 0, False, 0.0

    def reset(self, source):
        with self.lock:
            self._clear(source)

    @staticmethod
    def _move_states(states, prev, cur, scale, size):
        width, height = size
        for state in states:
            feats = state["feats"]
            if feats is None or len(feats) < 1:
                continue
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, cur, feats, None, **_LK_PARAMS)
            ok = ok.reshape(-1) == 1
            if int(ok.sum()) < 2:
                continue
            a = feats[ok].reshape(-1, 2)
            b = nxt[ok].reshape(-1, 2)
            matrix = None
            if len(a) >= 4:
                matrix, inliers = cv2.estimateAffinePartial2D(
                    a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
                if matrix is not None:
                    factor = float(np.hypot(matrix[0, 0], matrix[1, 0]))
                    if not 0.85 <= factor <= 1.18:
                        matrix = None
                    elif inliers is not None and int(inliers.sum()) >= 3:
                        keep = inliers.reshape(-1) == 1
                        a, b = a[keep], b[keep]
            if matrix is None:
                shift = np.median(b - a, axis=0)
                matrix = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=np.float64)
            linear, offset = matrix[:, :2], matrix[:, 2]
            poly = state["poly"] @ linear.T + offset / scale
            poly[:, 0] = np.clip(poly[:, 0], 0, width - 1)
            poly[:, 1] = np.clip(poly[:, 1], 0, height - 1)
            state["poly"] = poly.astype(np.float32)
            state["feats"] = b.reshape(-1, 1, 2).astype(np.float32)
            if len(b) < 10:      # top up the followed points inside the moved outline
                extra = _feature_points(cur, state["poly"] * scale, limit=30)
                state["feats"] = np.concatenate([state["feats"], extra])[:40]

    @staticmethod
    def _make_state(obj, gray, scale):
        poly = np.array(obj["poly"], dtype=np.float32).reshape(-1, 2)
        return {"poly": poly, "feats": _feature_points(gray, poly * scale)}

    def set_detection(self, source, frame_id, gray, scale, size, objects, rows, imgsz, det_ms, boosted):
        with self.lock:
            if source != self.source:
                return
            states = [self._make_state(o, gray, scale) for o in objects]
            if self.gray is not None and self.frame_id > frame_id and self.gray.shape == gray.shape:
                # Newer frames were already shown: bring these masks up to date.
                self._move_states(states, gray, self.gray, scale, size)
            else:
                self.gray, self.frame_id, self.scale, self.size = gray, frame_id, scale, size
            self.meta = [{k: o[k] for k in ("tid", "name", "conf", "color", "box_only")} for o in objects]
            self.states, self.rows = states, rows
            self.imgsz, self.det_ms, self.boosted, self.det_time = imgsz, det_ms, boosted, monotonic()

    def advance(self, source, frame_id, gray, scale, size):
        with self.lock:
            if source != self.source:
                self._clear(source)
            if self.gray is None or self.gray.shape != gray.shape:
                self.states, self.meta, self.rows = [], [], []
                self.gray, self.frame_id, self.scale, self.size = gray, frame_id, scale, size
            elif frame_id > self.frame_id:
                if self.states:
                    self._move_states(self.states, self.gray, gray, self.scale, self.size)
                self.gray, self.frame_id = gray, frame_id
            return self._output()

    def _output(self):
        if not self.states or monotonic() - self.det_time > TRACK_MAX_AGE_S:
            return [], []
        width, height = self.size
        objects = []
        for meta, state in zip(self.meta, self.states):
            poly = state["poly"]
            x1, y1 = float(poly[:, 0].min()), float(poly[:, 1].min())
            x2, y2 = float(poly[:, 0].max()), float(poly[:, 1].max())
            if meta["box_only"]:
                outline = [[round(x1), round(y1)], [round(x2), round(y1)],
                           [round(x2), round(y2)], [round(x1), round(y2)]]
            else:
                outline = np.rint(poly).astype(int).tolist()
            objects.append({**meta, "box": [round(x1), round(y1), round(x2), round(y2)], "poly": outline})
        return objects, self.rows


class DetectorService:
    """Local HTTP endpoint. The browser posts frames straight here, so
    images, video and camera frames never wait for a Streamlit rerun.
    Responses are tiny JSON (polygons, boxes, labels) drawn in the browser."""

    def __init__(self):
        self.clients = {}
        self.registry_lock = Lock()
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # Buffer the reply so headers and body leave in one packet.
            wbufsize = 1 << 16

            def setup(self):
                super().setup()
                try:
                    # Without this, small replies can wait ~40 ms for a delayed ACK.
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

            def _send(self, status, payload=None):
                body = json.dumps(payload).encode("utf-8") if payload is not None else b""
                try:
                    self.send_response(status)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type")
                    self.send_header("Access-Control-Allow-Private-Network", "true")
                    self.send_header("Access-Control-Max-Age", "600")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    if body:
                        self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    # The page cancelled this request (new source or closed tab).
                    self.close_connection = True

            def do_OPTIONS(self):
                self._send(204)

            def do_GET(self):
                parsed = urlparse(self.path)
                query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
                try:
                    if parsed.path == "/diagnose":
                        self._send(200, diagnose_report(service, query.get("cid", "")))
                    elif parsed.path == "/selftest":
                        probe = np.zeros((480, 640, 3), dtype=np.uint8)
                        probe[:, :] = (90, 90, 90)
                        times = []
                        for _ in range(2):
                            started = monotonic()
                            predict_objects(yolo, probe, 320, 0.05)
                            times.append(round((monotonic() - started) * 1000))
                        self._send(200, {"ok": True, "ms": times[-1], "first_ms": times[0]})
                    elif parsed.path == "/benchmark":
                        count = max(1, min(32, int(query.get("t", "2"))))
                        probe = np.zeros((480, 640, 3), dtype=np.uint8)
                        probe[:, :] = (90, 90, 90)
                        _THREAD_STATE.threads = count
                        torch.set_num_threads(count)
                        times = []
                        for _ in range(3):
                            started = monotonic()
                            predict_objects(yolo, probe, 320, 0.05)
                            times.append(round((monotonic() - started) * 1000))
                        self._send(200, {"ok": True, "threads": count, "first_ms": times[0], "ms": min(times[1:])})
                    elif parsed.path == "/clientlog":
                        diag_error("browser", query.get("msg", "")[:300])
                        self._send(200, {"ok": True})
                    else:
                        self._send(200, {"ok": True})   # lets the page check that the detector is up
                except Exception as error:
                    diag_error("server", f"{parsed.path}: {error}")
                    self._send(200, {"ok": False, "error": str(error)})

            def do_POST(self):
                try:
                    query = parse_qs(urlparse(self.path).query)
                    params = {key: values[0] for key, values in query.items()}
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 8_000_000:
                        raise ValueError("Bad frame size.")
                    body = self.rfile.read(length)
                    started = monotonic()
                    result = service.process(params, body)
                    with DIAG_LOCK:
                        DIAG["ok"] += 1
                        DIAG["last_ms"] = round((monotonic() - started) * 1000)
                    self._send(200, result)
                except Exception as error:
                    if "session not found" not in str(error):
                        diag_error("server", str(error))
                    self._send(500, {"error": str(error)})

        # Warm up the sizes used first so the first real frame is not slowed by model start-up.
        try:
            warm = np.zeros((480, FRAME_MAX_SIDE, 3), dtype=np.uint8)
            for size in sorted({IMAGE_IMGSZ, AUTO_SIZES[len(AUTO_SIZES) // 2]}):
                predict_objects(yolo, warm, size, DETECTION_CONF_KEEP)
                if GENERAL_MODEL is not None:
                    predict_objects(GENERAL_MODEL, warm, size, GENERAL_CONF, 1000)
        except Exception as error:
            print(f"Model warm-up skipped: {error}")

        host = os.environ.get("ROAD_HAZARD_API_HOST", "127.0.0.1")
        port = int(os.environ.get("ROAD_HAZARD_API_PORT", "0"))
        class QuietServer(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                import sys as _sys
                error = _sys.exc_info()[1]
                if not isinstance(error, (ConnectionError, TimeoutError, OSError)):
                    diag_error("server", f"request from {client_address}: {error!r}")

        self.server = QuietServer((host, port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        Thread(target=self.server.serve_forever, daemon=True).start()
        Thread(target=tune_cpu_threads, daemon=True).start()

    def register(self, client_id, alert_bus):
        with self.registry_lock:
            created = client_id not in self.clients
            client = self.clients.setdefault(client_id, {
                "lock": Lock(), "stabilizer": FrameClassStabilizer(),
                "state_lock": Lock(), "tracker": MotionTracker(), "trk_last_id": -1,
                "latest": None, "event": Event(),
                "gen": 0, "source": "", "stab_source": None, "last_id": -1,
                "auto_index": len(AUTO_SIZES) // 2, "auto_ema": None, "auto_n": 0,
            })
            client["bus"] = alert_bus
            if created:
                Thread(target=self._worker, args=(client,), daemon=True).start()

    def _worker(self, client):
        """Runs the model on the newest frame the browser sent, again and again."""
        while True:
            client["event"].wait()
            client["event"].clear()
            with client["state_lock"]:
                job, client["latest"] = client["latest"], None
            if job is None:
                continue
            try:
                self._detect_job(client, job)
            except Exception as error:
                diag_error("worker", str(error))

    def _detect_job(self, client, job):
        source, generation, params = job["source"], job["generation"], job["params"]
        with client["lock"]:
            if generation < client["gen"] or client["source"] != source:
                return
            if client["stab_source"] != source:
                client["stabilizer"].reset()
                client["stab_source"] = source
                client["last_id"] = -1
            quality = params.get("q", DEFAULT_QUALITY)
            auto = quality not in QUALITY_IMGSZ
            imgsz = AUTO_SIZES[client["auto_index"]] if auto else QUALITY_IMGSZ[quality]
            client["stabilizer"].stale_seconds = 5.0
            if params.get("s", "normal") == "high":
                new_conf, keep_conf = SENSITIVE_CONF_NEW, SENSITIVE_CONF_KEEP
            else:
                new_conf, keep_conf = DETECTION_CONF_NEW, DETECTION_CONF_KEEP
            model_frame, boosted = brighten_if_dark(job["frame"])
            started = monotonic()
            objects, rows = analyze_stream_frame(
                model_frame, client["stabilizer"], imgsz=imgsz,
                min_new_conf=new_conf, keep_conf=keep_conf,
            )
            elapsed = monotonic() - started
            if auto:
                self._adapt(client, elapsed)
            if generation < client["gen"]:
                return
            _, language = client["bus"].settings()
            client["bus"].publish_batch(rows, language, interval_s=1.5)
        client["tracker"].set_detection(
            source, job["frame_id"], job["gray"], job["scale"], job["size"],
            objects, rows, int(imgsz), int(elapsed * 1000), bool(boosted))

    def _process_tracked(self, client, params, frame, base, generation, source, frame_id, started):
        """Live camera and real-time video: answer every frame at once with the latest
        masks moved along with the picture; the model works on the newest frame meanwhile."""
        gray, scale = track_gray(frame)
        size = (int(frame.shape[1]), int(frame.shape[0]))
        with client["state_lock"]:
            if generation < client["gen"]:
                return {**base, "stale": True}
            if generation > client["gen"]:
                client["gen"], client["source"] = generation, source
            if client["source"] != source:
                client["source"] = source
            if client.get("trk_source") != source:
                client["trk_source"] = source
                client["trk_last_id"] = -1
                client["tracker"].reset(source)
            if frame_id <= client["trk_last_id"]:
                return {**base, "skipped": True}
            client["trk_last_id"] = frame_id
            client["latest"] = {
                "frame": frame, "gray": gray, "scale": scale, "size": size, "frame_id": frame_id,
                "source": source, "generation": generation, "params": params,
            }
        client["event"].set()
        tracker = client["tracker"]
        objects, rows = tracker.advance(source, frame_id, gray, scale, size)
        return {
            **base,
            "width": size[0],
            "height": size[1],
            "imgsz": int(tracker.imgsz),
            "ms": int(tracker.det_ms),
            "low_light": bool(tracker.boosted),
            "detections": rows,
            "direction_hint": direction_hint(rows),
            "objects": objects,
            "tracked": True,
        }

    def invalidate(self, client_id, source_id):
        """True when this token starts a newer source; older results go stale."""
        client = self.clients.get(client_id)
        generation = source_generation(source_id)
        if client is None or generation <= client["gen"]:
            return False
        client["gen"] = generation
        client["source"] = source_id
        return True

    @staticmethod
    def _adapt(client, elapsed):
        """Auto detail: move the inference size so one frame stays near the target time."""
        ema = client["auto_ema"]
        client["auto_ema"] = elapsed if ema is None else 0.7 * ema + 0.3 * elapsed
        client["auto_n"] += 1
        if client["auto_n"] < 4:
            return
        index = client["auto_index"]
        if client["auto_ema"] > AUTO_TARGET_S * 1.25 and index > 0:
            index -= 1
        elif client["auto_ema"] < AUTO_TARGET_S * 0.6 and index < len(AUTO_SIZES) - 1:
            index += 1
        else:
            return
        client["auto_index"], client["auto_ema"], client["auto_n"] = index, None, 0

    def process(self, params, jpeg_bytes):
        started = monotonic()
        client = self.clients.get(params.get("cid", ""))
        if client is None:
            raise ValueError("Detector session not found. Reload the page.")
        source = params.get("src", "")
        mode = params.get("mode", "")
        frame_id = int(params.get("id", "-1"))
        generation = source_generation(source)
        base = {"id": frame_id, "src": source, "mode": mode}
        if generation < client["gen"]:
            return {**base, "stale": True}
        # Decoding happens before the lock, so it overlaps with the previous
        # frame's inference.
        frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("The browser sent an unreadable image frame.")
        frame = resize_stream_frame(frame, max_side=FRAME_MAX_SIDE)
        if params.get("tr") == "1" and mode in ("video", "camera"):
            return self._process_tracked(client, params, frame, base, generation, source, frame_id, started)
        with client["lock"]:
            if generation < client["gen"]:
                return {**base, "stale": True}
            if generation > client["gen"]:
                client["gen"], client["source"] = generation, source
            if client["stab_source"] != source:
                client["stabilizer"].reset()
                client["stab_source"] = source
                client["last_id"] = -1
            # Frames of one source must be tracked in the order they were taken.
            if frame_id < client["last_id"]:
                return {**base, "skipped": True}
            client["last_id"] = frame_id
            # Stills always use the largest size; video and camera follow the
            # Detail setting chosen in the page.
            quality = params.get("q", DEFAULT_QUALITY)
            auto = mode != "image" and quality not in QUALITY_IMGSZ
            if mode == "image":
                imgsz = IMAGE_IMGSZ
            elif auto:
                imgsz = AUTO_SIZES[client["auto_index"]]
            else:
                imgsz = QUALITY_IMGSZ[quality]
            # Frames may arrive slowly, so remember tracked objects a little longer.
            client["stabilizer"].stale_seconds = 5.0
            # High sensitivity shows weaker detections too (webcam pictures are usually
            # noisier than the training pictures, so their scores are lower).
            if mode == "image":
                new_conf, keep_conf = IMAGE_CONF, DETECTION_CONF_KEEP
            elif params.get("s", "normal") == "high":
                new_conf, keep_conf = SENSITIVE_CONF_NEW, SENSITIVE_CONF_KEEP
            else:
                new_conf, keep_conf = DETECTION_CONF_NEW, DETECTION_CONF_KEEP
            model_frame, boosted = brighten_if_dark(frame)
            inference_started = monotonic()
            objects, rows = analyze_stream_frame(
                model_frame, client["stabilizer"], imgsz=imgsz,
                min_new_conf=new_conf, keep_conf=keep_conf,
            )
            if auto:
                self._adapt(client, monotonic() - inference_started)
            if generation < client["gen"]:  # media changed during inference
                return {**base, "stale": True}
            bus = client["bus"]
            _, language = bus.settings()
            bus.publish_batch(rows, language, interval_s=1.5)
        return {
            **base,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "imgsz": int(imgsz),
            "ms": int((monotonic() - started) * 1000),
            "low_light": bool(boosted),
            "detections": rows,
            "direction_hint": direction_hint(rows),
            "objects": objects,
        }


@st.cache_resource
def get_detector_service():
    return DetectorService()


def direction_hint(rows):
    """Give conservative image-side context, never an asserted safe route."""
    sectors = {"left": 0, "center": 0, "right": 0}
    for row in rows:
        sector = row.get("Image position")
        if sector in sectors:
            sectors[sector] += 1
    if not rows:
        return "No objects detected; a safe direction cannot be determined."
    if sectors["center"] > 0:
        return (
            "Stop and verify. An object is detected near the center of the camera image. "
            "The camera cannot confirm a safe route."
        )
    visible = [side for side, count in sectors.items() if count]
    if visible:
        side_text = ", ".join(visible)
        return (
            f"Objects are visible in the {side_text} of the camera image. "
            "A safe direction cannot be determined from detections alone. "
            "Stop and verify with a mobility aid or companion."
        )
    return (
        "Objects were detected, but their image position is unavailable. "
        "A safe direction cannot be determined; stop and verify."
    )


def direction_hint_amharic(rows):
    if not rows:
        return "አሁን የመንገድ ምልከታ የለም። ቆም ብለው በነጭ አገዳ ወይም በአጋዥ ያረጋግጡ።"
    sectors = {"left": 0, "center": 0, "right": 0}
    for row in rows:
        side = row.get("Image position")
        if side in sectors:
            sectors[side] += 1
    if sectors["center"] > 0:
        return "ቆም ብለው ያረጋግጡ። በካሜራው ምስል መሀል አካባቢ ነገር ታይቷል። ካሜራው ደህና መንገድ መሆኑን ማረጋገጥ አይችልም።"
    visible = [side for side, count in sectors.items() if count]
    if visible:
        side_names = {"left": "ግራ", "center": "መሀል", "right": "ቀኝ"}
        side_text = "፣ ".join(side_names[side] for side in visible)
        return (
            f"በካሜራው ምስል {side_text} ነገሮች ታይተዋል። "
            "ከእነዚህ ምልክቶች ብቻ ደህና መንገድ መወሰን አይቻልም። "
            "ቆም ብለው በነጭ አገዳ ወይም በአጋዥ ያረጋግጡ።"
        )
    return "ነገሮች ተለይተዋል፣ ግን በምስሉ ያሉበት አቅጣጫ አልታወቀም። ቆም ብለው በነጭ አገዳ ያረጋግጡ።"


CONTROL_HTML = """
<div class="controls">
  <button id="camera">Start camera</button>
  <button id="alarm">Enable alarms</button>
  <button id="repeat">Say again</button>
  <button id="guide">Path guidance</button>
  <button id="voice">Enable voice commands</button>
  <label for="language">Alert language</label>
  <select id="language">
    <option value="en-US">English</option>
    <option value="am-ET">Amharic</option>
  </select>
  <span id="status" role="status">Voice commands off</span>
</div>
"""

CONTROL_CSS = """
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
button,select{min-height:44px;padding:9px 12px;border:0;border-radius:8px;font-size:15px;font-weight:700}
button{cursor:pointer;color:white;background:#334155}
#camera{background:#059669}#alarm{background:#b91c1c}#repeat{background:#1d4ed8}#guide{background:#7c3aed}
#status{flex-basis:100%;font-size:13px}
"""

CONTROL_JS = """
export default function(component){
  const {parentElement,data,setTriggerValue,setStateValue}=component;
  window.roadHazardCurrentData=data;
  const camera=parentElement.querySelector('#camera');
  const alarm=parentElement.querySelector('#alarm');
  const repeat=parentElement.querySelector('#repeat');
  const guide=parentElement.querySelector('#guide');
  const voice=parentElement.querySelector('#voice');
  const language=parentElement.querySelector('#language');
  const status=parentElement.querySelector('#status');
  let cameraOn=(typeof window.roadHazardCameraWanted==='boolean')?window.roadHazardCameraWanted:Boolean(data.camera_active);
  let alarmsOn=Boolean(data.alarms_enabled);
  let lastMessage=window.roadHazardLastMessage||'';
  let lastSequence=window.roadHazardLastSequence||0;
  let recognition=window.roadHazardRecognition||null;
  const audioRegistry=window.__roadHazardControlAudio||(window.__roadHazardControlAudio=new WeakMap());
  let activeAudio=audioRegistry.get(parentElement)||[];
  const amharicCueText={
    'alerts/hazard_detected':'ማስጠንቀቂያ።',
    'objects/person':'ሰው','objects/pit':'ጉድጓድ','objects/obstacle':'እንቅፋት',
    'objects/step':'ደረጃ','objects/stairs':'መወጣጫ ደረጃዎች',
    'objects/damaged_road':'የተበላሸ መንገድ','objects/pile_of_stones':'የድንጋይ ክምር',
    'objects/pole':'ምሰሶ','objects/water_and_mud':'ውሃና ጭቃ',
    'objects/pithole':'የመንገድ ጉድጓድ','objects/building':'ሕንፃ',
    'objects/fence':'አጥር','objects/cable':'ገመድ','objects/bridge':'ድልድይ',
    'objects/curve':'ጥምዝ መንገድ','objects/car':'መኪና','objects/bicycle':'ብስክሌት',
    'positions/left':'በግራ','positions/center':'በመሀል','positions/right':'በቀኝ',
    'recommendations/verify_path':'እባክዎ መንገዱን ያረጋግጡ።',
    'recommendations/left_has_fewer_detections':'በግራ ያነሱ ነገሮች ታይተዋል።',
    'recommendations/center_has_fewer_detections':'በመሀል ያነሱ ነገሮች ታይተዋል።',
    'recommendations/right_has_fewer_detections':'በቀኝ ያነሱ ነገሮች ታይተዋል።',
    'recommendations/stop':'ቆም ይበሉ።',
    'controls/camera_started':'ካሜራው ተጀምሯል።','controls/camera_stopped':'ካሜራው ተዘግቷል።',
    'controls/alerts_enabled':'የድምፅ ማስጠንቀቂያ በርቷል።',
    'controls/alerts_disabled':'የድምፅ ማስጠንቀቂያ ጠፍቷል።',
    'controls/say_again':'እንደገና እነግርዎታለሁ።',
    'controls/language_english':'ቋንቋው እንግሊዝኛ ሆኗል።',
    'controls/language_amharic':'ቋንቋው አማርኛ ሆኗል።',
    'controls/voice_commands_enabled':'የድምፅ ትዕዛዞች በርተዋል።',
    'controls/voice_commands_disabled':'የድምፅ ትዕዛዞች ጠፍተዋል።'
  };

  language.value=data.alert_language||'en-US';
  camera.textContent=cameraOn?'Close camera':'Start camera';
  alarm.textContent=alarmsOn?'Disable alarms':'Enable alarms';

  function speak(text){
    if(!text||!('speechSynthesis'in window))return;
    speechSynthesis.cancel();
    const utterance=new SpeechSynthesisUtterance(text);
    utterance.lang=language.value;
    speechSynthesis.speak(utterance);
  }
  function playSequence(keys,fallback){
    const current=window.roadHazardCurrentData||{};
    const cueKeys=keys||[];
    const sources=cueKeys.map(key=>(current.audio_sources||{})[key]);
    if(!cueKeys.length || (sources.some(source=>!source) && current.alert_language!=='am-ET')){speak(fallback);return;}
    if('speechSynthesis'in window)speechSynthesis.cancel();
    activeAudio.forEach(audio=>{audio.pause();audio.src='';});
    activeAudio=[];
    audioRegistry.set(parentElement,activeAudio);
    const audioToken=(window.roadHazardAudioToken||0)+1;
    window.roadHazardAudioToken=audioToken;
    let index=0;
    const next=()=>{
      if(window.roadHazardAudioToken!==audioToken||index>=cueKeys.length)return;
      const key=cueKeys[index], source=sources[index++];
      if(source){
        const audio=new Audio(source);activeAudio.push(audio);audioRegistry.set(parentElement,activeAudio);
        audio.onended=next;audio.onerror=next;audio.play().catch(next);
      }else{
        const text=amharicCueText[key];
        if(!text || !('speechSynthesis'in window)){next();return;}
        const utterance=new SpeechSynthesisUtterance(text);utterance.lang='am-ET';
        utterance.onend=next;utterance.onerror=next;speechSynthesis.speak(utterance);
      }
    };
    next();
  }
  const control=(name,fallback)=>playSequence(['controls/'+name],fallback);
  // The camera is opened by the media component straight from this click (not after
  // a round trip through Streamlit), so it starts at once and in the same way every time.
  function cameraSignal(on){
    window.roadHazardCameraWanted=Boolean(on);
    window.dispatchEvent(new CustomEvent('roadhazard-camera',{detail:{on:Boolean(on)}}));
  }
  window.roadHazardCameraButtonSync=on=>{cameraOn=Boolean(on);camera.textContent=cameraOn?'Close camera':'Start camera';};
  const priorLanguage=window.roadHazardLastLanguage;
  if(priorLanguage && priorLanguage!==language.value){
    control(language.value==='am-ET'?'language_amharic':'language_english',language.value==='am-ET'?'ቋንቋው አማርኛ ነው':'Language set to English');
  }
  window.roadHazardLastLanguage=language.value;
  function repeatLast(){
    const current=window.roadHazardCurrentData||{};
    const latestMessage=window.roadHazardLastMessage||lastMessage;
    const sayAgain=(current.audio_sources||{})['controls/say_again'];
    if(!sayAgain){playSequence(current.alert_cues||[],latestMessage);return;}
    const cue=new Audio(sayAgain);
    cue.onended=()=>playSequence(current.alert_cues||[],latestMessage);
    cue.onerror=()=>playSequence(current.alert_cues||[],latestMessage);
    cue.play().catch(()=>playSequence(current.alert_cues||[],latestMessage));
  }
  function sayGuidance(){
    const current=window.roadHazardCurrentData||{};
    const recommendation=language.value==='am-ET'
      ?(current.recommendation_amharic||'አሁን የመንገድ ምልከታ የለም። ቆም ብለው በነጭ አገዳ ወይም በአጋዥ ያረጋግጡ።')
      :(current.recommendation||'No image-side guidance is available yet. Stop and check the path with a mobility aid or companion.');
    const directionSignal=(current.recommendation||'').toLowerCase();
    const cues=[];
    if(directionSignal.includes('stop'))cues.push('recommendations/stop');
    for(const side of ['left','center','right']){
      if(directionSignal.includes(side))cues.push('positions/'+side);
    }
    cues.push('recommendations/verify_path');
    playSequence(cues,recommendation);
  }

  if(data.alert_message){
    lastMessage=data.alert_message;
    window.roadHazardLastMessage=lastMessage;
  }
  if(data.alert_sequence>lastSequence && data.alert_message && alarmsOn){
    playSequence(data.alert_cues||[],lastMessage);
  }
  lastSequence=data.alert_sequence||0;
  window.roadHazardLastSequence=lastSequence;

  camera.onclick=()=>{
    cameraOn=!cameraOn;
    camera.textContent=cameraOn?'Close camera':'Start camera';
    cameraSignal(cameraOn);
    setTriggerValue('camera_command',cameraOn?'start':'stop');
    control(cameraOn?'camera_started':'camera_stopped',cameraOn?'Camera started':'Camera stopped');
  };
  alarm.onclick=()=>{
    alarmsOn=!alarmsOn;
    alarm.textContent=alarmsOn?'Disable alarms':'Enable alarms';
    setTriggerValue('alarm_command',alarmsOn?'enable':'disable');
    control(alarmsOn?'alerts_enabled':'alerts_disabled',alarmsOn?'Spoken alarms enabled':'Spoken alarms disabled');
  };
  repeat.onclick=repeatLast;
  guide.onclick=sayGuidance;
  language.onchange=()=>{
    setStateValue('alert_language',language.value);
    if(recognition){recognition.lang=language.value;recognition.stop();}
  };
  voice.onclick=()=>{
    const SpeechRecognition=window.SpeechRecognition||window.webkitSpeechRecognition;
    if(!SpeechRecognition){status.textContent='Voice recognition unavailable in this browser';return;}
    if(recognition){
      recognition.onend=null;recognition.stop();recognition=null;
      window.roadHazardRecognition=null;status.textContent='Voice commands off';
      voice.textContent='Enable voice commands';control('voice_commands_disabled',language.value==='am-ET'?'የድምፅ ትዕዛዞች ጠፍተዋል':'Voice commands disabled');return;
    }
    recognition=new SpeechRecognition();
    recognition.lang=language.value;
    recognition.continuous=true;
    recognition.interimResults=false;
    recognition.onresult=event=>{
      const text=event.results[event.results.length-1][0].transcript.toLowerCase().trim();
      if(/አማርኛ|amharic/.test(text)){language.value='am-ET';setStateValue('alert_language','am-ET');recognition.lang='am-ET';}
      else if(/english|እንግሊዝኛ/.test(text)){language.value='en-US';setStateValue('alert_language','en-US');recognition.lang='en-US';}
      if(/start|begin|journey/.test(text)||/ካሜራ.*ጀምር|ንገረኝ|ጀምርልኝ/.test(text)){
        cameraOn=true;camera.textContent='Close camera';cameraSignal(true);setTriggerValue('camera_command','start');control('camera_started',language.value==='am-ET'?'ካሜራው ተጀምሯል':'Camera started');
      }else if(/camera.*(stop|close|end)/.test(text)||/ካሜራ.*(ዝጋ|ጨርስ|አቋርጥ)/.test(text)){
        cameraOn=false;camera.textContent='Start camera';cameraSignal(false);setTriggerValue('camera_command','stop');control('camera_stopped',language.value==='am-ET'?'ካሜራው ተዘግቷል':'Camera stopped');
      }else if(/enable.*alarm|alarm on|speak on/.test(text)||/ድምፅ.*ክፈት/.test(text)){
        alarmsOn=true;alarm.textContent='Disable alarms';setTriggerValue('alarm_command','enable');control('alerts_enabled',language.value==='am-ET'?'ማስጠንቀቂያ ድምፅ በርቷል':'Spoken alarms enabled');
      }else if(/disable.*alarm|alarm off|mute/.test(text)||/ድምፅ.*ዝጋ/.test(text)){
        alarmsOn=false;alarm.textContent='Enable alarms';setTriggerValue('alarm_command','disable');control('alerts_disabled',language.value==='am-ET'?'ማስጠንቀቂያ ድምፅ ጠፍቷል':'Spoken alarms disabled');
      }else if(/recommend|direction|where should i go/.test(text)||/ወዴት ልሂድ/.test(text)){
        sayGuidance();
      }else if(/repeat|say again|what/.test(text)||/ምን አልክ|ድግምልኝ|አልሰሁም|ምንድን አለ|ወዴት ልሂድ/.test(text)){
        repeatLast();setTriggerValue('alarm_command','repeat');
      }
    };
    recognition.onerror=event=>{
      status.textContent='Voice error: '+event.error;
      if(event.error==='not-allowed'||event.error==='service-not-allowed'){
        recognition.onend=null;window.roadHazardRecognition=null;recognition=null;
        voice.textContent='Enable voice commands';
      }
    };
    recognition.onend=()=>{if(window.roadHazardRecognition===recognition){try{recognition.start()}catch(_){}}};
    window.roadHazardRecognition=recognition;
    recognition.start();
    status.textContent='Listening in '+(language.value==='am-ET'?'Amharic':'English');
    voice.textContent='Disable voice commands';
    control('voice_commands_enabled',language.value==='am-ET'?'የድምፅ ትዕዛዞች በርተዋል':'Voice commands enabled');
  };
  return ()=>{};
}
"""

MEDIA_HTML = """
<div class="media-app">
  <div class="media-pick-row">
    <label class="media-pick" for="media-file">Upload image or video</label>
    <input id="media-file" type="file" accept="image/*,video/*">
    <button id="media-clear" type="button">Clear</button>
    <label class="media-opt" for="media-video-mode">Video</label>
    <select id="media-video-mode">
      <option value="realtime">Real-time (skips frames if needed)</option>
      <option value="medium">Medium (half speed, more frames)</option>
      <option value="exact">Every frame (slower)</option>
    </select>
    <label class="media-opt" for="media-sens">Sensitivity</label>
    <select id="media-sens">
      <option value="auto">Auto (high for camera)</option>
      <option value="normal">Normal</option>
      <option value="high">High</option>
    </select>
    <label class="media-opt" for="media-quality">Detail</label>
    <select id="media-quality">
      <option value="auto">Auto (fastest that keeps up)</option>
      <option value="fast">Fast</option>
      <option value="balanced">Balanced</option>
      <option value="accurate">Accurate</option>
    </select>
    <span id="media-file-info"></span>
  </div>
  <div class="media-upload-note">Files stay in your browser; the detector receives only resized frames.</div>
  <div id="media-status" role="status">Choose an image or video, or press Start camera.</div>
  <details id="media-diag" class="media-diag">
    <summary>Diagnostics (open this if detection does not work)</summary>
    <div class="media-diag-buttons">
      <button id="media-diag-run" type="button">Run self-test</button>
      <button id="media-diag-bench" type="button">Speed test</button>
      <button id="media-diag-copy" type="button">Copy report</button>
    </div>
    <pre id="media-diag-out">Press "Run self-test".</pre>
  </details>
  <div id="media-image-pair" class="media-image-pair" hidden>
    <figure><figcaption>Original image</figcaption><img id="media-original" alt="Uploaded original image"></figure>
    <figure><figcaption>Detected objects, masks, and labels</figcaption><img id="media-prediction" alt="Image with detection masks and labels"></figure>
  </div>
  <div id="media-video-stage" class="media-video-stage" hidden>
    <figure id="media-detected-video-pane">
      <figcaption>Video with live masks and labels</figcaption>
      <div class="media-video-screen">
        <video id="media-video" playsinline></video>
        <canvas id="media-detected-frame" aria-label="Live colored masks, boxes, and labels" hidden></canvas>
        <button id="media-fs-exit" type="button" title="Exit full screen">&#x2715; Exit full screen</button>
      </div>
      <div class="media-fs-row"><button id="media-fs-toggle" type="button" title="Full screen">&#x26F6; Full screen</button></div>
      <div id="media-video-controls" class="media-video-controls" hidden>
        <button id="media-play-toggle" type="button" aria-label="Play video" title="Play video">
          <svg class="media-play-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>
          <svg class="media-pause-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 5h4v14H6zm8 0h4v14h-4z"/></svg>
        </button>
        <input id="media-video-seek" type="range" min="0" max="1000" value="0" aria-label="Seek video">
        <span id="media-video-time">0:00 / 0:00</span>
        <button id="media-mute-toggle" type="button">Mute</button>
      </div>
    </figure>
  </div>
  <div id="media-detections" aria-live="polite"></div>
  <div id="media-guidance" role="status"></div>
</div>
"""

MEDIA_CSS = """
.media-app{width:100%;margin:8px 0 16px}
.media-pick-row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.media-pick{display:inline-block;padding:10px 14px;border-radius:8px;background:#2563eb;color:#fff;font-weight:700;cursor:pointer}
#media-file{position:absolute;width:1px;height:1px;opacity:0;overflow:hidden}
#media-clear{padding:10px 14px;border:0;border-radius:8px;background:#475569;color:#fff;font-weight:700;cursor:pointer}
#media-file-info{font-size:13px;color:#64748b}
.media-opt{font-size:13px;font-weight:600}
#media-video-mode,#media-quality,#media-sens{min-height:38px;padding:6px 8px;border-radius:8px;border:1px solid #94a3b8;font-size:14px}
.media-upload-note{font-size:12px;color:#64748b;padding-top:4px}
#media-status{padding:8px 0;color:#64748b;font-size:14px}
.media-diag{margin:6px 0;font-size:13px;color:#475569}
.media-diag summary{cursor:pointer}
.media-diag-buttons{display:flex;gap:8px;margin:6px 0}
#media-diag-out{white-space:pre-wrap;word-break:break-word;background:#f1f5f9;padding:8px;border-radius:6px;max-height:260px;overflow:auto;margin:0}
.media-image-pair{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.media-image-pair:not([hidden]){display:grid}
#media-image-pair[hidden],#media-video-stage[hidden]{display:none!important}
.media-image-pair figure{margin:0;min-width:0}
.media-image-pair figcaption{font-weight:600;margin:4px 0}
.media-image-pair img{display:block;width:100%;height:auto;border-radius:8px}
.media-video-stage{width:100%;max-width:none}
.media-video-stage figure{margin:0;min-width:0}
.media-video-stage figcaption{font-weight:600;line-height:1.4;margin:4px 0}
.media-video-screen{position:relative;width:100%;height:min(92vh,1400px);min-height:320px;line-height:0;background:#000;overflow:hidden}
.media-video-screen video{position:relative;z-index:1;display:block;width:100%;height:100%;max-height:100%;object-fit:contain;background:#000}
#media-detected-frame{position:absolute;z-index:2;inset:0;display:block;width:100%;height:100%;object-fit:contain;background:transparent;pointer-events:none}
#media-detected-frame[hidden]{display:none!important}
.media-fs-row{display:flex;justify-content:flex-end;padding:6px 0 0}
.media-fs-row button{padding:7px 12px;cursor:pointer}
#media-fs-exit{display:none;position:absolute;z-index:5;top:12px;right:12px;padding:8px 14px;border-radius:8px;border:0;background:rgba(15,23,42,.75);color:#fff;font-size:14px;line-height:1.2;cursor:pointer}
.media-video-screen:fullscreen #media-fs-exit{display:block}
.media-video-screen:-webkit-full-screen #media-fs-exit{display:block}
.media-video-screen:fullscreen{width:100vw;height:100vh;max-height:none;min-height:0}
.media-video-screen:fullscreen video{max-height:none;height:100%}
.media-video-screen:-webkit-full-screen{width:100vw;height:100vh;max-height:none;min-height:0}
.media-video-screen:-webkit-full-screen video{max-height:none;height:100%}
.media-video-controls{display:flex;align-items:center;gap:10px;padding:8px 0}
.media-video-controls[hidden]{display:none!important}
.media-video-controls button{padding:7px 12px;cursor:pointer}
#media-play-toggle{width:42px;height:38px;padding:7px;display:inline-flex;align-items:center;justify-content:center}
#media-play-toggle svg{width:22px;height:22px;fill:currentColor}
#media-play-toggle .media-pause-icon{display:none}
#media-play-toggle.is-playing .media-play-icon{display:none}
#media-play-toggle.is-playing .media-pause-icon{display:block}
.media-video-stage:not(.camera-mode) .media-video-screen{cursor:pointer}
#media-video-seek{flex:1;min-width:80px}
#media-video-time{font-variant-numeric:tabular-nums;font-size:13px;white-space:nowrap}
.media-video-stage.camera-mode .media-video-screen{height:min(92vh,1400px);min-height:320px}
/* Use the whole browser width (not just the page's padded column). */
@media(min-width:601px){
  .media-video-screen{width:calc(100vw - 24px);max-width:none;margin-left:calc(50% - 50vw + 12px)}
  .media-video-screen:fullscreen{width:100vw;margin-left:0}
  .media-video-screen:-webkit-full-screen{width:100vw;margin-left:0}
}
/* Keep the matching, fully annotated sample frame above its video source. */
.media-video-stage.camera-mode #media-video-controls{display:none!important}
@media(max-width:600px){.media-video-screen,.media-video-stage.camera-mode .media-video-screen{height:72vh;min-height:280px}}
#media-detections{font-size:14px;padding:5px 0}
#media-guidance{font-size:14px;font-weight:600;padding:4px 0;color:#b45309}
"""

MEDIA_JS = r"""
// Stops everything a component instance started (camera, requests, timers).
function disposeState(s){
  if(!s||s.dead)return;
  s.dead=true;s.cameraToken++;s.stepToken++;s.cameraAttempt++;s.rtActive=false;s.videoWantedPlaying=false;
  for(const controller of s.aborts){try{controller.abort();}catch(_){}}
  s.aborts.clear();s.pending.clear();s.epoch++;
  if(s.stream){try{s.stream.getTracks().forEach(track=>track.stop());}catch(_){}s.stream=null;}
  if(s.wake){try{s.wake.release();}catch(_){}s.wake=null;}
  if(s.supervisor){clearInterval(s.supervisor);s.supervisor=0;}
  if(s.stopLoop){try{s.stopLoop();}catch(_){}}
}

export default function(component){
  const {parentElement,data,setTriggerValue,setStateValue}=component;
  const get=id=>parentElement.querySelector(id);
  const file=get('#media-file'), clear=get('#media-clear'), status=get('#media-status'), fileInfo=get('#media-file-info');
  const modeSelect=get('#media-video-mode'), qualitySelect=get('#media-quality'), sensSelect=get('#media-sens');
  const imagePair=get('#media-image-pair'), original=get('#media-original'), prediction=get('#media-prediction');
  const stage=get('#media-video-stage'), video=get('#media-video'), overlay=get('#media-detected-frame');
  const videoControls=get('#media-video-controls'), playToggle=get('#media-play-toggle'), seek=get('#media-video-seek'), timeLabel=get('#media-video-time'), muteToggle=get('#media-mute-toggle');
  const detections=get('#media-detections'), guidance=get('#media-guidance');
  const MAX_SIDE=640;            // longest side of frames sent to the detector
  const MAX_INFLIGHT=2;          // video: frames being analyzed at once (hides encode + network time)
  const POOL_SIZE=6;             // reusable canvases that hold frames while they are analyzed
  const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const registry=window.__roadHazardMediaStates||(window.__roadHazardMediaStates=new WeakMap());
  let state=registry.get(parentElement);
  if(state&&state.dead){registry.delete(parentElement);state=null;}
  if(!state){
    // Source numbers start from the clock, so they can never fall behind the
    // numbers the detector has already seen (even if this component restarts).
    state={mode:'',nextId:0,generation:Date.now(),sourceId:'',stream:null,objectUrl:null,
      pending:new Map(),aborts:new Set(),epoch:0,slotWaiters:[],backoffUntil:0,
      failedStart:false,starting:false,videoWantedPlaying:false,rtActive:false,atEnd:false,frameDur:1/30,base:0,totalFrames:0,uploadToken:0,
      stepToken:0,internalSeek:false,seekTimer:null,cameraToken:0,
      shown:null,shownCanvas:null,shownVersion:0,drawnVersion:-1,lastShownId:0,
      pool:[],poolIndex:0,cameraStartedAt:0,fpsEma:0,gapEma:0,lastResultAt:0,
      stopLoop:null,rafId:0,qualityInit:false,status:'',cameraError:'',failedAt:0,
      dead:false,recoverCount:0,lastRecover:0,wake:null,awakeWanted:false,supervisor:0,cameraAttempt:0,lastResync:0,resyncCount:0,offline:0,healthChecked:false};
    registry.set(parentElement,state);
    // Only one live instance may use the detector. A leftover one (for example
    // after Streamlit rebuilt the page) is shut down so the two cannot fight.
    const previous=window.__roadHazardActiveState;
    if(previous&&previous!==state)disposeState(previous);
    window.__roadHazardActiveState=state;
    const watched=state;
    watched.supervisor=window.setInterval(()=>{
      if(parentElement.isConnected!==false){watched.offline=0;return;}
      if(++watched.offline>10)disposeState(watched);
    },1000);
  }
  // 127.0.0.1 instead of "localhost": the detector listens on IPv4 only, and some
  // browsers try IPv6 first, which makes connections slow or flaky.
  const apiHost=window.location.hostname==='localhost'?'127.0.0.1':window.location.hostname;
  state.apiUrl='http://'+apiHost+':'+data.detector_port;
  state.clientId=data.client_id;
  if(!state.qualityInit){qualitySelect.value=data.default_quality||'balanced';state.qualityInit=true;}

  function sayStatus(text){state.status=text;status.textContent=text;if(/cannot|failed|could not|denied|not found|no camera|error|another dashboard/i.test(text))reportToServer(text);}
  // ---- Diagnostics: collects what the browser and the detector can see ----
  const diagOut=get('#media-diag-out');
  async function buildReport(runTest){
    const lines=[];
    const add=(k,v)=>lines.push(k+': '+v);
    add('time',new Date().toString());
    add('browser',navigator.userAgent);
    add('page',window.location.href);
    add('secure context (camera needs true)',window.isSecureContext);
    add('detector url',state.apiUrl);
    add('client id',state.clientId);
    add('wake lock supported',!!navigator.wakeLock);
    try{
      const devices=await navigator.mediaDevices.enumerateDevices();
      add('cameras found',devices.filter(d=>d.kind==='videoinput').length);
    }catch(e){add('cameras found','error: '+e.message);}
    try{
      const p=await navigator.permissions.query({name:'camera'});
      add('camera permission',p.state);
    }catch(e){add('camera permission','unknown');}
    add('camera running',!!state.stream);
    add('last status',state.status||'');
    try{
      const r=await fetch(state.apiUrl+'/diagnose?cid='+encodeURIComponent(state.clientId));
      const d=await r.json();
      for(const k of Object.keys(d))add('detector.'+k,Array.isArray(d[k])?(d[k].length?'\n    '+d[k].join('\n    '):'none'):d[k]);
    }catch(e){add('detector','CANNOT REACH ('+e.message+') - close old dashboard windows and run the launcher again');}
    if(runTest){
      try{
        const r=await fetch(state.apiUrl+'/selftest');
        const d=await r.json();
        add('model self-test',d.ok?('PASSED: '+d.ms+' ms per frame at size 320 (first run '+d.first_ms+' ms)'):('FAILED: '+d.error));
      }catch(e){add('model self-test','FAILED to run: '+e.message);}
    }
    return lines.join('\n');
  }
  get('#media-diag-run').addEventListener('click',async()=>{
    diagOut.textContent='Testing...';
    diagOut.textContent=await buildReport(true);
  });
  get('#media-diag-bench').addEventListener('click',async()=>{
    diagOut.textContent='Speed test: trying different CPU thread counts. This can take a minute...';
    const lines=['Speed test (milliseconds per frame at size 320, lower is better):'];
    for(const t of [1,2,4,6]){
      try{
        const r=await fetch(state.apiUrl+'/benchmark?t='+t);const d=await r.json();
        lines.push('  threads '+t+': '+(d.ok?d.ms+' ms (first '+d.first_ms+' ms)':'failed '+d.error));
      }catch(e){lines.push('  threads '+t+': failed '+e.message);break;}
      diagOut.textContent=lines.join('\n');
    }
    lines.push('Tell me these numbers. The app uses about half your CPU cores by default.');
    diagOut.textContent=lines.join('\n');
  });
  get('#media-diag-copy').addEventListener('click',async()=>{
    const text=diagOut.textContent.indexOf('browser:')>=0?diagOut.textContent:await buildReport(true);
    diagOut.textContent=text;
    try{await navigator.clipboard.writeText(text);sayStatus('Report copied. Paste it in your message.');}
    catch(_){const r=document.createRange();r.selectNodeContents(diagOut);const s=window.getSelection();s.removeAllRanges();s.addRange(r);sayStatus('Select and copy the report text (Ctrl+C).');}
  });
  // Tell the detector's error log about failures that only the browser can see.
  function reportToServer(msg){
    const now=Date.now();
    if(state.lastClientLog&&now-state.lastClientLog<5000)return;
    state.lastClientLog=now;
    try{fetch(state.apiUrl+'/clientlog?msg='+encodeURIComponent(msg),{mode:'cors'}).catch(()=>{});}catch(_){}
  }
  // While a camera or video is running, ask the browser not to let the screen/computer
  // go to sleep (sleep is a common reason a dashboard "stops working" later on).
  async function setAwake(on){
    try{
      if(on){
        if(!navigator.wakeLock||state.wake)return;
        const lock=await navigator.wakeLock.request('screen');
        if(!state.awakeWanted||state.dead){lock.release();return;}
        state.wake=lock;
        lock.addEventListener('release',()=>{if(state.wake===lock)state.wake=null;});
      }else if(state.wake){const lock=state.wake;state.wake=null;await lock.release();}
    }catch(_){state.wake=null;}
  }
  function keepAwake(on){state.awakeWanted=on;setAwake(on);}
  window.__roadHazardAwakeHandler=()=>{if(state.awakeWanted&&!state.wake&&!state.dead)setAwake(true);};
  if(!window.__roadHazardAwakeListener){
    window.__roadHazardAwakeListener=true;
    document.addEventListener('visibilitychange',()=>{
      if(document.visibilityState==='visible'&&window.__roadHazardAwakeHandler)window.__roadHazardAwakeHandler();
    });
  }
  if(!state.healthChecked){
    state.healthChecked=true;
    fetch(state.apiUrl+'/health').then(r=>r.json()).catch(()=>{
      sayStatus('Cannot reach the detector at '+state.apiUrl+'. Reload the page (Ctrl+F5). If it still fails, close old dashboard windows and run the launcher again.');
    });
  }

  // ---- Frames in flight: at most a few at a time, each tied to its own canvas ----
  function notifySlots(){
    const waiters=state.slotWaiters;state.slotWaiters=[];
    for(const check of waiters){if(!check())state.slotWaiters.push(check);}
  }
  function whenSlot(limit){
    return new Promise(resolve=>{
      const check=()=>{if(state.pending.size<limit){resolve();return true;}return false;};
      if(!check())state.slotWaiters.push(check);
    });
  }
  const whenIdle=()=>whenSlot(1);
  function resetPending(){
    for(const controller of state.aborts){try{controller.abort();}catch(_){}}
    state.aborts.clear();state.pending.clear();state.epoch++;
    notifySlots();
  }
  function setShown(canvas){
    state.shown=canvas;state.shownVersion++;
    overlay.hidden=!canvas;
  }
  function clearLive(){setShown(null);}
  function stopCameraCapture(){state.cameraToken++;}
  function stopStream(){
    stopCameraCapture();
    if(state.stream){state.stream.getTracks().forEach(track=>track.stop());state.stream=null;}
    video.pause();
    if(video.srcObject)video.srcObject=null;
  }
  function hideMedia(){imagePair.hidden=true;stage.hidden=true;detections.textContent='';guidance.textContent='';}
  // A new source number makes the detector forget old tracks and ignore old results.
  function newSource(prefix){
    state.generation=Math.max(state.generation+1,Date.now());
    state.sourceId=prefix+'-'+state.generation;
    state.lastResultAt=0;state.fpsEma=0;state.gapEma=0;
    setTriggerValue('media_clear',state.sourceId);
  }
  // If the detector ever rejects the current source as out of date, start a fresh one.
  function resync(){
    resetPending();
    newSource((state.mode||'source')+'-sync');
  }

  // ---- Copy a frame into a pooled canvas (the analyzed frame is kept until its result arrives) ----
  function grab(source,sw,sh){
    const scale=Math.min(1,MAX_SIDE/Math.max(sw,sh));
    const w=Math.max(1,Math.round(sw*scale)), h=Math.max(1,Math.round(sh*scale));
    let canvas=state.pool[state.poolIndex];
    if(!canvas){canvas=document.createElement('canvas');state.pool[state.poolIndex]=canvas;}
    state.poolIndex=(state.poolIndex+1)%POOL_SIZE;
    if(canvas.width!==w)canvas.width=w;
    if(canvas.height!==h)canvas.height=h;
    const ctx=canvas.getContext('2d');
    ctx.clearRect(0,0,w,h);
    ctx.drawImage(source,0,0,w,h);
    return {canvas,w,h,mt:null};
  }

  // ---- Send one frame straight to the detector endpoint (no Streamlit rerun) ----
  function postFrame(frame,mode,mediaTime){
    if(state.dead)return;
    const id=++state.nextId, src=state.sourceId, wall=performance.now(), epoch=state.epoch;
    const controller=new AbortController();
    state.pending.set(id,wall);state.aborts.add(controller);
    frame.mt=mediaTime;
    const finish=()=>{
      if(epoch!==state.epoch)return;
      state.pending.delete(id);state.aborts.delete(controller);
      notifySlots();
    };
    if(mode==='image')sayStatus('Detecting and masking objects…');
    frame.canvas.toBlob(blob=>{
      if(epoch!==state.epoch||src!==state.sourceId||!blob){finish();return;}
      const quality=qualitySelect.value||'balanced';
      const sens=sensSelect.value==='auto'?(mode==='camera'?'high':'normal'):sensSelect.value;
      const url=state.apiUrl+'/analyze?cid='+encodeURIComponent(state.clientId)+'&src='+encodeURIComponent(src)+'&id='+id+'&mode='+mode+'&q='+encodeURIComponent(quality)+'&s='+sens+'&tr='+((mode==='camera'||(mode==='video'&&modeSelect.value!=='exact'))?1:0);
      // text/plain keeps this a "simple" CORS request (no preflight per frame).
      fetch(url,{method:'POST',body:blob,headers:{'Content-Type':'text/plain'},signal:controller.signal})
        .then(r=>r.json())
        .then(res=>handleResult(res,id,src,mode,wall,frame))
        .catch(error=>{
          if(error.name==='AbortError')return;
          state.backoffUntil=performance.now()+800;
          if(src!==state.sourceId)return;
          if(mode==='image'&&(frame.tries||0)<4&&error instanceof TypeError){
            frame.tries=(frame.tries||0)+1;
            sayStatus('Detector not answering yet. Trying again ('+frame.tries+'/4)…');
            setTimeout(()=>{if(!state.dead&&src===state.sourceId&&state.mode==='image')postFrame(frame,'image',null);},900);
            return;
          }
          if(error instanceof TypeError)sayStatus('Cannot reach the detector at '+state.apiUrl+' ('+error.message+'). Check that it is reachable from this browser.');
          else sayStatus('Could not show the detection result: '+error.message);
        })
        .finally(finish);
    },'image/jpeg',0.75);
  }
  async function sendImageFile(imageFile,generation){
    if(state.pending.size)return;
    try{
      let frame;
      if(window.createImageBitmap){
        const bitmap=await createImageBitmap(imageFile,{resizeWidth:MAX_SIDE,resizeQuality:'medium'});
        if(generation!==state.generation||state.mode!=='image'){bitmap.close();return;}
        frame=grab(bitmap,bitmap.width,bitmap.height);
        bitmap.close();
      }else{
        const img=new Image();img.src=state.objectUrl;await img.decode();
        if(generation!==state.generation||state.mode!=='image')return;
        frame=grab(img,img.naturalWidth,img.naturalHeight);
      }
      postFrame(frame,'image',null);
    }catch(error){
      if(generation!==state.generation)return;
      sayStatus('Could not prepare the image for detection: '+error.message);
    }
  }
  function summarize(rows){
    const maskCount=rows.filter(x=>x['Segmentation mask returned']).length;
    const items=rows.map(x=>x.Object+' ('+x['Image position']+') '+Math.round(x.Confidence*100)+'% '+(x['Segmentation mask returned']?'masked':'box only'));
    return {maskCount,items};
  }

  // ---- Painter: transparent unique-color mask, outline, box and label ----
  function paintObjects(ctx,objects,line,fontSize){
    ctx.lineJoin='round';ctx.textBaseline='top';ctx.font='bold '+fontSize+'px sans-serif';
    for(const o of objects){
      const color='rgb('+o.color.join(',')+')';
      if(o.poly&&o.poly.length>=3){
        ctx.beginPath();
        o.poly.forEach((p,i)=>{if(i)ctx.lineTo(p[0],p[1]);else ctx.moveTo(p[0],p[1]);});
        ctx.closePath();
        ctx.globalAlpha=0.38;ctx.fillStyle=color;ctx.fill();
        ctx.globalAlpha=0.95;ctx.strokeStyle=color;ctx.lineWidth=line;ctx.stroke();
      }
      ctx.globalAlpha=1;
      const bx=o.box[0], by=o.box[1], bw=o.box[2]-o.box[0], bh=o.box[3]-o.box[1];
      ctx.strokeStyle=color;ctx.lineWidth=line*1.5;ctx.strokeRect(bx,by,bw,bh);
      const text=o.name+' '+o.conf.toFixed(2)+(o.box_only?' · box only':'');
      const tw=ctx.measureText(text).width, th=fontSize*1.3;
      const ly=Math.max(0,by-th);
      ctx.fillStyle=color;ctx.fillRect(bx,ly,tw+10,th);
      ctx.strokeStyle='#000';ctx.lineWidth=1;ctx.strokeRect(bx,ly,tw+10,th);
      ctx.lineWidth=3;ctx.strokeStyle='#000';ctx.strokeText(text,bx+5,ly+(th-fontSize)/2);
      ctx.fillStyle='#fff';ctx.fillText(text,bx+5,ly+(th-fontSize)/2);
    }
    ctx.globalAlpha=1;
  }
  // The analyzed frame itself plus its masks, so picture and masks can never disagree.
  function renderAnnotated(res,sourceCanvas,target){
    const w=sourceCanvas.width,h=sourceCanvas.height;
    const c=target||document.createElement('canvas');
    if(c.width!==w)c.width=w;
    if(c.height!==h)c.height=h;
    const ctx=c.getContext('2d');
    ctx.globalAlpha=1;ctx.drawImage(sourceCanvas,0,0);
    paintObjects(ctx,res.objects||[],Math.max(2,Math.round(Math.min(w,h)/200)),Math.max(12,Math.round(Math.min(w,h)/30)));
    return c;
  }

  function frameIndex(){return Math.max(0,Math.floor((video.currentTime-state.base)/state.frameDur+1e-6));}
  function formatTime(value){
    if(!Number.isFinite(value)||value<0)value=0;
    const seconds=Math.floor(value), minutes=Math.floor(seconds/60), remainder=seconds%60;
    return minutes+':'+String(remainder).padStart(2,'0');
  }

  function handleResult(res,id,src,mode,wall,frame){
    if(state.dead||src!==state.sourceId||mode!==state.mode)return;
    if(res.stale){
      // Normally a stale answer is rare. Many in a row mean another page is
      // using the same detector session, so stop instead of fighting over it.
      const now=performance.now();
      state.resyncCount=(now-state.lastResync<1500)?state.resyncCount+1:0;
      state.lastResync=now;
      if(state.resyncCount>=3){sayStatus('Another dashboard page or window is using this detector. Close the other ones and reload this page (Ctrl+F5).');return;}
      resync();return;
    }
    if(res.skipped)return;
    if(res.error){
      sayStatus('Frame processing error: '+res.error);
      if(/session not found/i.test(res.error)){
        // The detector lost this page's session (for example after sleep). Ask the
        // page to register it again, then carry on.
        const now=performance.now();
        state.backoffUntil=now+1500;
        if(!state.lastRecover||now-state.lastRecover>3000){state.lastRecover=now;setTriggerValue('media_clear','recover-'+(++state.recoverCount)+'-'+state.generation);}
        if(mode==='image'&&!frame.recovered){
          frame.recovered=true;
          setTimeout(()=>{if(!state.dead&&src===state.sourceId&&state.mode==='image')postFrame(frame,'image',null);},2000);
        }
      }
      return;
    }
    if(id<state.lastShownId)return;          // never show an older frame after a newer one
    state.lastShownId=id;
    const rows=res.detections||[];
    const {maskCount,items}=summarize(rows);
    guidance.textContent=res.direction_hint||'Image-side guidance is unavailable.';
    const now=performance.now(), ms=Math.round(now-wall);
    if(state.lastResultAt){
      const instant=1000/Math.max(1,now-state.lastResultAt);
      state.fpsEma=state.fpsEma?0.8*state.fpsEma+0.2*instant:instant;
      const gap=now-state.lastResultAt;
      state.gapEma=state.gapEma?0.8*state.gapEma+0.2*gap:gap;
    }
    state.lastResultAt=now;
    const fps=state.fpsEma?state.fpsEma.toFixed(1):'…';
    if(mode==='image'){
      prediction.onload=()=>sayStatus('Annotated image displayed: '+prediction.naturalWidth+'×'+prediction.naturalHeight+' · '+ms+' ms.');
      prediction.onerror=()=>sayStatus('Annotated image could not be decoded.');
      prediction.src=renderAnnotated(res,frame.canvas).toDataURL('image/jpeg',0.92);
      prediction.style.opacity='1';
      detections.textContent=items.length?'Detected: '+items.join(', ')+' · masks '+maskCount+'/'+items.length:'No objects detected. This does not prove the road is clear. · masks 0';
    }else{
      detections.textContent=items.length?'Detected now: '+items.join(', ')+' · masks '+maskCount+'/'+items.length:'No objects detected in the latest processed frame. · masks 0';
      state.shownCanvas=state.shownCanvas||document.createElement('canvas');
      setShown(renderAnnotated(res,frame.canvas,state.shownCanvas));
      if(mode==='video'){
        const tail=state.atEnd?' · video ended, press Play to replay.':'';
        if(modeSelect.value==='exact'){
          const index=frame.mt==null?frameIndex():Math.floor((frame.mt-state.base)/state.frameDur+1e-6);
          sayStatus('Frame '+(index+1)+(state.totalFrames?' of '+state.totalFrames:'')+' · '+maskCount+' masks on '+items.length+' detections · '+fps+' frames/s analyzed (size '+(res.imgsz||'…')+') · every frame is analyzed in order.'+tail);
        }else{
          sayStatus((modeSelect.value==='medium'?'Medium (half speed)':'Real time')+' · video '+formatTime(frame.mt)+' · '+maskCount+' masks on '+items.length+' detections · '+fps+' analyzed frames/s (detector '+(res.ms||ms)+' ms, size '+(res.imgsz||'…')+(res.low_light?', low-light boost':'')+')'+tail);
        }
      }else{
        sayStatus('Live camera: '+maskCount+' masks on '+items.length+' detections · '+fps+' frames/s · about '+ms+' ms behind live · size '+(res.imgsz||'…')+(res.low_light?' · low-light boost':'')+'.');
      }
    }
  }

  // ---- Show the newest analyzed frame, letterboxed exactly like the video ----
  // It is redrawn only when a new result arrives or the size changes.
  function drawOverlay(){
    const cw=overlay.clientWidth, ch=overlay.clientHeight;
    if(!cw||!ch)return;
    const dpr=window.devicePixelRatio||1;
    const pw=Math.round(cw*dpr), ph=Math.round(ch*dpr);
    const resized=overlay.width!==pw||overlay.height!==ph;
    if(!resized&&state.drawnVersion===state.shownVersion)return;
    if(resized){overlay.width=pw;overlay.height=ph;}
    state.drawnVersion=state.shownVersion;
    const ctx=overlay.getContext('2d');
    ctx.clearRect(0,0,pw,ph);
    const frame=state.shown;
    if(!frame||(state.mode!=='video'&&state.mode!=='camera'))return;
    const scale=Math.min(pw/frame.width,ph/frame.height);
    const w=frame.width*scale, h=frame.height*scale;
    ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='medium';
    ctx.drawImage(frame,(pw-w)/2,(ph-h)/2,w,h);
  }

  // ---- Uploaded video ----
  function waitFor(condition,timeout){
    return new Promise(resolve=>{
      const started=performance.now();
      const tick=()=>{
        if(condition())resolve(true);
        else if(performance.now()-started>timeout)resolve(false);
        else setTimeout(tick,5);
      };
      tick();
    });
  }
  // Measure the real frame rate using a hidden copy of the video.
  function probeFrameRate(url){
    return new Promise(resolve=>{
      const probe=document.createElement('video');
      probe.muted=true;probe.playsInline=true;probe.preload='auto';
      probe.style.cssText='position:absolute;width:2px;height:2px;opacity:0;pointer-events:none';
      parentElement.appendChild(probe);
      const times=[];let finished=false;
      const finish=()=>{
        if(finished)return;finished=true;
        try{probe.pause();}catch(_){}
        probe.removeAttribute('src');probe.load();probe.remove();
        const gaps=[];
        for(let i=1;i<times.length;i++){const gap=times[i]-times[i-1];if(gap>0.002&&gap<0.5)gaps.push(gap);}
        gaps.sort((a,b)=>a-b);
        resolve({dur:gaps.length?gaps[Math.floor(gaps.length/2)]:1/30,base:times.length?times[0]:0});
      };
      if(!probe.requestVideoFrameCallback){finish();return;}
      const callback=(now,meta)=>{times.push(meta.mediaTime);if(times.length>=10)finish();else probe.requestVideoFrameCallback(callback);};
      probe.requestVideoFrameCallback(callback);
      probe.src=url;
      probe.play().catch(finish);
      setTimeout(finish,2500);
    });
  }
  function seekTo(time){
    return new Promise(resolve=>{
      let settled=false;
      const done=()=>{
        if(settled)return;settled=true;
        video.removeEventListener('seeked',done);
        state.internalSeek=false;
        resolve();
      };
      state.internalSeek=true;
      video.addEventListener('seeked',done);
      setTimeout(done,4000);
      video.currentTime=time;
    });
  }
  // Capture the frame the video is showing right now and send it (does not wait for the result).
  function submitVideoFrame(mediaTime){
    if(video.readyState<2||!video.videoWidth)return false;
    const frame=grab(video,video.videoWidth,video.videoHeight);
    postFrame(frame,'video',mediaTime==null?video.currentTime:mediaTime);
    return true;
  }
  // Analyze the current (paused or just-sought) frame so it is masked and labeled.
  async function analyzeCurrent(){
    const ready=await waitFor(()=>video.readyState>=2&&!video.seeking,4000);
    if(!ready||state.mode!=='video')return false;
    await whenSlot(MAX_INFLIGHT);
    if(state.mode!=='video')return false;
    return submitVideoFrame();
  }
  function syncVideoControls(){
    if(!Number.isFinite(video.duration)||video.duration<=0){timeLabel.textContent='0:00 / 0:00';seek.value='0';return;}
    seek.value=String(Math.round(video.currentTime/video.duration*1000));
    timeLabel.textContent=formatTime(video.currentTime)+' / '+formatTime(video.duration);
  }
  function syncPlayButton(){
    const playing=state.mode==='video'&&state.videoWantedPlaying;
    playToggle.classList.toggle('is-playing',playing);
    playToggle.setAttribute('aria-label',playing?'Pause video':'Play video');
    playToggle.title=playing?'Pause video':'Play video';
  }

  // Mode "Every frame": step the video one frame at a time. While the detector
  // works on one frame the next frame is already being sought and captured.
  async function runSteps(token,restart){
    const cancelled=()=>token!==state.stepToken||state.mode!=='video';
    if(restart){newSource('video-restart');await seekTo(state.base+0.5*state.frameDur);}
    while(!cancelled()){
      await whenSlot(MAX_INFLIGHT);
      if(cancelled())return;
      const wait=state.backoffUntil-performance.now();
      if(wait>0){await sleep(wait);continue;}
      const ready=await waitFor(()=>video.readyState>=2&&!video.seeking,4000);
      if(cancelled())return;
      if(!ready){await sleep(50);continue;}
      submitVideoFrame();
      const next=state.base+(frameIndex()+1.5)*state.frameDur;   // middle of the next frame
      if(next>=video.duration-0.25*state.frameDur){
        await whenIdle();
        if(cancelled())return;
        state.videoWantedPlaying=false;state.atEnd=true;syncPlayButton();keepAwake(false);
        sayStatus('Video ended. Every frame was analyzed, masked and labeled.');
        return;
      }
      await seekTo(next);
    }
  }
  function startStepping(){
    if(state.mode!=='video')return;
    const restart=state.atEnd;
    state.atEnd=false;
    const token=++state.stepToken;
    state.rtActive=false;video.pause();
    state.videoWantedPlaying=true;syncPlayButton();keepAwake(true);
    sayStatus('Analyzing every frame in order. The next frame is prepared while the detector works.');
    runSteps(token,restart);
  }

  // Mode "Real-time": the video plays at normal speed. Whenever the detector is
  // free it takes the frame being shown and analyzes it. The picture you see is
  // always an analyzed frame together with its own masks, so they cannot drift apart.
  async function startRealtime(){
    if(state.mode!=='video')return;
    const token=++state.stepToken;
    if(state.atEnd){
      state.atEnd=false;newSource('video-restart');
      await seekTo(state.base+0.5*state.frameDur);
      if(token!==state.stepToken)return;
    }
    state.rtActive=true;state.videoWantedPlaying=true;syncPlayButton();keepAwake(true);
    const half=modeSelect.value==='medium';
    video.playbackRate=half?0.5:1;     // Medium: slower playback gives the detector twice the frames per second of video
    sayStatus(half?'Playing at half speed so more frames are analyzed.':'Playing in real time. Frames are analyzed as fast as the detector allows.');
    const take=mediaTime=>{
      if(token!==state.stepToken||state.mode!=='video')return false;
      if(state.pending.size<MAX_INFLIGHT&&performance.now()>=state.backoffUntil)submitVideoFrame(mediaTime);
      return true;
    };
    if(typeof video.requestVideoFrameCallback==='function'){
      const onFrame=(now,meta)=>{if(take(meta.mediaTime))video.requestVideoFrameCallback(onFrame);};
      video.requestVideoFrameCallback(onFrame);
    }else{
      const tick=()=>{if(take(video.currentTime))setTimeout(tick,25);};
      tick();
    }
    try{await video.play();}
    catch(_){if(token===state.stepToken)pausePlayback('Playback was blocked by the browser. Press Play again.');}
  }
  function startPlayback(){if(modeSelect.value==='exact')startStepping();else startRealtime();}
  function pausePlayback(message){
    state.videoWantedPlaying=false;state.rtActive=false;state.stepToken++;keepAwake(false);
    video.pause();syncPlayButton();
    if(message)sayStatus(message);
    analyzeCurrent();    // make sure the paused frame itself is masked and labeled
  }
  function toggleVideoPlayback(){
    if(state.mode!=='video')return;
    if(state.videoWantedPlaying)pausePlayback('Video paused. The current frame is analyzed.');
    else startPlayback();
  }
  playToggle.onclick=toggleVideoPlayback;
  get('.media-video-screen').onclick=event=>{
    if(state.mode==='video'&&event.button===0)toggleVideoPlayback();
  };
  modeSelect.onchange=()=>{
    if(state.mode==='video'&&state.videoWantedPlaying){pausePlayback();startPlayback();}
  };
  seek.oninput=()=>{if(Number.isFinite(video.duration)&&video.duration>0)video.currentTime=video.duration*(Number(seek.value)/1000);};
  // Full screen: the video and its mask overlay go full screen together, so they stay aligned.
  const fsButton=get('#media-fs-toggle'), fsTarget=get('.media-video-screen');
  const fsElement=()=>document.fullscreenElement||document.webkitFullscreenElement||null;
  fsButton.onclick=()=>{
    try{
      if(fsElement()){(document.exitFullscreen||document.webkitExitFullscreen).call(document);}
      else{const go=fsTarget.requestFullscreen||fsTarget.webkitRequestFullscreen;if(go){const r=go.call(fsTarget);if(r&&r.catch)r.catch(()=>sayStatus('Full screen was blocked by the browser.'));}
        else sayStatus('This browser does not support full screen.');}
    }catch(_){sayStatus('Full screen was blocked by the browser.');}
  };
  get('#media-fs-exit').onclick=event=>{event.stopPropagation();fsButton.onclick();};
  const onFsChange=()=>{fsButton.innerHTML=fsElement()===fsTarget?'&#x26F6; Exit full screen':'&#x26F6; Full screen';};
  if(window.__roadHazardFsHandler){document.removeEventListener('fullscreenchange',window.__roadHazardFsHandler);document.removeEventListener('webkitfullscreenchange',window.__roadHazardFsHandler);}
  window.__roadHazardFsHandler=onFsChange;
  document.addEventListener('fullscreenchange',onFsChange);document.addEventListener('webkitfullscreenchange',onFsChange);
  muteToggle.onclick=()=>{video.muted=!video.muted;muteToggle.textContent=video.muted?'Unmute':'Mute';};
  video.ontimeupdate=syncVideoControls;
  video.onloadedmetadata=syncVideoControls;
  video.onseeking=()=>{if(state.mode==='video'&&!state.internalSeek)setShown(null);};   // the old frame no longer matches
  video.onseeked=()=>{
    if(state.mode!=='video'||state.internalSeek)return;
    clearTimeout(state.seekTimer);
    state.seekTimer=setTimeout(()=>{        // the viewer jumped: restart tracking at the new place
      if(state.mode!=='video')return;
      state.atEnd=false;resetPending();newSource('video-seek');
      if(state.videoWantedPlaying&&modeSelect.value==='exact')startStepping();
      else if(!state.videoWantedPlaying)analyzeCurrent();
    },150);
  };
  video.onended=()=>{
    if(state.mode!=='video'||!state.rtActive)return;
    state.rtActive=false;state.videoWantedPlaying=false;state.atEnd=true;state.stepToken++;syncPlayButton();keepAwake(false);
    sayStatus('Video ended. Press Play to replay.');
    analyzeCurrent();
  };

  function humanSize(bytes){
    if(bytes<1024*1024)return (bytes/1024).toFixed(0)+' KB';
    if(bytes<1024*1024*1024)return (bytes/(1024*1024)).toFixed(1)+' MB';
    return (bytes/(1024*1024*1024)).toFixed(2)+' GB';
  }
  function onFile(event){
    const picked=event.target.files&&event.target.files[0];
    if(!picked)return;
    const generation=++state.generation;
    state.sourceId='upload-'+generation;
    state.stepToken++;state.videoWantedPlaying=false;state.rtActive=false;state.atEnd=false;
    state.lastResultAt=0;state.fpsEma=0;
    resetPending();clearLive();
    setTriggerValue('media_clear',state.sourceId);
    fileInfo.textContent=picked.name+' · '+humanSize(picked.size);
    if(state.stream||state.starting||window.roadHazardCameraWanted){state.cameraAttempt++;state.starting=false;if(state.stream)stopStream();window.roadHazardCameraWanted=false;syncCameraButton(false);setTriggerValue('camera_off','upload');}
    if(state.objectUrl)URL.revokeObjectURL(state.objectUrl);
    state.objectUrl=URL.createObjectURL(picked);
    detections.textContent='';
    const extension=picked.name.split('.').pop().toLowerCase();
    const isImage=picked.type.startsWith('image/')||['jpg','jpeg','png','webp','bmp','gif','tif','tiff'].includes(extension);
    const isVideo=picked.type.startsWith('video/')||['mp4','mov','m4v','webm','avi','mkv','mpeg','mpg'].includes(extension);
    if(isImage){
      state.mode='image';stage.classList.remove('camera-mode');videoControls.hidden=true;video.pause();video.removeAttribute('src');video.load();stage.hidden=true;imagePair.hidden=false;
      original.decoding='async';original.src=state.objectUrl;prediction.src=state.objectUrl;prediction.style.opacity='0.55';
      sayStatus('Image opened locally. Preparing a detection frame…');
      sendImageFile(picked,generation);
    }else if(isVideo){
      state.mode='video';state.uploadToken=generation;state.frameDur=1/30;state.base=0;state.totalFrames=0;
      stage.classList.remove('camera-mode');imagePair.hidden=true;stage.hidden=false;video.srcObject=null;video.preload='auto';video.src=state.objectUrl;video.controls=false;video.muted=false;video.playbackRate=1;
      video.onloadeddata=async()=>{
        if(state.mode!=='video'||state.uploadToken!==generation)return;
        sayStatus('Video opened. Measuring its frame rate…');
        const info=await probeFrameRate(state.objectUrl);
        if(state.mode!=='video'||state.uploadToken!==generation)return;
        state.frameDur=info.dur;state.base=info.base;
        state.totalFrames=Math.max(1,Math.floor((video.duration-info.base)/info.dur+0.5));
        syncVideoControls();
        sayStatus('Video ready: '+(1/info.dur).toFixed(1)+' frames per second, '+state.totalFrames+' frames. Press Play. Real time plays at normal speed; Every frame analyzes each frame in order.');
        analyzeCurrent();    // show masks on the first frame right away
      };
      video.load();
      videoControls.hidden=false;syncPlayButton();muteToggle.textContent='Mute';
      video.onerror=()=>sayStatus('This video format could not be played by the browser. Try MP4 (H.264).');
    }else{sayStatus('This file type is not supported. Choose an image or video.');}
  }
  function onClear(){
    file.value='';fileInfo.textContent='';
    state.generation=Math.max(state.generation+1,Date.now());state.sourceId='cleared-'+state.generation;
    state.mode='';state.videoWantedPlaying=false;state.rtActive=false;state.atEnd=false;state.stepToken++;
    resetPending();clearLive();
    setTriggerValue('media_clear',state.sourceId);
    if(state.stream)stopStream();
    if(state.stream||state.starting||window.roadHazardCameraWanted){state.cameraAttempt++;state.starting=false;window.roadHazardCameraWanted=false;syncCameraButton(false);setTriggerValue('camera_off','clear');}
    video.pause();video.removeAttribute('src');video.load();videoControls.hidden=true;
    if(state.objectUrl){URL.revokeObjectURL(state.objectUrl);state.objectUrl=null;}
    original.removeAttribute('src');prediction.removeAttribute('src');
    hideMedia();sayStatus('Choose an image or video, or press Start camera.');
  }
  file.onchange=onFile;clear.onclick=onClear;

  // ---- Live camera: same pipeline as uploaded video ----
  // Two frames are kept in flight so the detector never sits idle, but the
  // second frame is captured only shortly before the first one finishes, so it
  // is always a fresh frame (no growing backlog, no jumping).
  async function runCameraLoop(token){
    const cancelled=()=>state.cameraToken!==token||state.mode!=='camera';
    const hasRvfc=typeof video.requestVideoFrameCallback==='function';
    let fresh=true;
    if(hasRvfc){const onNew=()=>{fresh=true;if(!cancelled())video.requestVideoFrameCallback(onNew);};video.requestVideoFrameCallback(onNew);}
    while(!cancelled()){
      try{
        await whenSlot(MAX_INFLIGHT);
        if(cancelled())break;
        const wait=state.backoffUntil-performance.now();
        if(wait>0){await sleep(wait);continue;}
        if(!state.stream||video.readyState<2||!video.videoWidth){await sleep(15);continue;}
        if(hasRvfc&&!fresh){await sleep(3);continue;}   // same picture as before: wait for a new one
        fresh=false;
        if(state.pending.size>=1){
          // The detector handles frames one after another. Send the next frame
          // shortly before the current one finishes: the detector stays busy and
          // the frame is still fresh when it is analyzed.
          let oldest=Infinity;
          for(const started of state.pending.values())oldest=Math.min(oldest,started);
          const due=Math.max(oldest,state.lastResultAt)+Math.max(0,state.gapEma-30)-performance.now();
          if(due>2){await sleep(Math.min(due,40));continue;}
        }
        const frame=grab(video,video.videoWidth,video.videoHeight);
        postFrame(frame,'camera',video.currentTime);
      }catch(error){
        sayStatus('Camera loop problem: '+error.message+'. Retrying…');
        await sleep(250);
      }
    }
  }
  function startCameraCapture(){
    stopCameraCapture();
    runCameraLoop(state.cameraToken);
  }

  function syncCameraButton(on){
    if(typeof window.roadHazardCameraButtonSync==='function'){try{window.roadHazardCameraButtonSync(on);}catch(_){}}
  }
  function failCamera(message,code){
    keepAwake(false);
    state.cameraAttempt++;state.starting=false;state.cameraError=message;state.mode='';
    window.roadHazardCameraWanted=false;syncCameraButton(false);
    stopStream();stage.hidden=true;clearLive();resetPending();
    sayStatus(message);setStateValue('camera_error',code);
    setTriggerValue('camera_off','error');   // back to "Start camera" so it can be retried
  }
  // The camera is opened straight from the button click (a browser event), not
  // after a round trip through Streamlit, so it starts reliably and at once.
  function startCamera(){
    if(state.dead||state.stream||state.starting)return;
    const attempt=++state.cameraAttempt;
    state.starting=true;state.mode='camera';state.videoWantedPlaying=false;state.rtActive=false;state.atEnd=false;state.stepToken++;
    state.generation=Math.max(state.generation+1,Date.now());
    state.sourceId='camera-'+state.generation;state.lastResultAt=0;state.fpsEma=0;state.gapEma=0;resetPending();clearLive();
    videoControls.hidden=true;hideMedia();stage.classList.add('camera-mode');stage.hidden=false;video.controls=false;video.muted=true;video.playbackRate=1.0;
    setTriggerValue('media_clear',state.sourceId);
    if(state.objectUrl){URL.revokeObjectURL(state.objectUrl);state.objectUrl=null;}
    video.pause();video.removeAttribute('src');video.srcObject=null;
    const current=()=>!state.dead&&attempt===state.cameraAttempt&&state.mode==='camera';
    if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
      failCamera('Camera unavailable: open this page on localhost or HTTPS.','secure_context_required');
      return;
    }
    sayStatus('Requesting camera permission…');
    const timeout=setTimeout(()=>{
      if(current()&&state.starting)failCamera('The camera did not answer. Allow the camera when the browser asks, then press Start camera again.','timeout');
    },25000);
    const preferred={video:{width:{ideal:640},height:{ideal:480},frameRate:{ideal:30,max:30}},audio:false};
    navigator.mediaDevices.getUserMedia(preferred)
      .catch(error=>{
        // Some cameras reject the preferred settings; try again with any settings.
        if(error&&(error.name==='OverconstrainedError'||error.name==='NotReadableError'||error.name==='AbortError'))
          return navigator.mediaDevices.getUserMedia({video:true,audio:false});
        throw error;
      })
      .then(stream=>{
        clearTimeout(timeout);
        if(!current()){stream.getTracks().forEach(track=>track.stop());return;}
        state.stream=stream;video.srcObject=stream;video.muted=true;video.playsInline=true;
        video.play().catch(()=>{});
        state.starting=false;state.cameraStartedAt=performance.now();
        startCameraCapture();keepAwake(true);
        sayStatus('Camera opened. Waiting for the first analyzed frame (the first one can take a few seconds)…');
      })
      .catch(error=>{
        clearTimeout(timeout);
        if(!current())return;
        const name=(error&&error.name)||'Error';
        const hint=name==='NotAllowedError'?'Camera permission was denied. Allow the camera for this site and press Start camera again.'
          :name==='NotFoundError'?'No camera was found.'
          :name==='NotReadableError'?'The camera is in use by another program. Close it and press Start camera again.'
          :'Could not start camera ('+name+'). Press Start camera to retry.';
        failCamera(hint,name);
      });
  }
  function stopCamera(){
    keepAwake(false);
    state.cameraAttempt++;
    const wasCamera=state.mode==='camera';
    if(state.stream)stopStream();
    state.starting=false;
    if(wasCamera){
      state.mode='';state.videoWantedPlaying=false;resetPending();clearLive();stage.hidden=true;
      state.generation=Math.max(state.generation+1,Date.now());
      state.sourceId='camera-closed-'+state.generation;
      setTriggerValue('media_clear',state.sourceId);
      sayStatus('Camera closed.');
    }
  }
  window.__roadHazardCameraHandler=on=>{if(on)startCamera();else stopCamera();};
  if(!window.__roadHazardCameraListener){
    window.__roadHazardCameraListener=true;
    window.addEventListener('roadhazard-camera',event=>{
      const handler=window.__roadHazardCameraHandler;
      if(handler)handler(Boolean(event.detail&&event.detail.on));
    });
  }
  {
    const cameraWanted=(typeof window.roadHazardCameraWanted==='boolean')?window.roadHazardCameraWanted:Boolean(data.camera_active);
    if(cameraWanted)startCamera();
    else if(state.stream||state.mode==='camera')stopCamera();
  }

  // Display loop and watchdog. Each call owns its own loop, so an old call's
  // cleanup can never stop a newer one.
  if(state.stopLoop)state.stopLoop();
  let alive=true;
  const timer=window.setInterval(()=>{
    const now=performance.now();
    for(const started of state.pending.values()){
      if(now-started>20000){
        resetPending();
        sayStatus('A frame response timed out. Continuing with the next frame.');
        break;
      }
    }
    if(state.mode==='camera'&&state.stream&&!state.shown&&state.cameraStartedAt&&now-state.cameraStartedAt>5000){
      state.cameraStartedAt=now;
      sayStatus('Camera is on but no frame has been analyzed yet (video '+video.videoWidth+'×'+video.videoHeight+', ready state '+video.readyState+'). Waiting for the detector…');
    }
  },250);
  const loop=()=>{if(!alive)return;drawOverlay();state.rafId=requestAnimationFrame(loop);};
  state.rafId=requestAnimationFrame(loop);
  const stop=()=>{alive=false;clearInterval(timer);};
  state.stopLoop=stop;
  return stop;
}
"""

controls_component = st.components.v2.component(
    "road_hazard_full_controls",
    html=CONTROL_HTML,
    css=CONTROL_CSS,
    js=CONTROL_JS,
)

media_component = st.components.v2.component(
    "road_hazard_browser_media",
    html=MEDIA_HTML,
    css=MEDIA_CSS,
    js=MEDIA_JS,
)

sequence, latest_message, latest_cues = st.session_state.alert_bus.snapshot()

@st.fragment(run_every=0.3)
def live_controls():
    seq, message, cues = st.session_state.alert_bus.snapshot()
    language = st.session_state.alert_language
    control_cues = [
        "controls/camera_started", "controls/camera_stopped",
        "controls/alerts_enabled", "controls/alerts_disabled",
        "controls/say_again", "controls/language_english",
        "controls/language_amharic", "controls/voice_commands_enabled",
        "controls/voice_commands_disabled",
        "recommendations/stop",
            "recommendations/verify_path",
            "recommendations/left_has_fewer_detections",
        "recommendations/center_has_fewer_detections",
            "recommendations/right_has_fewer_detections",
    ]
    current_rows = st.session_state.alert_bus.current_rows()
    recommendation = direction_hint(current_rows) if current_rows else ""
    recommendation_amharic = direction_hint_amharic(current_rows)
    result = controls_component(
        data={
            "camera_active": st.session_state.camera_active,
            "alarms_enabled": st.session_state.alarms_enabled,
            "alert_language": st.session_state.alert_language,
            "alert_sequence": seq,
            "alert_message": message,
            "alert_cues": cues,
            "recommendation": recommendation,
            "recommendation_amharic": recommendation_amharic,
            "audio_sources": audio_data_for(language, list(cues) + control_cues),
        },
        default={"alert_language": st.session_state.alert_language},
        on_camera_command_change=lambda: None,
        on_alarm_command_change=lambda: None,
        on_alert_language_change=lambda: None,
        on_repeat_command_change=lambda: None,
        key="road-hazard-controls",
    )
    # No full-page rerun here: the camera itself is started by the browser.
    if result.camera_command == "start":
        st.session_state.camera_active = True
    elif result.camera_command == "stop":
        st.session_state.camera_active = False
    if result.alarm_command == "enable":
        st.session_state.alarms_enabled = True
    elif result.alarm_command == "disable":
        st.session_state.alarms_enabled = False
    if result.alert_language in {"en-US", "am-ET"}:
        st.session_state.alert_language = result.alert_language
    st.session_state.alert_bus.configure(
        st.session_state.alarms_enabled,
        st.session_state.alert_language,
    )


st.subheader("Camera, upload, and voice controls")
live_controls()

if "client_id" not in st.session_state:
    st.session_state.client_id = uuid.uuid4().hex
if "media_last_clear" not in st.session_state:
    st.session_state.media_last_clear = ""

detector_service = get_detector_service()
detector_service.register(st.session_state.client_id, st.session_state.alert_bus)


@st.fragment
def browser_media_panel():
    # Safe to repeat: restores this page's detector session if the server lost it.
    detector_service.register(st.session_state.client_id, st.session_state.alert_bus)
    result = media_component(
        data={
            "camera_active": st.session_state.camera_active,
            "alert_language": st.session_state.alert_language,
            "client_id": st.session_state.client_id,
            "detector_port": detector_service.port,
            "default_quality": DEFAULT_QUALITY,
        },
        on_camera_off_change=lambda: None,
        on_camera_error_change=lambda: None,
        on_media_clear_change=lambda: None,
        key="road-hazard-browser-media",
        width=1600,
    )

    clear_token = str(result.media_clear or "")
    if clear_token and clear_token != st.session_state.media_last_clear:
        st.session_state.media_last_clear = clear_token
        # A newer source makes any in-flight result from the old one stale.
        if detector_service.invalidate(st.session_state.client_id, clear_token):
            st.session_state.alert_bus.clear_current(st.session_state.alert_language)

    if result.camera_off:
        st.session_state.camera_active = False


browser_media_panel()

st.caption(
    "Video and camera always show an analyzed frame together with its own masks, boxes and "
    "labels, so they cannot drift apart. Real-time mode plays at normal speed and analyzes "
    "frames as fast as the detector allows. Every-frame mode analyzes each frame in order "
    "and plays as slowly as needed. Lower the Detail setting for more speed."
)
st.caption(
    "Distances are uncalibrated estimates, so alarms announce detections without "
    "claiming a measured distance. Direction means image position only; it does "
    "not identify a verified safe route."
)
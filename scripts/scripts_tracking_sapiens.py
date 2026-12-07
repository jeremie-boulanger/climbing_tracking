import os
import pickle
import numpy as np
import cv2
import torch
import streamlit as st

# ---------------------------------------------------------------------------
# Sapiens2 pose tracking (HuggingFace checkpoint, GPU via torch).
#
# Uses the local checkpoint <project>/sapiens/model_sapiens
# (Sapiens2ForPoseEstimation, the smallest "0.4b" keypoints308 variant,
# input 1024x768, 308 keypoints). Ids 0-132 of the 308 follow the
# COCO-WholeBody layout, so the same index map as DWPose applies and the
# output is converted to the 33 MediaPipe-pose landmarks used downstream.
# Requires: transformers>=5.10, torch with CUDA for GPU speed.
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAPIENS_MODEL = os.path.join(PROJECT_ROOT, "sapiens", "model_sapiens")          # 0.4b
SAPIENS_MODEL_1B = os.path.join(PROJECT_ROOT, "sapiens", "model_sapiens_1b")     # 1b (facebook/sapiens2-pose-1b)
SAPIENS_MODELS = {"0.4b": SAPIENS_MODEL, "1b": SAPIENS_MODEL_1B}

IN_H, IN_W = 1024, 768          # model input (H x W)
BOX_EXPAND = 1.25               # crop expansion around the person box
SEP_MIN = 10.0                  # px: L/R composite closer than this =
                                # collapsed pair (occlusion)

# Sapiens308 (ids 0-132 = COCO-WholeBody layout) -> MediaPipe-pose index,
# same landmarks as the DWPose map, so extract_tracking works unchanged.
SAPIENS_TO_MP = {
    0: 0,      # nose
    5: 11, 6: 12,   # shoulders
    7: 13, 8: 14,   # elbows
    9: 15, 10: 16,  # wrists
    11: 23, 12: 24, # hips
    13: 25, 14: 26, # knees
    15: 27, 16: 28, # ankles
    19: 29, 22: 30, # heels
    17: 31, 20: 32, # big toes (foot index)
    91: 15, 112: 16,  # hand roots (wrists)
    93: 21, 114: 22,  # thumb MCP
    96: 19, 117: 20,  # index MCP
    108: 17, 129: 18, # pinky MCP
}
N_MP = 33


class Sapiens2:
    """Lazy holder for the HF model + image processor.

    model_dir: local checkpoint dir, or a key of SAPIENS_MODELS
        ("0.4b" default, "1b" = facebook/sapiens2-pose-1b downloaded to
        sapiens/model_sapiens_1b).
    dtype: None (auto: fp16 on GPU, fp32 on CPU), "fp16", "bf16",
        "fp32", or "int8" (bitsandbytes 8-bit, GPU only)."""

    def __init__(self, model_dir=None, dtype=None):
        self.model_dir = SAPIENS_MODELS.get(model_dir, model_dir) \
            if isinstance(model_dir, str) else (model_dir or SAPIENS_MODEL)
        self.dtype = dtype
        self.model = None
        self.proc = None
        self.device = None
        self.flip_pairs = None

    def load(self):
        if self.model is None:
            from transformers import (Sapiens2ForPoseEstimation,
                                      Sapiens2ImageProcessor)
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
            dtype = self.dtype
            quant = {}
            if dtype == "int8":
                if self.device.type != "cuda":
                    raise RuntimeError("int8 quantization requires a GPU")
                from transformers import BitsAndBytesConfig
                quant = {"quantization_config": BitsAndBytesConfig(
                             load_in_8bit=True),
                         "device_map": "cuda"}
                torch_dtype = torch.float16
            else:
                if dtype in (None, "auto"):
                    torch_dtype = torch.float16 if self.device.type == "cuda" \
                        else torch.float32
                else:
                    torch_dtype = {"fp16": torch.float16,
                                   "bf16": torch.bfloat16,
                                   "fp32": torch.float32}[dtype]
            self.model = Sapiens2ForPoseEstimation.from_pretrained(
                self.model_dir, torch_dtype=torch_dtype, **quant)
            if not quant:
                self.model = self.model.to(self.device)
            self.model.eval()
            self.proc = Sapiens2ImageProcessor.from_pretrained(self.model_dir)
            fp = getattr(self.model.config, "flip_pairs", None)
            if fp:
                self.flip_pairs = torch.tensor(fp, dtype=torch.long,
                                               device=self.device)
        return self

    def estimate_pose(self, img_bgr, box):
        """308 keypoints (x, y, conf) in original image coords."""
        h_img, w_img = img_bgr.shape[:2]
        # expand the box and force the 3:4 (W:H) aspect of the model input
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        w = max(box[2] - box[0], 10) * BOX_EXPAND
        h = max(box[3] - box[1], 10) * BOX_EXPAND
        if w / h < IN_W / IN_H:
            w = h * IN_W / IN_H
        else:
            h = w * IN_H / IN_W
        x0 = int(np.clip(cx - w / 2, 0, w_img - 1))
        y0 = int(np.clip(cy - h / 2, 0, h_img - 1))
        x1 = int(np.clip(cx + w / 2, 1, w_img))
        y1 = int(np.clip(cy + h / 2, 1, h_img))
        crop = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        ch, cw = crop.shape[:2]

        inputs = self.proc(images=crop, return_tensors="pt")
        pv = inputs["pixel_values"].to(self.device)
        if self.device.type == "cuda":
            pv = pv.half()
        with torch.no_grad():
            out = self.model(pixel_values=pv)
            hm = out.heatmaps
            if self.flip_pairs is not None:
                # flip test: average with the horizontally flipped input
                # (flip_back inside forward restores the original layout)
                out_f = self.model(pixel_values=torch.flip(pv, dims=[-1]),
                                   flip_pairs=self.flip_pairs)
                hm = 0.5 * (hm + out_f.heatmaps)
        hm = hm[0].float()                          # (308, 256, 192)
        hm_h, hm_w = hm.shape[-2:]
        flat = hm.reshape(hm.shape[0], -1)
        idx = flat.argmax(dim=1)
        scores = torch.sigmoid(flat.max(dim=1).values)
        ky = (idx // hm_w).float() * (IN_H / hm_h)   # heatmap -> input coords
        kx = (idx % hm_w).float() * (IN_W / hm_w)
        # input coords -> original image coords
        pts = np.stack([x0 + kx.cpu().numpy() / IN_W * cw,
                        y0 + ky.cpu().numpy() / IN_H * ch], axis=1)
        conf = scores.cpu().numpy()
        return np.concatenate([pts, conf[:, None]], axis=1)


def _sapiens_to_mediapipe_pose(kps):
    """308 sapiens keypoints (x, y, conf) -> 33 MediaPipe-pose landmark
    dicts, so extract_tracking works unchanged on the output.

    Same occlusion handling as DWPose: when the L and R composites of a
    pair are closer than SEP_MIN pixels (model collapsing both sides onto
    the visible limb), the weaker side's visibility is scaled by the
    separation so the visibility-weighted filtering in extract_tracking
    suppresses it."""
    pose = [{'x': 0., 'y': 0., 'z': 0., 'visib': 0.} for _ in range(N_MP)]
    for s_idx, mp in SAPIENS_TO_MP.items():
        x, y, c = kps[s_idx]
        pose[mp] = {'x': float(x), 'y': float(y), 'z': 0.,
                    'visib': float(c)}

    # limb-consistency sanitation: a foot keypoint (heel/toe) farther than
    # MAX_LIMB_PX from its own ankle is a misprediction (e.g. predicted on
    # the other foot) — snap it back to the ankle so the ankle+heel+toe
    # composite used downstream is not dragged away
    MAX_LIMB_PX = 150.0
    for ank, heel, toe in [(27, 29, 31), (28, 30, 32)]:
        ax, ay = pose[ank]['x'], pose[ank]['y']
        for j in (heel, toe):
            if np.hypot(pose[j]['x'] - ax, pose[j]['y'] - ay) > MAX_LIMB_PX:
                pose[j]['x'], pose[j]['y'] = ax, ay
                pose[j]['visib'] = pose[ank]['visib']

    pairs = [
        ([15, 21, 19, 17], [16, 22, 20, 18]),   # hands
        ([27, 29, 31], [28, 30, 32]),           # feet
    ]
    for l_idx, r_idx in pairs:
        l_pts = np.array([[pose[i]['x'], pose[i]['y']] for i in l_idx])
        r_pts = np.array([[pose[i]['x'], pose[i]['y']] for i in r_idx])
        if not (l_pts.any() and r_pts.any()):
            continue
        d = float(np.linalg.norm(l_pts.mean(0) - r_pts.mean(0)))
        if d >= SEP_MIN:
            continue
        factor = d / SEP_MIN
        l_conf = np.mean([pose[i]['visib'] for i in l_idx])
        r_conf = np.mean([pose[i]['visib'] for i in r_idx])
        weak, strong = (l_idx, r_idx) if l_conf <= r_conf else (r_idx, l_idx)
        for i in weak:
            pose[i]['visib'] *= factor
    return pose


def sapiens_pose_tracking(video_file, tracking_yolo, tracking_initial,
                         model_dir=None, dtype=None):
    """Sapiens2 pose on the existing YOLO person boxes — drop-in
    replacement for mediapipe_tracking()/dwpose_pose_tracking(): same
    arguments, same output pickle format (MediaPipe-compatible
    list_pose), so extract_tracking works unchanged.

    model_dir: "0.4b" (default) or "1b" (or a checkpoint path).
    dtype: None/auto (fp16 on GPU), "fp16", "bf16", "int8", "fp32".

    Runs on GPU (torch/CUDA) when available, with flip test; the model
    always returns all 308 keypoints with a per-keypoint confidence on
    every frame where the box is tracked, so list_pose has no holes."""
    from scripts_tracking import fix_left_right_swaps

    with open(tracking_yolo, 'rb') as o:
        track_yolo = pickle.load(o)
    list_detection = track_yolo['list_detection']
    list_tracking_person = track_yolo['tracking_person']

    sapiens = Sapiens2(model_dir=model_dir, dtype=dtype).load()
    dev = str(sapiens.device)
    dt = sapiens.dtype or ("fp16" if sapiens.device.type == "cuda" else "fp32")
    st.write(f"Sapiens2 device: {dev} | dtype: {dt} | "
             f"model: {sapiens.model_dir} | flip test: on")

    list_pose = []
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        st.write("Error opening video stream or file")
        raise TypeError
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t_idx = 0
    bar = st.progress(0., text="Sapiens2 tracking progress")
    while cap.isOpened():
        bar.progress(t_idx / max(total_frames, 1),
                     text="Sapiens2 tracking progress")
        ret, image = cap.read()
        if not ret:
            break
        if t_idx > len(list_detection) - 1:
            break
        for tracking_person in list_tracking_person:
            if tracking_person in list_detection[t_idx]['id']:
                i_idx = list_detection[t_idx]['id'].index(tracking_person)
                b = list_detection[t_idx]['boxes'][i_idx, :]
                if b[2] - b[0] > 5 and b[3] - b[1] > 5:
                    kps = sapiens.estimate_pose(image, b)
                    list_pose.append({
                        'timestamp': list_detection[t_idx]['timestamp'],
                        'pose': _sapiens_to_mediapipe_pose(kps),
                        'world pose': [],
                        'size': (width, height)})
                break
        t_idx += 1
    cap.release()
    bar.empty()

    list_pose.sort(key=lambda e: e['timestamp'])
    list_pose = fix_left_right_swaps(list_pose)
    os.makedirs(os.path.dirname(tracking_initial) or ".", exist_ok=True)
    with open(tracking_initial, 'wb') as handle:
        pickle.dump(list_pose, handle)
    st.write(f"Sapiens2 pose saved at {tracking_initial} "
             f"({len(list_pose)} frames, device {dev}, dtype {dt})")
    return

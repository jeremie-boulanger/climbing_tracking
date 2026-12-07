import os
import pickle
import glob
import numpy as np
import cv2
import streamlit as st

# ---------------------------------------------------------------------------
# CIGPose pose tracking (ONNX, GPU when a CUDA provider is available).
#
# Uses the CIGPose COCO-WholeBody models in <project>/models/cigpose_models
# (133 keypoints, SimCC output, same layout as DWPose -> the same
# WB_TO_MP map and occlusion handling are reused from scripts_tracking_dwpose).
# Top-down: pose is estimated on the crop of an existing YOLO person box,
# frame by frame (the model itself is stateless; temporal consistency comes
# from the YOLO tracker + fix_left_right_swaps downstream).
# Models: https://github.com/namas191297/cigpose-onnx (releases zip).
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIGPOSE_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "cigpose_models")
DEFAULT_MODEL = os.path.join(CIGPOSE_MODEL_DIR,
                             "cigpose-m_coco-wholebody_256x192.onnx")

# reuse the CUDA/cuDNN preload + the 133->33 mapping from the DWPose module
from scripts_tracking_dwpose import (_preload_nvidia_libs, _wb_to_mediapipe_pose,
                                     WB_TO_MP)
_preload_nvidia_libs()

BOX_EXPAND = 1.25
POSE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
POSE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def available_models():
    return sorted(glob.glob(os.path.join(CIGPOSE_MODEL_DIR, "*.onnx")))


class CIGPose:
    """Lazy holder for the ONNX session."""

    def __init__(self, model_path=None):
        self.model_path = model_path or (available_models()[0]
                                         if available_models() else DEFAULT_MODEL)
        self.sess = None
        self.in_w = None
        self.in_h = None

    def load(self):
        if self.sess is None:
            import onnxruntime as ort
            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.sess = ort.InferenceSession(self.model_path,
                                             providers=providers)
            shape = self.sess.get_inputs()[0].shape      # (1, 3, H, W)
            self.in_h, self.in_w = int(shape[2]), int(shape[3])
        return self

    def estimate_pose(self, img_bgr, box):
        """133 wholebody keypoints (x, y, conf) in original image coords."""
        self.load()
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        w = max(box[2] - box[0], 10) * BOX_EXPAND
        h = max(box[3] - box[1], 10) * BOX_EXPAND
        src = np.array([[cx - w / 2, cy - h / 2],
                        [cx + w / 2, cy - h / 2],
                        [cx - w / 2, cy + h / 2]], dtype=np.float32)
        dst = np.array([[0, 0], [self.in_w, 0], [0, self.in_h]],
                       dtype=np.float32)
        M = cv2.getAffineTransform(src, dst)
        crop = cv2.warpAffine(img_bgr, M, (self.in_w, self.in_h),
                              flags=cv2.INTER_LINEAR)
        inp = ((crop[:, :, ::-1] - POSE_MEAN) / POSE_STD
               ).transpose(2, 0, 1)[None].astype(np.float32)
        simcc_x, simcc_y = self.sess.run(None, {"input": inp})
        # SimCC: heatmaps at 2x input resolution
        kx = np.argmax(simcc_x[0], axis=1) / 2.0
        ky = np.argmax(simcc_y[0], axis=1) / 2.0
        conf = np.maximum(simcc_x[0].max(axis=1),
                          simcc_y[0].max(axis=1)).clip(0, 1)
        Minv = cv2.invertAffineTransform(M)
        pts = np.stack([Minv[0, 0] * kx + Minv[0, 1] * ky + Minv[0, 2],
                        Minv[1, 0] * kx + Minv[1, 1] * ky + Minv[1, 2]],
                       axis=1)
        return np.concatenate([pts, conf[:, None]], axis=1)


def cigpose_pose_tracking(video_file, tracking_yolo, tracking_initial,
                         model_path=None):
    """CIGPose pose on the existing YOLO person boxes — drop-in replacement
    for mediapipe_tracking()/dwpose_pose_tracking(): same arguments, same
    output pickle format (MediaPipe-compatible list_pose), so
    extract_tracking works unchanged. GPU when onnxruntime has CUDA."""
    from scripts_tracking import fix_left_right_swaps

    with open(tracking_yolo, 'rb') as o:
        track_yolo = pickle.load(o)
    list_detection = track_yolo['list_detection']
    list_tracking_person = track_yolo['tracking_person']

    model = CIGPose(model_path=model_path).load()
    try:
        dev = ('GPU (CUDA)' if 'CUDAExecutionProvider' in
               model.sess.get_providers() else 'CPU')
    except Exception:
        dev = 'CPU'
    st.write(f"CIGPose device: {dev} | model: {model.model_path} "
             f"({model.in_h}x{model.in_w})")

    list_pose = []
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        st.write("Error opening video stream or file")
        raise TypeError
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t_idx = 0
    bar = st.progress(0., text="CIGPose tracking progress")
    while cap.isOpened():
        bar.progress(t_idx / max(total_frames, 1),
                     text="CIGPose tracking progress")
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
                    kps = model.estimate_pose(image, b)
                    list_pose.append({
                        'timestamp': list_detection[t_idx]['timestamp'],
                        'pose': _wb_to_mediapipe_pose(kps),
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
    st.write(f"CIGPose pose saved at {tracking_initial} "
             f"({len(list_pose)} frames, device {dev})")
    return

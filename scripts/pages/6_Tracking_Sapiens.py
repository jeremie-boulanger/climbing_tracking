# Page Title: Tracking (Sapiens2)
# Same UX as 1_Tracking.py, but the pose step uses Sapiens2 (HuggingFace checkpoint,
# torch/CUDA GPU) on the YOLO person boxes instead of MediaPipe.
# Pages 1 (MediaPipe) and 3 (DWPose) are unchanged.

import streamlit as st
import json
import os
import pickle
from scripts_tracking import *
from scripts_tracking_sapiens import sapiens_pose_tracking

# --------------------------------------------------
# Page config (must be FIRST!)
# --------------------------------------------------
st.set_page_config(layout="wide")
st.title("Tracking App — Sapiens2")

# --------------------------------------------------
# Session State Initialization
# --------------------------------------------------
defaults = {
    "title": "",
    "video": "",
    "tracking_yolo": "",
    "image_tracking": "",
    "tracking_sapiens": "",
    "tracking_pickle": "",
    "tracking_xlsx": "",
    "wall_image": "",
    "video_tracking": "",
    "list_climbers_tracking": "",
    "pixel_size_x": 0.0,
    "pixel_size_y": 0.0,
    "freq_cut": 0.5,
    "delta_t": 1,
    "option": "Option 1",
    "sapiens_model": "0.4b",
    "sapiens_dtype": "auto",
}

for key, value in defaults.items():
    st.session_state.setdefault(key, value)


def run_full_pipeline(s, do_image, do_video):
    """YOLO (if not already tracked) -> default climber (highest track)
    -> Sapiens2 -> extraction, for one session entry of the config.
    The pixel sizes and cut-off come from the session dict itself."""
    video = s["video"].strip()
    ty = s["tracking_yolo"].strip()
    if not os.path.isfile(ty):
        yolo_tracking(
            video, ty,
            title=s.get("title", ""),
            out_image_name=s.get("image_tracking", "").strip() or None,
            model_name=YOLO_MODEL,
            display=False,
            stream=True)
    with open(ty, "rb") as f:
        data = pickle.load(f)
    ranked, stats = rank_climber_tracks(data["list_detection"])
    if not ranked:
        raise RuntimeError("No person track long enough after YOLO.")
    top = ranked[0]
    st.write(f"Default climber: track {top} "
             f"({stats[top]['frames']} frames, "
             f"top y={stats[top]['top_y']})")
    # the Sapiens2 pass follows the ids stored in the yolo pickle
    with open(ty, "wb") as f:
        pickle.dump({"list_detection": data["list_detection"],
                     "tracking_person": [top]}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    pose_out = s["tracking_sapiens"].strip()
    if os.path.isfile(pose_out):
        st.write(f"Skip pose (already exists): {pose_out}")
    else:
        sapiens_pose_tracking(video, ty, pose_out,
                         model_dir=s.get("sapiens model", "0.4b"),
                         dtype=s.get("sapiens dtype", "auto"))
    pk_out = s["tracking_pickle"].strip()
    if os.path.isfile(pk_out):
        st.write(f"Skip extract (already exists): {pk_out}")
    else:
        extract_tracking(
            pose_out,
            pk_out,
            s["tracking_xlsx"].strip(),
            s.get("frequency cut-off", 0.1),
            s.get("pixel size X (m/p)", 0.0),
            s.get("pixel size Y (m/p)", 0.0))
        st.write(f"Extraction complete: {pk_out} — "
                 f"pixel size {s.get('pixel size X (m/p)')} m/p applied")
    wall = s.get("wall image", "").strip()
    if do_image and wall and not os.path.isfile(wall):
        extract_median_image(video, wall)
    vid = s.get("video_tracking", "").strip()
    if do_video and vid and not os.path.isfile(vid):
        write_on_video(video, vid, pk_out)

# --------------------------------------------------
# Columns Layout
# --------------------------------------------------
col_yolo, col_sapiens, col_video = st.columns(3)

# --------------------------------------------------
# YOLO COLUMN
# --------------------------------------------------
with col_yolo:

    st.header("YOLO tracking: track every person in the video")
    show_example = st.toggle("Show JSON example")

    if show_example:
        st.json({
            "session":[
            {
                "title": "CL_B1E1",
                "video": "./data/videos/CL_B1E1.mp4",
                "tracking_yolo": "./data/tracking/CL_B1E1/CL_B1E1_tracking_yolo.pickle",
                "image_tracking": "./data/tracking/CL_B1E1/CL_B1E1_tracking.png",
                "tracking_sapiens": "./data/tracking/CL_B1E1/CL_B1E1_sapiens_pose.pickle",
                "tracking_pickle": "./data/tracking/CL_B1E1/CL_B1E1_tracking_sapiens.pickle",
                "tracking_xlsx": "./data/tracking/CL_B1E1/CL_B1E1_tracking_sapiens.xlsx",
                "wall image": "./data/tracking/CL_B1E1/CL_B1E1_wall_image.png",
                "video_tracking": "./data/tracking/CL_B1E1/CL_B1E1_tracking_sapiens.mp4",
                "pixel size X (m/p)": 0.00483,
                "pixel size Y (m/p)": 0.00483,
                "frequency cut-off": 0.1,
                "delta t": 0.02,
                "sapiens model": "0.4b",
                "sapiens dtype": "auto",
            }]
        })

    # ---------------- JSON uploader (persisted) ----------------
    data, json_err = session_json_uploader(st)
    if json_err:
        st.error(json_err)

    if data is not None:
        try:
            sessions = data.get("session", [])

            if not sessions:
                st.warning("No session found.")
            else:
                selected = st.selectbox(
                    "Choose a session:", [s["title"] for s in sessions]
                )
                s = next(x for x in sessions if x["title"] == selected)

                # Update state safely
                st.session_state.title = s.get("title", "")
                st.session_state.video = s.get("video", "")
                st.session_state.tracking_yolo = s.get("tracking_yolo", "")
                st.session_state.image_tracking = s.get("image_tracking", "")
                # accept both key spellings in the JSON
                st.session_state.tracking_sapiens = s.get(
                    "tracking_sapiens", s.get("tracking_mediapipe", ""))
                st.session_state.sapiens_model = s.get("sapiens model", "0.4b")
                st.session_state.sapiens_dtype = s.get("sapiens dtype", "auto")
                st.session_state.tracking_pickle = s.get("tracking_pickle", "")
                st.session_state.tracking_xlsx = s.get("tracking_xlsx", "")
                st.session_state.wall_image = s.get("wall image", "")
                st.session_state.video_tracking = s.get("video_tracking", "")
                st.session_state.pixel_size_x = s.get("pixel size X (m/p)", 0.0)
                st.session_state.pixel_size_y = s.get("pixel size Y (m/p)", 0.0)
                st.session_state.freq_cut = s.get("frequency cut-off", 0.5)
                st.session_state.delta_t = s.get("delta t", 1.0)

                st.success("Fields imported successfully.")

                # ---------- FULL PIPELINE (all sessions) ----------
                st.subheader("Full pipeline on all sessions")
                c1, c2 = st.columns(2)
                with c1:
                    do_image = st.checkbox("Wall image OUT", value=True,
                                          key="pipeline_wall_image")
                with c2:
                    do_video = st.checkbox("Tracking video OUT", value=False,
                                           key="pipeline_video")
                submitted_pipeline = st.button(
                    "Run YOLO + Sapiens2 + extract on all sessions "
                    "(default = highest climber)")
                if submitted_pipeline:
                    with st.spinner("Running full pipeline..."):
                        for i, s in enumerate(sessions):
                            title = s.get("title", "?")
                            st.write(f"Processing: {title}")
                            try:
                                run_full_pipeline(s, do_image, do_video)
                            except Exception as e:
                                st.error(f"{title}: {e}")
                        st.success("Full pipeline complete on all sessions.")


        except Exception as e:
            st.error(f"JSON error: {e}")
    else:
        for key, value in defaults.items():
            st.session_state[key] = value
#

    # ---------------- CLEAR FIELDS ----------------
    if st.button("Clear All Fields"):
        for key, value in defaults.items():
            st.session_state[key] = value
        st.success("Fields cleared.")

# ---------------- YOLO FORM ----------------
with col_yolo:
    placeholder_yolo_user_form = st.empty()
    with placeholder_yolo_user_form:
        with st.form("yolo_form"):
            st.text_input("Title", key="title")
            st.text_input("Video IN", key="video")
            st.text_input("YOLO Tracking OUT", key="tracking_yolo")
            st.text_input("Tracking Image OUT", key="image_tracking")
            st.text_input("Heatmap Image OUT", key="heatmap_tracking", value="./data/tracking/heatmap.png")
            submitted_yolo = st.form_submit_button("Run YOLO Tracking")

    if submitted_yolo:
        with st.spinner("Running YOLO tracking..."):
            # Vérifier si le pickle existe
            if not os.path.isfile(st.session_state.tracking_yolo):
                # Appel de yolo_tracking avec la nouvelle signature
                detections, people, heatmap_acc = yolo_tracking(
                    st.session_state.video,
                    st.session_state.tracking_yolo,
                    title=st.session_state.title,
                    out_image_name=st.session_state.image_tracking,
                    heatmap_image_name=st.session_state.heatmap_tracking,
                    model_name=YOLO_MODEL,
                    display=False,
                    stream=True
                )
            else:
                # Charger les données existantes
                with open(st.session_state.tracking_yolo, "rb") as f:
                    data = pickle.load(f)
                detections = data["list_detection"]
                if os.path.isfile(st.session_state.heatmap_tracking):
                    heatmap_acc = cv2.imread(st.session_state.heatmap_tracking, cv2.IMREAD_UNCHANGED)
                else:
                    heatmap_acc = None

            st.success("YOLO complete. Select the climber(s) in the "
                       "Sapiens2 column.")

    # ---------------- Preview YOLO Image & Heatmap ----------------
    placeholder_yolo_image = st.empty()
    with placeholder_yolo_image.container():  # garde tout dans col_yolo
        # Image tracking
        image_width = 400  # largeur en pixels, ajuste comme tu veux

        # Image tracking
        if os.path.isfile(st.session_state.image_tracking):
            img_tracking = cv2.imread(st.session_state.image_tracking)
            img_tracking_rgb = cv2.cvtColor(img_tracking, cv2.COLOR_BGR2RGB)
            st.image(
                img_tracking_rgb,
                caption=f"Tracking Image: {st.session_state.title}",
                width = 'stretch'
            )

        # Heatmap
        if st.session_state.get("heatmap_tracking") and os.path.isfile(st.session_state.heatmap_tracking):
            heatmap_img = cv2.imread(st.session_state.heatmap_tracking)
            heatmap_rgb = cv2.cvtColor(heatmap_img, cv2.COLOR_BGR2RGB)
            st.image(
                heatmap_rgb,
                caption="Accumulated Heatmap",
                width = 'stretch'
            )



# --------------------------------------------------
# DWPOSE COLUMN
# --------------------------------------------------
with col_sapiens:

    st.header("Sapiens2 Pose Tracking")

    # climber candidates from the YOLO pickle, as checkboxes: the top
    # track is pre-checked; tick extra tracks if the climber leaves the
    # camera view and comes back re-detected with a new id
    selected = []
    ty = st.session_state.tracking_yolo
    if ty and os.path.isfile(ty):
        with open(ty, "rb") as f:
            data = pickle.load(f)
        ranked, stats = rank_climber_tracks(data["list_detection"])
        if ranked:
            st.caption("Climber candidates, best first (highest point "
                       "reached). The top track is pre-checked; tick "
                       "more if needed.")
            for tid in ranked:
                if st.checkbox(
                        f"track {tid} — {stats[tid]['frames']} frames, "
                        f"top y = {stats[tid]['top_y']} px",
                        value=(tid == ranked[0]),
                        key=f"climber_{st.session_state.title}_{tid}"):
                    selected.append(tid)
        else:
            st.info("No person track long enough in the YOLO tracking "
                    "(100 frames minimum). Run the YOLO step again.")
    else:
        st.info("Run the YOLO step first — the climber candidates come "
                "from its pickle.")
    st.session_state.list_climbers_tracking = ",".join(map(str, selected))

    with st.expander("Sapiens2 model (GPU)"):
        st.selectbox("Model size", ["0.4b", "1b"], key="sapiens_model",
                     help="1b = facebook/sapiens2-pose-1b, downloaded to "
                          "sapiens/model_sapiens_1b (308 keypoints, 1024x768)")
        st.selectbox("dtype", ["auto", "fp16", "bf16", "int8", "fp32"],
                     key="sapiens_dtype",
                     help="auto = fp16 on GPU, fp32 on CPU. int8 = "
                          "bitsandbytes 8-bit (GPU only, moins précis)")

    placeholder_sapiens = st.empty()
    with placeholder_sapiens:
        with st.form("sapiens_form"):
            st.text_input("Sapiens2 Tracking OUT", key="tracking_sapiens")
            submitted_sapiens = st.form_submit_button("Run Sapiens2")

    if submitted_sapiens:
        if len(st.session_state.list_climbers_tracking)==0:
            st.warning("No climber selected — tick at least one track above.")
        if len(st.session_state.list_climbers_tracking)>0: #with placeholders["status_sapiens"]:
            with st.spinner("Running Sapiens2 tracking..."):

                climbers = [int(x) for x in st.session_state.list_climbers_tracking.split(",")]

                # Load previous YOLO tracking
                with open(st.session_state.tracking_yolo, "rb") as f:
                    data = pickle.load(f)
                detections = data["list_detection"]

                prev = data["tracking_person"]
                if climbers != prev:
                    with open(st.session_state.tracking_yolo, "wb") as f:
                        pickle.dump(
                            {"list_detection": detections, "tracking_person": climbers},
                            f,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )

                sapiens_pose_tracking(
                    st.session_state.video,
                    st.session_state.tracking_yolo,
                    st.session_state.tracking_sapiens,
                    model_dir=st.session_state.sapiens_model,
                    dtype=st.session_state.sapiens_dtype,
                )

                st.success("Sapiens2 complete.")

    # -------------- EXTRACTION ------------------
    st.header("Extract Pose & Export")
    # NOTE: pixel size / cut-off inputs are OUTSIDE the form on purpose —
    # Streamlit does not update widgets inside a st.form from
    # session_state, so values loaded from the JSON config were lost
    # (pixel size fell back to 0 and the (m) columns were wrong).
    st.number_input("Pixel Size X (m/p)", key="pixel_size_x", min_value=0.0,
                    step=0.0001, format="%.5f")
    st.number_input("Pixel Size Y (m/p)", key="pixel_size_y", min_value=0.0,
                    step=0.0001, format="%.5f")
    st.number_input("Cut-off Frequency", key="freq_cut", min_value=0.001,
                    step=0.01, format="%.3f")
    placeholder_extraction = st.empty()
    with placeholder_extraction:
        with st.form("extract_form"):
            st.text_input("Pickle OUT", key="tracking_pickle")
            st.text_input("Excel OUT", key="tracking_xlsx")
            submitted_extract = st.form_submit_button("Extract Tracking")

    if submitted_extract:
        if 1:#with placeholders["status_extract"]:
            with st.spinner("Extracting pose data..."):
                extract_tracking(
                    st.session_state.tracking_sapiens,
                    st.session_state.tracking_pickle,
                    st.session_state.tracking_xlsx,
                    st.session_state.freq_cut,
                    st.session_state.pixel_size_x,
                    st.session_state.pixel_size_y
                )
                st.success("Extraction complete.")

# --------------------------------------------------
# VIDEO COLUMN
# --------------------------------------------------
with col_video:

    st.header("Generate Media")
    placeholder_image_wall_form = st.empty()
    with placeholder_image_wall_form:
        with st.form("media_form"):
            st.text_input("Wall Image OUT", key="wall_image")
            wall_submit = st.form_submit_button("Extract Wall Image")

            st.text_input("Video OUT", key="video_tracking")
            video_submit = st.form_submit_button("Create Tracking Video")

    if wall_submit:
        if 1:#with placeholders["status_wall"]:
            with st.spinner("Extracting wall image..."):
                extract_median_image(st.session_state.video, st.session_state.wall_image)
                st.success("Wall image extracted.")

    placeholder_wall_image = st.empty()

    # Preview YOLO image
    if os.path.isfile(st.session_state.wall_image):
        placeholder_wall_image.image(
            st.session_state.wall_image,
            caption=f"Climbing wall: {st.session_state.title}",
            width="stretch",
        )

    if video_submit:
        if 1:#with placeholders["status_video"]:
            with st.spinner("Generating video..."):
                write_on_video(
                    st.session_state.video,
                    st.session_state.video_tracking,
                    st.session_state.tracking_pickle,
                )
                st.success("Video generated.")

    placeholder_video = st.empty()
    if os.path.isfile(st.session_state.video_tracking):
#        video_bytes = open(st.session_state.video_tracking, "rb").read()
        placeholder_video.video(st.session_state.video_tracking)

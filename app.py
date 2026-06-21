"""Streamlit demo dashboard — single-photo path AND video + tracking path.

Run:  streamlit run app.py

Sample inputs (no upload needed — pick from data/):
  • Images: data/eval/images/*.jpg  (e.g. 5df8816356fc2b29.jpg = side-view car, no plate)
  • Videos: data/videos/car-detection.mp4   (real traffic → tracking + plate voting)
            outputs/demo_parking_src.mp4    (triggers an illegal-parking violation)
"""
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import evidence
from src.pipeline import Pipeline
from src.tracker import VideoTracker

st.set_page_config(page_title="Traffic Violation Detection", layout="wide")
st.title("🚦 Automated Traffic Violation Detection — Prototype")


@st.cache_resource
def get_pipeline():
    return Pipeline("config.yaml")


@st.cache_resource
def get_tracker():
    return VideoTracker()


# The seven required violation types, with the internal detector names that map to each, and
# whether each is decidable from a single still ("both") or needs motion/time ("video" only).
COVERAGE = [
    ("Helmet non-compliance", {"helmet", "no_helmet"}, "both"),
    ("Seatbelt non-compliance", {"seatbelt", "no_seatbelt"}, "both"),
    ("Triple riding", {"triple_riding"}, "both"),
    ("Wrong-side driving", {"wrong_side_driving", "wrong_side"}, "video"),
    ("Stop-line violation", {"stop_line"}, "both"),
    ("Red-light violation", {"red_light"}, "both"),
    ("Illegal parking", {"illegal_parking", "parking"}, "video"),
]


def render_coverage(detected: set, mode: str):
    """Always show all 7 required violations with their status for this input — so judges see full
    coverage, and see honestly which need video (temporal) vs. fire on a single still."""
    st.markdown("#### Violation coverage (all 7)")
    rows = []
    for name, aliases, scope in COVERAGE:
        fired = bool(aliases & detected)
        applicable = scope == "both" or mode == "video"
        if fired:
            status = "🟥 Detected"
        elif not applicable:
            status = "🎥 Needs video mode (temporal)"
        else:
            status = "✅ Checked — none found"
        rows.append({"Violation": name, "Status": status})
    st.table(pd.DataFrame(rows))


mode = st.radio("Mode", ["📷 Single image", "🎥 Video (tracking)"], horizontal=True)

# ───────────────────────────── IMAGE MODE ─────────────────────────────
if mode == "📷 Single image":
    st.caption("Helmet · Seatbelt · Triple-riding · Stop-line · Red-light · ANPR  "
               "(parking & wrong-side are temporal → Video mode)  |  human-in-the-loop guardrail")
    pipe = get_pipeline()
    if "log" not in st.session_state:
        st.session_state.log = []

    c1, c2 = st.columns(2)
    camera = c1.text_input("Camera ID", "CAM-MG-ROAD-01")
    geo = c2.text_input("Geo (lat,lon)", "12.9759,77.6033")
    uploaded = st.file_uploader("Upload a traffic image", type=["jpg", "jpeg", "png"])

    if uploaded:
        # getvalue() (not read()) — Streamlit reruns the script on every interaction, and read()
        # consumes the buffer, so the 2nd run onward would get empty bytes -> None image -> "no
        # detection". getvalue() returns the full bytes every time.
        data = np.frombuffer(uploaded.getvalue(), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not decode the uploaded image — try re-uploading.")
            st.stop()
        out = pipe.process(img, camera=camera, geo=geo)

        left, right = st.columns(2)
        left.subheader("Input")
        left.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_column_width=True)
        if not out.usable:
            right.error(f"❌ Frame rejected by quality gate: {out.quality.get('reason')}")
        else:
            right.subheader("Annotated evidence (bystander faces blurred)")
            right.image(cv2.cvtColor(out.annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

            st.markdown("#### Vehicle identity")
            if out.plate.get("readable"):
                st.markdown(f"**Plate:** `{out.plate.get('text')}`  (conf {out.plate.get('confidence', 0):.2f})")
            else:
                st.markdown(f"**Plate:** `—`  _(not captured — {out.plate.get('note', 'unreadable')})_")
                if out.vehicles:
                    st.warning("🔎 Plate not readable → **soft identity for manual review:** "
                               + "; ".join(v.describe() for v in out.vehicles))
                else:
                    st.caption("No vehicle in frame to fingerprint.")

            if out.signal.get("state"):
                EMOJI = {"red": "🔴", "yellow": "🟡", "green": "🟢", "unknown": "⚪"}
                s = out.signal["state"]
                st.markdown(f"#### Traffic signal\n{EMOJI.get(s, '⚪')} **{s.upper()}** "
                            f"detected (conf {out.signal.get('confidence', 0):.2f})"
                            + ("  — red-light/stop-line checks active" if s == "red"
                               else "  — no red-light violation possible"))

            st.markdown("#### Violations")
            if not out.records:
                st.success("No violations detected (or all duplicates suppressed).")
            for r in out.records:
                badge = "🟥 AUTO-ISSUE" if r["action"] == "auto_issue" else "🟨 HUMAN REVIEW"
                with st.expander(f"{badge} — {r['violation']}  (conf {r['confidence']})", expanded=True):
                    st.write(f"**Routing:** {r['routing_reason']}")
                    st.write(f"**Note:** {r['note']}")
                    st.json({k: r[k] for k in
                             ["plate", "plate_readable", "vehicle_fingerprint", "camera_id",
                              "timestamp_utc", "original_sha256", "model_version"]})
                evidence.save_record(pipe.cfg["storage"]["evidence_dir"], r, out.annotated)
                st.session_state.log.append(r)

            render_coverage({f.vtype for f in out.findings}, mode="image")

    st.divider()
    st.subheader("📊 Analytics (session)")
    if st.session_state.get("log"):
        df = pd.DataFrame(st.session_state.log)
        a, b, c = st.columns(3)
        a.metric("Total findings", len(df))
        b.metric("Auto-issued", int((df["action"] == "auto_issue").sum()))
        c.metric("Sent to review", int((df["action"] == "review").sum()))
        st.bar_chart(df["violation"].value_counts())
        st.dataframe(df[["violation", "plate", "confidence", "action", "camera_id", "timestamp_utc"]])
    else:
        st.info("Process some images to populate analytics.")

# ───────────────────────────── VIDEO MODE ─────────────────────────────
else:
    st.caption("ByteTrack identity (no plate needed) · plate voting across frames · "
               "illegal parking · triple-riding · helmet · wrong-side driving")
    st.info("No file? Try the bundled samples: **data/videos/car-detection.mp4** (real traffic) "
            "or **outputs/demo_parking_src.mp4** (triggers a parking violation).")

    src = st.text_input("Or path to a video on disk", "data/videos/car-detection.mp4")
    uploaded = st.file_uploader("…or upload a video", type=["mp4", "mov", "avi"])

    st.caption("Triple-riding (COCO YOLO) and helmet (if `models/helmet.pt` present) run "
               "automatically on every frame. Parking and wrong-side need the scene hints below.")
    c1, c2, c3 = st.columns(3)
    do_parking = c1.checkbox("Detect illegal parking", value=True)
    park_seconds = c2.slider("Parking time limit (s)", 1, 15, 3)
    max_seconds = c3.slider("Process up to (s)", 5, 60, 20)

    FLOW_LABELS = {
        "Off (don't check)": None,
        "Traffic flows → right": "ltr",
        "Traffic flows ← left": "rtl",
        "Traffic flows ↓ down": "ttb",
        "Traffic flows ↑ up": "btt",
    }
    flow_label = st.selectbox(
        "Wrong-side driving: expected lane direction (a vehicle moving the opposite way is flagged)",
        list(FLOW_LABELS.keys()))
    expected_flow = FLOW_LABELS[flow_label]

    s1, s2 = st.columns(2)
    do_signal = s1.checkbox("Detect red-light / stop-line (needs a visible red signal)", value=True)
    stop_line_pct = s2.slider("Stop-line position (% of frame height)", 0, 100, 55) \
        if do_signal else 55
    do_seatbelt = st.checkbox("Detect seatbelt (needs models/seatbelt.pt, else routed to review)",
                              value=True)

    band = st.slider("No-parking zone (vertical band, % of frame height)", 0, 100, (60, 92)) \
        if do_parking else None

    if st.button("▶ Run tracking"):
        # resolve input path
        if uploaded is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tmp.write(uploaded.getvalue())   # getvalue() not read() — survives Streamlit reruns
            tmp.close()
            path = tmp.name
        elif src and os.path.exists(src):
            path = src
        else:
            st.error("Provide a valid video path or upload a file.")
            st.stop()

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        roi = None
        if do_parking:
            y1, y2 = int(band[0] / 100 * h), int(band[1] / 100 * h)
            roi = [[5, y1], [w - 5, y1], [w - 5, y2], [5, y2]]

        out_path = "outputs/st_tracked.mp4"
        with st.spinner("Tracking… (first run loads the OCR model)"):
            res = get_tracker().run(path, roi_pts=roi, park_seconds=float(park_seconds),
                                    expected_flow=expected_flow,
                                    detect_seatbelt=do_seatbelt, detect_signal=do_signal,
                                    stop_line_frac=stop_line_pct / 100.0,
                                    max_frames=int(max_seconds * fps), out_path=out_path)

        viols = res["violations"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Frames processed", res["frames"])
        m2.metric("Vehicles tracked", res["tracks"])
        m3.metric("Total violations", len(viols))

        if viols:
            df = pd.DataFrame(viols)
            # one chip per violation type so judges see *which* detectors fired
            counts = df["violation"].value_counts()
            chips = st.columns(len(counts))
            ICON = {"illegal_parking": "🅿️", "triple_riding": "🛵", "no_helmet": "⛑️",
                    "wrong_side_driving": "↩️", "seatbelt": "💺", "no_seatbelt": "💺",
                    "red_light": "🚦", "stop_line": "🛑"}
            for chip, (name, n) in zip(chips, counts.items()):
                chip.metric(f"{ICON.get(name, '🚦')} {name.replace('_', ' ')}", int(n))

            st.subheader("🟥 Violations")
            auto = int((df["action"] == "auto_issue").sum()) if "action" in df else 0
            st.caption(f"{auto} auto-issue · {len(df) - auto} routed to human review")
            st.dataframe(df)
        else:
            hint = "" if expected_flow else " (wrong-side check was off)"
            st.success(f"No violations detected — vehicles passed through cleanly{hint}.")

        render_coverage({v["violation"] for v in viols}, mode="video")

        # reliable inline preview: decode evenly-spaced annotated frames
        st.subheader("Annotated frames")
        cap = cv2.VideoCapture(out_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or res["frames"]
        idxs = [int(total * f) for f in (0.1, 0.35, 0.6, 0.85)]
        cols = st.columns(len(idxs))
        for col, fi in zip(cols, idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if ok:
                col.image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), caption=f"frame {fi}",
                          use_column_width=True)
        cap.release()

        if os.path.exists(out_path):
            with open(out_path, "rb") as fh:
                st.download_button("⬇ Download annotated video", fh.read(),
                                   "tracked.mp4", "video/mp4")
            st.video(out_path)  # may or may not play inline depending on browser codec support

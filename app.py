# -*- coding: utf-8 -*-
"""
كشف كسور معصم الأطفال في صور الأشعة السينية — نسخة بحثية للعرض.

الموديل: YOLOv10 مدرَّب على GRAZPEDWRI-DX (ورقة بحثية: arXiv 2407.15689).
الأوزان تُحمَّل عند أول تشغيل من figshare وتُتحقَّق (الحجم + SHA-256 + أسماء الفئات) قبل أي تنبؤ.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="كشف كسور المعصم — عرض بحثي", page_icon="🦴", layout="wide")

# ---------------------------------------------------------------- بيانات الموديلات
EXPECTED_CLASSES = [
    "boneanomaly",
    "bonelesion",
    "foreignbody",
    "fracture",
    "metal",
    "periostealreaction",
    "pronatorsign",
    "softtissue",
    "text",
]

AR_NAMES = {
    "boneanomaly": "تشوّه عظمي",
    "bonelesion": "إصابة عظمية",
    "foreignbody": "جسم غريب",
    "fracture": "كسر",
    "metal": "معدن (شرائح/مسامير)",
    "periostealreaction": "تفاعل السِّمحاق",
    "pronatorsign": "علامة الكبّ (Pronator sign)",
    "softtissue": "تورم الأنسجة الرخوة",
    "text": "نص مطبوع على الصورة",
}

MODELS = {
    "s": {
        "title": "YOLOv10-S — الافتراضي (الأخف والأسرع)",
        "url": "https://ndownloader.figshare.com/files/47827894",
        "size": 16510075,
        "sha256": "a50e9cd5933073c6b9157c2b90dd3741a5eb235bbbf01527babdb45787325c0f",
        "mAP5095": "51.7",
        "mAP50": "76.1",
        "f1": "67.5",
        "params": "8.0M",
    },
    "m": {
        "title": "YOLOv10-M — أفضل نتيجة في الورقة",
        "url": "https://ndownloader.figshare.com/files/47827897",
        "size": 33463351,
        "sha256": "29532c351e9fca85250cfbd905737ea4dce1d01139d74b575e126d8aa376029d",
        "mAP5095": "51.9",
        "mAP50": "75.9",
        "f1": "67.8",
        "params": "16.5M",
    },
    "n": {
        "title": "YOLOv10-N — أصغر موديل",
        "url": "https://ndownloader.figshare.com/files/47827891",
        "size": 5730611,
        "sha256": "b37ea90aa871a8a730d91abd583429efc9c189e86a8a385a9be30d423c9e869c",
        "mAP5095": "39.1",
        "mAP50": "59.5",
        "f1": "63.0",
        "params": "2.7M",
    },
}

SAMPLE_PATHS = sorted((Path(__file__).resolve().parent / "samples").glob("*.png"))

CACHE_DIR = Path(os.environ.get("FRACTURE_WEIGHTS_DIR", Path.home() / ".cache" / "fracture-weights"))


class WeightError(RuntimeError):
    pass


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "fracture-demo/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@st.cache_resource(show_spinner=False)
def load_model(key: str):
    """يحمّل الأوزان ويتحقق منها. يعيد (model, error_message)."""
    meta = MODELS[key]
    dest = CACHE_DIR / f"grazpedwri-yolov10{key}.pt"

    if not dest.exists() or dest.stat().st_size != meta["size"]:
        try:
            _download(meta["url"], dest)
        except Exception as exc:  # noqa: BLE001
            return None, f"تعذّر تحميل ملف الأوزان من figshare: {exc}"

    if dest.stat().st_size != meta["size"]:
        dest.unlink(missing_ok=True)
        return None, (
            "ملف الأوزان الذي نزل من figshare حجمه غير متوقع "
            f"({dest.stat().st_size} بايت بدل {meta['size']} بايت). احذف الملف وأعد المحاولة."
        )

    digest = _sha256(dest)
    if digest != meta["sha256"]:
        dest.unlink(missing_ok=True)
        return None, "بصمة الملف (SHA-256) لا تطابق البصمة المحفوظة، فتم حذف الملف. أعد المحاولة."

    try:
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        return None, f"مكتبة ultralytics غير متاحة في بيئة التشغيل: {exc}"

    try:
        model = YOLO(str(dest))
        names = [model.names[i] for i in sorted(model.names)]
    except Exception as exc:  # noqa: BLE001
        return None, f"الملف نزل لكن تعذّر تحميله كموديل YOLO: {exc}"

    if names != EXPECTED_CLASSES:
        return None, (
            "الموديل المحمَّل لا يحتوي على فئات GRAZPEDWRI-DX المتوقعة "
            f"(وجدت: {', '.join(names)}). أوقفت التنبؤ بدل عرض نتائج غير صحيحة."
        )

    return model, None


def to_rgb(image: Image.Image) -> Image.Image:
    """يوحّد أنواع الصور: صور الأشعة الأصلية 16-بت تُحوَّل إلى 8-بت بتمديد النطاق (1%-99%)."""
    if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.array(image).astype(np.float32)
        lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max()) or 1.0
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255.0
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    return image.convert("RGB")


def predict(model, image: Image.Image, conf: float):
    arr = np.array(to_rgb(image))
    result = model.predict(source=arr, imgsz=640, conf=conf, verbose=False)[0]
    plotted = result.plot()  # BGR
    annotated = Image.fromarray(plotted[:, :, ::-1])
    rows = []
    for box in result.boxes:
        cls_id = int(box.cls)
        name = model.names[cls_id]
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        rows.append(
            {
                "الفئة": AR_NAMES.get(name, name),
                "Class": name,
                "الثقة": float(box.conf),
                "x1": round(x1), "y1": round(y1), "x2": round(x2), "y2": round(y2),
            }
        )
    rows.sort(key=lambda r: r["الثقة"], reverse=True)
    return annotated, rows


# ---------------------------------------------------------------- التنسيق (RTL)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"], .stMarkdown, .stText, .stButton button, .stSelectbox, .stSlider,
    .stFileUploader, .stDataFrame, .stAlert, .stCaption { font-family: 'IBM Plex Sans Arabic', sans-serif !important; }
    .stApp { direction: rtl; text-align: right; }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label { text-align: right; }
    .block-container { padding-top: 2.2rem; max-width: 1150px; }
    .hero {
        background: linear-gradient(135deg, #0b2b3c 0%, #123f52 55%, #0e6b73 100%);
        border-radius: 20px; padding: 34px 32px; color: #fff; margin-bottom: 18px;
    }
    .hero h1 { color: #fff; font-size: 2rem; margin: 0 0 10px; font-weight: 700; }
    .hero p { color: #cfe6ea; margin: 0; font-size: 1.02rem; line-height: 1.8; }
    .hero .badge {
        display: inline-block; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.25);
        color: #d9f2f4; border-radius: 999px; padding: 3px 12px; font-size: .8rem; margin-bottom: 14px;
    }
    .note {
        background: #fff7ed; border: 1px solid #fed7aa; border-right: 5px solid #ea580c;
        border-radius: 12px; padding: 14px 16px; margin: 8px 0 20px; color: #7c2d12; font-size: .95rem; line-height: 1.9;
    }
    .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px 18px; }
    .metric-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 6px; }
    .metric { flex: 1 1 150px; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px 14px; }
    .metric b { display: block; font-size: 1.35rem; color: #0f766e; }
    .metric span { font-size: .82rem; color: #64748b; }
    section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <span class="badge">عرض بحثي · Research demo</span>
      <h1>كشف كسور معصم الأطفال في صور الأشعة السينية</h1>
      <p>
        ارفع صورة أشعة سينية للمعصم، وسيكشف الموديل مواضع الكسور وغيرها من العلامات
        ويرسمها على الصورة مع نسبة الثقة لكل اكتشاف.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="note">
      <b>ليست أداة تشخيص.</b> هذه نسخة عرض بحثية لموديل تعلّم آلي، وليست جهازًا طبيًا ولا بديلًا عن
      تقييم طبيب الأشعة. النتائج قد تكون خاطئة في الاتجاهين: قد يفوته كسر موجود، وقد يرسم موضعًا لا يوجد به كسر.
      لا تستخدمها في أي قرار طبي.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- الشريط الجانبي
with st.sidebar:
    st.subheader("إعدادات الكشف")
    model_key = st.selectbox(
        "الموديل",
        options=list(MODELS.keys()),
        index=0,
        format_func=lambda k: MODELS[k]["title"],
    )
    conf = st.slider("حد الثقة الأدنى", min_value=0.05, max_value=0.90, value=0.25, step=0.05)
    st.caption("الفئات التسع: كسر، تشوّه عظمي، إصابة عظمية، جسم غريب، معدن، تفاعل السمحاق، علامة الكبّ، تورم الأنسجة، نص.")

    meta = MODELS[model_key]
    st.markdown("---")
    st.markdown("**نتائج الورقة البحثية على GRAZPEDWRI-DX**")
    st.markdown(
        f"""
        <div class="metric-row">
          <div class="metric"><b>{meta['mAP5095']}%</b><span>mAP@50-95</span></div>
          <div class="metric"><b>{meta['mAP50']}%</b><span>mAP@50</span></div>
          <div class="metric"><b>{meta['f1']}%</b><span>F1</span></div>
          <div class="metric"><b>{meta['params']}</b><span>Parameters</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "هذه الأرقام من تقييم الباحثين في الورقة نفسها، وليست من تشغيل قمنا به هنا. "
        "المصدر: Pediatric Wrist Fracture Detection in X-rays via YOLOv10 (arXiv 2407.15689)."
    )

# ---------------------------------------------------------------- منطقة العمل
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("1 · الصورة")
    uploaded = st.file_uploader("ارفع صورة أشعة سينية (PNG أو JPG)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

    st.caption("أو جرّب صورة من مجموعة البيانات العامة:")
    sample_cols = st.columns(2)
    sample_choice = None
    for i, path in enumerate(SAMPLE_PATHS):
        with sample_cols[i % 2]:
            st.image(to_rgb(Image.open(path)), use_container_width=True, caption=f"عينة {i + 1}")
            if st.button(f"استخدم العينة {i + 1}", key=f"sample{i}", use_container_width=True):
                st.session_state["sample"] = str(path)

_qp = st.query_params.get("sample")
if _qp and _qp.isdigit() and 1 <= int(_qp) <= len(SAMPLE_PATHS):
    st.session_state["sample"] = str(SAMPLE_PATHS[int(_qp) - 1])

image = None
if uploaded is not None:
    image = Image.open(uploaded)
    st.session_state.pop("sample", None)
elif st.session_state.get("sample"):
    image = Image.open(st.session_state["sample"])

with right:
    st.subheader("2 · النتيجة")
    if image is None:
        st.info("ارفع صورة أو اختر عينة ليبدأ الكشف.")
    else:
        with st.spinner("جاري تحميل الموديل…"):
            model, err = load_model(model_key)
        if err:
            st.error(err)
            st.stop()
        with st.spinner("جاري الكشف على الصورة…"):
            annotated, rows = predict(model, image, conf)

        st.image(annotated, use_container_width=True, caption="الاكتشافات مرسومة على الصورة")

        fractures = [r for r in rows if r["Class"] == "fracture"]
        if fractures:
            top = max(r["الثقة"] for r in fractures)
            st.success(f"عدد مواضع الكسر المكتشفة: {len(fractures)} — أعلى ثقة {top * 100:.0f}%")
        elif rows:
            st.warning("لم يُكتشف كسر فوق حد الثقة الحالي، لكن هناك علامات أخرى. غياب الكسر هنا لا ينفيه.")
        else:
            st.warning("لا توجد اكتشافات فوق حد الثقة الحالي. هذا لا ينفي وجود كسر — جرّب خفض الحد.")

        if rows:
            st.dataframe(
                [{k: r[k] for k in ("الفئة", "Class", "الثقة")} for r in rows],
                use_container_width=True,
                hide_index=True,
                column_config={"الثقة": st.column_config.NumberColumn("الثقة", format="%.3f")},
            )
            import io as _io

            buf = _io.BytesIO()
            annotated.save(buf, format="PNG")
            st.download_button(
                "تنزيل الصورة بعد الكشف",
                data=buf.getvalue(),
                file_name="detections.png",
                mime="image/png",
            )

st.markdown("---")
st.markdown(
    """
    <div class="card">
      <b>عن الموديل والبيانات</b><br>
      موديل YOLOv10 كُتبت أوراقه في كشف كسور معصم الأطفال، ومدرَّب على مجموعة
      <b>GRAZPEDWRI-DX</b> العامة (20,327 صورة أشعة سينية لمعاصم أطفال، 67,771 مربّع تحديد).
      الأوزان منشورة من الباحثين على figshare، وتُحمَّل هنا عند أول تشغيل وتُتحقَّق بصمتها قبل الاستخدام.
      الصور المرفوعة تُعالَج في ذاكرة الجلسة ولا تُخزَّن.
    </div>
    """,
    unsafe_allow_html=True,
)

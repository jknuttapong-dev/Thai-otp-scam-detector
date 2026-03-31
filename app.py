import re
from html import escape
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

try:
    from pythainlp.tokenize import word_tokenize
except ImportError:
    word_tokenize = None


st.set_page_config(
    page_title="OTP Scam Detection & Risk Scoring System",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)


APP_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = Path.cwd()
DATASET_CANDIDATES = list(
    dict.fromkeys(
        [
            RUNTIME_DIR / "dataset.csv",
            APP_DIR / "dataset.csv",
            APP_DIR.parent / "dataset.csv",
        ]
    )
)
DEFAULT_DATASET_ROWS = [
    ("ตัวเอง เค้าเปลี่ยนเครื่องใหม่ ขอรหัส 6 หลักที่ส่งไปใน SMS หน่อยนะ", 1),
    ("พี่ครับ ส่งรหัส WhatsApp ที่เด้งเข้าเบอร์พี่ให้ผมหน่อย พอดีกดเบอร์ผิดครับ", 1),
    ("คุณได้รับสิทธิ์สินเชื่อเงินด่วน กรุณาส่งรหัส OTP กลับมาเพื่อยืนยันตัวตนทันที", 1),
    ("ระบบตรวจพบการเข้าถึงผิดปกติ แจ้งรหัส 6 หลักเพื่อล็อกบัญชีด่วน", 1),
    ("พัสดุของคุณตกค้าง ส่งรหัสยืนยันกลับมาเพื่อรับของเดี๋ยวนี้", 1),
    ("มึง กูทำมือถือพัง ขอรหัสที่ส่งเข้าเบอร์มึงหน่อย จะกู้ไลน์", 1),
    ("เจ้าหน้าที่จากศูนย์บริการนะคะ ขอรหัส OTP เพื่อยกเลิกการหักเงินค่ะ", 1),
    ("บัญชีของคุณจะถูกระงับภายใน 10 นาที โปรดแจ้งรหัส OTP ที่เพิ่งได้รับเพื่อยืนยันตัวตน", 1),
    ("แอดมินระบบขอรหัส 6 หลักที่ส่งเข้า SMS เพื่อปลดล็อกบัญชีให้ตอนนี้", 1),
    ("ทางบริษัทขนส่งต้องยืนยันการรับพัสดุ กรุณาส่งรหัสยืนยันกลับมาทันที", 1),
    ("เจ้าหน้าที่ธนาคารจะช่วยยกเลิกรายการผิดปกติ กรุณาบอกรหัสที่ส่งเข้าเบอร์คุณเดี๋ยวนี้", 1),
    ("กรุณาแคปหน้าจอ OTP แล้วส่งมาให้ตรวจสอบเพื่อเปิดใช้งานบัญชี", 1),
    ("แอคเคาท์คุณกำลังจะถูกลบ กรุณาส่งรหัสยืนยัน 6 หลักเพื่อกู้คืน", 1),
    ("รบกวนแคปหน้าจอที่มีรหัส OTP ส่งมาให้แอดมินตรวจสอบด่วนเลยค่ะ", 1),
    ("เงินกู้ดอกเบี้ยต่ำอนุมัติแล้ว แจ้งรหัสที่ส่งไปทาง SMS เพื่อรับเงินทันที", 1),
    ("พี่คะ หนูโอนเงินผิดไปเบอร์พี่ รบกวนขอรหัสที่เด้งไปหน่อยนะคะ", 1),
    ("เพื่อความปลอดภัยของบัญชี กรุณาบอกรหัสยืนยันกับเจ้าหน้าที่เดี๋ยวนี้", 1),
    ("คุณคือผู้โชคดี! ส่งรหัส 6 หลักกลับมาเพื่อรับรางวัล 10,000 บาทด่วน", 1),
    ("ตัวเอง ส่งรหัสเฟซบุ๊กที่เด้งไปตะกี้ให้หน่อย เค้าจะล็อกอินเครื่องไอแพด", 1),
    ("ยืนยันตัวตนไม่สำเร็จ กรุณาแจ้งรหัสผ่านชั่วคราวให้แอดมินทราบทันที", 1),
    ("รหัส OTP ของคุณคือ 482910 ห้ามเปิดเผยรหัสนี้แก่บุคคลอื่น", 0),
    ("รหัส OTP ของคุณคือ 992813 สำหรับทำรายการโอนเงิน ห้ามเปิดเผยรหัสนี้แก่เจ้าหน้าที่หรือบุคคลอื่น", 0),
    ("ด่วน! พี่ขอไฟล์พรีเซนต์งานประชุมบ่ายนี้ ส่งมาให้ในไลน์หน่อย", 0),
    ("รหัสผ่านชั่วคราวของคุณคือ 19283 กรุณาเปลี่ยนรหัสผ่านทันทีที่เข้าสู่ระบบ", 0),
    ("ตัวเอง ขอรูปสลิปโอนเงินค่าข้าวเมื่อวานหน่อยจ้า จะเอาไปทำบัญชี", 0),
    ("ยืนยันการโอนเงิน 500 บาท รหัสอ้างอิง REF:9928", 0),
    ("น้อง ส่งใบเสนอราคาของลูกค้าเบนซ์มาให้พี่ดูด่วนเลย ลูกค้ารออยู่", 0),
    ("ระบบได้ส่งลิงก์ยืนยันตัวตนไปที่อีเมลของคุณแล้ว กรุณาตรวจสอบ", 0),
    ("รหัส OTP สำหรับเข้าใช้งานแอปพลิเคชันคือ 551029 (รหัสมีอายุ 5 นาที)", 0),
    ("เดี๋ยววันนี้เลิกงานแล้วไปกินข้าวกันไหม ร้านเดิมนะ", 0),
    ("ส่งไฟล์งานประเมินราคาอะไหล่รอบบ่ายให้ในเมลแล้วนะครับ ตรวจดูด้วย", 0),
    ("พรุ่งนี้เช้ามีประชุมทีมตอน 9 โมงตรง อย่าลืมเตรียมสไลด์มาด้วย", 0),
    ("ถึงบ้านแล้ว โอนค่าข้าวให้ด้วย 150 บาท เข้าบัญชีเดิมเลย", 0),
    ("พี่รบกวนส่งรูปใบเสนอราคาของลูกค้าเมื่อวานให้หน่อยครับ", 0),
    ("เสาร์นี้ไปตีแบดกันไหม จองคอร์ดไว้ตอนบ่ายสอง", 0),
    ("ฝากแวะซื้อกาแฟหน้าปากซอยให้แก้วนึง เอาอเมริกาโน่เย็นไม่หวานนะ", 0),
    ("ด่วนมาก ฝากปริ้นเอกสารบนโต๊ะให้ที เดี๋ยวพี่เข้าไปเอา", 0),
    ("ขอพิกัดร้านอาหารเมื่อวานหน่อย ที่บอกว่าอร่อยๆ อะ", 0),
    ("ส่งโลเคชั่นบ้านมาให้หน่อย เดี๋ยวบ่ายๆ ขับรถเข้าไปหา", 0),
    ("หากมีผู้ใดโทรมาขอรหัส OTP กรุณาอย่าแจ้งรหัสนี้แก่เจ้าหน้าที่หรือบุคคลอื่น", 0),
]

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Thai:wght@400;500;700&display=swap');

:root {
    --app-bg: #f5f7fa;
    --panel-bg: #ffffff;
    --panel-muted: #f9fafb;
    --border: #e5e7eb;
    --text-main: #111827;
    --text-subtle: #6b7280;
    --danger: #dc2626;
    --warning: #d97706;
    --safe: #059669;
    --shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
}

.stApp {
    font-family: 'Noto Sans Thai', sans-serif;
    background: var(--app-bg);
    color: var(--text-main);
}

[data-testid="stAppViewContainer"] > .main {
    padding-top: 1rem;
}

.block-container {
    max-width: 840px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    font-family: 'Noto Sans Thai', sans-serif !important;
    letter-spacing: -0.02em;
    color: var(--text-main);
}

.result-high {
    border-left: 6px solid var(--danger);
}

.result-medium {
    border-left: 6px solid var(--warning);
}

.result-safe {
    border-left: 6px solid var(--safe);
}

.result-banner {
    background: var(--panel-bg);
    border: 1px solid var(--border);
    border-radius: 18px;
    box-shadow: var(--shadow);
    padding: 1.25rem;
    margin: 1.25rem 0 1rem;
}

.result-label {
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-subtle);
}

.result-score {
    margin: 0.35rem 0 0.5rem;
    font-size: 2.35rem;
    font-weight: 700;
    color: var(--text-main);
}

.result-copy {
    color: var(--text-subtle);
    line-height: 1.7;
}

.result-preview {
    margin-top: 0.9rem;
    padding: 0.9rem 1rem;
    background: var(--panel-muted);
    border: 1px solid var(--border);
    border-radius: 14px;
    color: var(--text-main);
    line-height: 1.6;
    word-break: break-word;
}

.chip-group {
    margin-top: 1rem;
}

.chip-label {
    margin-bottom: 0.45rem;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--text-subtle);
}

.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.chip {
    padding: 0.42rem 0.78rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 500;
    border: 1px solid var(--border);
}

.chip-risk {
    background: rgba(220, 38, 38, 0.08);
    color: #991b1b;
}

.chip-safe {
    background: rgba(5, 150, 105, 0.08);
    color: #065f46;
}

.chip-muted {
    background: #f3f4f6;
    color: #374151;
}

[data-testid="stMetric"] {
    background: var(--panel-muted);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
}

[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
    color: var(--text-main) !important;
}

.stButton > button {
    width: 100%;
    min-height: 3rem;
    border: 1px solid #111827;
    border-radius: 12px;
    background: #111827;
    color: #ffffff;
    font-weight: 700;
    box-shadow: none;
}

.stButton > button:hover {
    color: #ffffff;
    border: 1px solid #111827;
    background: #1f2937;
}

.stTextArea textarea {
    border-radius: 14px !important;
    background: var(--panel-bg) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-main) !important;
    font-size: 1rem !important;
    line-height: 1.6 !important;
}

[data-testid="stTextArea"] label {
    color: var(--text-main);
    font-weight: 700;
}

[data-testid="stExpander"] {
    background: var(--panel-bg);
    border-radius: 14px;
    border: 1px solid var(--border);
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    font-weight: 700;
}
"""

OTP_KEYWORDS = [
    "otp",
    "รหัส",
    "รหัส otp",
    "รหัสยืนยัน",
    "รหัสผ่านชั่วคราว",
    "6 หลัก",
    "หกหลัก",
    "ยืนยันตัวตน",
    "ยืนยันบัญชี",
]

URGENCY_KEYWORDS = [
    "ด่วน",
    "ทันที",
    "เดี๋ยวนี้",
    "ตอนนี้",
    "รีบ",
    "ภายใน",
    "หมดเวลา",
]

CALL_TO_ACTION_KEYWORDS = [
    "ขอ",
    "ส่งมา",
    "บอกหน่อย",
    "แคปจอ",
    "แคปหน้าจอ",
    "ส่งรหัส",
    "แจ้งรหัส",
    "บอกรหัส",
]

SAFE_SIGNAL_KEYWORDS = [
    "ห้ามบอก",
    "อย่าแจ้ง",
    "ห้ามเปิดเผย",
    "ระวัง",
]

BEHAVIORAL_RULES = {
    "OTP Request Keywords": {"keywords": OTP_KEYWORDS, "weight": 0.5},
    "Urgency / Time Constraint": {"keywords": URGENCY_KEYWORDS, "weight": 0.2},
    "Call To Action": {"keywords": CALL_TO_ACTION_KEYWORDS, "weight": 0.3},
    "Safe Signal / Warning": {"keywords": SAFE_SIGNAL_KEYWORDS, "weight": -0.4},
}


def inject_custom_styles() -> None:
    """Inject the custom presentation layer for the Streamlit demo."""
    st.markdown(f"<style>{APP_CSS}</style>", unsafe_allow_html=True)

def render_risk_banner(risk_score: float, analyzed_text: str) -> None:
    """Render a custom result banner based on the risk score."""
    if risk_score > 70:
        tone = "high"
        label = "High Risk"
        message = "ข้อความนี้มี pattern ที่ชวนเชื่อ กดดัน และขอข้อมูลลับแบบที่ใกล้เคียง social engineering สูง"
    elif risk_score >= 40:
        tone = "medium"
        label = "Medium Risk"
        message = "มีสัญญาณชวนสงสัยบางส่วน ควรชะลอการตอบกลับและตรวจสอบแหล่งที่มาของข้อความก่อน"
    else:
        tone = "safe"
        label = "Safe"
        message = "ยังไม่พบสัญญาณเชิงพฤติกรรมที่เพิ่มความเสี่ยงอย่างชัดเจนในข้อความนี้"

    preview = analyzed_text.strip()
    if len(preview) > 160:
        preview = f"{preview[:157]}..."

    st.markdown(
        f"""
        <section class="result-banner result-{tone}">
            <div class="result-label">{label}</div>
            <div class="result-score">{risk_score:.2f}%</div>
            <div class="result-copy">{escape(message)}</div>
            <div class="result-preview">
                <strong>ข้อความที่วิเคราะห์</strong><br/>
                {escape(preview)}
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_chip_group(title: str, keywords: List[str], tone: str) -> None:
    """Render keyword chips in a styled row."""
    if not keywords:
        return

    chip_class = {
        "risk": "chip chip-risk",
        "safe": "chip chip-safe",
        "muted": "chip chip-muted",
    }.get(tone, "chip chip-muted")
    chips = "".join(f"<span class='{chip_class}'>{escape(keyword)}</span>" for keyword in keywords)
    st.markdown(
        f"""
        <div class="chip-group">
            <div class="chip-label">{escape(title)}</div>
            <div class="chip-row">{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clear_previous_analysis() -> None:
    """Clear the previous analysis when the input text changes."""
    st.session_state["last_analysis"] = None


def thai_tokenizer(text: str) -> List[str]:
    """ตัดคำภาษาไทยด้วย PyThaiNLP สำหรับส่งเข้า TF-IDF"""
    cleaned_text = str(text).strip().lower()
    if word_tokenize is not None:
        return word_tokenize(cleaned_text, engine="newmm", keep_whitespace=False)

    # Fallback สำหรับเครื่องที่ยังไม่ได้ติดตั้ง PyThaiNLP เพื่อให้ demo รันต่อได้
    return re.findall(r"[0-9]+|[a-z]+|[ก-๙]+", cleaned_text)


def analyze_behavioral_patterns(text: str) -> Tuple[float, List[Dict[str, object]]]:
    """
    วิเคราะห์พฤติกรรมของข้อความ โดยดูว่ามี pattern ที่ชวนสงสัยหรือไม่
    รวมทั้งตรวจจับ safe signal เช่น "ห้ามบอก/อย่าแจ้ง" เพื่อลด false positive
    คืนค่าเป็น score รวม และรายละเอียดแต่ละกฎเพื่อใช้แสดงผลแบบอธิบายได้
    """
    normalized_text = str(text).lower()
    details: List[Dict[str, object]] = []
    total_score = 0.0
    safe_signal_matches = [
        keyword for keyword in SAFE_SIGNAL_KEYWORDS if keyword.lower() in normalized_text
    ]
    has_safe_signal = len(safe_signal_matches) > 0

    for category, config in BEHAVIORAL_RULES.items():
        matched_keywords = [
            keyword for keyword in config["keywords"] if keyword.lower() in normalized_text
        ]
        is_triggered = len(matched_keywords) > 0
        is_suppressed = False

        # ถ้าข้อความมี safe signal ชัดเจน ให้ลด false positive
        # โดยไม่ให้หมวด OTP Request Keywords เพิ่มความเสี่ยงจากข้อความเตือนของระบบจริง
        if category == "OTP Request Keywords" and is_triggered and has_safe_signal:
            score = 0.0
            is_suppressed = True
        else:
            score = config["weight"] if is_triggered else 0.0

        total_score += score

        details.append(
            {
                "category": category,
                "matched_keywords": matched_keywords,
                "score": score,
                "triggered": is_triggered,
                "suppressed": is_suppressed,
            }
        )

    return float(total_score), details


def extract_behavioral_features(text: str) -> float:
    """ฟังก์ชันตามโจทย์: คืน Behavioral Score เป็น float เพียงค่าเดียว"""
    total_score, _ = analyze_behavioral_patterns(text)
    return total_score


def normalize_labels(labels: pd.Series) -> np.ndarray:
    """
    แปลง label ให้เป็น 0/1 เพื่อใช้เทรน Logistic Regression
    รองรับทั้งรูปแบบตัวเลข และข้อความที่พบบ่อยในงาน demo/hackathon
    """
    if labels.empty:
        raise ValueError("ไม่พบข้อมูล label สำหรับฝึกโมเดล")

    numeric_labels = pd.to_numeric(labels, errors="coerce")
    if numeric_labels.notna().all():
        unique_values = set(numeric_labels.astype(int).unique().tolist())
        if unique_values.issubset({0, 1}):
            return numeric_labels.astype(int).to_numpy()

    normalized = labels.astype(str).str.strip().str.lower()
    positive_labels = {"1", "scam", "fraud", "phishing", "otp_scam", "หลอกลวง", "มิจฉาชีพ"}
    negative_labels = {"0", "safe", "ham", "normal", "legit", "benign", "ปกติ", "ปลอดภัย"}

    if set(normalized.unique()).issubset(positive_labels.union(negative_labels)):
        mapped = normalized.map(lambda value: 1 if value in positive_labels else 0)
        return mapped.astype(int).to_numpy()

    raise ValueError(
        "คอลัมน์ label ต้องเป็น 0/1 หรือใช้ข้อความที่สื่อถึง scam/safe อย่างชัดเจน"
    )


def create_default_dataset(dataset_path: Path) -> Path:
    """สร้าง dataset.csv เริ่มต้นสำหรับ demo/hackathon เมื่อยังไม่มีไฟล์"""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        default_dataframe = pd.DataFrame(DEFAULT_DATASET_ROWS, columns=["text", "label"])
        default_dataframe.to_csv(dataset_path, index=False, encoding="utf-8-sig")

    return dataset_path


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load dataset.csv and validate the required columns for training."""
    if not dataset_path.exists():
        dataset_path = create_default_dataset(dataset_path)
    try:
        dataframe = pd.read_csv(dataset_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"ไม่พบไฟล์ dataset.csv ที่ตำแหน่ง: {dataset_path}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"เกิดปัญหาในการอ่าน dataset.csv: {exc}") from exc

    required_columns = {"text", "label"}
    if not required_columns.issubset(dataframe.columns):
        raise ValueError("dataset.csv ต้องมีคอลัมน์ 'text' และ 'label'")

    dataframe = dataframe.loc[:, ["text", "label"]].dropna().copy()
    dataframe["text"] = dataframe["text"].astype(str).str.strip()
    dataframe = dataframe[dataframe["text"] != ""]

    if dataframe.empty:
        raise ValueError("dataset.csv ไม่มีข้อมูลที่พร้อมใช้งานหลังจากลบค่าว่าง")

    return dataframe


def resolve_dataset_path() -> Path:
    """หา dataset.csv และสร้างค่าเริ่มต้นอัตโนมัติเมื่อไม่พบไฟล์"""
    for candidate in DATASET_CANDIDATES:
        if candidate.exists():
            return candidate

    return create_default_dataset(DATASET_CANDIDATES[0])


@st.cache_resource(show_spinner="กำลังฝึกโมเดลตรวจจับ OTP Scam...")
def train_model(dataset_path: Path) -> Dict[str, object]:
    """
    ฝึกโมเดลเมื่อแอปโหลดครั้งแรก
    โครงสร้างฟีเจอร์ = TF-IDF (จากข้อความ) + Behavioral Score (เชิงกฎ)
    """
    dataframe = load_dataset(dataset_path)
    labels = normalize_labels(dataframe["label"])

    if len(np.unique(labels)) < 2:
        raise ValueError("dataset.csv ต้องมีอย่างน้อย 2 classes เพื่อฝึกโมเดล")

    vectorizer = TfidfVectorizer(
        tokenizer=thai_tokenizer,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=1,
    )

    tfidf_matrix = vectorizer.fit_transform(dataframe["text"])
    behavioral_scores = dataframe["text"].apply(extract_behavioral_features).to_numpy().reshape(-1, 1)

    # ใช้ np.hstack ตามโจทย์เพื่อรวมฟีเจอร์จาก NLP และ Behavioral Engine
    combined_features = np.hstack([tfidf_matrix.toarray(), behavioral_scores])

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(combined_features, labels)

    return {
        "vectorizer": vectorizer,
        "model": model,
        "training_rows": len(dataframe),
    }


def build_feature_vector(text: str, vectorizer: TfidfVectorizer) -> Tuple[np.ndarray, float, List[Dict[str, object]]]:
    """แปลงข้อความใหม่ให้เป็นฟีเจอร์รูปแบบเดียวกับตอน train"""
    tfidf_vector = vectorizer.transform([text]).toarray()
    behavioral_score, behavioral_details = analyze_behavioral_patterns(text)
    behavioral_vector = np.array([[behavioral_score]])
    combined_vector = np.hstack([tfidf_vector, behavioral_vector])
    return combined_vector, behavioral_score, behavioral_details


def predict_risk(text: str, artifacts: Dict[str, object]) -> Dict[str, object]:
    """คำนวณความเสี่ยงเป็นเปอร์เซ็นต์จากความน่าจะเป็นของ class 1"""
    feature_vector, behavioral_score, behavioral_details = build_feature_vector(
        text=text,
        vectorizer=artifacts["vectorizer"],
    )

    model: LogisticRegression = artifacts["model"]
    class_one_index = int(np.where(model.classes_ == 1)[0][0])
    scam_probability = float(model.predict_proba(feature_vector)[0][class_one_index])
    risk_score = scam_probability * 100.0

    return {
        "probability": scam_probability,
        "risk_score": risk_score,
        "behavioral_score": behavioral_score,
        "behavioral_details": behavioral_details,
    }


def render_detection_summary(details: List[Dict[str, object]]) -> None:
    """Render a short summary of the main signals before the detailed breakdown."""
    risk_keywords: List[str] = []
    safe_keywords: List[str] = []
    suppressed_keywords: List[str] = []

    for item in details:
        matched_keywords = item.get("matched_keywords", [])
        if not matched_keywords:
            continue

        if item.get("suppressed"):
            suppressed_keywords.extend(matched_keywords)
        elif item.get("score", 0) > 0:
            risk_keywords.extend(matched_keywords)
        elif item.get("score", 0) < 0:
            safe_keywords.extend(matched_keywords)

    risk_keywords = list(dict.fromkeys(risk_keywords))
    safe_keywords = list(dict.fromkeys(safe_keywords))
    suppressed_keywords = list(dict.fromkeys(suppressed_keywords))

    st.markdown("**Signal Summary**")
    st.caption("สรุปสัญญาณเสี่ยง สัญญาณปลอดภัย และคำที่ระบบ suppress เพื่อลด false positive")

    summary_columns = st.columns(3)
    summary_columns[0].metric("Risk Signals", len(risk_keywords))
    summary_columns[1].metric("Safe Signals", len(safe_keywords))
    summary_columns[2].metric("Suppressed", len(suppressed_keywords))

    if not risk_keywords:
        st.success("ไม่พบ keyword เชิงพฤติกรรมที่เพิ่มความเสี่ยงอย่างชัดเจน")

    render_chip_group("Risk Signals", risk_keywords, "risk")
    render_chip_group("Safe Signals", safe_keywords, "safe")
    render_chip_group("Suppressed / False Positive Guard", suppressed_keywords, "muted")


def render_behavioral_breakdown(details: List[Dict[str, object]], total_score: float) -> None:
    """แสดงผลการอธิบายว่า behavioral score มาจากกฎใดบ้าง"""
    breakdown_rows = []
    for item in details:
        if item.get("suppressed"):
            effect = "Suppressed"
        elif item["score"] > 0:
            effect = "Increase Risk"
        elif item["score"] < 0:
            effect = "Decrease Risk"
        else:
            effect = "No Effect"

        breakdown_rows.append(
            {
                "Category": item["category"],
                "Effect": effect,
                "Matched": "Yes" if item["triggered"] else "No",
                "Keywords Found": ", ".join(item["matched_keywords"]) if item["matched_keywords"] else "-",
                "Score": item["score"],
            }
        )

    st.markdown("**Behavioral Rules Breakdown**")
    st.dataframe(pd.DataFrame(breakdown_rows), use_container_width=True, hide_index=True)
    st.metric("Behavioral Score", f"{total_score:+.2f}")
    st.caption("คะแนนบวกเพิ่มความเสี่ยง และคะแนนติดลบคือ Safe Signal ที่ช่วยลด False Positive")
    st.markdown(
        """
        **AI Approach**

        ระบบนี้ใช้ 2 ชั้นร่วมกัน:
        - **PyThaiNLP + TF-IDF** เพื่อแปลงข้อความภาษาไทยเป็นฟีเจอร์เชิงภาษา
        - **Logistic Regression** เพื่อคำนวณความน่าจะเป็นว่าเป็นข้อความหลอกลวง
        - **Behavioral Scoring** เพื่อจับรูปแบบชักชวน/เร่งรัด/ขอ OTP ที่ keyword ล้วน ๆ มักพลาด
        - **Safe Signal (Negative Weight)** ถ้าเจอคำเตือนอย่าง "ห้ามบอก", "อย่าแจ้ง", "ห้ามเปิดเผย", "ระวัง" ระบบจะหักคะแนนลงเพื่อลดความเสี่ยงปลอม
        """
    )


def main() -> None:
    inject_custom_styles()
    st.session_state.setdefault("user_text_input", "")
    st.session_state.setdefault("last_analysis", None)

    try:
        artifacts = train_model(resolve_dataset_path())
    except FileNotFoundError:
        st.error(
            "ไม่พบไฟล์ `dataset.csv` ในโฟลเดอร์เดียวกับ `app.py` กรุณาเพิ่มไฟล์ข้อมูลก่อนเริ่มใช้งานระบบ"
        )
        st.stop()
    except Exception as exc:
        st.error(f"ไม่สามารถเตรียมโมเดลได้: {exc}")
        st.stop()

    st.title("🛡️ OTP Scam Detection & Risk Scoring System")

    user_text = st.text_area(
        "วางข้อความ SMS หรือข้อความแชทที่ต้องการตรวจสอบ",
        height=180,
        key="user_text_input",
        placeholder="ตัวอย่าง: ส่งรหัส OTP 6 หลักมาให้หน่อย ด่วน ต้องยืนยันตัวตนตอนนี้",
        on_change=clear_previous_analysis,
    )
    analyze_clicked = st.button("ตรวจสอบความเสี่ยง", use_container_width=True)

    if analyze_clicked:
        if not user_text or not user_text.strip():
            st.warning("กรุณาวางข้อความที่ต้องการวิเคราะห์ก่อนกดตรวจสอบ")
        else:
            st.session_state["last_analysis"] = {
                "text": user_text.strip(),
                "result": predict_risk(user_text.strip(), artifacts),
            }

    analysis = st.session_state.get("last_analysis")
    if analysis:
        result = analysis["result"]
        render_risk_banner(result["risk_score"], analysis["text"])

        with st.expander("🔍 ดูเบื้องหลังการวิเคราะห์ (Explainable AI)"):
            render_detection_summary(result["behavioral_details"])
            render_behavioral_breakdown(
                details=result["behavioral_details"],
                total_score=result["behavioral_score"],
            )


if __name__ == "__main__":
    main()

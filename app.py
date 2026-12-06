import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageEnhance

# ตั้งค่าหน้าเว็บแบบเต็มจอ (Wide Layout)
st.set_page_config(
    page_title="Car Pokedex | สารานุกรมจำแนกโลโก้รถยนต์",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ตกแต่ง CSS ให้ดูสะอาดตาแบบ Editorial / Catalog
st.markdown("""
<style>
    .block-container {
        padding-top: 4.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }
    .header-box {
        border-bottom: 2px solid #1E293B;
        padding-bottom: 1.2rem;
        margin-bottom: 1.8rem;
    }
    .header-tag {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        color: #B91C1C;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
        line-height: 1.2;
    }
    .header-sub {
        font-size: 0.98rem;
        color: #475569;
        margin-top: 0.4rem;
    }
    .dossier-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.6rem 1.8rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .brand-eyebrow {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .brand-heading {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.15rem 0 0.2rem 0;
    }
    .brand-thai {
        font-size: 1rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .spec-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 0.8rem;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1.3rem;
    }
    .spec-label {
        font-size: 0.78rem;
        color: #64748B;
        margin-bottom: 0.15rem;
    }
    .spec-value {
        font-size: 0.95rem;
        font-weight: 600;
        color: #0F172A;
    }
    .section-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1E293B;
        margin-top: 1.1rem;
        margin-bottom: 0.4rem;
        border-left: 3px solid #B91C1C;
        padding-left: 0.6rem;
    }
    .section-body {
        font-size: 0.94rem;
        color: #334155;
        line-height: 1.65;
        margin-bottom: 0.8rem;
    }
    .trivia-box {
        background-color: #F8FAFC;
        border-left: 3px solid #334155;
        padding: 0.85rem 1rem;
        border-radius: 0 6px 6px 0;
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.6;
        margin-top: 1rem;
    }
    .conf-row {
        margin-bottom: 0.65rem;
    }
    .conf-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 0.25rem;
    }
    .conf-bar-bg {
        width: 100%;
        height: 8px;
        background-color: #E2E8F0;
        border-radius: 99px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        background-color: #0F172A;
        border-radius: 99px;
    }
    .conf-bar-top {
        background-color: #B91C1C;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_car_model():
    return tf.keras.models.load_model('car_pokedex_model.keras')

model = load_car_model()

# ลำดับ Class ต้องเรียงตามตัวอักษรตรงกับชุดข้อมูลที่เทรน
class_names = ['hyundai', 'lexus', 'mazda', 'mercedes', 'opel', 'skoda', 'toyota', 'volkswagen']

# ฐานข้อมูลเชิงลึกสำหรับ Car Pokedex
car_database = {
    'hyundai': {
        'en_name': 'HYUNDAI',
        'th_name': 'ฮุนได (Hyundai Motor Company)',
        'origin': 'โซล, เกาหลีใต้',
        'founded': 'ค.ศ. 1967',
        'group': 'Hyundai Motor Group',
        'segment': 'รถยนต์นั่งส่วนบุคคล / รถยนต์ไฟฟ้า (EV)',
        'logo_story': 'ตัวอักษร H แบบเอียงไม่ได้เป็นเพียงอักษรย่อของชื่อแบรนด์ แต่ถูกออกแบบให้เป็นภาพเงาของคนสองคนกำลังจับมือกัน คือ "ตัวแทนบริษัท" และ "ลูกค้า" เพื่อสื่อถึงความไว้วางใจและความพึงพอใจร่วมกัน ส่วนวงรีที่ล้อมรอบสื่อถึงการขยายธุรกิจสู่ระดับสากล',
        'models': 'IONIQ 5, Tucson, Elantra, Sonata, Staria',
        'trivia': 'คำว่า "Hyundai" (현대) ในภาษาเกาหลีมีความหมายตรงตัวว่า "ความทันสมัย" (Modernity) สะท้อนถึงวิสัยทัศน์การพัฒนาอุตสาหกรรมยุคใหม่ของเกาหลีใต้'
    },
    'lexus': {
        'en_name': 'LEXUS',
        'th_name': 'เล็กซัส (Lexus Division)',
        'origin': 'นาโกย่า, ญี่ปุ่น',
        'founded': 'ค.ศ. 1989',
        'group': 'Toyota Motor Corporation',
        'segment': 'รถยนต์หรูระดับพรีเมียม (Luxury Vehicles)',
        'logo_story': 'ตัวอักษร L วางเอียงอย่างสมมาตรภายในกรอบวงรี ถูกคำนวณสัดส่วนความโค้งด้วยสมการทางคณิตศาสตร์อย่างแม่นยำ เพื่อสื่อถึงความประณีต ความหรูหรา และเทคโนโลยีวิศวกรรมระดับสูงสุดของญี่ปุ่น',
        'models': 'LS 400 (รุ่นบุกเบิก), RX, NX, ES, LFA',
        'trivia': 'ก่อนเปิดตัวในปี 1989 โครงการพัฒนารถหรูนี้ใช้รหัสลับว่า "Circle F" (Flagship) และใช้เวลาพัฒนาถึง 6 ปีโดยทีมวิศวกรกว่า 1,400 คน เพื่อท้าชนรถหรูฝั่งยุโรปโดยเฉพาะ'
    },
    'mazda': {
        'en_name': 'MAZDA',
        'th_name': 'มาสด้า (Mazda Motor Corporation)',
        'origin': 'ฮิโรชิมา, ญี่ปุ่น',
        'founded': 'ค.ศ. 1920',
        'group': 'Mazda Motor Corporation (อิสระ)',
        'segment': 'รถยนต์นั่งส่วนบุคคลที่เน้นสมรรถนะการขับขี่',
        'logo_story': 'สัญลักษณ์รูปตัวอักษร M ที่กางออกคล้ายปีกนกกำลังโบยบิน (เปิดตัวในปี 1997) สื่อถึงความคิดสร้างสรรค์ ความคล่องตัว และการทะยานสู่อนาคต ภายในกรอบวงกลมที่แสดงถึงความพร้อมในการเปิดรับนวัตกรรมใหม่',
        'models': 'MX-5 Miata, RX-7, Mazda3, CX-5',
        'trivia': 'มาสด้าเป็นผู้ผลิตรถยนต์รายเดียวของโลกที่พัฒนาเครื่องยนต์โรตารี (Rotary Engine) จนประสบความสำเร็จในเชิงพาณิชย์ และสามารถคว้าแชมป์รายการ Le Mans 24 Hours ได้ในปี 1991'
    },
    'mercedes': {
        'en_name': 'MERCEDES-BENZ',
        'th_name': 'เมอร์เซเดส-เบนซ์ (Mercedes-Benz)',
        'origin': 'ชตุทท์การ์ท, เยอรมนี',
        'founded': 'ค.ศ. 1926 (ต้นกำเนิด ค.ศ. 1886)',
        'group': 'Mercedes-Benz Group AG',
        'segment': 'รถยนต์หรูและยานยนต์เพื่อการพาณิชย์ระดับโลก',
        'logo_story': 'ดาวสามแฉก (Three-Pointed Star) ในวงกลม สื่อถึงวิสัยทัศน์ของ กอทท์ลีบ เดมเลอร์ ผู้ร่วมก่อตั้ง ที่ต้องการพัฒนาเครื่องยนต์เพื่อการคมนาคมครอบคลุมทั้ง 3 มิติ ได้แก่ "พื้นดิน ผืนน้ำ และอากาศ"',
        'models': 'S-Class, E-Class, C-Class, G-Class, 300 SL Gullwing',
        'trivia': 'ชื่อ "Mercedes" มาจากชื่อลูกสาวของ เอมิล เยลลิเนค นักธุรกิจชาวออสเตรีย ซึ่งเป็นผู้สั่งซื้อและช่วยผลักดันการพัฒนารถแข่งของบริษัทในช่วงต้นศตวรรษที่ 20'
    },
    'opel': {
        'en_name': 'OPEL',
        'th_name': 'โอเปิล (Opel Automobile GmbH)',
        'origin': 'รึสเซลส์ไฮม์, เยอรมนี',
        'founded': 'ค.ศ. 1862',
        'group': 'Stellantis N.V.',
        'segment': 'รถยนต์นั่งส่วนบุคคลสไตล์ยุโรป',
        'logo_story': 'วงกลมที่พาดผ่านด้วยสายฟ้าแนวนอน (ภาษาเยอรมันเรียกว่า Der Blitz) สื่อถึงความรวดเร็ว พลังงาน และความก้าวหน้าทางวิศวกรรมยานยนต์ โดยมีต้นแบบแนวคิดมาจากรถบรรทุกรุ่นดังในอดีตอย่าง Opel Blitz',
        'models': 'Corsa, Astra, Insignia, Manta, Kadett',
        'trivia': 'ก่อนจะหันมาผลิตรถยนต์ในปี 1899 บริษัท Opel เริ่มต้นธุรกิจจากการเป็นผู้ผลิต "จักรเย็บผ้า" และ "รถจักรยาน" รายใหญ่ของประเทศเยอรมนีมาก่อน'
    },
    'skoda': {
        'en_name': 'ŠKODA',
        'th_name': 'สโกด้า (Škoda Auto)',
        'origin': 'มลาดา โบเลสลาฟ, สาธารณรัฐเช็ก',
        'founded': 'ค.ศ. 1895',
        'group': 'Volkswagen Group',
        'segment': 'รถยนต์ยุโรปเน้นพื้นที่ใช้สอยและความคุ้มค่า',
        'logo_story': 'สัญลักษณ์ลูกศรติดปีก (Winged Arrow) ในวงกลม โดย "ปีกนก" สื่อถึงความก้าวหน้าทางเทคนิคและวิสัยทัศน์ที่กว้างไกล "ลูกศร" สื่อถึงความแม่นยำในการผลิต และ "วงกลม" สื่อถึงความเป็นสากลและคุณภาพ',
        'models': 'Octavia, Superb, Fabia, Kodiaq, Enyaq',
        'trivia': 'Škoda เป็นหนึ่งใน 5 ผู้ผลิตรถยนต์ที่เก่าแก่ที่สุดในโลกที่ยังคงดำเนินกิจการต่อเนื่องมาจนถึงปัจจุบัน โดยมีประวัติศาสตร์ยาวนานกว่า 130 ปี'
    },
    'toyota': {
        'en_name': 'TOYOTA',
        'th_name': 'โตโยต้า (Toyota Motor Corporation)',
        'origin': 'เมืองโตโยต้า จังหวัดไอจิ, ญี่ปุ่น',
        'founded': 'ค.ศ. 1937',
        'group': 'Toyota Group',
        'segment': 'รถยนต์นั่ง รถกระบะ และเทคโนโลยีไฮบริด',
        'logo_story': 'วงรี 3 วงซ้อนกัน วงรีสองวงด้านในตั้งฉากกันเป็นรูปตัวอักษร T สื่อถึง "หัวใจของลูกค้า" และ "หัวใจของผลิตภัณฑ์" ที่ผสานเข้าด้วยกัน ล้อมรอบด้วยวงรีวงใหญ่ที่สื่อถึงโลกซึ่งโอบรับเทคโนโลยีของโตโยต้า',
        'models': 'Corolla, Camry, Hilux, Land Cruiser, Prius',
        'trivia': 'นามสกุลเดิมของผู้ก่อตั้งคือ "Toyoda" แต่เปลี่ยนชื่อแบรนด์เป็น "Toyota" เพราะการเขียนด้วยอักษรคาตาคานะ (トヨタ) ใช้การลากเส้น 8 ขีด ซึ่งเป็นเลขมงคลแห่งความเจริญรุ่งเรืองตามความเชื่อญี่ปุ่น'
    },
    'volkswagen': {
        'en_name': 'VOLKSWAGEN',
        'th_name': 'โฟล์คสวาเกน (Volkswagen AG)',
        'origin': 'ว็อลฟส์บวร์ค, เยอรมนี',
        'founded': 'ค.ศ. 1937',
        'group': 'Volkswagen Group',
        'segment': 'รถยนต์นั่งส่วนบุคคลมาตรฐานเยอรมัน',
        'logo_story': 'ตัวอักษร V (ย่อมาจาก Volks แปลว่า ประชาชน) วางซ้อนอยู่เหนือตัวอักษร W (ย่อมาจาก Wagen แปลว่า รถยนต์) ภายในกรอบวงกลม สื่อความหมายตรงตัวว่าเป็น "รถยนต์สำหรับประชาชนทั่วไป"',
        'models': 'Beetle (รถเต่า), Golf, Polo, Passat, ID.4',
        'trivia': 'รถรุ่นบุกเบิกอย่าง Volkswagen Beetle ถูกออกแบบให้ดูแลรักษาง่าย ทนทาน และมีราคาที่คนทั่วไปเข้าถึงได้ จนมียอดผลิตสะสมทั่วโลกสูงกว่า 21 ล้านคัน'
    }
}

def smart_predict_emblem(img_rgb, deep_scan=True):
    """
    ระบบสแกนเจาะจุด 2 ระยะ (2-Stage Multi-Scale Localization & Center-Refinement):
    ระยะที่ 1: สแกนภาพเต็มใบ + ตารางสแกน 45% และ 28% เพื่อหาตำแหน่งโลโก้คร่าวๆ
    ระยะที่ 2: ขยับกรอบย่อย 20% และ 26% รอบจุดที่พบเพื่อจัดโลโก้ให้อยู่กึ่งกลางและเพิ่มความคมชัด
    """
    w, h = img_rgb.size
    boxes = [(0.0, 0.0, 1.0, 1.0)]
    crops = [img_rgb]

    if deep_scan:
        # กรอบขนาดกลาง 45% (3x3 = 9 จุด)
        starts_med = [0.10, 0.275, 0.45]
        for y in starts_med:
            for x in starts_med:
                boxes.append((x, y, x + 0.45, y + 0.45))
                crops.append(img_rgb.crop((int(w * x), int(h * y), int(w * (x + 0.45)), int(h * (y + 0.45)))))

        # กรอบเจาะจุดขนาดเล็ก 28% (5x5 = 25 จุด)
        starts_small = [0.10, 0.23, 0.36, 0.49, 0.62]
        for y in starts_small:
            for x in starts_small:
                boxes.append((x, y, x + 0.28, y + 0.28))
                crops.append(img_rgb.crop((int(w * x), int(h * y), int(w * (x + 0.28)), int(h * (y + 0.28)))))

    batch_stage1 = np.array([
        np.array(c.resize((224, 224))) / 255.0 for c in crops
    ])
    preds_stage1 = model.predict(batch_stage1, verbose=0)

    # หากภาพเต็มใบมั่นใจเกิน 82% อยู่แล้ว ให้ใช้ผลภาพเต็มใบทันที
    full_max = float(np.max(preds_stage1[0]))
    if full_max >= 0.82 or not deep_scan:
        return preds_stage1[0], crops[0], "ภาพเต็มใบ (Full Frame)", False

    # หาจุดที่ให้ความมั่นใจสูงสุดจากระยะที่ 1
    best_idx = int(np.argmax(np.max(preds_stage1, axis=1)))
    if best_idx == 0:
        return preds_stage1[0], crops[0], "ภาพเต็มใบ (Full Frame)", False

    # ระยะที่ 2: ขยับจัดกึ่งกลางละเอียด (Fine-Centering) รอบจุดที่ตรวจพบ
    bx1, by1, bx2, by2 = boxes[best_idx]
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0

    fine_crops = []
    fine_arrays = []
    offsets = [-0.07, 0.0, 0.07]
    sizes = [0.20, 0.26]

    for sz in sizes:
        for dy in offsets:
            for dx in offsets:
                nx1 = max(0.0, min(1.0 - sz, cx + dx - sz / 2.0))
                ny1 = max(0.0, min(1.0 - sz, cy + dy - sz / 2.0))
                nx2, ny2 = nx1 + sz, ny1 + sz
                patch = img_rgb.crop((int(w * nx1), int(h * ny1), int(w * nx2), int(h * ny2)))
                # เพิ่มความคมชัดขอบโลโก้เล็กน้อยเพื่อลดอาการเบลอจากการขยายภาพ
                patch_sharp = ImageEnhance.Sharpness(patch).enhance(1.5)
                fine_crops.append(patch_sharp)
                fine_arrays.append(np.array(patch_sharp.resize((224, 224))) / 255.0)

    preds_stage2 = model.predict(np.array(fine_arrays), verbose=0)
    max_s2 = np.max(preds_stage2, axis=1)

    # เลือกกรอบจัดกึ่งกลางที่มั่นใจสูงสุด 3 อันดับแรกมาหาค่าเฉลี่ย (ป้องกันการทายเพี้ยนจากมุมเดียว)
    top3_fine_idx = np.argsort(max_s2)[::-1][:3]
    final_preds = np.mean(preds_stage2[top3_fine_idx], axis=0)
    best_fine_crop = fine_crops[int(top3_fine_idx[0])]

    return final_preds, best_fine_crop, "สแกนเจาะจุดและจัดกึ่งกลางอัตโนมัติ (2-Stage Focus)", True

def render_brand_card(brand_key, confidence=None):
    info = car_database[brand_key]
    conf_badge = ""
    if confidence is not None:
        conf_badge = f" · ความเชื่อมั่นของระบบ {confidence:.2f}%"

    html = f"""
<div class="dossier-card">
    <div class="brand-eyebrow">ข้อมูลจำเพาะแบรนด์รถยนต์{conf_badge}</div>
    <div class="brand-heading">{info['en_name']}</div>
    <div class="brand-thai">{info['th_name']}</div>
    <div class="spec-grid">
        <div>
            <div class="spec-label">ประเทศและเมืองต้นกำเนิด</div>
            <div class="spec-value">{info['origin']}</div>
        </div>
        <div>
            <div class="spec-label">ปีที่ก่อตั้ง</div>
            <div class="spec-value">{info['founded']}</div>
        </div>
        <div>
            <div class="spec-label">เครือบริษัท / กลุ่มทุน</div>
            <div class="spec-value">{info['group']}</div>
        </div>
        <div>
            <div class="spec-label">กลุ่มผลิตภัณฑ์หลัก</div>
            <div class="spec-value">{info['segment']}</div>
        </div>
    </div>
    <div class="section-title">ความหมายและที่มาของสัญลักษณ์</div>
    <div class="section-body">{info['logo_story']}</div>
    <div class="section-title">รุ่นรถที่เป็นเอกลักษณ์และสร้างชื่อเสียง</div>
    <div class="section-body">{info['models']}</div>
    <div class="trivia-box">
        <strong>เกร็ดน่ารู้ทางประวัติศาสตร์:</strong> {info['trivia']}
    </div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)

# ส่วนหัวของหน้าเว็บ
st.markdown("""
<div class="header-box">
    <div class="header-tag">Automotive Emblem Encyclopedia & Vision System</div>
    <div class="header-title">Car Pokedex: สารานุกรมจำแนกโลโก้รถยนต์</div>
    <div class="header-sub">ระบบวิเคราะห์ภาพถ่ายสัญลักษณ์หน้ารถและรวบรวมประวัติศาสตร์ 8 แบรนด์ยานยนต์ระดับโลก</div>
</div>
""", unsafe_allow_html=True)

tab_scan, tab_catalog = st.tabs(["สแกนภาพโลโก้รถยนต์ (Image Classifier)", "สารานุกรมข้อมูลทั้ง 8 แบรนด์ (Brand Directory)"])

# แท็บที่ 1: ระบบอัปโหลดและวิเคราะห์ภาพ
with tab_scan:
    col_left, col_right = st.columns([1, 1.35], gap="large")

    with col_left:
        st.markdown("**อัปโหลดภาพถ่ายโลโก้รถยนต์**")
        uploaded_file = st.file_uploader(
            "รองรับไฟล์ภาพนามสกุล JPG, JPEG และ PNG",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )
        deep_scan_enabled = st.checkbox(
            "เปิดโหมดสแกนเจาะจุดอัตโนมัติ (รองรับภาพถ่ายรถเต็มคันระยะไกล)",
            value=True
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            img_rgb = image.convert('RGB')

            preds, best_crop, scan_mode_label, is_zoomed = smart_predict_emblem(img_rgb, deep_scan=deep_scan_enabled)

            if is_zoomed:
                c_img1, c_img2 = st.columns([1.4, 1])
                with c_img1:
                    st.image(image, caption="ภาพต้นฉบับ", use_container_width=True)
                with c_img2:
                    st.image(best_crop, caption="จุดที่ AI โฟกัสและจัดกึ่งกลาง", use_container_width=True)
            else:
                st.image(image, caption="ภาพต้นฉบับที่นำเข้าสู่ระบบ", use_container_width=True)

            top_idx = int(np.argmax(preds))
            top_brand = class_names[top_idx]
            top_conf = float(preds[top_idx]) * 100

            st.markdown("---")
            st.markdown("**ผลการวิเคราะห์ความน่าจะเป็น (Top 3 Predictions)**")
            st.caption(f"โหมดการประมวลผล: {scan_mode_label}")

            top3_idx = np.argsort(preds)[::-1][:3]
            bars_html = ""
            for rank, idx in enumerate(top3_idx):
                b_name = car_database[class_names[idx]]['en_name']
                prob_pct = float(preds[idx]) * 100
                fill_class = "conf-bar-fill conf-bar-top" if rank == 0 else "conf-bar-fill"
                bars_html += f"""
<div class="conf-row">
    <div class="conf-header">
        <span>{rank + 1}. {b_name}</span>
        <span>{prob_pct:.2f}%</span>
    </div>
    <div class="conf-bar-bg">
        <div class="{fill_class}" style="width: {min(prob_pct, 100):.1f}%;"></div>
    </div>
</div>
"""
            st.markdown(bars_html, unsafe_allow_html=True)

            if top_conf < 60.0:
                st.caption("หมายเหตุ: ค่าความเชื่อมั่นค่อนข้างต่ำ เนื่องจากตัวโลโก้อาจอยู่นอกกรอบสแกนกลางภาพ หรือมีแสงสะท้อนจัด")
        else:
            st.markdown("""
<div style="background-color: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 8px; padding: 1.5rem; color: #475569; font-size: 0.92rem; line-height: 1.6;">
    <strong>ความสามารถของระบบสแกนอัจฉริยะ:</strong><br>
    1. รองรับทั้งภาพถ่ายโลโก้ระยะใกล้ และภาพถ่ายหน้ารถ/ท้ายรถเต็มคัน<br>
    2. ระบบจะไล่สแกนหาตำแหน่งโลโก้ จัดกึ่งกลาง และปรับความคมชัดให้อัตโนมัติ<br>
    3. รองรับทั้งหมด 8 ยี่ห้อ: Hyundai, Lexus, Mazda, Mercedes-Benz, Opel, Škoda, Toyota และ Volkswagen
</div>
""", unsafe_allow_html=True)

    with col_right:
        if uploaded_file is not None:
            render_brand_card(top_brand, confidence=top_conf)
        else:
            st.markdown("""
<div class="dossier-card" style="background-color: #F8FAFC; text-align: center; padding: 3.5rem 2rem;">
    <div style="font-size: 1.1rem; font-weight: 700; color: #334155; margin-bottom: 0.5rem;">
        ยังไม่มีข้อมูลการสแกนในขณะนี้
    </div>
    <div style="font-size: 0.92rem; color: #64748B; max-width: 420px; margin: 0 auto; line-height: 1.6;">
        อัปโหลดภาพโลโก้รถยนต์ทางด้านซ้าย เพื่อดูประวัติความเป็นมา ความหมายของสัญลักษณ์ และรุ่นรถสำคัญของแบรนด์นั้นๆ
    </div>
</div>
""", unsafe_allow_html=True)

# แท็บที่ 2: สารานุกรมให้ผู้ใช้เลือกอ่านข้อมูลทั้ง 8 แบรนด์ได้เอง
with tab_catalog:
    selected_brand = st.selectbox(
        "เลือกยี่ห้อรถยนต์ที่ต้องการศึกษาข้อมูล:",
        options=class_names,
        format_func=lambda k: f"{car_database[k]['en_name']} — {car_database[k]['th_name']}"
    )
    render_brand_card(selected_brand)

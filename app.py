import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Car Pokedex", page_icon="🚗")

@st.cache_resource
def load_car_model():
    return tf.keras.models.load_model('car_pokedex_model.keras')

model = load_car_model()
class_names = ['hyundai', 'lexus', 'mazda', 'mercedes', 'opel', 'skoda', 'toyota', 'volkswagen']

car_info = {
    'hyundai': 'ประเทศต้นกำเนิด: เกาหลีใต้ | จุดเด่น: โลโก้ตัว H เอียง สื่อถึงคนสองคนจับมือกัน (บริษัทและลูกค้า)',
    'lexus': 'ประเทศต้นกำเนิด: ญี่ปุ่น | จุดเด่น: แบรนด์รถหรูในเครือ Toyota โลโก้ตัว L ในวงรี',
    'mazda': 'ประเทศต้นกำเนิด: ญี่ปุ่น | จุดเด่น: โลโก้รูปปีกนกตัว M สื่อถึงการบินไปสู่อนาคต',
    'mercedes': 'ประเทศต้นกำเนิด: เยอรมนี | จุดเด่น: ดาวสามแฉก สื่อถึงการครองความเป็นเจ้าแห่งพื้นดิน ผืนน้ำ และอากาศ',
    'opel': 'ประเทศต้นกำเนิด: เยอรมนี | จุดเด่น: โลโก้รูปสายฟ้าในวงกลม สื่อถึงความเร็วและพลัง',
    'skoda': 'ประเทศต้นกำเนิด: สาธารณรัฐเช็ก | จุดเด่น: โลโก้รูปลูกศรมีปีก สื่อถึงความก้าวหน้าและอิสระ',
    'toyota': 'ประเทศต้นกำเนิด: ญี่ปุ่น | จุดเด่น: วงรี 3 วงซ้อนกันเป็นรูปตัว T สื่อถึงหัวใจของลูกค้าและแบรนด์',
    'volkswagen': 'ประเทศต้นกำเนิด: เยอรมนี | จุดเด่น: ตัวอักษร V ซ้อนบน W ในวงกลม แปลว่า รถของประชาชน'
}

st.title("🚗 Car Pokedex: ระบบจำแนกโลโก้รถยนต์")
st.write("อัปโหลดภาพโลโก้รถยนต์เพื่อให้ AI ทำนายยี่ห้อพร้อมแสดงข้อมูลความรู้เบื้องต้น")

uploaded_file = st.file_uploader("เลือกภาพโลโก้รถยนต์ (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="ภาพที่อัปโหลด", use_container_width=True)

    img = image.convert('RGB').resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)[0]
    top_idx = np.argmax(preds)
    top_brand = class_names[top_idx]
    confidence = preds[top_idx] * 100

    st.success(f"🚗 ยี่ห้อที่ทำนายได้: **{top_brand.upper()}** (ความเชื่อมั่น: **{confidence:.2f}%**)")
    st.info(f"📖 **ข้อมูล Car Pokedex:** {car_info.get(top_brand, 'ไม่มีข้อมูลเพิ่มเติม')}")

    st.subheader("📊 ค่าความเชื่อมั่น 3 อันดับแรก (Prediction Confidence)")
    top3_idx = np.argsort(preds)[::-1][:3]
    for idx in top3_idx:
        brand = class_names[idx]
        prob = float(preds[idx])
        st.write(f"**{brand.upper()}**: {prob*100:.2f}%")
        st.progress(prob)

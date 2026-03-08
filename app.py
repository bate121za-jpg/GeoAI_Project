import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
from streamlit_folium import folium_static
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# ⚙️ 1. ตั้งค่าหน้าเว็บ (Page Config)
# ==========================================
st.set_page_config(page_title="Kyushu Landslide GeoAI", page_icon="⛰️", layout="wide")
st.title("🌍 Kyushu Landslide Prediction System")
st.markdown("**ระบบภูมิสารสนเทศปัญญาประดิษฐ์ เพื่อประเมินพื้นที่เสี่ยงภัยดินถล่ม (เกาะคิวชู)**")
st.markdown("---")

# ==========================================
# 📦 2. โหลดโมเดลจริงและรายการตัวแปร
# ==========================================
@st.cache_resource 
def load_core_files():
    try:
        # 🚨 โหลดจากไฟล์จริงที่ท่านประธานอัปโหลดมา
        model = joblib.load('landslide_model_final_app.pkl')
        expected_features = joblib.load('features_final_app.pkl')
        return model, expected_features
    except Exception as e:
        return None, None

model, expected_features = load_core_files()

# ค่าคงที่อ้างอิงจากข้อมูล Training (สามารถปรับแก้ได้ถ้าค่าจริงตอนเทรนต่างจากนี้)
HOTSPOT_LAT = 32.85  
HOTSPOT_LON = 130.95 
TRAIN_MAX_ELEV = 1700.0 
soil_stats_dict = {
    'Volcanic_Soil': {'mean_slope': 15.5, 'mean_elev': 450.0},
    'Mountain_Soil': {'mean_slope': 25.0, 'mean_elev': 600.0},
    'Lowland_Soil':  {'mean_slope': 5.0,  'mean_elev': 50.0},
    'Hilly_Soil':    {'mean_slope': 12.0, 'mean_elev': 200.0},
    'Plateau_Soil':  {'mean_slope': 8.0,  'mean_elev': 150.0},
    'Other_Soil':    {'mean_slope': 10.0, 'mean_elev': 100.0}
}

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0 
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2-lon1)/2)**2
    return R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1-a)))

def preprocess_features(lat, lon, slope, elev, soil):
    # จัดกลุ่มดิน
    if '火山' in soil: soil_group = 'Volcanic_Soil'
    elif '山地' in soil: soil_group = 'Mountain_Soil'
    elif '丘陵' in soil: soil_group = 'Hilly_Soil'
    elif '台地' in soil: soil_group = 'Plateau_Soil'
    elif any(k in soil for k in ['低地', '平野', '砂丘', '盆地', '地区']): soil_group = 'Lowland_Soil'
    else: soil_group = 'Other_Soil'

    mean_slope = soil_stats_dict[soil_group]['mean_slope']
    mean_elev = soil_stats_dict[soil_group]['mean_elev']

    # สร้าง Feature ตามที่โมเดลต้องการเป๊ะๆ
    relative_slope = slope / (mean_slope + 1)
    relative_elev = elev / (mean_elev + 1)
    slope_elev_ratio = slope / (elev + 1)
    
    slope_rad = np.radians(slope)
    tan_slope = max(np.tan(slope_rad), 0.001)
    proxy_catchment = (TRAIN_MAX_ELEV - elev) + 10 
    
    twi_proxy = np.log(proxy_catchment / tan_slope)
    spi_proxy = proxy_catchment * tan_slope
    dist_hotspot = haversine(lat, lon, HOTSPOT_LAT, HOTSPOT_LON)

    # เก็บใส่ Dictionary
    feature_dict = {
        'Dist_to_Hotspot_km': dist_hotspot, 
        'Relative_Slope': relative_slope,
        'Relative_Elev': relative_elev, 
        'TWI_Proxy': twi_proxy,
        'SPI_Proxy': spi_proxy, 
        'Slope_Elevation_Ratio': slope_elev_ratio
    }
    
    # 🚨 จัดเรียงคอลัมน์ให้ตรงกับไฟล์ features_final_app.pkl แบบเป๊ะๆ
    df_ready = pd.DataFrame([feature_dict])
    if expected_features is not None:
        df_ready = df_ready[expected_features] # บังคับเรียงคอลัมน์
        
    return df_ready

# ==========================================
# 🖥️ 3. ส่วนแสดงผลบนเว็บ (Frontend UI)
# ==========================================
if model is None or expected_features is None:
    st.error("❌ ไม่พบไฟล์ 'landslide_model_final_app.pkl' หรือ 'features_final_app.pkl' กรุณาวางไฟล์ทั้งสองในโฟลเดอร์เดียวกับ app.py")
    st.stop()

tab1, tab2 = st.tabs(["📍 ตรวจสอบทีละจุด", "📁 อัปโหลดไฟล์ CSV"])

# --- TAB 1: กรอกทีละจุด ---
with tab1:
    st.subheader("กรอกพิกัดและข้อมูลภูมิประเทศเพื่อตรวจสอบความเสี่ยง")
    col1, col2 = st.columns(2)
    
    with col1:
        lat_input = st.number_input("ละติจูด (Latitude)", value=32.8243, format="%.4f")
        lon_input = st.number_input("ลองจิจูด (Longitude)", value=130.0385, format="%.4f")
        soil_input = st.selectbox("ชนิดดิน (Soil Type)", ['貝津丘陵地 (Hilly)', '火山灰 (Volcanic)', '山地 (Mountain)', '低地 (Lowland)', 'อื่นๆ'])
        
    with col2:
        slope_input = st.number_input("ความชัน (Slope - องศา)", value=20.0, min_value=0.0, max_value=90.0)
        elev_input = st.number_input("ความสูง (Elevation - เมตร)", value=300.0, min_value=0.0)
        
    if st.button("🚀 วิเคราะห์ความเสี่ยง", use_container_width=True):
        features_df = preprocess_features(lat_input, lon_input, slope_input, elev_input, soil_input)
        prob = model.predict_proba(features_df)[0][1] * 100
        
        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            if prob >= 50:
                st.error(f"## 🚨 เสี่ยงถล่ม!\nโอกาสเกิดภัยพิบัติ: **{prob:.2f}%**")
                marker_color = 'red'
            else:
                st.success(f"## ✅ ปลอดภัย\nโอกาสเกิดภัยพิบัติ: **{prob:.2f}%**")
                marker_color = 'green'
                
            st.write("📊 **ข้อมูลที่ AI ใช้พิจารณา:**")
            for col in expected_features:
                st.write(f"- {col}: {features_df[col][0]:.2f}")
            
        with res_col2:
            m = folium.Map(location=[lat_input, lon_input], zoom_start=12, tiles='CartoDB Positron')
            folium.Marker(
                [lat_input, lon_input], 
                popup=f"Risk: {prob:.2f}%", 
                icon=folium.Icon(color=marker_color, icon='info-sign')
            ).add_to(m)
            folium_static(m, width=700, height=300)

# --- TAB 2: อัปโหลดไฟล์ ---
with tab2:
    st.subheader("อัปโหลดไฟล์ CSV เพื่อประเมินความเสี่ยงพร้อมกันหลายจุด")
    st.info("💡 ไฟล์ CSV สามารถเป็นข้อมูลดิบ (Lat, Lon, Slope, Elev, Soil_Type) หรือข้อมูล Final ที่สกัดตัวแปรมาแล้วก็ได้ครับ")
    
    uploaded_file = st.file_uploader("เลือกไฟล์ CSV ของคุณ", type=['csv'])
    
    if uploaded_file is not None:
        df_new = pd.read_csv(uploaded_file)
        
        if st.button("ประมวลผลทั้งหมด"):
            with st.spinner('กำลังใช้ GeoAI ประมวลผล...'):
                results_list = []
                
                # เช็คว่าไฟล์ที่อัปโหลดมา มีตัวแปรครบพร้อมเข้าโมเดลเลยไหม?
                has_all_features = all(feat in df_new.columns for feat in expected_features)
                
                for idx, row in df_new.iterrows():
                    if has_all_features:
                        # ถ้าอัปโหลดไฟล์ Kyushu_Final_Best_Dataset.csv ที่แปลงข้อมูลมาแล้ว ให้ดึงเข้าโมเดลได้เลย
                        feat_df = pd.DataFrame([row[expected_features]])
                    else:
                        # ถ้าเป็นข้อมูลดิบ ให้ผ่าน Pipeline แปลงข้อมูลก่อน
                        feat_df = preprocess_features(
                            row.get('Latitude', 32.0), 
                            row.get('Longitude', 130.0), 
                            row.get('Slope', 20), 
                            row.get('Elevation', 100), 
                            str(row.get('Soil_Type', 'Other'))
                        )
                        
                    prob = model.predict_proba(feat_df)[0][1] * 100
                    results_list.append(prob)
                
                df_new['Risk_%'] = np.round(results_list, 2)
                df_new['Status'] = np.where(df_new['Risk_%'] >= 50, '🚨 Danger', '✅ Safe')
                
                st.success("วิเคราะห์เสร็จสมบูรณ์!")
                st.dataframe(df_new)
                
                if 'Latitude' in df_new.columns and 'Longitude' in df_new.columns:
                    st.markdown("### 🗺️ แผนที่สรุปผลการวิเคราะห์")
                    m_batch = folium.Map(location=[df_new['Latitude'].mean(), df_new['Longitude'].mean()], zoom_start=9)
                    for idx, row in df_new.iterrows():
                        color = 'red' if row['Risk_%'] >= 50 else 'green'
                        folium.CircleMarker(
                            location=[row['Latitude'], row['Longitude']],
                            radius=5, color=color, fill=True, popup=f"Risk: {row['Risk_%']}%"
                        ).add_to(m_batch)
                    folium_static(m_batch, width=800, height=400)
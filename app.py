import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.tree import DecisionTreeRegressor

#إعداد الصفحة
st.set_page_config(page_title="لوحة تحليل بيانات Spotify", page_icon="🎵", layout="wide")
st.title("🎵 تحليل وتوقع خصائص الاغاني على Spotify")
st.markdown("تم تطوير هذه اللوحة لواجب لمعسكر تحليل البيانات وتتضمن تحليلا للبيانات واداة تنبؤ تعتمد على الذكاء الاصطناعي - اعداد المتدرب: علي موجد.")

#تحميل البيانات النظيفة من الذاكرة المؤقتة لضمان سرعة اللوحة
@st.cache_data
def load_data():
    return pd.read_csv('cleaned_dataset.csv')

try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ الرجاء التأكد من وجود ملف cleaned_dataset.csv في نفس المجلد.")
    st.stop()

#القائمة الجانبية (Sidebar) للفلاتر
st.sidebar.header("ادوات التصفية")
if 'track_genre' in df.columns:
    genres = df['track_genre'].dropna().unique().tolist()
    selected_genre = st.sidebar.selectbox("اختر نوع الموسيقى:", ["الكل"] + genres)

    # تطبيق الفلتر على البيانات
    if selected_genre != "الكل":
        filtered_df = df[df['track_genre'] == selected_genre]
    else:
        filtered_df = df
else:
    filtered_df = df

#مؤشرات الأداء الأساسية (KPIs) مع الشرح
st.subheader("🎯 مؤشرات الاداء  (KPIs)")
st.info("💡 **ما هي الـ KPIs؟** هي اختصار لـ (Key Performance Indicators)، وتعني المقاييس أو الأرقام الحيوية التي تلخص لنا أهم المعلومات في البيانات بلمحة بصر، وتتغير هذه الأرقام بناء على الفلتر الذي تختاره من القائمة الجانبية.")

col1, col2, col3 = st.columns(3)
col1.metric("اجمالي الاغاني", f"{len(filtered_df):,}")

if 'popularity' in filtered_df.columns:
    col2.metric("متوسط الشعبية (Popularity)", f"{filtered_df['popularity'].mean():.1f}/100")

if 'duration_min' in filtered_df.columns:
    col3.metric("متوسط مدة الاغنية", f"{filtered_df['duration_min'].mean():.2f} دقيقة")

st.divider()

#الرسوم البيانية التفاعلية
row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.subheader("⚡ العلاقة بين الطاقة والشعبية")
    if 'energy' in filtered_df.columns and 'popularity' in filtered_df.columns:
        sample_df = filtered_df.head(1000) # اخذ عينة لتسريع الرسم
        fig_scatter = px.scatter(
            sample_df,
            x="energy",
            y="popularity",
            color="track_genre" if 'track_genre' in sample_df.columns and selected_genre == "الكل" else None,
            hover_data=['track_name', 'artists'] if 'track_name' in sample_df.columns else None
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.warning("الاعمدة المطلوبة غير متوفرة")

with row1_col2:
    st.subheader("📊 توزيع الخصائص الصوتية")
    features = ['danceability', 'energy', 'valence', 'acousticness']
    available_features = [f for f in features if f in filtered_df.columns]

    if available_features:
        avg_features = filtered_df[available_features].mean().reset_index()
        avg_features.columns = ['الخاصية', 'المتوسط']

        fig_bar = px.bar(
            avg_features,
            x='الخاصية',
            y='المتوسط',
            color='الخاصية',
            text_auto='.2f'
        )
        st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

#أداة التنبؤ بالذكاء الاصطناعي (Machine Learning)
st.subheader("🤖 اداة التنبؤ: توقع شعبية اغنيتك (Machine Learning)")
st.markdown("حرك المؤشرات أدناه لتصميم اغنيتك، وسيقوم نموذج **شجرة القرارات (Decision Tree Regressor)** بتوقع مدى شعبيتها!")

@st.cache_resource
def train_prediction_model(data):
    features = ['danceability', 'energy', 'valence', 'acousticness']
    available = [f for f in features if f in data.columns]
    if not available or 'popularity' not in data.columns:
        return None, None
    X = data[available]
    y = data['popularity']

    #تدريب النموذج
    model = DecisionTreeRegressor(max_depth=5, random_state=42)
    model.fit(X, y)
    return model, available

pred_model, model_features = train_prediction_model(df)

if pred_model:
    col_a, col_b = st.columns(2)
    with col_a:
        input_dance = st.slider("مستوى الرقص (Danceability)", 0.0, 1.0, 0.5)
        input_energy = st.slider("الطاقة (Energy)", 0.0, 1.0, 0.5)
    with col_b:
        input_valence = st.slider("الايجابية (Valence)", 0.0, 1.0, 0.5)
        input_acoustic = st.slider("الموسيقى الصوتية (Acousticness)", 0.0, 1.0, 0.5)

    #تجهيز المدخلات والتنبؤ
    input_data = pd.DataFrame([[input_dance, input_energy, input_valence, input_acoustic]], columns=model_features)
    prediction = pred_model.predict(input_data)[0]

    st.success(f"📈 التوقع: بناء على الخصائص التي اخترتها يتوقع النموذج ان تحقق هذه الاغنية نسبة شعبية تقدر بـ **{prediction:.1f} / 100**")

st.divider()

#عرض عينة من البيانات
st.subheader("📋 عينة من البيانات بعد التنظيف")
display_cols = [c for c in ['track_name', 'artists', 'popularity', 'track_genre', 'duration_min'] if c in filtered_df.columns]
st.dataframe(filtered_df[display_cols].head(15), use_container_width=True)

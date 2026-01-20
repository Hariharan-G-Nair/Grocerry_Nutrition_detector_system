import streamlit as st
import os
from PIL import Image
import tempfile

from Groq_API_NF_key import API_key
os.environ["GROQ_API_KEY"] = API_key

from ultralytics import YOLO
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate


# ---------------- LOAD MODELS ---------------- #

@st.cache_resource
def load_yolo():
    return YOLO(r"C:\Users\HARIHARAN\Desktop\Grocerry_nutrition_detector_app_\runs\detect\train\weights\best.pt")

@st.cache_resource
def load_llm():
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)

model = load_yolo()
llm = load_llm()


# ---------------- FOOD DETECTION ---------------- #

def get_image(img_path, confidence=0.4):
    results = model(img_path, conf=confidence)
    names = model.names
    labels = []

    for image in results:
        for box in image.boxes:
            image_class = int(box.cls[0])
            image_label = names[image_class]
            labels.append(image_label)

    return list(set(labels))


# ---------------- PROMPT ---------------- #

nutrition_prompt = PromptTemplate(
    input_variables=["foods"],
    template="""
You are a nutrition expert.

For the foods: {foods}

Give estimated nutrition per normal serving in this format:

Food:
Calories:
Protein (g):
Carbs (g):
Fat (g):

Also give one short health tip.
"""
)

nutrition_chain = nutrition_prompt | llm


def nutrition_predictor(image_path):
    foods = get_image(image_path)
    
    if len(foods) == 0:
        return None, "❌ No food detected. Try another image."

    food_text = ", ".join(foods)
    result = nutrition_chain.invoke({"foods": food_text})

    return foods, result.content


# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(page_title="Food Calorie Detector", page_icon="🍔", layout="centered")

st.title("🍱 AI Food Calorie & Nutrition Detector")
st.write("Upload a food image to detect items and estimate calories using AI.")

uploaded_file = st.file_uploader("Upload a food image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Analyze Food"):
        with st.spinner("Detecting food & analyzing nutrition..."):
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                image.save(tmp.name)
                img_path = tmp.name

            foods, result = nutrition_predictor(img_path)

        if foods:
            st.success("✅ Food Detected!")
            st.write("### 🍽 Detected items:")
            st.write(", ".join(foods))

            st.write("### 🧮 Nutrition Estimation:")
            st.text(result)
        else:
            st.error(result)

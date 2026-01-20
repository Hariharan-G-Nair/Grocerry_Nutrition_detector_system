# 🥦 Grocery Nutrition Detector System

The **Grocery Nutrition Detector** is an AI-powered application that identifies grocery food items from images using a fine-tuned **YOLOv8** object detection model. Once the food items are detected, the system integrates **LangChain** with **Large Language Models (LLMs)** to retrieve and generate detailed nutritional information such as calories, macronutrients, and health insights.

This end-to-end pipeline allows users to upload an image of grocery items and instantly receive accurate, human‑readable nutrition data, making it useful for **diet tracking, fitness applications, and smart grocery analysis**.

---

## 🚀 Features

* Fine-tuned YOLOv8 model for grocery food detection
* Image upload and automatic food item recognition
* LangChain + LLM integration for nutrition generation
* Returns calories, macros, and health insights
* Ready to integrate with Streamlit / web apps

---

## 🧠 Tech Stack

* Python
* Ultralytics YOLOv8
* OpenCV
* LangChain
* LLM (Groq / HuggingFace / OpenAI – configurable)
* Streamlit (optional frontend)

---

## 📂 Project Workflow

1. User uploads a grocery image
2. YOLOv8 detects food items
3. Detected labels are passed to LangChain
4. LLM generates nutrition information
5. Results are shown in readable format

---

## ⚙️ Installation

```bash
# Clone repository
git clone https://github.com/Hariharan-G-Nair/Grocerry_Nutrition_detector_system.git
cd Grocerry_Nutrition_detector_system

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Usage

```bash
python app.py
```

Or if using Streamlit:

```bash
streamlit run app.py
```

Upload a grocery image and view detected food items with nutrition details.

---

## 📊 Dataset

The dataset is **not included** in this repository due to size limits.
You can use datasets from:

* Roboflow
* Kaggle food datasets
* Custom grocery images

Train your model using Ultralytics YOLOv8 and update the model path in the code.

---

## 🏋️ Use Cases

* AI nutrition assistant
* Fitness & bodybuilding diet tracking
* Smart grocery apps
* Health and wellness platforms

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

Hariharan G Nair
ML & AI Enthusiast

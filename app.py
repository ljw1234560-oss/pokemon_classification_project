import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from models.m8 import build_m8
import csv

# ------------------------
# 설정
# ------------------------
st.set_page_config(page_title="Pokemon Classifier", layout="centered")
st.title("Pokemon Image Classification Demo")

# ------------------------
# class_names 추출 (csv 기반)
# ------------------------
CSV_PATH = "runs/M8/test_predictions.csv"

class_set = set()

with open(CSV_PATH, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        class_set.add(row["true_label_name"])

class_names = sorted(list(class_set))

# ------------------------
# 모델 로드
# ------------------------
@st.cache_resource
def load_model():
    model = build_m8(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(torch.load("best.pt", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ------------------------
# 전처리
# ------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ------------------------
# 이미지 업로드
# ------------------------
uploaded_file = st.file_uploader("Upload a Pokemon image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    x = transform(image).unsqueeze(0)

    # ------------------------
    # 추론
    # ------------------------
    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)[0]

    top_prob, top_idx = torch.topk(probs, 5)

    # ------------------------
    # 결과 출력
    # ------------------------
    st.subheader("Prediction Result")

    top_class = class_names[top_idx[0].item()]
    st.success(f"Top Prediction: {top_class}")

    st.subheader("Top-5 Predictions")

    for i in range(5):
        idx = top_idx[i].item()
        name = class_names[idx]
        prob = top_prob[i].item()

        st.write(f"{name}: {prob*100:.2f}%")

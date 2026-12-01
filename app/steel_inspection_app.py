import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import sobel
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st

st.set_page_config(page_title="Steel Surface Defect Inspector", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "data" / "cnn_model.pt"
CSV_PATH = BASE_DIR / "data" / "optical_features.csv"
IMG_DIR = BASE_DIR / "data" / "IMAGES"
XML_DIR = BASE_DIR / "data" / "ANNOTATIONS"

CLASS_NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

class SteelDefectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = SteelDefectCNN()
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, float(checkpoint['train_mean']), float(checkpoint['train_std'])

@st.cache_data
def load_test_metadata():
    df = pd.read_csv(CSV_PATH)
    return df[df['split'] == 'test'].reset_index(drop=True)

def parse_xml_boxes(image_id):
    xml_path = XML_DIR / f"{image_id}.xml"
    if not xml_path.exists():
        return []
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall('object'):
        box = obj.find('bndbox')
        boxes.append([
            int(box.find('xmin').text), int(box.find('ymin').text),
            int(box.find('xmax').text), int(box.find('ymax').text)
        ])
    return boxes

def inspect_steel_image(img_pil, model, train_mean, train_std):
    img_200 = np.array(img_pil.convert('L').resize((200, 200)), dtype=np.float32) / 255.0
    img_64 = np.array(img_pil.convert('L').resize((64, 64)), dtype=np.float32) / 255.0
    img_tensor = torch.tensor(((img_64 - train_mean) / train_std)[None, None, :, :])

    # Time live CNN + Grad-CAM execution on CPU
    t0 = time.perf_counter()
    model.zero_grad()
    activations = model.features[:11](img_tensor)
    activations.retain_grad()

    logits = model.classifier(model.features[11](activations))
    probs = F.softmax(logits, dim=1).squeeze().detach().numpy() * 100.0
    pred_idx = int(np.argmax(probs))

    logits[0, pred_idx].backward()
    weights = activations.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(200, 200), mode='bilinear', align_corners=False)
    heatmap = cam.squeeze().detach().numpy()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Optical physics descriptors (same formulas as Section 2)
    gx = float(np.abs(sobel(img_200, axis=1)).mean())
    gy = float(np.abs(sobel(img_200, axis=0)).mean())
    optical_stats = {
        "Mean Reflectance": round(float(img_200.mean()), 3),
        "Optical Contrast (Std)": round(float(img_200.std()), 3),
        "Sobel Edge Energy": round(gx + gy, 3),
        "Anisotropy Ratio (Gx/Gy)": round(gx / (gy + 1e-8), 3)
    }
    return img_200, heatmap, pred_idx, probs, latency_ms, optical_stats



model, train_mean, train_std = load_model()
df_test = load_test_metadata()

st.sidebar.header("Inspection Controls")
source = st.sidebar.radio("Image Source", ["Blind Test Set (NEU-DET)", "Upload Custom Image"])

img_pil = None
true_class = None
boxes = []
sample_label = ""

if source == "Blind Test Set (NEU-DET)":
    selected_class = st.sidebar.selectbox("Defect Class", CLASS_NAMES)
    class_ids = df_test[df_test['class_name'] == selected_class]['image_id'].tolist()
    selected_id = st.sidebar.selectbox("Test Capture ID", class_ids)
    img_pil = Image.open(IMG_DIR / f"{selected_id}.jpg")
    true_class = selected_class
    boxes = parse_xml_boxes(selected_id)
    sample_label = selected_id
    show_boxes = st.sidebar.checkbox("Show Inspector XML Boxes", value=True)
else:
    uploaded = st.sidebar.file_uploader("Upload a steel image", type=["jpg", "jpeg", "png"])
    show_boxes = False
    if uploaded is not None:
        img_pil = Image.open(uploaded)
        sample_label = uploaded.name

alpha = st.sidebar.slider("Grad-CAM Heatmap Opacity", min_value=0.0, max_value=0.85, value=0.45, step=0.05)



st.title("Steel Surface Defect Inspector — 2D CNN + Grad-CAM")
st.caption("Real-time Explainable Deep Learning inspection dashboard running on standard CPU.")

if img_pil is None:
    st.info("Upload a steel surface image in the left sidebar to start the inspection.")
else:
    img_200, heatmap, pred_idx, probs, latency_ms, optical_stats = inspect_steel_image(
        img_pil, model, train_mean, train_std
    )
    pred_name = CLASS_NAMES[pred_idx]
    y_peak, x_peak = np.unravel_index(np.argmax(heatmap), heatmap.shape)

    # Check Ground Truth & Pointing Game if XML boxes exist
    audit_main = "Custom Upload"
    audit_delta = None
    audit_color = "off"
    if true_class is not None:
        box_mask = np.zeros((200, 200), dtype=np.uint8)
        for xmin, ymin, xmax, ymax in boxes:
            box_mask[max(0, ymin):min(200, ymax), max(0, xmin):min(200, xmax)] = 1
        cls_match = (pred_name == true_class)
        pg_hit = (box_mask[y_peak, x_peak] == 1)
        audit_main = "Match" if cls_match else "Mismatch"
        pg_text = "Pointing Game: Hit" if pg_hit else "Pointing Game: Outside"
        audit_delta = pg_text if cls_match else f"True: {true_class} | {pg_text}"
        audit_color = "normal" if (cls_match and pg_hit) else "off"

    # Top KPI row
    c1, c2, c3, c4 = st.columns([1.2, 0.9, 1.0, 1.1])
    c1.metric("Predicted Defect", pred_name)
    c2.metric("Confidence", f"{probs[pred_idx]:.1f}%")
    c3.metric("Live CPU Latency", f"{latency_ms:.2f} ms")
    c4.metric("Inspector Audit", audit_main, delta=audit_delta, delta_color=audit_color)

    st.divider()

    # Main 2-column layout
    col_left, col_right = st.columns([1.25, 1.0])

    with col_left:
        st.subheader(f"Visual Explainability ({sample_label})")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), dpi=140)
        axes[0].imshow(img_200, cmap='gray', vmin=0, vmax=1)
        axes[0].set_title("Original Capture (200x200)", fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(img_200, cmap='gray', vmin=0, vmax=1)
        axes[1].imshow(heatmap, cmap='jet', alpha=alpha, vmin=0, vmax=1)
        if show_boxes:
            for xmin, ymin, xmax, ymax in boxes:
                axes[1].add_patch(patches.Rectangle(
                    (xmin, ymin), xmax - xmin, ymax - ymin,
                    edgecolor='white', facecolor='none', lw=1.8, ls='--'
                ))
        axes[1].plot(x_peak, y_peak, marker='*', color='white', markeredgecolor='black', markersize=13)
        axes[1].set_title("Grad-CAM Heatmap + Peak", fontweight='bold')
        axes[1].axis('off')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Class Probabilities (%)")
        fig_bar, ax_bar = plt.subplots(figsize=(6, 2.8), dpi=140)
        colors = ['#2E8B57' if i == pred_idx else '#5598BA' for i in range(len(CLASS_NAMES))]
        ax_bar.barh(CLASS_NAMES, probs, color=colors)
        ax_bar.set_xlim(0, 112)
        ax_bar.set_xlabel("Probability (%)")
        ax_bar.invert_yaxis()
        for i, v in enumerate(probs):
            ax_bar.text(v + 1.5, i, f"{v:.1f}%", va='center', fontsize=9)
        ax_bar.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

        st.subheader("Optical Physics Signature")
        optical_df = pd.DataFrame(
            [{"Optical Descriptor": k, "Value": f"{v:.3f}"} for k, v in optical_stats.items()]
        )
        st.dataframe(optical_df, hide_index=True, use_container_width=True)

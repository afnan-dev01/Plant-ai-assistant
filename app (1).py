import os
import io
import base64
import logging

import gradio as gr
import torch
from PIL import Image
from groq import Groq
from transformers import AutoImageProcessor, AutoModelForImageClassification

# ============================================================
# 1. CONFIGURATION
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("plantai")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Colab-only fallback. On Hugging Face Spaces, add GROQ_API_KEY
# under Settings -> Variables and secrets.
if not GROQ_API_KEY:
    try:
        from google.colab import userdata
        GROQ_API_KEY = userdata.get("GROQ_API_KEY")
    except Exception:
        GROQ_API_KEY = None

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Add it to Colab Secrets or "
        "your hosting provider's environment secrets."
    )

client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

DISEASE_MODEL_NAME = os.getenv(
    "DISEASE_MODEL_NAME",
    "neghani/plantvillage-mobilenetv2"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 2. LOAD THE PLANT DISEASE CLASSIFIER
# ============================================================

disease_processor = None
disease_model = None
disease_model_error = None

try:
    logger.info("Loading disease model: %s", DISEASE_MODEL_NAME)
    disease_processor = AutoImageProcessor.from_pretrained(
        DISEASE_MODEL_NAME
    )
    disease_model = AutoModelForImageClassification.from_pretrained(
        DISEASE_MODEL_NAME
    )
    disease_model.to(DEVICE)
    disease_model.eval()
    logger.info("Disease model loaded on %s", DEVICE)
except Exception as exc:
    disease_model_error = str(exc)
    logger.exception("Disease model could not be loaded")


def detect_disease(image):
    """Return the top PlantVillage classifier label and model score."""
    if disease_model is None or disease_processor is None:
        return (
            "Disease classifier unavailable. "
            "The image can still be examined by the vision model, "
            "but no trained disease-classifier result is available."
        )

    if not isinstance(image, Image.Image):
        return "Invalid image."

    inputs = disease_processor(
        images=image.convert("RGB"),
        return_tensors="pt"
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = disease_model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]
    confidence, predicted_index = torch.max(probabilities, dim=0)

    score = float(confidence.item())
    label_id = int(predicted_index.item())
    label = disease_model.config.id2label[label_id]
    label = label.replace("_", " ")

    # This is a model score, not a calibrated probability.
    if score < 0.60:
        return (
            f"Uncertain classifier result: {label} "
            f"(model score {score:.1%}). Please do not treat this "
            "as a confirmed diagnosis."
        )

    return (
        f"Top classifier result: {label} "
        f"(model score {score:.1%}). This is an automated estimate, "
        "not a confirmed diagnosis."
    )


# ============================================================
# 3. IMAGE UTILITIES
# ============================================================

def encode_image(image):
    if not isinstance(image, Image.Image):
        raise ValueError("Please upload a valid image.")

    image = image.convert("RGB")
    image.thumbnail((1100, 1100))

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)

    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


# ============================================================
# 4. PLANT / FLOWER IDENTIFICATION AND DISEASE EXPLANATION
# ============================================================

def analyze_plant(image, mode):
    if image is None:
        return "🌿 Please upload or capture an image first."

    try:
        image_url = encode_image(image)

        disease_result = "Not requested."
        if mode == "Leaf disease analysis":
            disease_result = detect_disease(image)

        prompt = f"""
You are PlantAI, a careful botanical and plant-care assistant.

Analysis mode: {mode}

Automated leaf classifier result:
{disease_result}

Analyze the attached image and respond with useful headings.

For a plant, leaf, or flower, provide:
1. Likely common name.
2. Scientific name only if reasonably identifiable.
3. Botanical family, if known.
4. Visible characteristics.
5. Natural habitat or origin, if known.
6. Growing conditions.
7. Sunlight and watering needs.
8. Common uses and interesting facts.

For leaf disease analysis, additionally provide:
9. What symptoms are visibly present.
10. What the classifier result may indicate.
11. General plant-care and prevention suggestions.
12. When to seek advice from a local agricultural expert.

Important:
- First check whether the image actually shows a plant.
- If it does not, say that it is not a plant image.
- Do not invent a plant name, scientific name, or disease.
- If several plants look similar, give a cautious likely identification.
- Clearly separate visible observations from possibilities.
- The classifier is trained on a limited set of PlantVillage classes.
  It may not cover this plant or conditions in real gardens.
- A classifier score is not a calibrated probability or diagnosis.
- Never claim that a disease is confirmed from this image alone.
- If the image is blurry or unclear, request a clearer image.
Use clear, accessible language.
"""

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url}
                        }
                    ]
                }
            ],
            temperature=0.3,
            max_completion_tokens=1400
        )

        return response.choices[0].message.content or (
            "The AI returned an empty response. Please try again."
        )

    except Exception as exc:
        logger.exception("Image analysis failed")
        return f"⚠️ Image analysis error: {exc}"


# ============================================================
# 5. CHATBOT
# ============================================================

def extract_message_text(content):
    """Handle plain-text and Gradio message-block content."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return " ".join(part for part in parts if part)

    return ""


def plant_chatbot(message, history):
    if not message or not message.strip():
        return "🌿 Please enter a question."

    try:
        messages = [
            {
                "role": "system",
                "content": """
You are PlantAI Assistant, a helpful botanical and plant-care
educational assistant.

You can answer questions about plant and flower identification,
botany, gardening, soil, watering, sunlight, plant growth,
agriculture, and common plant diseases.

Answer clearly and accurately. Use headings or bullets when useful.
Do not invent scientific facts. Explain uncertainty. Do not claim
that a plant disease is confirmed without reliable evidence.
For pesticide or treatment questions, give cautious general
educational guidance and recommend checking local agricultural
guidance and product labels.
"""
            }
        ]

        # Gradio ChatInterface passes recent messages as a list
        # of dictionaries when using its messages format.
        for item in (history or [])[-8:]:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = extract_message_text(item.get("content"))

            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": message})

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.5,
            max_completion_tokens=1000
        )

        return response.choices[0].message.content or (
            "I couldn't generate a response. Please try again."
        )

    except Exception as exc:
        logger.exception("Chatbot request failed")
        return f"⚠️ Chatbot error: {exc}"


# ============================================================
# 6. NATURE-THEMED GRADIO INTERFACE
# ============================================================

CUSTOM_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #edf7ed, #f8fff5);
}
#main-title {
    text-align: center;
    color: #174d32;
}
#main-description {
    text-align: center;
    color: #557461;
}
button.primary {
    background: #287b4c !important;
    color: white !important;
}
footer {
    visibility: hidden;
}
"""

with gr.Blocks(title="PlantAI - Smart Plant Assistant") as demo:
    gr.Markdown(
        """
        # 🌿 PlantAI
        ### Smart Plant Identification & Disease Detection

        Discover the world of plants with artificial intelligence.
        """,
        elem_id="main-title"
    )

    gr.Markdown(
        "Identify Plants • Discover Flowers • Detect Possible Diseases",
        elem_id="main-description"
    )

    if disease_model is None:
        gr.Markdown(
            "⚠️ The separate disease classifier did not load. "
            "Plant/flower image analysis and the chatbot may still work. "
            "Check the application logs for the model-loading error."
        )

    with gr.Tabs():
        with gr.Tab("🌱 Plant Scanner"):
            gr.Markdown("### Upload a plant, leaf, or flower photograph")

            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(
                        sources=["upload", "webcam"],
                        type="pil",
                        label="Capture or upload image",
                        height=350
                    )

                    mode_input = gr.Dropdown(
                        choices=[
                            "Plant / flower identification",
                            "Leaf disease analysis"
                        ],
                        value="Plant / flower identification",
                        label="Select analysis"
                    )

                    analyze_button = gr.Button(
                        "🌿 Analyze Image",
                        variant="primary"
                    )

                with gr.Column():
                    result_output = gr.Markdown(
                        "### 🌱 Your plant information will appear here."
                    )

            analyze_button.click(
                fn=analyze_plant,
                inputs=[image_input, mode_input],
                outputs=result_output
            )

        with gr.Tab("💬 PlantAI Chatbot"):
            gr.Markdown(
                """
                ### Ask PlantAI Anything
                Ask questions about plants, flowers, gardening,
                diseases, and plant care.
                """
            )

            gr.ChatInterface(
                fn=plant_chatbot,
                chatbot=gr.Chatbot(
                    height=430,
                    placeholder="🌿 Ask me about plants..."
                ),
                textbox=gr.Textbox(
                    placeholder="Ask your plant question here...",
                    container=False
                ),
                title="PlantAI Assistant",
                submit_btn="Ask PlantAI"
            )

    gr.Markdown(
        """
        ---
        🌿 **PlantAI** | Python • Gradio • Groq • PyTorch

        *AI predictions are educational estimates, not confirmed
        botanical or medical diagnoses. Confirm important plant-health
        decisions with a qualified agricultural expert.*
        """
    )


# ============================================================
# 7. LAUNCH
# ============================================================

if __name__ == "__main__":
    demo.launch(
        share=bool(os.getenv("GRADIO_SHARE", "").lower() == "true"),
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="emerald",
            neutral_hue="slate"
        ),
        css=CUSTOM_CSS
    )

# 🌿 PlantAI — Smart Plant Identification & Disease Detection

PlantAI is a Python web application built with Gradio. It uses Groq's
multimodal AI model to inspect plant, leaf, and flower photographs and
answer botanical questions. A separate pretrained PlantVillage image
classifier provides an additional leaf-classification estimate.

## Features

- Upload a plant, leaf, or flower photograph.
- Capture an image using a webcam (browser permission is required).
- Ask the vision model for a likely plant or flower identification.
- Request a leaf-disease analysis with a separate image classifier.
- Chat with PlantAI about plants, flowers, gardening, and plant care.
- Nature-inspired green Gradio interface.

## Technology

- Python
- Gradio 6
- Groq API (`qwen/qwen3.8-27b`)
- PyTorch
- Hugging Face Transformers
- PlantVillage MobileNetV2 classifier

## Important limitations

- The disease classifier is a pretrained model; this repository does not
  claim that the model was trained from scratch by the project author.
- PlantVillage has a limited set of crop and disease categories.
  It may not cover ornamental plants, every disease, or real-world
  photographs taken in gardens.
- A classifier score is not a calibrated probability or a confirmed
  diagnosis.
- The Groq vision model provides a likely visual interpretation, not
  guaranteed botanical identification.
- Verify important plant-health decisions with a qualified local
  agricultural expert.

## 1. Get a Groq API key

Create an API key in the Groq Console:

https://console.groq.com/keys

Do not put your API key in `app.py`, commit it to Git, or share it.

## 2. Run locally

Use Python 3.10 or newer.

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_REPOSITORY_FOLDER

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set the API key:

**Windows PowerShell**
```powershell
$env:GROQ_API_KEY="your_groq_api_key"
```

**macOS / Linux**
```bash
export GROQ_API_KEY="your_groq_api_key"
```

Start the app:

```bash
python app.py
```

Open the local Gradio URL printed in the terminal.

## 3. Run in Google Colab

1. Upload `app.py` and `requirements.txt` to your Colab session.
2. Install dependencies:

```python
!pip install -r requirements.txt
```

3. In Colab, open the Secrets panel (key icon).
4. Add a secret named `GROQ_API_KEY` and enable notebook access.
5. Launch the application:

```python
!python app.py
```

For a temporary public Gradio link from Colab, set `GRADIO_SHARE=true`
before launching:

```python
import os
os.environ["GRADIO_SHARE"] = "true"
!python app.py
```

## 4. Deploy on Hugging Face Spaces

1. Create a new Space: https://huggingface.co/new-space
2. Choose **Gradio** as the SDK.
3. Upload `app.py` and `requirements.txt` to the Space repository.
4. Open the Space's **Settings**.
5. Under **Variables and secrets**, add a secret:
   - Name: `GROQ_API_KEY`
   - Value: your Groq API key
6. Wait for the Space to build and launch.

Do not add your API key to the repository files.

## Configuration

The app supports these optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | None | Required Groq API key |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model ID |
| `DISEASE_MODEL_NAME` | `neghani/plantvillage-mobilenetv2` | Hugging Face image-classifier model |
| `GRADIO_SHARE` | `false` | Set to `true` for a temporary public Gradio link |

## Project files

```text
PlantAI/
├── app.py
├── requirements.txt
└── README.md
```

## Troubleshooting

### Missing GROQ_API_KEY
Add the key to your environment or hosting provider's secret settings.
Never paste it into a public source file.

### Disease model fails to load
The app will log the model-loading error and continue to provide
Groq-powered plant/flower image analysis and chatbot functionality.
Check the model repository availability and your internet connection.

### Groq model/API error
Check that your API key is active, your account has available quota,
and the model ID is currently available to your Groq account.

### Webcam does not open
Allow camera permission in your browser. You can always use the
image-upload option instead.

## License

Add a license file before redistributing this project. Check the
licenses and terms of the third-party model and datasets you use.

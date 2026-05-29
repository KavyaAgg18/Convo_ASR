# United-MedASR: Whisper Fine-Tuning Pipeline

This repository contains an end-to-end pipeline reproducing the core training aspects of **United-MedASR** (arXiv:2412.00055). It demonstrates how to load medical audio data, preprocess it, fine-tune an OpenAI Whisper model, and run optimized inference for medical Automatic Speech Recognition (ASR).

## 🚀 Project Flow

The main workflow is contained within the `United_MedASR_Whisper.ipynb` notebook and follows these steps:

1. **Setup & Configuration**: Define model scale (`N_SAMPLES`), learning rates, and target paths.
2. **Data Loading**: Loads pairs of audio files (`.mp3`) and truth transcriptions form a CSV file, attaching the appropriate local file paths.
3. **Preprocessing**: 
    - Loads audio and resamples to **16 kHz** (`datasets.Audio`).
    - Extracts 80-channel **log-Mel spectrograms** using the Whisper Feature Extractor.
    - Tokenizes the reference transcriptions.
4. **Fine-Tuning**:
    - Leverages the Hugging Face `Seq2SeqTrainer` to train `openai/whisper-small` (or `medium`).
    - Uses a custom collator to pad audio features and token sequences dynamically.
5. **Optimized Inference**:
    - Converts the fine-tuned Hugging Face checkpoint to **CTranslate2 format**.
    - Utilizes `faster-whisper` combined with a **Silero VAD filter** (Voice Activity Detection) to transcribe the test dataset at high speed.
6. **Evaluation & Visualization**:
    - Calculates the **Word Error Rate (WER)** and **Character Error Rate (CER)**.
    - Plots loss curves and bar charts mapping errors by synthetic voice types.
7. **Semantic Correction (Optional)**:
    - Demonstrates a hook for a Post-ASR correct using a **BART** model to fix noisy medical terms dynamically (e.g., `amoxycillin` → `amoxicillin`).

## 📂 Repository Structure

```text
.
├── United_MedASR_Whisper.ipynb     # Main execution pipeline (Preprocessing -> Training -> Inference)
├── Audio                           # Data directory 
│   ├── Aud/Audio/                  # Raw .mp3 files
│   ├── CSV/Sheet 3-Table 1.csv     # Metadata and gold-standard transcriptions 
│   └── Output/                     # Generated artifacts (Checkpoints, CT2 models, plots, results CSV)
└── README.md                       # Project documentation
```

## 🛠 Usage

1. **Install Dependencies**: Run the first notebook cell to install the necessary libraries (`transformers`, `datasets`, `evaluate`, `faster-whisper`, `jiwer`, etc.).
2. **Environment**: Ensure you are running on a machine with a GPU (CUDA or macOS MPS) for practical training times.
3. **Quick Test**: In the Configuration cell of the notebook, keep `N_SAMPLES = 40` to run a rapid smoke test.
4. **Full Run**: Once the flow works smoothly, set `N_SAMPLES = None` to train across your full dataset. Run the notebook from top to bottom.

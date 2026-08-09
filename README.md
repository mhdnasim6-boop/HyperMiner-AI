# 🛰️ HyperMiner AI

> **AI-powered Hyperspectral Mineral Identification using Spectral Angle Mapper (SAM) and Large Language Models**

HyperMiner AI is an interactive hyperspectral image analysis application that identifies minerals from AVIRIS hyperspectral imagery using the **Spectral Angle Mapper (SAM)** algorithm. The application allows users to explore hyperspectral data, inspect pixel-wise spectral signatures, compare them against reference mineral spectra, and generate AI-powered geological interpretations using a locally hosted Large Language Model (LLM).

---

## ✨ Features

- 📂 Upload hyperspectral datasets (.mat format)
- 🌈 Interactive False Color visualization
- 🖱️ Click any pixel to inspect its spectrum
- 📈 Interactive spectral signature visualization
- 🧪 Mineral identification using Spectral Angle Mapper (SAM)
- 🏆 Top-5 matching minerals with similarity scores
- 📊 Pixel spectrum vs. reference mineral spectrum comparison
- 💡 Explainable AI showing how the mineral was identified
- 🤖 AI-generated geological interpretation using a local LLM (Ollama)
- 📍 Interactive and user-friendly Streamlit interface

---

# Workflow

```text
Upload Dataset
        │
        ▼
False Color Visualization
        │
        ▼
Select Pixel
        │
        ▼
Spectral Signature
        │
        ▼
Spectral Angle Mapper (SAM)
        │
        ▼
Top 5 Mineral Matches
        │
        ▼
Reference Spectrum Comparison
        │
        ▼
AI Geological Interpretation
```

---

# Architecture

```
                    HyperMiner AI

          Hyperspectral Dataset (.mat)
                     │
                     ▼
            Data Loading & Parsing
                     │
                     ▼
         False Color Visualization
                     │
                     ▼
         Interactive Pixel Selection
                     │
                     ▼
        Spectral Signature Extraction
                     │
                     ▼
        Spectral Angle Mapper (SAM)
                     │
                     ▼
      Reference Mineral Library Matching
                     │
                     ▼
        Top-5 Mineral Identification
                     │
                     ▼
      LLM Geological Interpretation
```

---

# Dataset

**Dataset**

- AVIRIS Cuprite Hyperspectral Dataset

**Reference Library**

- Cuprite Ground Truth Endmember Library

The project performs spectral matching against the provided Cuprite reference endmember spectra rather than using a generic mineral library.

---

# Technologies Used

| Component | Technology |
|-----------|------------|
| Programming Language | Python |
| UI | Streamlit |
| Visualization | Plotly |
| Numerical Computing | NumPy |
| MAT File Processing | SciPy |
| Spectral Matching | Spectral Angle Mapper (SAM) |
| LLM | Ollama |
| Language Model | Qwen2.5 (or Llama 3.1) |

---

# Installation

Clone the repository

```bash
git clone https://github.com/yourusername/HyperMiner-AI.git
cd HyperMiner-AI
```

Create a virtual environment

```bash
conda create -n hyperminer python=3.12
conda activate hyperminer
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Start Ollama

Start the Ollama server

```bash
ollama serve
```

Pull a model (only once)

```bash
ollama pull qwen2.5:3b
```

---

# Run the Application

```bash
streamlit run app.py
```

---

# Using HyperMiner AI

1. Upload the Cuprite hyperspectral dataset.
2. Explore the False Color visualization.
3. Click any pixel of interest.
4. Inspect its spectral signature.
5. Review the Top-5 mineral matches.
6. Compare the observed spectrum with the matched reference spectrum.
7. Generate an AI-powered geological interpretation.

---

# Project Structure

```
HyperMiner-AI/

│── app.py
│── requirements.txt
│── README.md

├── data/
│      Cuprite_data_R188.mat
│      Cuprite_GT_nEnd12.mat

├── utils/
│      data_loader.py
│      visualization.py
│      sam.py
│      llm.py

├── docs/

├── assets/
```

---

# Example Output

The application provides

- Selected pixel coordinates
- Spectral signature visualization
- Top-5 mineral matches
- SAM similarity score
- Spectral comparison plot
- AI-generated geological interpretation

---

# Why Spectral Angle Mapper?

Unlike Euclidean distance, **Spectral Angle Mapper (SAM)** compares the **shape of spectra** rather than their magnitude. This makes it robust to illumination differences and a widely used algorithm for hyperspectral mineral identification.

---

# Future Improvements

- Whole-image mineral mapping
- Support for additional hyperspectral datasets
- Integration with USGS Spectral Library
- Exportable PDF reports
- Multi-pixel comparison
- Batch analysis

---
![alt text](<Screenshot 2026-08-09 at 1.36.00 PM.png>)
![alt text](<Screenshot 2026-08-09 at 1.36.12 PM.png>)
![alt text](<Screenshot 2026-08-09 at 1.36.33 PM.png>)
![alt text](<Screenshot 2026-08-09 at 1.36.42 PM.png>)
![alt text](<Screenshot 2026-08-09 at 1.36.53 PM.png>)
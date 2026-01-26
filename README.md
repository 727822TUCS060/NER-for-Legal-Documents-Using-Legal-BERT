This is NER using legal bert extracts the legal entities from the document and summarizes which can export in the form of CSV and txt.
Tech stack used in this are Python,streamlit,LegalBert ML model,Tokenization
# ⚖️ Legal NER: Named Entity Recognition using Legal-BERT

## 📄 Overview
This project is a Named Entity Recognition (NER) tool designed specifically for legal documents. It utilizes **Legal-BERT**, a pre-trained language model fine-tuned on legal text, to automatically extract and classify entities such as:
- **Judges**
- **Court Names**
- **Laws/Statutes**
- **Case Numbers**
- **Dates & Organizations**

The application features a user-friendly web interface built with **Streamlit**, allowing users to paste legal text or upload documents to visualize extracted entities instantly.
## 🛠️ Tech Stack
- **Language:** Python 3.8+
- **Model:** Legal-BERT (Hugging Face Transformers)
- **Interface:** Streamlit
## Screenshots
<img width="1519" height="829" alt="Screenshot 2026-01-18 193708" src="https://github.com/user-attachments/assets/246a9fb4-3ac1-4b6e-b6d4-ca38e055d85e" />

<img width="1497" height="838" alt="Screenshot 2025-11-04 213839" src="https://github.com/user-attachments/assets/32b4e14e-405e-45b3-88c7-36a9cda693cc" />

<img width="1496" height="716" alt="Screenshot 2025-11-04 213812" src="https://github.com/user-attachments/assets/f481267a-2723-412a-a84b-8747f77f083a" />

## 🚀 How to Run Locally

### Prerequisites
Ensure you have **Python** installed. It is recommended to use a virtual environment.
**Install all the requirements module
pip intsall - r requirements.txt**
**Run Command
python -m streamlit run app.py**

### Step 1: Clone the Repository
```bash
git clone [https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git](https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git)
cd YOUR-REPO-NAME

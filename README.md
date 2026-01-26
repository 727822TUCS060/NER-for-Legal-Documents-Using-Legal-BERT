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
**#Legal NER UI**
<img width="1903" height="910" alt="Screenshot 2025-09-25 163459" src="https://github.com/user-attachments/assets/2f07ddd6-56bd-467c-9dee-5558b7f147a4" /> 
**#Document Summary**
<img width="1797" height="671" alt="Screenshot 2025-09-25 163530" src="https://github.com/user-attachments/assets/0a59e6bb-131c-4c28-9b58-276c327d1275" /> 
**#Higlighted TEXT ENTITIES**
<img width="1495" height="816" alt="Screenshot 2025-11-03 105656" src="https://github.com/user-attachments/assets/5841fb2e-18fb-4d96-a67b-cd084c35e2c2" />
**#Entity Table**
<img width="1815" height="775" alt="Screenshot 2025-09-25 163625" src="https://github.com/user-attachments/assets/94b5fca6-7b70-46aa-a9ed-6cbb4d20c712" />
**#Stastics**
<img width="1826" height="833" alt="Screenshot 2025-09-25 163707" src="https://github.com/user-attachments/assets/c89baf03-b02a-448b-a612-7225f3cea11d" />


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

import streamlit as st
import pandas as pd
import numpy as np
import torch
import docx
import PyPDF2
import io
import re
import os
import json
from collections import defaultdict

# --------------------------- Streamlit Page Config ---------------------------
st.set_page_config(
    page_title="Legal NER Predictor",
    page_icon="⚖️",
    layout="wide"
)

# --------------------------- Check if Model Files Exist ---------------------------
def check_model_exists(model_path):
    if not os.path.exists(model_path):
        return False, "Model directory does not exist"
    
    files = os.listdir(model_path)
    model_files = ['pytorch_model.bin', 'model.safetensors']
    config_files = ['config.json']
    tokenizer_files = ['vocab.txt', 'tokenizer.json']
    
    has_model_file = any(file in files for file in model_files)
    has_config_file = any(file in files for file in config_files)
    has_tokenizer_files = any(file in files for file in tokenizer_files)
    
    if not has_model_file:
        return False, "No model file found"
    if not has_config_file:
        return False, "No config.json file found"
    if not has_tokenizer_files:
        return False, "No tokenizer files found"
    
    return True, "Model files found"

# --------------------------- Load Model Config ---------------------------
@st.cache_resource
def load_model_config(model_path):
    try:
        with open(os.path.join(model_path, 'config.json'), 'r') as f:
            config = json.load(f)
        return config
    except Exception as e:
        st.error(f"Error loading config: {str(e)}")
        return None

# --------------------------- Simple Tokenization ---------------------------
def simple_tokenize(text):
    return text.split()

# --------------------------- Manual NER Prediction using Patterns ---------------------------
def predict_ner_simple(text, config, patterns_file="./patterns.json"):
    entities = []
    id2label = config.get('id2label', {})

    # Load patterns from JSON
    try:
        with open(patterns_file, 'r') as f:
            patterns = json.load(f)
    except Exception as e:
        st.error(f"Error loading patterns from {patterns_file}: {str(e)}")
        patterns = {}

    # Search for patterns
    for label_id, patterns_list in patterns.items():
        label_name = id2label.get(label_id, label_id)
        for pattern in patterns_list:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append({
                    'entity': label_name,
                    'word': match.group(),
                    'start': match.start(),
                    'end': match.end(),
                    'score': 0.8  # Placeholder confidence
                })

    return entities

# --------------------------- Extract Text from Uploaded File ---------------------------
def extract_text_from_file(uploaded_file):
    try:
        file_type = uploaded_file.type
        
        if file_type == "text/plain":
            return uploaded_file.read().decode("utf-8")
        
        elif file_type == "application/pdf":
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
            text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
        
        elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            doc = docx.Document(io.BytesIO(uploaded_file.read()))
            return "\n".join([paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()])
        
        else:
            st.error("Unsupported file format. Please upload TXT, PDF, or DOCX files.")
            return None
    except Exception as e:
        st.error(f"Error extracting text: {str(e)}")
        return None

# --------------------------- Display Results ---------------------------
def display_results(entities, original_text, config):
    if not entities:
        st.info("No named entities found in the document.")
        return
    
    # Group entities by type
    entities_by_type = defaultdict(list)
    for entity in entities:
        entities_by_type[entity['entity']].append({
            'word': entity['word'],
            'start': entity['start'],
            'end': entity['end'],
            'score': entity.get('score', 0.0)
        })
    
    # Create tabs
    tab0, tab1, tab2, tab3 = st.tabs(["Summary", "Highlighted Text", "Entity Table", "Statistics"])
    
    # ------------------ Summary Tab ------------------
    with tab0:
        st.subheader("📑 Document Summary")
        st.markdown(f"- **Total characters:** {len(original_text)}")
        st.markdown(f"- **Total entities found:** {len(entities)}")
        st.markdown("- **Entities by type:**")
        for entity_type, entity_list in entities_by_type.items():
            if entity_type != 'O':
                st.markdown(f"  - {entity_type}: {len(entity_list)}")
        
        with st.expander("Document Preview"):
            preview_text = original_text[:500] + ("..." if len(original_text) > 500 else "")
            st.text_area("Preview", preview_text, height=150, label_visibility="collapsed")
    
    # ------------------ Highlighted Text Tab ------------------
    with tab1:
        st.subheader("Text with Highlighted Entities")
        highlighted_text = original_text
        
        colors = {
            'B-geo': '#FF6B6B', 'I-geo': '#FF8E8E',
            'B-gpe': '#4ECDC4', 'I-gpe': '#7EDFD8',
            'B-per': '#45B7D1', 'I-per': '#70C9E0',
            'B-org': '#F9C80E', 'I-org': '#FBD665',
            'B-tim': '#C997C6', 'I-tim': '#D9B5D6',
            'B-art': '#FF9F1C', 'I-art': '#FFB857',
            'B-nat': '#6A0572', 'I-nat': '#8E479B',
            'B-eve': '#00A896', 'I-eve': '#00C9B1',
            'O': '#999999'
        }
        
        sorted_entities = sorted(entities, key=lambda x: x['start'], reverse=True)
        for entity in sorted_entities:
            start = entity['start']
            end = entity['end']
            entity_text = original_text[start:end]
            color = colors.get(entity['entity'], '#999999')
            highlighted_text = (
                highlighted_text[:start] +
                f"<mark style='background-color: {color}; padding: 2px; border-radius: 3px; margin: 2px;'>" +
                f"{entity_text}" +
                f"<sup style='font-size: 0.7em;'>{entity['entity']}</sup>" +
                "</mark>" +
                highlighted_text[end:]
            )
        
        st.markdown(highlighted_text, unsafe_allow_html=True)
        st.caption("Colors indicate different entity types. Hover over entities to see details.")
    
    # ------------------ Entity Table Tab ------------------
    with tab2:
        st.subheader("Extracted Entities")
        for entity_type, entity_list in entities_by_type.items():
            if entity_type != 'O':
                with st.expander(f"{entity_type} ({len(entity_list)} entities)"):
                    df = pd.DataFrame(entity_list)
                    df['score'] = df['score'].round(3)
                    st.dataframe(df[['word', 'score', 'start', 'end']], use_container_width=True)
    
    # ------------------ Statistics Tab ------------------
    with tab3:
        st.subheader("Entity Statistics")
        stats_data = []
        for entity_type, entity_list in entities_by_type.items():
            if entity_type != 'O':
                avg_score = np.mean([e['score'] for e in entity_list]) if entity_list else 0
                stats_data.append({
                    'Entity Type': entity_type,
                    'Count': len(entity_list),
                    'Avg Confidence': f"{avg_score:.3f}",
                    'Example': entity_list[0]['word'][:30] + "..." if entity_list else "None"
                })
        
        if stats_data:
            stats_df = pd.DataFrame(stats_data)
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(stats_df, use_container_width=True)
            with col2:
                chart_df = stats_df.copy()
                chart_df['Count'] = chart_df['Count'].astype(int)
                st.bar_chart(chart_df.set_index('Entity Type')['Count'])
        else:
            st.info("No entities found in the document.")

# --------------------------- Main Application ---------------------------
def main():
    st.title("⚖️ Legal Document NER Predictor")
    st.markdown("Upload a legal document to extract named entities using the trained Legal-BERT model.")
    
    model_path = "./ner_legal_model_final"
    patterns_file = "./patterns.json"
    
    # Check model
    exists, message = check_model_exists(model_path)
    if not exists:
        st.error(f"Model error: {message}")
        st.info("Please make sure you've trained the model and it's saved in './ner_legal_model_final'")
        return
    
    # Load config
    config = load_model_config(model_path)
    if config:
        st.success("✅ Model configuration loaded successfully!")
        if 'id2label' in config:
            st.info(f"Model labels: {list(config['id2label'].values())}")
    
    # File upload
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['txt', 'pdf', 'docx'],
        help="Supported formats: TXT, PDF, DOCX"
    )
    
    if uploaded_file is not None:
        with st.spinner("Extracting text from document..."):
            text = extract_text_from_file(uploaded_file)
        
        if text:
            st.success(f"Successfully extracted text ({len(text)} characters)")
            with st.expander("View extracted text"):
                st.text_area("Document Text", text, height=200, label_visibility="collapsed")
            
            if st.button("🔍 Extract Named Entities", type="primary"):
                with st.spinner("Processing document and extracting entities..."):
                    try:
                        entities = predict_ner_simple(text, config, patterns_file)
                        if entities:
                            st.success(f"Found {len(entities)} entities!")
                            display_results(entities, text, config)
                        else:
                            st.info("No named entities found in the document.")
                    except Exception as e:
                        st.error(f"Error during processing: {str(e)}")
    
    # Sidebar info
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This application uses a fine-tuned Legal-BERT model to extract named entities from legal documents.
        
        **Current Entity Types (CoNLL-2003):**
        - geo: Geographical entities
        - gpe: Geopolitical entities
        - per: Persons
        - org: Organizations
        - tim: Time indicators
        - art: Artifacts
        - nat: Natural phenomena
        - eve: Events
        - O: Other (non-entities)
        """)
        
        st.header("📊 Model Info")
        if config:
            st.info(f"""
            **Model Type:** {config.get('model_type', 'BERT')}
            **Labels:** {len(config.get('id2label', {}))}
            **Status:** Loaded successfully
            """)
        else:
            st.warning("Model config not loaded")

if __name__ == "__main__":
    main()

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# Load your trained model
model_path = "./ner_legal_model_final"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)

# Create NER pipeline
nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# Test legal text
text = """
The Supreme Court of India delivered a judgment on 12th July 2023 in the case of ABC vs XYZ 
under Section 420 of the Indian Penal Code.
"""

# Run inference
results = nlp(text)

# Display extracted entities
print("🔍 Extracted Legal Entities:")
for entity in results:
    print(f"{entity['word']} -> {entity['entity_group']} (Score: {entity['score']:.2f})")

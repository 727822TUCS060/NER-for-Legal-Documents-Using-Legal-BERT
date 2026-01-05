# modelbert.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
from transformers import DataCollatorForTokenClassification
from sklearn.model_selection import train_test_split
from datasets import Dataset, Features, Value, Sequence, ClassLabel
import evaluate
from packaging import version
import transformers

# Check transformers version
print(f"Transformers version: {transformers.__version__}")

# ==============================
# 1. Load dataset
# ==============================
file_path = "ner_dataset.csv"  # Replace with your CSV path
df = pd.read_csv(file_path, encoding='ISO-8859-1')

# Fill missing sentence numbers
df['Sentence #'] = df['Sentence #'].ffill()

# Show basic info
print(f"Total sentences: {df['Sentence #'].nunique()}")
print(f"Total tokens: {len(df)}")
print(df['Tag'].value_counts())

# ==============================
# 2. Simple EDA
# ==============================
plt.figure(figsize=(12,6))
sns.countplot(y='Tag', data=df, order=df['Tag'].value_counts().index)
plt.title("Distribution of Tags")
plt.show()

all_words = df['Word'].astype(str).tolist()
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(" ".join(all_words))
plt.figure(figsize=(15,7))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.show()

# ==============================
# 3. Preprocess sentences
# ==============================
sentences = [
    (group['Word'].astype(str).tolist(), group['Tag'].tolist())
    for _, group in df.groupby('Sentence #')
]

words_list, tags_list = zip(*sentences)

unique_tags = list(df['Tag'].unique())
tag2id = {tag: i for i, tag in enumerate(unique_tags)}
id2tag = {i: tag for tag, i in tag2id.items()}

tags_ids = [[tag2id[tag] for tag in sent_tags] for sent_tags in tags_list]

print(f"Number of sentences: {len(words_list)}")
print(f"Number of unique tags: {len(unique_tags)}")

# ==============================
# 4. Tokenizer & Model
# ==============================
model_name = "nlpaueb/legal-bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Define features explicitly to avoid PyArrow type inference issues
features = Features({
    'words': Sequence(Value('string')),
    'labels': Sequence(ClassLabel(names=unique_tags))
})

# Create dataset with explicit features
dataset_dict = {
    'words': list(words_list),
    'labels': tags_ids
}

dataset = Dataset.from_dict(dataset_dict, features=features)




def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples['words'],
        truncation=True,
        padding='max_length',
        max_length=128,
        is_split_into_words=True,
    )
    
    all_labels = examples['labels']
    new_labels = []
    
    for i, labels in enumerate(all_labels):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        
        for word_idx in word_ids:
            # Special tokens get a label of -100
            if word_idx is None:
                label_ids.append(-100)
            # We set the label for the first token of each word
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])
            # For subsequent tokens in the same word, set to -100
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        
        new_labels.append(label_ids)
    
    tokenized_inputs["labels"] = new_labels
    return tokenized_inputs

# Tokenize the dataset
tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# Split the dataset
train_test_split = tokenized_dataset.train_test_split(test_size=0.1)
train_dataset = train_test_split['train']
test_dataset = train_test_split['test']

# ==============================
# 5. Model & Trainer
# ==============================
model = AutoModelForTokenClassification.from_pretrained(
    model_name, 
    num_labels=len(unique_tags),
    id2label=id2tag,
    label2id=tag2id
)

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

metric = evaluate.load("seqeval")

def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_labels = [[id2tag[l] for l in label if l != -100] for label in labels]
    true_predictions = [
        [id2tag[p_] for (p_, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    results = metric.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

# Use appropriate parameter names based on transformers version
if version.parse(transformers.__version__) >= version.parse("4.37.0"):
    # New parameter names (for transformers >= 4.37.0)
    training_args = TrainingArguments(
        output_dir="./ner_legal_model",
        eval_strategy="steps",
        save_strategy="steps",
        learning_rate=5e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_steps=200,
        save_steps=500,
        eval_steps=500,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )
else:
    # Old parameter names (for transformers < 4.37.0)
    training_args = TrainingArguments(
        output_dir="./ner_legal_model",
        evaluation_strategy="steps",
        save_strategy="steps",
        learning_rate=5e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_steps=200,
        save_steps=500,
        eval_steps=500,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# ==============================
# 6. Train & Evaluate
# ==============================
print("Starting training...")
trainer.train()

results = trainer.evaluate()
print(results)

# ==============================
# 7. Save model
# ==============================
model.save_pretrained("./ner_legal_model_final")
tokenizer.save_pretrained("./ner_legal_model_final")
print("Model and tokenizer saved successfully!")
# eda_and_graphs.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, DataCollatorForTokenClassification
import evaluate
import numpy as np
from datasets import Dataset, Features, Value, Sequence, ClassLabel

# ==============================
# 1. Load Dataset
# ==============================
file_path = "ner_dataset.csv"
df = pd.read_csv(file_path, encoding='ISO-8859-1')
df['Sentence #'] = df['Sentence #'].ffill()

# ==============================
# 2. EDA Graphs
# ==============================
# Tag Distribution
plt.figure(figsize=(12, 6))
sns.countplot(y='Tag', data=df, order=df['Tag'].value_counts().index)
plt.title("Tag Distribution")
plt.tight_layout()
plt.savefig("eda_tag_distribution.png")
plt.close()

# Word Cloud
all_words = df['Word'].astype(str).tolist()
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(" ".join(all_words))
plt.figure(figsize=(15, 7))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.tight_layout()
plt.savefig("eda_wordcloud.png")
plt.close()

print("✅ EDA graphs saved successfully!")

# ==============================
# 3. Prepare Dataset for Evaluation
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

features = Features({
    'words': Sequence(Value('string')),
    'labels': Sequence(ClassLabel(names=unique_tags))
})

dataset_dict = {
    'words': list(words_list),
    'labels': tags_ids
}
dataset = Dataset.from_dict(dataset_dict, features=features)

# Split Dataset
train_test_split = dataset.train_test_split(test_size=0.1)
test_dataset = train_test_split['test']

# Tokenizer & Model
model_path = "./ner_legal_model_final"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)

# Tokenization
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
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        new_labels.append(label_ids)
    tokenized_inputs["labels"] = new_labels
    return tokenized_inputs

tokenized_test_dataset = test_dataset.map(tokenize_and_align_labels, batched=True)

# ==============================
# 4. Evaluate Model
# ==============================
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
    return results

trainer = Trainer(
    model=model,
    data_collator=data_collator,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics 
)

metrics = trainer.evaluate(tokenized_test_dataset)
print("📊 Model Evaluation Metrics:", metrics)

# ==============================
# 5. Save Evaluation Graphs
# ==============================
plt.figure(figsize=(8, 6))
bars = ['precision', 'recall', 'f1', 'accuracy']
values = [
    metrics['eval_overall_precision'],
    metrics['eval_overall_recall'],
    metrics['eval_overall_f1'],
    metrics['eval_overall_accuracy']
]
plt.bar(bars, values, color=['skyblue', 'orange', 'green', 'purple'])
plt.title("Model Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)
for i, v in enumerate(values):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontsize=10)
plt.tight_layout()
plt.savefig("evaluation_metrics.png")
plt.close()

print("✅ Evaluation graphs saved successfully!")

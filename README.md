# 🌍 Contradictory, My Dear Watson
### Multilingual Natural Language Inference using XLM-RoBERTa

## 📌 Project Overview

Natural Language Inference (NLI) is an important task in Natural Language Processing (NLP) that focuses on understanding the semantic relationship between two sentences.

The objective of this project is to develop a multilingual deep learning model that can understand the relationship between a given **premise** and **hypothesis** and classify it into one of three categories:

- **Entailment:** The hypothesis logically follows from the premise.
- **Neutral:** The hypothesis cannot be confirmed or contradicted using the premise.
- **Contradiction:** The hypothesis conflicts with the information provided in the premise.

This project is based on the Kaggle competition **Contradictory, My Dear Watson**, which involves Natural Language Inference across multiple languages.

To solve this problem, I implemented and fine-tuned **XLM-RoBERTa-base**, a pretrained multilingual transformer model, using PyTorch and Hugging Face Transformers.

The project covers the complete machine learning workflow, including data collection, exploratory data analysis, preprocessing, tokenization, model fine-tuning, validation, performance evaluation, and test-set prediction.

---

## 🎯 Problem Statement

Machines can identify individual words in a sentence, but understanding the actual meaning and relationship between two sentences is more challenging.

For example:

**Premise:**
> A man is playing football in the park.

**Hypothesis 1:**
> A person is playing a sport outdoors.

**Prediction:** Entailment

**Hypothesis 2:**
> A man is sleeping inside his house.

**Prediction:** Contradiction

**Hypothesis 3:**
> The man is wearing a blue shirt.

**Prediction:** Neutral

The model must understand the context and semantic meaning of both sentences rather than simply checking whether they contain similar words.

The challenge becomes more difficult when the sentences are written in different languages.

---

## 🧠 Model Architecture

### XLM-RoBERTa (Cross-lingual Language Model - RoBERTa)

The main model used in this project is:

`xlm-roberta-base`

XLM-RoBERTa is a multilingual transformer model pretrained on text from 100 languages. It uses a transformer-based architecture to generate contextual representations of words and sentences.

It is suitable for multilingual NLP tasks because it can process text across different languages using a shared model.

### Why XLM-RoBERTa?

Traditional NLP techniques such as Bag of Words and TF-IDF mainly represent text based on word occurrence and frequency.

However, Natural Language Inference requires understanding:
- Sentence context.
- Word relationships.
- Semantic similarity.
- Negation and contradiction.
- Relationships between two complete sentences.
- Different linguistic structures across languages.

XLM-RoBERTa uses contextual representations to capture these relationships more effectively than basic frequency-based approaches.

### Model Workflow

The overall model pipeline is:

1. Input two sentences: premise and hypothesis.
2. Pass both sentences through the XLM-RoBERTa tokenizer.
3. Convert text into token IDs and attention masks.
4. Pass the tokenized sentence pair into the pretrained transformer.
5. Generate contextual representations.
6. Pass the representation through the classification head.
7. Generate scores for three classes.
8. Select the class with the highest prediction score.

The output is one of:

`0 = Entailment`

`1 = Neutral`

`2 = Contradiction`

---

## ⚙️ Project Workflow

### 1. Data Collection

The dataset is obtained from the Kaggle competition:

**Contradictory, My Dear Watson**

The project uses three main files:

- `train.csv` — Training dataset containing premise, hypothesis and labels.
- `test.csv` — Test dataset containing sentence pairs for prediction.
- `sample_submission.csv` — Template defining the required submission format.

The training data contains examples across multiple languages.

### 2. Exploratory Data Analysis (EDA)

Before training the model, Exploratory Data Analysis is performed to understand the dataset.

The following analyses are included:

**Dataset Structure**
- Number of rows and columns.
- Column names and data types.
- Dataset information.

**Missing Value Analysis**

Checks whether premise, hypothesis or other important fields contain missing values.

**Class Distribution**

Visualizes the distribution of the three target classes:
- Entailment
- Neutral
- Contradiction

This helps identify potential class imbalance.

**Language Distribution**

Analyzes the number of samples available for different languages.

**Duplicate Analysis**

Checks for:
- Exact duplicate rows.
- Duplicate premise-hypothesis pairs.

This helps identify possible data duplication and potential validation leakage.

**Sentence Length Analysis**

Studies the word-count distribution of premises and hypotheses across languages.

This analysis helps understand sentence lengths and informs the choice of maximum token sequence length.

### 3. Data Preprocessing

The training dataset is divided into two subsets:

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Validation | 20% |

The split uses:

- `random_state = 42`
- `stratify = train_df['label']`

Stratification helps maintain similar class proportions in both subsets.

The dataset is then converted into Hugging Face Dataset objects for efficient preprocessing and model training.

### 4. Text Tokenization

The project uses the XLM-RoBERTa tokenizer.

Both sentences are passed together:

```python
tokenizer(
    examples['premise'],
    examples['hypothesis'],
    truncation=True,
    max_length=128,
    padding='max_length'
)
```

The tokenizer converts natural language into numerical token IDs that can be processed by the transformer.

**Important parameters:**

- `truncation=True`: Truncates sequences that exceed the maximum length.
- `max_length=128`: Sets the maximum combined sequence length.
- `padding='max_length'`: Pads shorter sequences to the specified length.

The tokenizer also generates attention masks, which help the model distinguish actual tokens from padding tokens.

After tokenization, the label column is renamed to `labels`, and the original text columns are removed from the tokenized training and validation datasets.

---

## 🚀 5. Model Training and Fine-Tuning

The pretrained XLM-RoBERTa model is loaded using Hugging Face Transformers.

```python
model = AutoModelForSequenceClassification.from_pretrained(
    "xlm-roberta-base",
    num_labels=3
)
```

The model is configured for three-class sequence classification.

Fine-tuning means taking an already pretrained language model and training it further on the specific Natural Language Inference task.

During training, the model learns to distinguish entailment, neutral and contradiction relationships from the labeled examples.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Model | XLM-RoBERTa-base |
| Learning Rate | 2e-5 |
| Training Batch Size | 8 |
| Evaluation Batch Size | 8 |
| Epochs | 3 |
| Weight Decay | 0.01 |
| Maximum Token Length | 128 |
| Number of Classes | 3 |
| Evaluation Strategy | Every Epoch |
| Checkpoint Selection | Best Validation Accuracy |

### Training Process

The Hugging Face `Trainer` API is used to manage the training process.

The training pipeline includes:

1. Loading the pretrained model.
2. Defining training hyperparameters.
3. Passing the tokenized training dataset.
4. Passing the validation dataset.
5. Calculating validation accuracy.
6. Evaluating the model after each epoch.
7. Saving model checkpoints.
8. Loading the best checkpoint based on validation accuracy.

The model is trained using PyTorch with GPU acceleration when available.

---

## 📊 6. Model Evaluation

After fine-tuning, the model is evaluated on the validation dataset.

The project uses the following evaluation metrics:

### Accuracy

Measures the percentage of predictions that are correct.

### Precision

Measures how many predictions made for a particular class were actually correct.

### Recall

Measures how many actual examples of a particular class were correctly identified.

### F1-Score

The harmonic mean of precision and recall. It provides a balance between the two metrics.

### Classification Report

The project generates a classification report for:

- Entailment
- Neutral
- Contradiction

This helps understand how well the model performs on each individual class.

### Training vs Validation Accuracy

The project also compares training accuracy and validation accuracy.

This comparison helps identify possible overfitting.

A large difference between training and validation performance may indicate that the model is memorizing training examples rather than generalizing effectively.

### Prediction Visualization

A bar chart is generated to compare:

- Correct validation predictions.
- Incorrect validation predictions.

This provides a simple visual representation of model performance.

---

## 🔮 7. Test Prediction and Submission Generation

After evaluating the model, the trained model is used to predict labels for the competition test dataset.

The process involves:

1. Loading `test.csv`.
2. Extracting premise and hypothesis columns.
3. Tokenizing the sentence pairs using the same tokenizer.
4. Passing the tokenized data through the trained model.
5. Extracting prediction logits.
6. Selecting the class with the highest score using `argmax`.
7. Inserting the predicted labels into `sample_submission.csv`.

The final submission file is saved as:

```text
submission.csv
```

This file follows the competition's required submission structure and can be uploaded to Kaggle for evaluation.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained transformer model and fine-tuning |
| XLM-RoBERTa | Multilingual language model |
| Hugging Face Datasets | Dataset preprocessing |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Data splitting and evaluation metrics |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Kaggle | Competition dataset and evaluation |
| Google Colab / Kaggle Notebooks | Model development and training |

---

## 📁 Project Structure

```text
contradictory-my-dear-watson/
│
├── README.md
│
├── notebook/
│   └── contradictory_my_dear_watson.ipynb
│
├── outputs/
│   └── submission.csv
│
├── requirements.txt
│
└── .gitignore
```

*The directory structure above is a suggested GitHub organization for the project.*

---

## 💡 Key Learning Outcomes

Through this project, I explored and implemented:

- Natural Language Processing.
- Natural Language Inference.
- Multilingual text classification.
- Exploratory Data Analysis.
- Text preprocessing and tokenization.
- Transformer-based architectures.
- Contextual language representations.
- Transfer learning and fine-tuning.
- Hugging Face Transformers and Datasets.
- PyTorch model training.
- Model evaluation and performance analysis.
- Kaggle competition submission workflow.

---

## 🔬 Future Improvements

Some possible improvements to explore:

1. Experiment with larger multilingual transformer models.
2. Compare different maximum sequence lengths, such as 128 and 256.
3. Implement dynamic padding to reduce unnecessary computation.
4. Track macro F1-score alongside accuracy.
5. Perform language-wise performance analysis.
6. Tune learning rate, batch size and training epochs.
7. Use a confusion matrix to identify frequently confused classes.
8. Experiment with different multilingual pretrained models.

---

## 🏁 Conclusion

This project demonstrates the application of multilingual transformer-based deep learning to Natural Language Inference.

By fine-tuning XLM-RoBERTa, the system learns to identify whether a hypothesis is entailed by, neutral toward, or contradicts a given premise.

The project brings together the complete NLP development pipeline, from data exploration and preprocessing to transformer fine-tuning, evaluation and Kaggle submission generation.

It also provides practical experience with transfer learning, multilingual NLP and modern transformer architectures.

---

## 👨‍💻 Author

**Aryan Deo**

B.Tech Computer Science and Engineering

GitHub: [Add your GitHub profile link]

---

**Project Category:** Natural Language Processing | Deep Learning | Multilingual NLP  
**Competition:** Kaggle — Contradictory, My Dear Watson  
**Model:** XLM-RoBERTa-base  
**Framework:** PyTorch and Hugging Face Transformers

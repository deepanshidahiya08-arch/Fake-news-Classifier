# Fake News Classifier

A machine learning project that classifies news articles as fake or real using deep learning techniques with LSTM (Long Short-Term Memory) neural networks.

## 📋 Overview

This project builds a classifier to detect fake news by analyzing article content, titles, and metadata. The model uses natural language processing (NLP) and deep learning to understand text patterns associated with fake and legitimate news sources.

## 📁 Project Structure

```
fake_news_classifier/
├── FAKE_NEWS_CLASSIFIER.ipynb    # Main Jupyter notebook with complete pipeline
├── fake_news.csv                 # Dataset containing news articles
└── README.md                      # This file
```

## 📊 Dataset

**File:** `fake_news.csv`

The dataset contains the following columns:
- **id**: Unique identifier for each article
- **title**: Title of the news article
- **author**: Author of the article
- **text**: Full text content of the article
- **label**: Classification label (0 = Real, 1 = Fake)

## 🛠️ Technologies & Libraries

- **Python 3.x**
- **TensorFlow/Keras** - Deep learning framework
- **Pandas** - Data manipulation and analysis
- **NLTK** - Natural Language Toolkit for text preprocessing
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning utilities

## 🔄 Pipeline Overview

The project follows this workflow:

### 1. **Data Loading & Exploration**
   - Load the CSV dataset using Pandas
   - Check dataset shape and missing values
   - Perform data cleaning by removing null values

### 2. **Feature Engineering**
   - Separate independent features (X) from the target label (Y)
   - X includes: title, author, and text columns
   - Y is the binary label (fake/real)

### 3. **Text Preprocessing**
   - Remove special characters and non-alphabetic content using regex
   - Convert text to lowercase
   - Remove stopwords using NLTK
   - Apply Porter Stemmer for stemming

### 4. **Text Representation**
   - One-hot encoding of text documents
   - Vocabulary size: 5000 words
   - Padding sequences to uniform length

### 5. **Model Architecture**
   - **Embedding Layer**: Converts text to dense vector representations
   - **LSTM Layer**: Captures sequential patterns in the text
   - **Dense Layer**: Fully connected output layer
   - **Activation**: Sigmoid for binary classification

### 6. **Model Training & Evaluation**
   - Train the model on the preprocessed data
   - Evaluate performance on test set
   - Generate classification metrics and confusion matrix

## 🚀 How to Use

### Prerequisites
```bash
pip install pandas tensorflow nltk numpy scikit-learn
```

### Running the Project

1. **Open the Jupyter Notebook:**
   ```bash
   jupyter notebook FAKE_NEWS_CLASSIFIER.ipynb
   ```

2. **Execute the cells sequentially:**
   - Cell 1-2: Import libraries and check environment
   - Cell 3-8: Load and explore data
   - Cell 9-16: Prepare features and targets
   - Cell 17-26: Import TensorFlow components
   - Cell 27+: Preprocess text data
   - Final cells: Build, train, and evaluate the model

## 📈 Key Features

✅ Automated text cleaning pipeline  
✅ NLTK-based stopword removal  
✅ Porter Stemmer for word normalization  
✅ One-hot encoding for text representation  
✅ LSTM neural network for sequence modeling  
✅ Binary classification (Fake vs Real)  

## 📊 Expected Output

The model generates:
- Classification accuracy scores
- Confusion matrix visualization
- Performance metrics (Precision, Recall, F1-Score)
- Model predictions on test data

## 🔍 Model Performance

Performance metrics will be displayed after training:
- **Accuracy**: Overall correctness of predictions
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positive cases
- **F1-Score**: Harmonic mean of precision and recall

## 🛠️ Customization

You can modify the following parameters:

- **Vocabulary Size**: Change `voc_size` (currently 5000)
- **LSTM Units**: Adjust hidden layer dimensions
- **Batch Size & Epochs**: Modify training parameters
- **Learning Rate**: Adjust optimizer settings
- **Maximum Sequence Length**: Change padding length

## 📝 Notes

- The project removes all rows with missing values to ensure data quality
- Text preprocessing includes removal of punctuation, numbers, and special characters
- Stopwords are removed to focus on meaningful content
- LSTM layers help capture temporal dependencies in the text sequence

## 🤝 Contributing

Feel free to enhance this project by:
- Improving text preprocessing techniques
- Experimenting with different neural network architectures
- Adding more evaluation metrics
- Implementing cross-validation
- Deploying the model as a web service

## 📄 License

This project is open source and available for educational purposes.

---

**Last Updated:** May 2026

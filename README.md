## Topic Modeling and Sentiment Analysis in Financial Text
    
### CONTENTS OF THIS REPO:

```
i220985_AhmedMurtaza_A3.zip/
│
├── topicModelling.ipynb                          # Main Jupyter notebook with all code
│
├── data/
│   ├── Sentences_66Agree.txt                   
│   ├── Sentences_75Agree.txt                         
│   └── Sentences_AllAgree.txt
│
├── results/
│   ├── sentiment_predictions.csv              # All model predictions on test set
│   ├── experiment_summary.json                # Summary of all experiments
│   ├── train_embeddings.npy                   # Sentence embeddings for RAG
│   ├── faiss_index.bin                        # FAISS vector index
│   └── complete_performance_overview.png      # Comprehensive visualization
│
├── models/
│   └── finbert_finetuned/                     # Fine-tuned model (if applicable)
│       └── best_model/                        # Best checkpoint from training
│
├── report.pdf                                  # Formal report (4-8 pages)
│
└── README.md                                 
```

### SYSTEM REQUIREMENTS:
- Python 3.8 or higher
- CUDA-capable GPU (recommended but not required)
- At least 8GB RAM (16GB recommended)
- ~10GB disk space for models and data


### DEPENDENCIES:
Core Libraries:
- torch>=2.0.0
- transformers>=4.30.0
- sentence-transformers>=2.2.0
- faiss-cpu>=1.7.0 (or faiss-gpu if using GPU)
- gensim>=4.3.0
- scikit-learn>=1.2.0
- pandas>=1.5.0
- numpy>=1.23.0
- matplotlib>=3.6.0
- seaborn>=0.12.0
- nltk>=3.8.0

All dependencies are listed in notebooks/requirements.txt


### INSTALLATION INSTRUCTIONS:

1. Extract the ZIP file:
   unzip i220985_AhmedMurtaza_A3.zip
   cd i220985_AhmedMurtaza_A3
2. Create a virtual environment (recommended):
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
3. Install dependencies:
   pip install -r notebooks/requirements.txt
4. Download NLTK data (first time only):
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
5. Place dataset files in the data/ folder:
   - Sentences_50Agree.txt
   - Sentences_66Agree.txt
   - Sentences_75Agree.txt
   - Sentences_AllAgree.txt
   - README.txt


### RUNNING THE NOTEBOOKS:

#### OPTION 1: Jupyter Notebook
1. Launch Jupyter:
   jupyter notebook
2. Open: notebooks/i220985.ipynb
3. Run cells sequentially from top to bottom (Cell → Run All)
4. Expected runtime: 
   - Without fine-tuning: ~20-30 minutes (CPU), ~10-15 minutes (GPU)
   Note: Fine-tuning was not required as FinBERT achieved 95.51% accuracy


#### OPTION 2: Google Colab
1. Upload the notebook to Google Colab
2. Upload dataset files to Colab or mount Google Drive:
   from google.colab import drive
   drive.mount('/content/drive')
3. Update the data path in Cell 3:
   data_path = '/content/drive/MyDrive/data/Sentences_75Agree.txt'
4. Run all cells


### NOTEBOOK STRUCTURE:
The notebook is organized into 31 cells grouped as follows:

Cells 1-2:   Installation and imports
Cells 3-4:   Data loading and EDA
Cell 5:      Text preprocessing
Cells 6-9:   LDA topic modeling
Cell 10:     Data preparation for sentiment analysis

Cells 11-12: FinBERT implementation and evaluation
Cells 13-16: Gemma LLM implementation and evaluation
Cells 17-24: RAG system implementation and evaluation

Cells 25-27: Fine-tuning decision and implementation (if needed)
Cells 28-30: Error analysis and results export
Cell 31:     Final visualization


### IMPORTANT NOTES:

1. RANDOM SEEDS: All random seeds are set to 42 for reproducibility
2. DATASET FILE: The notebook uses 'Sentences_75Agree.txt' by default.
   To change this, modify the data_path variable in Cell 3.
3. GPU USAGE: The code automatically detects and uses GPU if available.
   For CPU-only execution, models will run slower but work correctly.
4. FINE-TUNING: The notebook automatically determines if fine-tuning is
   required based on the 90% accuracy threshold. If any model achieves
   ≥90% accuracy, fine-tuning is skipped.
5. MODEL DOWNLOADS: On first run, the following models will be downloaded:
   - ProsusAI/finbert (~500MB)
   - google/gemma-2-2b-it (~5GB)
   - sentence-transformers/all-MiniLM-L6-v2 (~80MB)
   Ensure you have sufficient disk space and internet bandwidth.
6. MEMORY REQUIREMENTS:
   - Minimum: 8GB RAM
   - Recommended: 16GB RAM
   - GPU memory: 6GB+ recommended for Gemma model


### REPRODUCING RESULTS:

To reproduce the exact results reported in the PDF:

1. Use the same dataset file: Sentences_75Agree.txt
2. Ensure random seed is set to 42 (already configured)
3. Run all notebook cells sequentially without modifications
4. Results should match within ±1% due to floating-point variations
5. Check these key metrics after completion:
   - Best LDA coherence score: ~0.45-0.55 (varies by topic number)
   - FinBERT accuracy: 95.51%
   - Gemma accuracy: 62.08%
   - RAG accuracy: 82.05%
   - Fine-tuned accuracy: Not applicable (FinBERT exceeded 90% threshold)


### OUTPUT FILES:

After running the notebook, the following files are generated:

1. sentiment_predictions.csv
   - Contains all predictions from all models
   - Columns: sentence, true_label, true_sentiment, finbert_pred, 
     llm_pred, rag_pred, topic, [finetuned_pred if applicable]

2. train_embeddings.npy
   - Sentence embeddings for the training set (384-dimensional vectors)
   - Used by the RAG system for retrieval

3. faiss_index.bin
   - FAISS vector index for efficient similarity search
   - Required for RAG predictions

4. experiment_summary.json
   - JSON file with all experimental results
   - Dataset statistics, model performance, topic modeling results

5. complete_performance_overview.png
   - Comprehensive visualization of all results
   - Includes accuracy comparison, confusion matrices, and more

6. finbert_finetuned/best_model/ (NOT INCLUDED)
   - Fine-tuning was not required as FinBERT achieved 95.51% accuracy
   - This exceeds the 90% threshold specified in assignment requirements

### EXPECTED OUTPUTS:

When you run the notebook successfully, you should see:

1. Dataset loaded with 2264 samples (using Sentences_75Agree.txt)

2. LDA topics with coherence scores between 0.45-0.55

3. FinBERT accuracy: 95.51% (exceeds 90% threshold)

4. Gemma accuracy: 62.08% (struggles without financial domain knowledge)

5. RAG accuracy: 82.05% (significant improvement over standalone Gemma)

6. Fine-tuning: Not triggered (FinBERT already exceeds 90%)

7. Multiple visualizations including:
   - Sentiment distribution charts
   - Confusion matrices for each model
   - Topic distribution plots
   - Performance comparison charts

### EVALUATION CELLS:

The following cells contain evaluation code that instructors may re-run:

- Cell 12: FinBERT evaluation (Accuracy: 95.51%)
- Cell 15: Gemma LLM evaluation (Accuracy: 62.08%)
- Cell 23: RAG evaluation (Accuracy: 82.05%)
- Cell 27: Fine-tuned model evaluation (Not applicable - threshold exceeded)

All evaluation cells print metrics and display confusion matrices.

### VERSION INFORMATION:
-------------------
Notebook Version: 1.0
Last Updated: November 23, 2025
Python Version: 3.10+
PyTorch Version: 2.0+
Transformers Version: 4.30+
CUDA Version: 11.8+ or CPU

### MODIFICATIONS FOR DIFFERENT DATASETS:

To use a different agreement level dataset:

1. Change line in Cell 3:
   data_path = './data/Sentences_50Agree.txt'  # or 66, 75, AllAgree

2. Re-run all cells from Cell 3 onwards

Note: Different agreement levels will have different sample sizes and
class distributions, which may affect model performance.
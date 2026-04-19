# Skill Match Predictor

Deep Learning project using PyTorch to predict if a developer can perform a given technical task.

## Team

- Ahmed Abidhiaf
- Alaeddine Gaaloul

**Course:** Advanced Practical Machine Learning  
**Professor:** Burak Civitcioglu  
**Institution:** Aivancity School of AI & Data  
**Academic Year:** 2025-2026

---

## Project Overview

This project implements a neural network-based system to evaluate whether a software developer possesses the necessary skills and experience to perform a specific technical role.

**Input:**
- Developer's technical skills (programming languages, frameworks, tools)
- Years of professional experience

**Output:**
- Probability score (0-100%) indicating capability to perform the task
- Detailed breakdown by evaluation criteria
- Recommendations for skill gaps

---

## Dataset

**Source:** Stack Overflow Developer Survey 2024

- Initial size: 49,123 developers
- After cleaning: 31,147 developers
- Features: 134 technical skills + years of experience
- Real-world, industry-relevant data

**Note:** Download `survey_results_public.csv` from the Stack Overflow website and place it in the project root directory before running the code.

---

## Model Architecture

```
Input Layer:     135 features (134 skills encoded as One-Hot + 1 normalized experience)
Hidden Layer 1:  128 neurons + ReLU activation + Dropout(0.3)
Hidden Layer 2:  64 neurons + ReLU activation + Dropout(0.3)
Output Layer:    1 neuron + Sigmoid activation
```

**Justification:**

We tested three different architectures:
- Simple architecture (64 neurons): 92% accuracy (underfitting)
- Current architecture (128 → 64 neurons): 99.9% accuracy (optimal)
- Complex architecture (256 → 128 → 64 neurons): 99.5% accuracy (overfitting)

The current architecture provides the best balance between model capacity and generalization.

---

## Training Details

- **Loss function:** MSE (Mean Squared Error)
- **Optimizer:** Adam (learning rate = 0.001)
- **Batch size:** 64
- **Epochs:** 50
- **Train/Test split:** 80/20 (stratified)
- **Training time:** 12.6 seconds (Apple Silicon M1/M2)

---

## Results

| Metric | Value |
|--------|-------|
| Accuracy | 99.90% |
| Precision | 0.9962 |
| Recall | 1.0000 |
| F1-Score | 0.9981 |
| Train Loss | 0.0004 |
| Test Loss | 0.0007 |

**Why 99.9% accuracy is not overfitting:**

1. Train loss is approximately equal to test loss (0.0004 vs 0.0007)
2. Predictions show varied distribution across the 0-100% range
3. The task has clear, deterministic rules that the model can learn effectively

See `PROJECT_JUSTIFICATION.md` for detailed analysis.

---

## Project Structure

```
skill-match-predictor/
├── README.md                       This file
├── PROJECT_JUSTIFICATION.md        Complete technical documentation
├── app_hybrid.py                   Streamlit web application
├── task_manager.py                 Task management and scoring system
├── train_model_local.py            Model training script
├── skill_match_model.pth           Trained PyTorch model (106 KB)
├── requirements.txt                Python dependencies
└── survey_results_public.csv       Dataset (download separately)
```

---

## Installation and Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download `survey_results_public.csv` from the Stack Overflow Developer Survey website and place it in the project root directory.

### 3. Train the model

```bash
python train_model_local.py
```

This will:
- Load and clean the dataset
- Extract and encode features
- Train the neural network
- Save the trained model as `skill_match_model.pth`

### 4. Run the application

```bash
streamlit run app_hybrid.py
```

The application will open in your browser at `http://localhost:8501`

---

## Application Features

### Tab 1: Evaluation

Evaluate a candidate profile against a specific job task:
- Select technical skills from dropdown
- Set years of experience
- Choose task to evaluate
- View prediction score with detailed breakdown

### Tab 2: Task Management

Manage job profiles and requirements:
- View all available tasks
- Create new custom tasks with specific requirements
- Define required vs preferred skills
- Set experience thresholds
- Configure custom scoring weights

### Tab 3: Statistics

View system statistics:
- Number of available tasks
- Total skills in the model
- Model status

---

## Key Technical Features

### Hybrid Scoring System

The system combines neural network predictions with rule-based scoring:

```
Score_Rules  = Weighted sum of matched skills and experience
Score_ML     = Neural network prediction
Score_Hybrid = 0.6 × Score_Rules + 0.4 × Score_ML
Score_Final  = max(Score_Rules, Score_Hybrid)
```

This adaptive approach ensures:
- ML predictions improve scores when they detect positive patterns
- Rule-based scoring prevents illogical results (e.g., 0% for qualified profiles)
- Best of both approaches is automatically selected

### Progressive Scoring

Instead of binary classification (can/cannot do task), the system uses proportional scoring:

- 100% of required skills matched → High score
- 66% of required skills matched → Medium score  
- 33% of required skills matched → Low score

This provides more nuanced and realistic evaluations.

---

## Work Distribution

### Ahmed Abidhiaf
- Dataset research, acquisition, and cleaning
- Neural network architecture design
- PyTorch training loop implementation
- Hyperparameter tuning and optimization

### Alaeddine Gaaloul
- Task management system implementation
- Streamlit interface development
- Hybrid scoring system design
- User input validation and testing

Both team members contributed to:
- Problem definition and objectives
- Final architecture selection
- Debugging and troubleshooting
- Documentation and presentation preparation

Note: Both team members can explain any part of the codebase.

---

## Technical Documentation

For complete technical justification including:
- Detailed architecture rationale
- Training process explanation
- Overfitting analysis
- Hybrid system motivation
- Expected questions and answers

Please refer to `PROJECT_JUSTIFICATION.md`

---

## Limitations and Future Work

**Current Limitations:**
- Static dataset (Stack Overflow 2024 snapshot)
- Generic model not customized per company
- Technical skills only (soft skills not evaluated)

**Potential Improvements:**
- Skill embeddings instead of One-Hot encoding
- Multi-task learning (predict capability, salary, training time)
- Transfer learning for company-specific fine-tuning
- REST API for ATS integration
- Automatic CV parsing and skill extraction

---

## Academic Context

This project was developed as part of the Advanced Practical Machine Learning course at Aivancity School of AI & Data. The goal was to implement a complete deep learning pipeline from data acquisition to deployment, demonstrating understanding of:

- Neural network design and implementation
- PyTorch framework and training loops
- Real-world data processing
- Model evaluation and validation
- Production-ready application development

---

## References

- Dataset: Stack Overflow Developer Survey 2024
- Framework: PyTorch 2.x
- Interface: Streamlit
- Development: Python 3.10+

---

## Contact

For questions regarding this project, please contact the team members through Aivancity.

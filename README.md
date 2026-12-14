# ♻️ RecycleVision - Garbage Image Classification Using Deep Learning

RecycleVision ek deep learning project hai jo kachre ki image dekhkar batata hai ki wo kis category ka hai:
**cardboard, glass, metal, paper, plastic, trash**.
Ek Streamlit app mein image upload karke prediction dekh sakte hain.

## Use Cases
- Smart recycling bins
- Municipal waste management
- Educational tools for waste segregation
- Environmental analytics

## Dataset
- Garbage Classification (6 classes), Kaggle
- Total 2,527 images (80% training, 20% validation = 505 images)
- Classes: cardboard, glass, metal, paper, plastic, trash

## Project Structure
```
RecycleVision/
├── eda.py             # Exploratory Data Analysis
├── train.py           # Preprocessing + model training
├── evaluate.py        # Evaluation + best model selection
├── app.py             # Streamlit app
├── outputs/           # Graphs, confusion matrices, comparison table
└── models/
    ├── best_model.keras
    └── class_names.json
```

## Step-by-Step Approach

### 1. EDA (`eda.py`)
- Har class mein images ki count (bar chart)
- Har class ki sample image
- Color (RGB) distribution
- Observation: `trash` class mein images bahut kam hain (class imbalance)

### 2. Preprocessing (`train.py`)
- Images ko 224x224 size mein resize kiya
- Pixel values normalize kiye
- Data augmentation: random flip, rotation, zoom
- Class imbalance ke liye class weights use kiye

### 3. Model Development (`train.py`)
- **Baseline CNN:** 3 convolution layers + dense layers
- **MobileNetV2:** transfer learning (base layers frozen, custom dense layers added)
- **EfficientNetB0:** transfer learning (base layers frozen, custom dense layers added)

### 4. Evaluation (`evaluate.py`)
Metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Baseline CNN | 0.5663 | 0.6006 | 0.5663 | 0.5575 |
| MobileNetV2 | 0.8475 | 0.8509 | 0.8475 | 0.8471 |
| **EfficientNetB0** | **0.8713** | **0.8743** | **0.8713** | **0.8712** |

Confusion matrices `outputs/` folder mein saved hain.

### 5. Best Model
**EfficientNetB0** ka F1-Score sabse zyada (0.871) raha, isliye isko `models/best_model.keras` ke naam se save kiya aur app mein use kiya.

### 6. Streamlit App (`app.py`)
- Image upload karo
- Predicted category aur confidence score dikhta hai
- Top-3 predictions dikhte hain

## Limitations
- `trash` class mein images kam hain, isliye uska F1-Score (0.79) baaki classes se kam hai
- Dataset chhota hai (2,527 images), aur images real-world waste se alag ho sakti hain

## Future Improvements
- Zyada images wala dataset use karna (12 ya 10 classes)
- Fine-tuning (base model ke kuch layers unfreeze karna)
- Streamlit Cloud pe deploy karna

## How to Run

1. Python 3.12 install karo (TensorFlow ke liye)
2. Libraries install karo:
```
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn pillow streamlit
```
3. App chalao:
```
streamlit run app.py
```
Browser mein `http://localhost:8501` khulega.

## Tech Stack
Python, TensorFlow, Keras, Scikit-learn, Matplotlib, Seaborn, Streamlit
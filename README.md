# 🔢 Handwritten Digit Recognition Using CNN

MNIST dataset par train kiya gaya **Convolutional Neural Network (CNN)** jo haath se likhe digits (0-9) pehchanta hai.
Saath mein ek modern **Streamlit dashboard** hai: image upload, confidence %, prediction history, accuracy/loss charts, confusion matrix aur reset.

## ✨ Features
- TensorFlow/Keras CNN (Conv + BatchNorm + MaxPool + Dropout) with data augmentation
- Training ke baad accuracy, loss, confusion matrix, classification report, training graphs auto-generate
- Streamlit app: sidebar navigation, image upload, predicted digit, confidence %, probability chart
- Smart preprocessing: white background auto-invert, crop, 20px resize, center of mass centering (MNIST style)
- Prediction history (CSV download), Reset button
- Windows + VS Code ready (`.vscode/` settings aur launch configs included)

## 📁 Folder Structure
```
digit_recognition_cnn/
├── app.py                  # Streamlit dashboard
├── train_model.py          # CNN training + evaluation
├── requirements.txt
├── README.md
├── .gitignore
├── model/                  # trained model (digit_cnn.keras), metrics.json, training_history.csv
├── utils/
│   ├── __init__.py         # paths + constants
│   └── preprocessing.py    # MNIST loader + image preprocessing + predict
├── evaluation/
│   ├── __init__.py
│   └── evaluate.py         # confusion matrix, graphs, metrics
├── assets/                 # generated graphs + sample_digits/ test images
├── tests/test_project.py   # smoke tests (TensorFlow ke bina chalte hain)
├── docs/                   # VS Code guide, college explanation, viva Q&A, GitHub guide
└── .vscode/                # interpreter + run configs
```

## 🚀 Quick Start (Windows + VS Code + PowerShell)
**Python 3.11 ya 3.12 install hona chahiye** (TensorFlow ke liye safe).

```powershell
# 1. Project folder mein jao (apna path likho)
cd C:\Users\<YourName>\Desktop\digit_recognition_cnn

# 2. Virtual environment banao
py -3.12 -m venv .venv      # 3.11 ho to: py -3.11 -m venv .venv

# 3. Activate karo
.\.venv\Scripts\Activate.ps1

# 4. Dependencies install karo
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Model train karo (quick test: 5 epochs)
python train_model.py --epochs 5

# 6. App chalao
streamlit run app.py
```
Browser mein `http://localhost:8501` khulega.

Detailed beginner guide: [`docs/VSCODE_SETUP.md`](docs/VSCODE_SETUP.md)

## 🧪 Tests
```powershell
python tests/test_project.py
```

## 🧠 Model Architecture
| Layer | Detail |
|---|---|
| Input | 28 x 28 x 1 |
| Augmentation | RandomRotation, RandomTranslation, RandomZoom (sirf training mein) |
| Block 1 | Conv2D(32) -> BatchNorm -> Conv2D(32) -> MaxPool -> Dropout(0.25) |
| Block 2 | Conv2D(64) -> BatchNorm -> Conv2D(64) -> MaxPool -> Dropout(0.25) |
| Classifier | Flatten -> Dense(128, ReLU) -> Dropout(0.5) -> Dense(10, Softmax) |
| Optimizer / Loss | Adam (lr=1e-3) / sparse categorical crossentropy |

## 📊 Results
Training ke baad `model/metrics.json` aur `assets/` mein aapke apne run ke asli numbers aur graphs save hote hain
(`training_curves.png`, `confusion_matrix.png`, `misclassified_examples.png`).
Is table mein apna result bharo:

| Metric | Value |
|---|---|
| Test Accuracy | (train karne ke baad bharo) |
| Test Loss | (train karne ke baad bharo) |

## 🛠️ Troubleshooting (short)
| Error | Solution |
|---|---|
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` phir venv dobara activate |
| `No matching distribution found for tensorflow` | Python version galat (3.13+ ya 32-bit). Python 3.11/3.12 (64-bit) install karo |
| `ModuleNotFoundError: No module named 'tensorflow'` | venv activate nahi hai ya install nahi hua: `pip install -r requirements.txt` |
| `streamlit is not recognized` | `python -m streamlit run app.py` |
| App mein "Model nahi mila" | `python train_model.py` chalao, phir browser refresh |

Poori list: `docs/VSCODE_SETUP.md`.

## 📚 Docs
- [VS Code setup guide](docs/VSCODE_SETUP.md)
- [College project explanation](docs/COLLEGE_PROJECT_EXPLANATION.md)
- [Viva questions & answers](docs/VIVA_QA.md)
- [GitHub upload guide](docs/GITHUB_UPLOAD.md)

## 📄 License
Educational / college project use ke liye free.

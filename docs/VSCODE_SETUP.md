# VS Code Setup Guide (Windows, bilkul beginner ke liye)

> Har step ke baad dekho ki output sahi aaya ya nahi. Error aaye to neeche Troubleshooting dekho.

## Step 1: Python check karo
PowerShell kholo (Start -> "PowerShell") aur chalao:
```powershell
py --list
```
List mein **3.11** ya **3.12** dikhna chahiye. Nahi hai to https://www.python.org/downloads/ se 3.12 (64-bit) install karo
aur installer mein **"Add python.exe to PATH"** tick karo.

## Step 2: VS Code extensions
VS Code -> Extensions (Ctrl+Shift+X) -> install karo: **Python** (Microsoft) aur **Pylance**.

## Step 3: Project folder kholo
ZIP ko extract karo (e.g. Desktop par). VS Code mein: **File -> Open Folder -> digit_recognition_cnn**.
Terminal kholo: **Terminal -> New Terminal** (Ctrl + `). Neeche PowerShell dikhega.

Check karo ki sahi folder mein ho:
```powershell
pwd
dir
```
`app.py` aur `train_model.py` dikhne chahiye.

## Step 4: Virtual environment banao
```powershell
py -3.12 -m venv .venv
```
(Python 3.11 ho to `py -3.11 -m venv .venv`). Phir activate:
```powershell
.\.venv\Scripts\Activate.ps1
```
Prompt ke aage `(.venv)` dikhna chahiye.

## Step 5: Python interpreter select karo (VS Code)
1. `Ctrl + Shift + P`
2. Type karo: **Python: Select Interpreter**
3. Wo option chuno jisme **`.venv`** likha ho (`.\.venv\Scripts\python.exe`).

Neeche status bar mein `3.12.x ('.venv')` dikhna chahiye.

## Step 6: Dependencies install karo
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
TensorFlow bada hai (500MB+), 5-10 minute lag sakte hain.

Verify:
```powershell
python -c "import tensorflow as tf; print(tf.__version__)"
```

## Step 7: Tests chalao (optional but achhi aadat)
```powershell
python tests/test_project.py
```
Last line: `SAB TESTS PASS HO GAYE`.

## Step 8: Model train karo
Quick test (5 epochs):
```powershell
python train_model.py --epochs 5
```
Full training (default 15 epochs, early stopping ke saath):
```powershell
python train_model.py
```
Pehli baar MNIST automatically download hota hai (internet chahiye). Khatam hone par `model/digit_cnn.keras`,
`model/metrics.json` aur `assets/*.png` bante hain.

## Step 9: App chalao
```powershell
streamlit run app.py
```
Browser `http://localhost:8501` par khulega. Band karne ke liye terminal mein `Ctrl + C`.
Test ke liye `assets/sample_digits/` ki images upload karo.

## Run buttons (optional)
`Run and Debug` (Ctrl+Shift+D) mein 3 ready configs hain: Train model, Evaluate saved model, Run Streamlit app.

---
# Troubleshooting (common errors)

| Error / Problem | Reason | Fix |
|---|---|---|
| `py : The term 'py' is not recognized` | Python installed nahi / PATH nahi | Python reinstall karo, "Add to PATH" tick karo; ya `python` use karo |
| `...Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell policy | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` -> Y -> activate dobara |
| `ERROR: No matching distribution found for tensorflow` | Python 3.13+/32-bit/purana pip | Python 3.11 ya 3.12 (64-bit) se venv banao; `python -m pip install --upgrade pip` |
| `ModuleNotFoundError: No module named 'tensorflow'` | venv active nahi / install nahi hua | `.\.venv\Scripts\Activate.ps1` phir `pip install -r requirements.txt`; VS Code interpreter bhi `.venv` ho |
| `ModuleNotFoundError: No module named 'utils'` | Galat folder se chalaya | Project root mein jao (`cd` karke) jahan `app.py` hai |
| `'streamlit' is not recognized` | venv active nahi | Activate karo ya `python -m streamlit run app.py` |
| `Could not find a version that satisfies ...` (pip) | Internet / proxy | Internet check karo; college WiFi par hotspot try karo |
| MNIST download fail (`URLError`, SSL) | Internet / firewall | Internet on karo, phir `python train_model.py` dobara |
| `DLL load failed while importing _pywrap_tensorflow_internal` | Visual C++ runtime missing | "Microsoft Visual C++ Redistributable (x64)" install karo, PC restart |
| Windows "path too long" install error | Long paths off | Project ko `C:\dev\` jaisi chhoti path mein rakho / Windows long paths enable karo |
| Training bahut slow | CPU par chal raha hai | `--epochs 5` use karo; laptop plugged-in rakho |
| App mein "Model nahi mila" | Training nahi hui | `python train_model.py` chalao, browser refresh (F5) |
| Port 8501 busy | Purana app chal raha hai | `streamlit run app.py --server.port 8502` |
| Prediction galat aa rahi hai | Image saaf nahi | Mota stroke, ek digit, saaf background; background option manually chuno |
| `(.venv)` nahi dikhta VS Code terminal mein | Interpreter select nahi | Step 5 dobara; terminal band karke naya kholo |

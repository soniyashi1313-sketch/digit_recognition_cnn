# GitHub Par Project Upload Karne Ka Tarika

## Ek baar ka setup
1. https://git-scm.com/download/win se **Git** install karo.
2. https://github.com par account banao.
3. PowerShell mein apna naam/email set karo:
```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## GitHub par repository banao
GitHub -> **New repository** -> Name: `digit-recognition-cnn` -> Public -> **README / .gitignore add MAT karo** (humare paas already hain) -> Create.

## Project upload karo (VS Code terminal, project folder ke andar)
```powershell
git init
git add .
git commit -m "Initial commit: Handwritten Digit Recognition using CNN"
git branch -M main
git remote add origin https://github.com/<your-username>/digit-recognition-cnn.git
git push -u origin main
```
Push par browser login/Personal Access Token maang sakta hai - screen ke instruction follow karo.

## Check karo
- `.venv/` upload nahi hona chahiye (`.gitignore` ise rokta hai).
- `model/digit_cnn.keras` upload ho sakta hai (chhoti file hai) - project dekhne wale bina training ke app chala sakte hain.

## Baad mein changes push karna
```powershell
git add .
git commit -m "Describe your change"
git push
```

## Tips
- Repository ke README mein app ke screenshots add karo: app chalao, screenshot lo, `assets/screenshots/` mein rakho, README mein `![App](assets/screenshots/home.png)` likho.
- Repository description mein likho: "Handwritten digit recognition using CNN, TensorFlow & Streamlit".

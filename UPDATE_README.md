# UI Update Pack - Digit Recognition CNN

Yeh pack aapke EXISTING project par copy hota hai (naya project nahi).

## Files
| File | Kaam | Existing file replace? |
|---|---|---|
| app.py | Naya dashboard UI + working navigation | HAAN (pehle backup lo -> app_old.py) |
| assets/style.css | Saari custom CSS (dark gradient, cards) | Nayi |
| .streamlit/config.toml | Dark theme | Nayi |
| utils/model_utils.py | Model load, preprocessing, predict, metrics | Nayi (preprocessing.py ko touch nahi karti) |
| utils/ui_components.py | HTML cards | Nayi |
| utils/charts.py | Plotly graphs | Nayi |
| evaluation/generate_metrics.py | Optional: metrics pehle se bana lo | Nayi |

## Training graph ke liye (optional, 2 lines)
train_model.py me `model.fit(...)` ke baad add karo (variable ka naam `history` ho to):

    import json
    json.dump(history.history, open("model/history.json", "w"))

Phir train dobara chalao. Bina iske baaki sab chalega, bas Training Progress graph me "history file nahi mili" dikhega
(main fake graph nahi dikhata).

## Assumptions
- Model `model/` folder me .keras ya .h5 file hai (sabse latest wali use hoti hai).
- Model input MNIST jaisa /255 normalized hai (28x28).
- Accuracy / confusion matrix MNIST test set par real evaluate hote hain (pehli baar internet chahiye agar MNIST cached nahi hai).

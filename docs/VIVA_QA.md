# Viva Questions and Answers (Simple Hinglish)

### Basic
**1. Ye project kya karta hai?**
Haath se likhe digit (0-9) ki image leta hai aur CNN se predict karta hai ki wo kaunsa digit hai, confidence % ke saath.

**2. CNN ka full form aur kyun use kiya?**
Convolutional Neural Network. Image data mein pixels ke aaspaas ka pattern (edges, curves) important hota hai; CNN ye spatial features automatically seekhta hai, normal neural network se behtar.

**3. MNIST dataset kya hai?**
70,000 handwritten digit images (28x28 grayscale): 60,000 train aur 10,000 test, 10 classes.

**4. Normalization kyun (255 se divide)?**
Pixel values 0-1 mein aane se training tez aur stable hoti hai.

**5. Input shape (28, 28, 1) ka matlab?**
28 height, 28 width, 1 channel (grayscale). Colour image mein 3 channels hote.

### CNN concepts
**6. Convolution kya hai?**
Chhota filter (kernel, jaise 3x3) image par slide karta hai aur har jagah dot product nikalta hai, jisse feature map banta hai (edges, strokes).

**7. Pooling kyun?**
Feature map ka size kam karta hai, computation ghatata hai, aur chhote shifts ke prati model ko robust banata hai. Hum MaxPooling use karte hain.

**8. ReLU activation kya hai?**
f(x) = max(0, x). Fast hai aur vanishing gradient problem kam karta hai.

**9. Softmax kyun last layer mein?**
Ye 10 outputs ko probabilities mein badalta hai (sum = 1). Sabse badi probability = predicted digit, wahi confidence hai.

**10. Dropout kya karta hai?**
Training mein randomly kuch neurons band karta hai taaki model memorize na kare (overfitting kam ho).

**11. BatchNormalization ka kaam?**
Layer ke outputs ko normalize karta hai, training stable aur tez hoti hai.

**12. Flatten aur Dense layer?**
Flatten 2D features ko 1D vector banata hai; Dense layer us vector se final decision leti hai.

**13. Padding "same" ka matlab?**
Image ke charo taraf zeros lagana taaki convolution ke baad size same rahe.

### Training
**14. Loss function kaunsa aur kyun?**
Sparse categorical crossentropy: multi-class classification ke liye, aur labels integers (0-9) hain isliye "sparse" (one-hot ki zaroorat nahi).

**15. Optimizer Adam kyun?**
Adaptive learning rate deta hai, kam tuning mein achha chalta hai.

**16. Epoch, batch size, learning rate?**
Epoch = poore training data ka ek pass. Batch size = ek baar mein kitni images (128). Learning rate = weights update ka step size.

**17. Overfitting kya hai aur humne kaise roka?**
Model train data yaad kar leta hai, naye data par kharab chalta hai. Roka: Dropout, data augmentation, EarlyStopping, validation split.

**18. EarlyStopping aur ReduceLROnPlateau?**
EarlyStopping: validation accuracy 3 epoch tak na badhe to training roko aur best weights wapas lo. ReduceLROnPlateau: validation loss ruke to learning rate aadha kar do.

**19. Data augmentation kya hai?**
Training images ko halka rotate/shift/zoom karna, taaki model alag handwriting par bhi chale. Ye sirf training mein hota hai.

**20. Validation set aur test set mein fark?**
Validation: training ke dauran tuning/monitoring. Test: sabse last mein, model ne kabhi nahi dekha, final honest performance.

### Evaluation
**21. Confusion matrix kya hai?**
10x10 table: row = asli digit, column = predicted digit. Diagonal sahi predictions hain; baaki galtiyan (jaise 4 ko 9 bolna).

**22. Precision, Recall, F1?**
Precision = jitne "7" bole, unmein kitne sach mein 7. Recall = asli 7 mein se kitne pakde. F1 = dono ka balance.

**23. Sirf accuracy kaafi kyun nahi?**
Accuracy kaun si class mein galti ho rahi hai wo nahi batati; confusion matrix aur F1 se pata chalta hai.

### App aur preprocessing
**24. Uploaded image direct model ko kyun nahi dete?**
MNIST: black background + white digit + 20px box + centered. Normal photo mein ulta hota hai (white paper, black pen), size alag. Isliye invert, crop, resize, center karte hain.

**25. Auto-invert kaise decide hota hai?**
Image ke border pixels ka median dekhte hain; agar bright (>127) hai to background white maanke invert karte hain.

**26. Confidence percentage kya hai?**
Softmax ki sabse badi probability x 100.

**27. Streamlit kya hai?**
Python library jisse bina HTML/CSS/JS ke web app banta hai. Har interaction par script upar se dobara chalti hai, isliye `st.session_state` mein history rakhte hain.

**28. `st.cache_resource` kyun?**
Model ek baar load hota hai aur reuse hota hai; har click par dobara load nahi hota.

**29. Model kis format mein save hai?**
`.keras` format (architecture + weights + optimizer state ek file mein).

### Advanced / extra
**30. Is model ki limitations?**
Sirf single digit, MNIST style handwriting par best, bahut noisy ya alag style (printed fonts) par kam accuracy.

**31. Accuracy kaise badha sakte hain?**
Zyada augmentation, deeper network / ResNet, ensemble, hyperparameter tuning, real-world handwritten data se fine-tuning.

**32. Transfer learning yahan kyun zaroori nahi?**
MNIST chhota aur simple hai; scratch se CNN 99% ke aaspaas pahunch jata hai.

**33. Future scope?**
Multi-digit recognition, drawing canvas, EMNIST letters, TFLite mobile app, Grad-CAM explainability.

**34. MLP (simple neural network) se CNN behtar kyun?**
MLP image ko flat vector maanta hai aur pixel positions ka structure kho deta hai; CNN weight sharing se kam parameters mein spatial pattern seekhta hai.

**35. Parameters kitne hain?**
Training ke baad `model/metrics.json` (ya app ke Model Performance page) mein exact number milta hai; `model.summary()` bhi dikhata hai.

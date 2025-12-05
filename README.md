# Dog Breed Classification Using CNN Models 🐶

## 🔎 Project Overview  
This project implements an automated Dog-Breed Classification System using three powerful pre-trained Convolutional Neural Network (CNN) models: **AlexNet**, **VGG-16**, and **ResNet-18**. It takes any image as input and predicts whether it's a dog — and if yes, its breed — along with confidence scores and a consolidated final prediction.

---

## 🚀 Features  
- Classifies **any uploaded image** (not restricted to a fixed dataset).  
- Uses three pre-trained CNN models (AlexNet, VGG-16, ResNet-18) for robust prediction.  
- Outputs top-1 breed label + confidence % for each model.  
- Computes **agreement-based confidence score** across models to decide final breed prediction.  
- Simple, automated Python script (`predict_image.py`) — no manual labeling or dataset formatting required.  
- Compatible with Google Colab — easy to demo and share.  

---

## 🧰 Tech Stack & Libraries  
- **Python 3.8+**  
- **PyTorch & torchvision** — for neural network and pre-trained models  
- **Pillow** — for image loading and preprocessing  
- **torchvision.transforms** — for image resizing, normalization, cropping  
- **Google Colab** / local environment — for running inference  

---

## 📂 Folder Structure

/ (project root)
│ README.md
│ predict_image.py
│ imagenet1000_clsid_to_human.txt
│ /sample_images ← (optional) for test images
│ /screenshots ← (optional) for output images / results


---

## 🔧 How to Use (Single Image Prediction)  

1. Clone this repository:  
git clone https://github.com/Hardikkulshreshtha/Creating-our-own-image-classifier.git
cd Creating-our-own-image-classifier


2. Install dependencies (if using local environment):  
```bash
pip install torch torchvision pillow
Place any image you want to test (e.g. mydog.jpg) into the project folder or note its path.

Run the prediction script:


python predict_image.py
When prompted, enter the image path (e.g. mydog.jpg).

View the output:

---------------------------------------------------
Image: mydog.jpg
---------------------------------------------------
Model       | Prediction                | Confidence
---------------------------------------------------
AlexNet     | golden retriever          | 84.52%
VGG         | golden retriever          | 91.23%
ResNet      | golden retriever          | 93.07%
---------------------------------------------------
Agreement Score:       100.00%
Average Confidence:    89.61%
Overall Accuracy:      91.51%
---------------------------------------------------
Final Predicted Breed: golden retriever

📄 Prediction Logic Explained
Each model produces a top-1 prediction and its confidence (softmax).

Agreement Score: The percentage of models that agree on the same breed label.

Average Confidence: Mean of confidence scores across models.

Overall Accuracy Score: Weighted score combining agreement (40%) and confidence (60%) — used to judge reliability of prediction.

High agreement + high confidence → more reliable output.

✅ Benefits & Use Cases
Useful for pet adoption websites or animal shelters needing to identify breeds from photos.

Can be extended to mobile/web apps for dog breed recognition.

Demonstrates real-world use of pre-trained CNNs, image processing, and confidence-based ensemble logic — great for ML/AI portfolios and job applications.

🔭 Future Improvements
Add multi-dog detection — support images with more than one dog.

Fine-tune CNN models on a dedicated dog-breed dataset for better accuracy.

Wrap as a web app (Flask / Streamlit / FastAPI) so users can upload images via browser, get instant results.

Add batch-processing — classify multiple images at once.

Add visual output — draw bounding box and predicted label on the image.

👤 Author
Hardik Kulshreshtha
LinkedIn · GitHub · Email: hardik.kul123@gmail.com

📄 License
This project is released under the MIT License. Feel free to use, modify, and distribute as long as you provide proper credit to the author.


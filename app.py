import os
import torch
import torch.nn as nn
from PIL import Image
import io
import base64
from flask import Flask, render_template, request, jsonify
import torchvision.transforms as transforms
from model import CatsDogsCNN

app = Flask(__name__)

model = None
device = None
transform = None

def load_model():
    global model, device, transform
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = CatsDogsCNN(num_classes=2)
    model = model.to(device)
    
    checkpoint_path = 'checkpoints/best_model.pth'
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"Model loaded successfully! Best validation accuracy: {checkpoint['val_acc']:.2f}%")
    else:
        print("Model checkpoint not found!")
        print("Please download the trained model from:")
        print("https://drive.google.com/file/d/1ogagWCxNYvYQ2x5bag5i_XspfXbbaLi0/view?usp=sharing")
        print("Then create a 'checkpoints' folder and place 'best_model.pth' inside it.")
        return False
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return True

def predict_image(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert('RGB')
        
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        class_names = ['Cat', 'Dog']
        prediction = class_names[predicted_class]
        
        return {
            'prediction': prediction,
            'confidence': confidence * 100,
            'cat_probability': probabilities[0][0].item() * 100,
            'dog_probability': probabilities[0][1].item() * 100
        }
    
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file:
        try:
            image_bytes = file.read()
            result = predict_image(image_bytes)
            
            if result:
                image_base64 = base64.b64encode(image_bytes).decode('utf-8')
                result['image'] = image_base64
                return jsonify(result)
            else:
                return jsonify({'error': 'Failed to process image'})
                
        except Exception as e:
            return jsonify({'error': f'Error processing image: {str(e)}'})

if __name__ == '__main__':
    if load_model():
        print("Starting Flask app...")
        app.run(debug=True, host='0.0.0.0', port=8080)
    else:
        print("Failed to load model. Please ensure the model is downloaded and placed in the checkpoints folder.")
        print("Download link: https://drive.google.com/file/d/1ogagWCxNYvYQ2x5bag5i_XspfXbbaLi0/view?usp=sharing")

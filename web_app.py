import os
import sys
import base64
import io
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
import cv2
import json
import tempfile

# Add the current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the color grading processor from main_fixed
# We'll adapt it for web use
try:
    from main_fixed import VideoProcessor
except:
    # If import fails, we'll implement a simpler version
    pass

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'web_uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'mp4', 'mov', 'avi', 'mkv'}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_image(image_data, settings):
    """Process a single image with the given settings"""
    try:
        # Convert base64 to image
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        img_array = np.array(image, dtype=np.float32) / 255.0
        
        # Apply adjustments
        processed = img_array.copy()
        
        # Get settings
        exposure = settings.get('exposure', 0.0)
        contrast = settings.get('contrast', 1.0)
        saturation = settings.get('saturation', 1.0)
        temperature = settings.get('temperature', 6500)
        highlights = settings.get('highlights', 0.5)
        shadows = settings.get('shadows', 0.5)
        
        # Apply exposure
        processed = processed * (2 ** exposure)
        
        # Apply contrast
        mean = np.mean(processed, axis=(0, 1), keepdims=True)
        processed = np.clip(mean + (processed - mean) * contrast, 0, 1)
        
        # Apply saturation (using HSV)
        hsv = cv2.cvtColor((processed * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv = hsv.astype(np.float32) / 255.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 1)
        processed = cv2.cvtColor((hsv * 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
        processed = processed.astype(np.float32) / 255.0
        
        # Apply temperature
        temp_factor = (temperature - 6500) / 3500
        processed[:, :, 0] = np.clip(processed[:, :, 0] * (1 + temp_factor * 0.2), 0, 1)
        processed[:, :, 2] = np.clip(processed[:, :, 2] * (1 - temp_factor * 0.2), 0, 1)
        
        # Apply highlights
        highlight_mask = np.max(processed, axis=2) > 0.6
        highlight_adjust = (highlights - 0.5) * 0.8
        for c in range(3):
            processed[:, :, c] = np.where(highlight_mask, processed[:, :, c] * (1 + highlight_adjust), processed[:, :, c])
        
        # Apply shadows
        shadow_mask = np.max(processed, axis=2) < 0.4
        shadow_adjust = (shadows - 0.5) * 0.8
        for c in range(3):
            processed[:, :, c] = np.where(shadow_mask, processed[:, :, c] * (1 + shadow_adjust), processed[:, :, c])
        
        processed = np.clip(processed, 0, 1)
        
        # Convert back to image
        processed_uint8 = (processed * 255).astype(np.uint8)
        result_image = Image.fromarray(processed_uint8)
        
        # Convert to base64
        buffered = io.BytesIO()
        result_image.save(buffered, format="PNG")
        result_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return result_base64
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

def auto_grade_image(image_data):
    """Apply auto grading to an image"""
    try:
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        img_array = np.array(image, dtype=np.float32) / 255.0
        
        processed = img_array.copy()
        
        # Auto white balance
        avg = np.mean(processed, axis=(0, 1))
        wb = avg / np.mean(avg)
        processed = processed / wb
        processed = np.clip(processed, 0, 1)
        
        # Auto contrast
        for c in range(3):
            p_low = np.percentile(processed[:, :, c], 2)
            p_high = np.percentile(processed[:, :, c], 98)
            processed[:, :, c] = (processed[:, :, c] - p_low) / (p_high - p_low + 1e-6)
        processed = np.clip(processed, 0, 1)
        
        # Boost saturation
        hsv = cv2.cvtColor((processed * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv = hsv.astype(np.float32) / 255.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.2, 0, 1)
        processed = cv2.cvtColor((hsv * 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
        processed = processed.astype(np.float32) / 255.0
        
        processed = np.clip(processed, 0, 1)
        
        # Convert back to image
        processed_uint8 = (processed * 255).astype(np.uint8)
        result_image = Image.fromarray(processed_uint8)
        
        # Convert to base64
        buffered = io.BytesIO()
        result_image.save(buffered, format="PNG")
        result_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return result_base64
        
    except Exception as e:
        print(f"Error in auto grade: {e}")
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    try:
        data = request.json
        image_data = data.get('image')
        settings = data.get('settings', {})
        
        if not image_data:
            return jsonify({'error': 'No image provided'}), 400
        
        result = process_image(image_data, settings)
        
        if result:
            return jsonify({'success': True, 'image': result})
        else:
            return jsonify({'error': 'Failed to process image'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/auto_grade', methods=['POST'])
def auto_grade():
    try:
        data = request.json
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'No image provided'}), 400
        
        result = auto_grade_image(image_data)
        
        if result:
            return jsonify({'success': True, 'image': result})
        else:
            return jsonify({'error': 'Failed to auto grade'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save the file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Check if it's a video
        video_extensions = {'mp4', 'mov', 'avi', 'mkv'}
        is_video = filename.rsplit('.', 1)[1].lower() in video_extensions
        
        # For images, read and convert to base64
        if not is_video:
            with Image.open(filepath) as img:
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'image': img_base64,
                    'is_video': False
                })
        else:
            # For videos, just return the filename
            return jsonify({
                'success': True,
                'filename': filename,
                'is_video': True,
                'message': 'Video uploaded successfully. Processing videos in web version is limited.'
            })
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates folder
    os.makedirs('templates', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
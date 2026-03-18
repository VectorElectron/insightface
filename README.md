# InsightFace Vectron

A lightweight, operator-based face detection and recognition engine designed for cross-platform and cross-language deployment, based on the InsightFace model.

## Key Features

### 🚀 Full Operator-based Pipeline
InsightFace Vectron implements the entire face detection and recognition process through a series of specialized operators, each optimized for their specific task:

- **Resize Operator**: Efficiently resizes images for optimal processing
- **Detection Operator**: Performs face detection using SCRFD model
- **NMS (Non-Maximum Suppression) Operator**: Filters redundant detections
- **Alignment Operator**: Aligns faces for consistent recognition
- **Keypoint Operator**: Detects facial landmarks
- **Embedding Operator**: Extracts facial features for recognition
- **Distance Operator**: Computes similarity between facial embeddings
- **Compose Operator**: Integrates all operations into a unified pipeline

  > **Note**: Currently, only resizing, detection, and NMS are merged. For ultimate performance, you can further merge alignment and embedding into a single ONNX model, then compile it to TensorRT for even better performance.

This modular design allows for easy customization and optimization of each component.

### 🔄 Cross-Language & Edge Support
The ONNX-based architecture enables versatile deployment:

- **Multiple Languages**: Python (native support), C++, C#, Java, JavaScript, and more via ONNX runtime bindings
- **Edge Acceleration**: Supports TensorRT for NVIDIA devices and other edge acceleration frameworks
- **Cross-Platform**: Runs seamlessly on Windows, Linux, macOS, mobile devices, and edge devices

### 📦 Lightweight Design
- Minimal dependencies (only ONNX runtime and NumPy)
- Compact model files
- Efficient inference with ONNX runtime optimization

## Installation

### From PyPI
```bash
pip install insightface-vectron
```

### From Source
```bash
pip install -e .
```

### Package Location
After pip installation, the package is located at `site-packages/insightface_vectron/`.

### Model Files
The required model files are included in the package. Key files:
- `scrfd_500m_bnkps.onnx` (face detection model)
- `w600k_mbf.onnx` (face recognition model)
- `2d106det.onnx` (facial landmark detection model)
- Various operator models for preprocessing and postprocessing

## Python Usage

After installing the package, you can use InsightFace Vectron as follows:

```python
import numpy as np
from imageio.v2 import imread
from insightface_vectron import detect, align, keypoint, embedding

# Load an image
image = imread('path/to/your/image.jpg')

# Run face detection
boxes, scores, kps, batchs = detect(image, dial=1024, conf_thr=0.7, iou_thr=0.25, top_k=1024)

# Print detection results
print(f"Detected {len(boxes)} faces")
for i, (box, score) in enumerate(zip(boxes, scores)):
    print(f"Face {i+1}: Confidence = {score:.2f}, Bounding Box = {box}")

# Get facial landmarks
landmarks = keypoint(image, boxes)
print(f"Landmarks shape: {landmarks.shape}")

# Align faces
if len(kps) > 0:
    aligned_faces = align(image, kps)
    print(f"Aligned faces shape: {aligned_faces.shape}")

# Extract face embeddings
face_embeddings, aligned_faces = embedding(image, kps)
print(f"Embedding shape: {face_embeddings.shape}")

# Advanced usage: Face recognition example
if len(face_embeddings) > 1:
    # Calculate similarity between first two faces
    from insightface_vectron import net_dist
    similarity = net_dist.run(None, {
        'x1': face_embeddings[0:1].astype(np.float32),
        'x2': face_embeddings[1:2].astype(np.float32)
    })[0]
    print(f"Similarity between first two faces: {similarity[0, 0]:.4f}")
```

### Testing
You can run the built-in test to verify the installation:

```python
from insightface_vectron import test
test()
```

This will load test images, run face detection and recognition, and display the results with bounding boxes, landmarks, and similarity scores.

![Python Example](https://github.com/user-attachments/assets/61e39075-3866-49d5-8d7e-8c94cdaa19a7)

## Model Files

InsightFace Vectron provides a set of pre-trained models and necessary files for face detection and recognition. These files are included in the package and can also be downloaded separately if needed.

| File | Description | Download |
|------|-------------|----------|
| 2d106det.onnx | Facial landmark detection model | [Download](https://github.com/VectorElectron/insightface/releases/download/model/2d106det.onnx) |
| box_aligner.onnx | Face alignment based on bounding boxes | [Download](https://github.com/VectorElectron/insightface/releases/download/model/box_aligner.onnx) |
| dist_cosine.onnx | Cosine distance calculation for embeddings | [Download](https://github.com/VectorElectron/insightface/releases/download/model/dist_cosine.onnx) |
| face_aligner.onnx | Face alignment based on landmarks | [Download](https://github.com/VectorElectron/insightface/releases/download/model/face_aligner.onnx) |
| gdp.jpg | Sample image for testing | [Download](https://github.com/VectorElectron/insightface/releases/download/model/gdp.jpg) |
| index.html | Web interface for browser-based detection | [Download](https://github.com/VectorElectron/insightface/releases/download/model/index.html) |
| keypoint_inv.onnx | Inverse transformation for landmarks | [Download](https://github.com/VectorElectron/insightface/releases/download/model/keypoint_inv.onnx) |
| players.jpg | Sample image for testing | [Download](https://github.com/VectorElectron/insightface/releases/download/model/players.jpg) |
| scrfd_500m_bnkps.onnx | Main face detection model | [Download](https://github.com/VectorElectron/insightface/releases/download/model/scrfd_500m_bnkps.onnx) |
| scrfd_500m_one.onnx | Combined detection model | [Download](https://github.com/VectorElectron/insightface/releases/download/model/scrfd_500m_one.onnx) |
| scrfd_concat.onnx | Concatenation operator for detection results | [Download](https://github.com/VectorElectron/insightface/releases/download/model/scrfd_concat.onnx) |
| scrfd_nms.onnx | Non-Maximum Suppression operator | [Download](https://github.com/VectorElectron/insightface/releases/download/model/scrfd_nms.onnx) |
| scrfd_resize.onnx | Image resizing operator | [Download](https://github.com/VectorElectron/insightface/releases/download/model/scrfd_resize.onnx) |
| w600k_mbf.onnx | Face embedding model | [Download](https://github.com/VectorElectron/insightface/releases/download/model/w600k_mbf.onnx) |
| yaoming.jpg | Sample image for testing | [Download](https://github.com/VectorElectron/insightface/releases/download/model/yaoming.jpg) |

## JavaScript Usage

InsightFace Vectron supports pure frontend deployment using ONNX Runtime Web. For a complete implementation, please refer to `insightface_vectron/model/index.html`.

### Live Demo
Try the complete mobile-compatible pure frontend face detection and recognition experience at:
[https://vectorelectron.github.io/release/insightface/index.html](https://vectorelectron.github.io/release/insightface/index.html)

### Quick Start

```html
<!DOCTYPE html>
<html>
<head>
    <title>InsightFace Vectron JS Example</title>
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.0/dist/ort.min.js"></script>
</head>
<body>
    <input type="file" id="imageInput" accept="image/*">
    <button onclick="runDetection()">Run Face Detection</button>
    <div id="results"></div>

    <script>
        let session;

        // Initialize model (simplified)
        async function init() {
            const basePath = './model/'; // Path to model files
            
            // Load model
            const opt = { executionProviders: ['wasm'] };
            session = await ort.InferenceSession.create(basePath + 'scrfd_500m_one.onnx', opt);

            console.log('Model loaded successfully');
        }

        // Run detection (simplified)
        async function runDetection() {
            // Full implementation available in model/index.html
            console.log('Running face detection...');
            // Implementation details omitted - refer to index.html
        }

        // Initialize on page load
        window.onload = init;
    </script>
</body>
</html>
```

For the complete implementation with image processing and UI components, please refer to the full code in `insightface_vectron/model/index.html`.

![Mobile Example](https://github.com/user-attachments/assets/909857f8-a0cb-4faf-8496-398f4fc27e72)

## License
BSD 3-Clause License
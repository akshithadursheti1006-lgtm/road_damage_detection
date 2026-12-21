# AI-Based Road Damage Detection

## Project Description
This project detects road damages using Python, OpenCV and YOLO11.

## Technologies Used
- Python
- YOLO11
- OpenCV
- Streamlit
- NumPy

## Road Damage Classes
1. Longitudinal Crack
2. Transverse Crack
3. Alligator Crack
4. Pothole

## Features
- Image Detection
- Video Detection
- Live Camera Detection

## How to Run

```bash
python -m streamlit run app.py
```

## Model
Custom-trained YOLO11 model: `best.pt`.

## Output
The system displays detected road damages with bounding boxes, damage labels and confidence scores.
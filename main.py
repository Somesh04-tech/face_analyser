"""
Offline face recognition using OpenCV's LBPH recognizer.

Modes:
  - Register: python main.py --register "Person Name"
	This collects multiple face images and trains an LBPH model.

  - Recognize (default): python main.py
	Runs the webcam and predicts registered names in real-time.

Data layout created in workspace:
  faces/<name>/*.jpg    - collected face images per person
  model.yml             - trained LBPH model
  labels.pkl             - mapping label_id -> name
"""

import argparse
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
from audio import audio

import cv2
import numpy as np


DATA_DIR = Path("faces")
MODEL_PATH = Path("model.yml")
LABELS_PATH = Path("labels.pkl")


def ensure_dirs():
	DATA_DIR.mkdir(exist_ok=True)


def capture_images_for(name: str, samples: int = 20):
	person_dir = DATA_DIR / name
	person_dir.mkdir(parents=True, exist_ok=True)

	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		print("Cannot open camera")
		return

	print(f"Collecting {samples} face samples for '{name}'. Press 'q' to cancel.")
	collected = 0
	while collected < samples:
		ret, frame = cap.read()
		if not ret:
			break

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		faces = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
		rects = faces.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

		for (x, y, w, h) in rects:
			face_img = gray[y:y+h, x:x+w]
			save_path = person_dir / f"{collected:03d}.jpg"
			cv2.imwrite(str(save_path), face_img)
			collected += 1
			cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
			break

		cv2.putText(frame, f"Collected: {collected}/{samples}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
		cv2.imshow("Capture", frame)
		key = cv2.waitKey(1) & 0xFF
		if key == ord('q'):
			print("Cancelled by user")
			break

	cap.release()
	cv2.destroyAllWindows()
	print(f"Collected {collected} images for {name} in {person_dir}")


def train_model():
	# Prepare training data
	label_map: Dict[int, str] = {}
	images = []
	labels = []

	current_label = 0
	for person_dir in sorted(DATA_DIR.iterdir()):
		if not person_dir.is_dir():
			continue
		label_map[current_label] = person_dir.name
		for img_path in sorted(person_dir.glob('*.jpg')):
			img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
			if img is None:
				continue
			images.append(img)
			labels.append(current_label)
		current_label += 1

	if not images:
		print("No training images found. Register people first.")
		return

	recognizer = cv2.face.LBPHFaceRecognizer_create()
	recognizer.train(images, np.array(labels, dtype=np.int32))
	recognizer.write(str(MODEL_PATH))
	with open(LABELS_PATH, 'wb') as f:
		pickle.dump(label_map, f)
	print(f"Trained model saved to {MODEL_PATH}, labels saved to {LABELS_PATH}")


def recognize_loop():
	if not MODEL_PATH.exists() or not LABELS_PATH.exists():
		print("Model or labels not found. Run --register to collect data and train.")
		return

	recognizer = cv2.face.LBPHFaceRecognizer_create()
	recognizer.read(str(MODEL_PATH))
	with open(LABELS_PATH, 'rb') as f:
		label_map = pickle.load(f)

	face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		print("Cannot open camera")
		return

	print("Starting recognition. Press 'q' to quit.")
	announced_once = False
	while True:
		ret, frame = cap.read()
		if not ret:
			break

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80,80))

		ex = 0
		for (x, y, w, h) in rects:
			face_img = gray[y:y+h, x:x+w]
			label_id, confidence = recognizer.predict(face_img)
			name = label_map.get(label_id, 'Unknown')
			
			audio.announce_name(name)
			announced_once = True
				
			cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
			cv2.putText(frame, f"{name} ({confidence:.1f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
		
		cv2.imshow('Recognition', frame)
		if cv2.waitKey(1) & 0xFF == ord('q'):
			break

	cap.release()
	cv2.destroyAllWindows()


def parse_args():
	p = argparse.ArgumentParser(description='OpenCV LBPH face recognizer')
	p.add_argument('--register', '-r', help='Register a person name (collect images and train)')
	p.add_argument('--samples', '-s', type=int, default=20, help='Number of samples to collect when registering')
	return p.parse_args()


def main():
	args = parse_args()
	ensure_dirs()
	if args.register:
		capture_images_for(args.register, samples=args.samples)
		train_model()
		return

	recognize_loop()


if __name__ == '__main__':
	main()

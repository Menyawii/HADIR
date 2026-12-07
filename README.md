# HADIR: Human Attendance Detection and Identification Recognition

An automated attendance system that replaces paper registers and ID cards with two checks at once: it recognises the person's face at the camera, and it confirms their phone is actually nearby by reading the Wi-Fi signal strength (RSSI). The second check is what makes proxy attendance hard, because a friend cannot mark you present from another building.

Graduation project, Faculty of Computers and Data Science, Alexandria University, 2024/2025. Eight-person team, supervised by Dr. Doaa B. Ebaid.

**My part was the machine learning**: the face recognition pipeline, the threshold study, and the accuracy evaluation that produced the results below.

## How it works

1. **Enrolment.** A person registers once; their photo is stored and an encoding is cached so later checks are fast.
2. **Recognition.** At check-in the camera frame is processed, faces are detected with OpenCV Haar cascades, and each face is embedded with DeepFace using FaceNet. The embedding is compared against the stored encodings; a distance below the threshold counts as a match.
3. **Liveness.** A liveness check runs on the frame so a printed photo or a phone screen held up to the camera is rejected.
4. **Proximity.** The check-in also carries the phone's Wi-Fi signal strength. If the device is not close enough to the room's access point, attendance is refused even when the face matches.
5. **Recording.** A verified check-in is written to the attendance database and appears in the session view.

## Results

Measured on the team's test set while sweeping the recognition threshold:

| Threshold | Accuracy | F1 | FAR | FRR |
| --- | --- | --- | --- | --- |
| 0.30 | 0.679 | 0.609 | 0.000 | 0.562 |
| 0.40 | 0.857 | 0.857 | 0.000 | 0.250 |
| 0.50 | 0.857 | 0.857 | 0.000 | 0.250 |
| 0.60 | 0.857 | 0.857 | 0.000 | 0.250 |
| 0.70 | 0.786 | 0.800 | 0.167 | 0.250 |
| 0.80 | 0.643 | 0.706 | 0.500 | 0.250 |

The system ships at 0.40: 85.7% accuracy with no false accepts. The honest weak point is the 25% false reject rate, meaning about one genuine attempt in four is not recognised first time and needs a second try. The evaluator's own note is to move from Haar cascades to MTCNN and to test on a larger set.

## Stack

Python, OpenCV, DeepFace with FaceNet, TensorFlow, Flask with SQLAlchemy on SQLite, plus a desktop demo application.

## Repo layout

```
HD/                    desktop application and the shared recognition core
  core/models/         face recognition, image processing, liveness detection
  core/session/        attendance sessions, Wi-Fi verification
  core/evaluation/     accuracy evaluator
  core/utils/          configuration, encoding cache, exceptions
  demo/                camera, registration, session and verification handlers
  evaluation_results/  the threshold study: report, raw results, chart
  run_demo.py          entry point for the desktop demo
webapp/                Flask web application
  app.py               routes, authentication, attendance views
  core/                the same recognition core, used by the web app
HADIR GRADUATION PROJECT I FINAL.pdf   Project I report
HADIR_II.pdf                           Project II report
```

## Running it

Desktop demo:

```
pip install -r HD/requirements.txt
python HD/run_demo.py
```

Web app (a Windows helper is included as `webapp/Create start_app.bat`):

```
pip install -r webapp/requirements.txt
python webapp/app.py
```

## Two things to know before running it

- The liveness module loads the third-party Silent-Face-Anti-Spoofing models from a path set inside `HD/core/models/liveness_detection.py`. That library is not vendored in this repo, so download it and point the path at it before using liveness.
- The Flask app in `webapp/` is the web shell around the same core; the desktop demo in `HD/` is the complete, runnable path.

## Team

Ziad Tarek Mohamed, Ahmed Ali Ahmed, Yousef Medhat Kamel, Khaled Mahmoud El-Shabrawy, Ahmed Nayer Mahmoud, Omar Mohamed Amer, Youssef Mohei El-Din, Mohab Emad Morris.

Supervised by Dr. Doaa B. Ebaid, Data Science Department, Faculty of Computers and Data Science.

## Note

The test dataset of face images used for the evaluation is not included, for privacy.

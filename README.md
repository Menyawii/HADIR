# HADIR: Human Attendance Detection and Identification Recognition

An automated attendance system that replaces paper registers and ID cards with two checks at once: it recognises the person's face at the camera, and it confirms their phone is actually nearby by reading the Wi-Fi signal strength (RSSI). The second check is what makes proxy attendance hard, because a friend cannot mark you present from another building.

Graduation project, Faculty of Computers and Data Science, Alexandria University, 2024/2025. Eight-person team, supervised by Dr. Doaa B. Ebaid.

**My part was the machine learning.** This repository holds the recognition side: face detection and encoding, the comparison and threshold logic, the liveness check, the attendance session and Wi-Fi verification logic, the accuracy evaluation, and the command-line demo that ties them together. The web interface was built separately by the team and is not part of this repository.

## How it works

1. **Enrolment.** A person registers once. Their photo is captured, checked for quality, compared against existing registrations so the same face cannot be enrolled twice, and stored with an encoding.
2. **Recognition.** At check-in the camera frame is processed, faces are detected with OpenCV Haar cascades, and each face is embedded with DeepFace using FaceNet. The embedding is compared against the stored encodings; a distance below the threshold counts as a match.
3. **Liveness.** A liveness check runs on the frame so a printed photo or a phone screen held up to the camera is rejected.
4. **Proximity.** The check-in also reads the device's Wi-Fi signal strength. If the device is not close enough to the room's access point, attendance is refused even when the face matches.
5. **Recording.** A verified check-in is written to the attendance session and counted for that session.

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

## Repo layout

```
src/
  core/models/         face recognition, image preprocessing, liveness detection
  core/session/        attendance sessions, Wi-Fi proximity verification
  core/evaluation/     accuracy evaluator (the threshold study)
  core/utils/          configuration, encoding cache, exceptions
  demo/                command-line demo: menu, camera, registration, verification
  demo/handlers/       one handler per flow
  demo/ui/             terminal output and network display
  evaluation_results/  report.md and results.json (the threshold study)
  run_demo.py          entry point for the demo
  test_system.py       quick self-check of the models and camera
  requirements.txt
```

The full graduation report is [Project documentation.pdf](Project%20documentation.pdf) (Project II, June 2025): design, evaluation and results.

## Setup

Python 3.10 or newer and a webcam.

```
git clone https://github.com/Menyawii/HADIR.git
cd HADIR
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r src/requirements.txt
```

DeepFace downloads the FaceNet weights the first time it runs, so the first start is slow and needs internet.

## Test it, step by step

**1. Check the models and camera without the menu.** From the repository root:

```
python src/test_system.py
```

That loads the recognition models, opens the camera for a moment and reports what it found. If it passes, the rest will run.

**2. Start the demo.** From the repository root:

```
python src/run_demo.py
```

It prints `Initializing system...`, checks the requirements, creates the working folders (`temp_images/`, `stored_images/`) and shows the menu:

```
=== Attendance System Menu ===
1. Start New Session
2. Verify Attendance
3. End Session
4. Test Verification
5. Register New Student
6. Exit
Select an option (1-6):
```

**3. Register a face first, or there is nothing to match.** Choose `5`. It prints the registration instructions, opens the camera window, and you press SPACE to capture or Q to quit. The capture is quality-checked, then checked against existing registrations: if the face is already enrolled it says which student ID it belongs to and asks `View existing registration? (y/n)` and `Continue with new registration anyway? (y/n)`. It then asks for `Enter Student ID:`, and for the account fields `Enter Email:` and `Enter Password:`.

**4. Start a session.** Choose `1`. It asks `Enter Teacher ID:` and `Enter Hall ID:`, creates the attendance session and the matching Wi-Fi session, and prints the Session ID. Keep that ID, the next steps need it.

**5. Verify attendance.** Choose `2`. It asks `Enter Student ID:` and `Enter Session ID:`, then opens the camera with the instruction to position your face inside the green box and press SPACE to capture or Q to quit. On a match it prints the confidence score, the timestamp and the network address it read. On a failure it prints recovery options, including whether the Wi-Fi check was what refused it.

**6. Test the recogniser on its own.** Choose `4`, enter a student ID, and it runs a verification pass without touching a session. This is the quickest way to see the threshold behaviour in the results table.

**7. End the session.** Choose `3`, then `Enter Session ID:` and `Enter Teacher ID:`.

Choose `6` to exit.

## Configuration

All of it lives in `src/core/utils/config.py`:

- `FACE_RECOGNITION_THRESHOLD = 0.4` (the value the evaluation settled on)
- `FACE_DETECTION_CONFIDENCE = 0.9`
- `IMAGE_SIZE = (224, 224)`
- working folders `temp_images/` and `stored_images/`, log file `facial_recognition.log`

## One dependency to know about

The liveness module loads the third-party Silent-Face-Anti-Spoofing models from a path set inside `src/core/models/liveness_detection.py`. That library is not bundled here, so download it and point the path at it before using the liveness check. Recognition, registration, sessions and Wi-Fi verification run without it.

## Team

Ziad Tarek Mohamed, Ahmed Ali Ahmed, Yousef Medhat Kamel, Khaled Mahmoud El-Shabrawy, Ahmed Nayer Mahmoud, Omar Mohamed Amer, Youssef Mohei El-Din, Mohab Emad Morris.

Supervised by Dr. Doaa B. Ebaid, Data Science Department, Faculty of Computers and Data Science.

## Contact

For work, email me at **ymenyawi@gmail.com**.

## Note

The test dataset of face images used for the evaluation is not included, for privacy.

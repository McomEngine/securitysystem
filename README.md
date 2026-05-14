<img width="1425" height="772" alt="Screenshot 2026-05-14 at 20 13 32" src="https://github.com/user-attachments/assets/448ad94c-bf0f-47b3-897d-80d3f9c80bdb" />

## Features

- Abandoned object & vehicle detection
- Abnormal movement & speed analysis
- Weapon, knife and fighting detection
- Vehicle and crowd density alerts
- Multi-camera support
- Real-time tracking with ByteTrack
- CoreML acceleration (Apple Silicon)

---

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/securitysystem-main.git
cd securitysystem-main

# 2. Create environment (recommended)
conda create -n scanit python=3.12
conda activate scanit

# 3. Install dependencies
pip install ultralytics PyQt6 opencv-python numpy

USAGE

python main.py

# Drone Pre-Flight Cybersecurity Assistant

A polished Streamlit web application for screening drone missions for cybersecurity anomalies before takeoff. The app is built to feel like an operator-facing mission assurance console used in autonomous drone operations.

## Features

- Mission input panel for operator, drone, mission profile, battery level, and location
- CSV telemetry upload plus bundled demo dataset
- Threat detection for GPS spoofing, abnormal speed, rogue operators, repeated commands, and unusual LAND commands
- AI-style plain-language risk explanations for each alert
- Mission risk score from 0 to 100 with LOW / MEDIUM / HIGH labels and category breakdown
- Attack simulation mode that injects realistic cyber anomalies
- Real-time replay that steps through telemetry line by line and surfaces alerts live
- Dashboard with alert counts, telemetry charts, and export to CSV / JSON

## Project Structure

```text
drone-cyber-assistant/
├── app.py
├── data/
│   └── demo_telemetry.csv
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── detection.py
    ├── exporter.py
    └── simulation.py
```

## Telemetry CSV Schema

The app expects these columns:

- `timestamp`
- `drone_id`
- `operator_id`
- `latitude`
- `longitude`
- `altitude_m`
- `speed_mps`
- `command`

## Run Locally

```bash
cd /home/kali/drone-cyber-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Demo Workflow

1. Launch the app.
2. Click `Load Demo Dataset`.
3. Review the baseline mission risk score and alert console.
4. Click `Simulate Attack` to inject a GPS jump, speed spike, and rogue operator.
5. Start `Real-Time Replay` to watch alerts surface as the logs play back.
6. Export the results as CSV and JSON.

## Notes

- The threat engine is rule-based for transparency and easy demonstration.
- `demo_telemetry.csv` provides a clean mission baseline, while `Simulate Attack` creates compromised conditions for presentations and testing.

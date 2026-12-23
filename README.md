# PharmaBot

PharmaBot is an autonomous mobile robot for transporting medicines inside hospitals, developed at MedRobots. The code also calls it PharmaRobot. This repository brings its software together in one place.

| Folder | What it is | Main technologies |
| --- | --- | --- |
| [PharmaBot-Hub](https://github.com/paulopotapov/PharmaBot-Hub) | Web platform for robots, missions, medicines, cold chain, requirements, tests and risks | Next.js, TypeScript, PostgreSQL |
| [pharmabot-mission-planner](https://github.com/geralmedrobots/rexroth-mission-planner) | MedRobots dashboard that plans routes and sends missions to Bosch Rexroth's ROKIT Navigator | React, TypeScript, MQTT, VDA 5050 |
| [pharmabot-ros2](https://github.com/geralmedrobots/MiguelRodrigues) | Robot software: manual control, motor drivers and testing | ROS 2, C++ |
| [pharmabot-sensor-fusion](https://github.com/geralmedrobots/medrobots-sensor-fusion) | Sensor calibration and fusion, with a bridge to the Reeman robot | ROS 2, Python, C++ |
| [pharmabot-predictive-intelligence](pharmabot-predictive-intelligence) | PharmaBot Predictive Intelligence: 3D digital twin and predictive maintenance on simulated data | Python, PyTorch, FastAPI, React, Three.js, Kubernetes |

`pharmabot-predictive-intelligence` lives in this repository. Each of the other folders links to its own repository. ROKIT Navigator is a Bosch Rexroth product and is not part of this project.

## Credits

PharmaBot is a MedRobots team project. Each repository's commit history shows who contributed.

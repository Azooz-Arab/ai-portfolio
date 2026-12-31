# Fly Rover

A PC-based obstacle avoidance experiment for an ESP32-S3 four-wheel rover. A Python controller reads distance samples, runs a small recurrent network and returns forward, pivot left, pivot right or stop. The board enforces local interlocks.

**Scope.** The included CSV is a hand-designed, fruit-fly-inspired demonstration. It contains no measured brain data. The timing, motor rules and sensor mapping are engineering choices. This is not a simulation of a complete Drosophila brain. The physical prototype has not been validated.

## Run the simulation

Open a terminal in this folder. Use Python 3.10+ with Tk for the window. On Windows, replace python with py if needed.

```sh
python rover.py
python rover.py --steps 2000
python -m unittest -v
```

Space pauses or resumes the animation. The amber line shows the estimated clearance along the heading. The green trail shows the path. The simulated sensor samples five rays against expanded obstacle boundaries. It approximates a clearance envelope and is more forgiving than a real sonar. In the default 600 × 400 cm arena the 2,000-step run travelled 27.61 m with zero blocked forward steps. This is one deterministic test, not a hardware performance claim.

## Controller

Each sample drives four synchronous updates of a leaky, rectified tanh network. Closing speed and proximity excite an alarm unit. Two mutually inhibiting steering units receive alternating directional bias on obstacle encounters. A minimum turn duration and separate 32 cm entry and 50 cm release thresholds reduce rapid switching. A single sensor cannot tell which side is clear. No echo, an invalid range or a reading of 12 cm or less requests a stop.

## Optional measured graph

Supply a **small selected** connection CSV with columns `pre_root_id,post_root_id,syn_count,sign`. Sign must be explicitly curated as 1 or -1. Preserve the dataset attribution and check its reuse terms. Do not assume that synapse counts encode signs. Replace the example IDs with your chosen sensory and motor nodes.

```sh
python import_graph.py subset.csv --inputs 1 2 3 4 5 --outputs 6 7 8
python rover.py --edges custom.csv
```

Input order is clear, near, closing, left bias and right bias. Output order is go, left, right. The importer normalizes incoming weights by total absolute synapse count. The mapping is an experimental adapter. Arbitrary graphs may fail to move or turn. Evaluate in simulation only.

## Board setup

Use Arduino IDE with the ESP32-S3 board package. Open fly_rover.ino inside a folder named fly_rover. Replace CHANGE_ME locally with a unique 12–63 character Wi-Fi password. Never commit your edited password. The board creates an isolated Fly-Rover access point. Only connect a trusted controller. Commands are plaintext on that local network.

| Example GPIO | Purpose |
| --- | --- |
| 4, 5 | Left forward and reverse logic inputs |
| 6, 7 | Right forward and reverse logic inputs |
| 8, 9 | Left and right enable signals, external pull-downs required |
| 10, 11 | HC-SR04 trigger and level-shifted echo |
| 12 | Normally open hold-to-run button to ground |

Check pin availability on your board. Use one motor driver channel per motor and verify driver ratings against motor stall current. With two L293Ds, use one chip per side with both channels sharing logic signals, never tie motor outputs together. Use a separate appropriate motor supply and a common ground. Never power motors from GPIO. Shift the 5 V echo to 3.3 V logic. See [Adafruit sonar notes](https://learn.adafruit.com/ultrasonic-sonar-distance-sensors/pinouts). The software uses full on/off drive, not speed control.

1. Keep motor power disconnected. Join Fly-Rover on the PC and run `python rover.py --host 192.168.4.1`. Observe readings. The default sends only stop.
2. After validating wiring, secure the chassis with wheels raised and an independent motor power cutoff. Run `python rover.py --host 192.168.4.1 --drive`. Hold the physical button briefly to check each direction. Release to stop. Do not test near people or drop-offs.
3. The protocol is a sequence number and centimetres followed by a newline. The reply echoes that number and one of S/F/L/R. The firmware drops late replies after 150 ms and limits each connection to 30 seconds. Disconnect, stale readings or invalid commands stop output in the control loop. This software watchdog cannot protect against a frozen board. Use a hardware cutoff.

Tests cover the Python controller, loopback protocol and simulation only. No physical stopping distance, ESP32 compilation or actual vehicle behavior has been verified.

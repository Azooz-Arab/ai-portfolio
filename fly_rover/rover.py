"""PC side of Fly Rover. No third-party modules needed for the demo."""
import argparse
import csv
import math
import socket
from collections import defaultdict
from pathlib import Path

STOP, DRIVE, LEFT, RIGHT = "SFLR"
DT = 0.08


class Brain:
    """Leaky recurrent units, with sensor inputs and engineered motor readout."""
    def __init__(self, edges=None):
        path = edges or Path(__file__).with_name("demo.csv")
        self.incoming = defaultdict(list)
        self.state = defaultdict(float)
        self.last = None
        self.escape = None
        self.alternate = RIGHT
        with open(path, newline="", encoding="utf8") as f:
            for row in csv.DictReader(f):
                w = float(row["weight"])
                if not math.isfinite(w):
                    raise ValueError("Non-finite weight")
                self.incoming[row["target"]].append((row["source"], w))
        if not {"left", "right", "go"} <= self.incoming.keys():
            raise ValueError("Missing left, right or go readout")

    def step(self, cm):
        if not 2 <= cm <= 400:
            self.state.clear()
            self.escape = self.last = None
            return STOP
        if cm <= 32 and self.escape is None:
            self.alternate = LEFT if self.alternate == RIGHT else RIGHT
            self.escape = self.alternate
            self.hold = 11
        if self.escape and self.hold > 0:
            self.hold -= 1
        elif cm >= 50:
            self.escape = None
        sensors = dict(clear=float(cm > 32), near=max(0, 1-cm/60),
                       closing=min(1, max(0, ((self.last or cm)-cm)/8)),
                       biasL=float(self.escape == LEFT), biasR=float(self.escape == RIGHT))
        self.last = cm
        for _ in range(4):
            self.state.update(sensors)
            new = {}
            for target, inputs in self.incoming.items():
                z = sum(self.state[src]*w for src, w in inputs)
                new[target] = .35*self.state[target] + .65*max(0, math.tanh(z))
            self.state.update(new)
        if cm <= 12:
            return STOP
        l, r = self.state["left"], self.state["right"]
        if self.escape:
            if max(l, r) < .15 or abs(l-r) < .05:
                return STOP
            return LEFT if l > r else RIGHT
        return DRIVE if self.state["go"] > .2 else STOP


class World:
    """Centimetres. Circular robot footprint and a five-ray clearance approximation."""
    width, height = 600, 400
    obstacles = [(260, 205, 43), (425, 90, 28), (110, 85, 30), (470, 315, 39)]
    def __init__(self):
        self.x, self.y, self.a = 72., 205., 0.
        self.blocked = 0
        self.distance = 0.

    def free(self, x, y, radius):
        return (radius < x < self.width-radius and radius < y < self.height-radius
                and all(math.hypot(x-u, y-v) > r+radius for u,v,r in self.obstacles))

    def sonar(self):
        for d in range(1, 401, 2):
            if any(not self.free(self.x+d*math.cos(self.a+k),
                             self.y+d*math.sin(self.a+k), 14) for k in (-.6, -.3, 0, .3, .6)):
                return d
        return 400

    def move(self, action):
        if action in (LEFT, RIGHT):
            self.a += (-1 if action == LEFT else 1)*DT*1.75
        if action == DRIVE:
            x = self.x + 22*DT*math.cos(self.a)
            y = self.y + 22*DT*math.sin(self.a)
            if self.free(x, y, 12):
                self.x, self.y = x, y
                self.distance += 22*DT
            else:
                self.blocked += 1


def demo(brain):
    import tkinter as tk
    root = tk.Tk()
    root.title("Fly Rover   /   Simulation")
    canvas = tk.Canvas(root, width=600, height=454, bg="#101d2d", highlightthickness=0)
    canvas.pack()
    world = World()
    trail = []
    paused = tk.BooleanVar(value=False)
    root.bind("<space>", lambda _: paused.set(not paused.get()))
    def tick():
        if not paused.get():
            d = world.sonar()
            action = brain.step(d)
            canvas.delete("all")
            for i in range(0,601,40):
                canvas.create_line(i,0,i,400,fill="#1b3144")
                canvas.create_line(0,i,600,i,fill="#1b3144")
            for x,y,r in world.obstacles:
                canvas.create_oval(x-r,y-r,x+r,y+r,fill="#34536a",outline="#7597aa")
            x,y,a = world.x, world.y, world.a
            trail.append((x,y))
            if len(trail)>1:
                canvas.create_line(*trail[-500:], fill="#41988c",width=2)
            canvas.create_line(x,y,x+d*math.cos(a),y+d*math.sin(a),
                               fill="#ffc768",dash=(5,3))
            canvas.create_oval(x-12,y-12,x+12,y+12,fill="#54e5c4")
            canvas.create_line(x,y,x+16*math.cos(a),y+16*math.sin(a),width=4,fill="#ffffff")
            canvas.create_text(300,426,text=f"SONAR  {d} cm      ACTION  {action}      TRAVEL  {world.distance/100:.1f} m      SPACE  pause",
                               fill="white",font=("Arial",12))
            world.move(action)
        root.after(round(DT*1000),tick)
    tick()
    root.mainloop()


def live(brain, host, armed):
    with socket.create_connection((host, 5050), timeout=3) as sock:
        sock.settimeout(.4)
        with sock.makefile("rb") as stream:
            while True:
                data = stream.readline(40)
                if not data:
                    return
                seq, cm = map(int, data.split())
                choice = brain.step(cm)
                out = choice if armed else STOP
                print(f"{seq}  {cm} cm  decision {choice}  sent {out}", flush=True)
                sock.sendall(f"{seq} {out}\n".encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--edges", help="Signed graph CSV, including input/output adapters")
    p.add_argument("--host", help="ESP32 address, e.g. 192.168.4.1")
    p.add_argument("--drive", action="store_true", help="Request real motion (board enforces session limit)")
    p.add_argument("--steps", type=int, help="Headless simulation length")
    args = p.parse_args()
    if args.drive and args.edges:
        p.error("Custom graphs are restricted to simulation and telemetry")
    b = Brain(args.edges)
    if args.host:
        try:
            live(b, args.host, args.drive)
        except (KeyboardInterrupt, OSError, ValueError):
            print("Link closed. Board watchdog stops the motors.")
    elif args.steps:
        w = World()
        for i in range(args.steps):
            w.move(b.step(w.sonar()))
        print(f"{w.distance/100:.2f} m simulated, {w.blocked} blocked steps")
    else:
        demo(b)

import argparse
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field

import pygame

try:
    import serial  # pyserial
except Exception:
    serial = None


# -----------------------------
# Serial input (optional)
# Expected line examples:
#   breath=0.63,phase=1
#   amp=0.63,phase=IN
#   rs=72.35,phase=EX
#   0.63,1
#   123.4
#   Rsensor: 123.4
# -----------------------------
LINE_PATTERNS = [
    re.compile(
        r"breath\s*=\s*(?P<breath>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)",
        re.I,
    ),
    re.compile(
        r"amp\s*=\s*(?P<breath>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)",
        re.I,
    ),
    re.compile(r"(?P<breath>[-+]?\d*\.?\d+)\s*,\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
]

RS_PHASE_PATTERNS = [
    re.compile(r"rs\s*=\s*(?P<rs>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
    re.compile(r"(?:rsensor|resistance)\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)\s*,\s*phase\s*=\s*(?P<phase>[A-Za-z0-9_+-]+)", re.I),
]

RS_PATTERNS = [
    re.compile(r"rs\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)", re.I),
    re.compile(r"(?:rsensor|direnc|resistance)\s*[:=]\s*(?P<rs>[-+]?\d*\.?\d+)", re.I),
    re.compile(r"^\s*(?P<rs>[-+]?\d*\.?\d+)\s*$", re.I),
]


def normalize_phase_token(token: str):
    t = token.strip().upper()
    if t in ("1", "IN", "INHALE", "I", "UP"):
        return 1  # inhale
    if t in ("0", "EX", "EXHALE", "E", "DOWN"):
        return 0  # exhale
    if t in ("2", "HOLD", "H", "MID", "PAUSE"):
        return 2  # hold
    return None


def parse_line(line: str):
    line = line.strip()
    for pat in LINE_PATTERNS:
        m = pat.match(line)
        if not m:
            continue
        breath = float(m.group("breath"))
        phase = normalize_phase_token(m.group("phase"))
        return breath, phase
    return None, None


def parse_resistance(line: str):
    line = line.strip()
    for pat in RS_PATTERNS:
        m = pat.search(line)
        if m:
            return float(m.group("rs"))
    return None


def parse_rs_phase(line: str):
    line = line.strip()
    for pat in RS_PHASE_PATTERNS:
        m = pat.search(line)
        if m:
            rs = float(m.group("rs"))
            phase = normalize_phase_token(m.group("phase"))
            return rs, phase
    return None, None


class SerialReader:
    def __init__(self, port: str, baud: int = 115200, timeout: float = 0.01):
        if serial is None:
            raise RuntimeError("pyserial not installed. Run: pip install pyserial")
        self.ser = serial.Serial(port, baudrate=baud, timeout=timeout)
        self.last_ok_time = 0.0
        self.latest_breath = None
        self.latest_phase = None
        # Resistance fallback state (for simple numeric firmware output)
        self.rs_filt = None
        self.rs_min = None
        self.rs_max = None
        self.prev_norm = None

    def poll(self):
        try:
            line = self.ser.readline().decode(errors="ignore")
        except Exception:
            return
        if not line:
            return

        rs, rs_phase = parse_rs_phase(line)
        if rs is not None:
            self._update_from_rs(rs, rs_phase)
            return

        breath, phase = parse_line(line)
        if breath is None:
            rs_only = parse_resistance(line)
            if rs_only is None:
                return
            self._update_from_rs(rs_only, None)
            return

        if 0.0 <= breath <= 1.0:
            b = breath
        else:
            b = max(0.0, min(1.0, (breath + 100.0) / 200.0))

        self.latest_breath = b
        self.latest_phase = phase
        self.last_ok_time = time.time()

    def _update_from_rs(self, rs: float, phase_hint):
        alpha = 0.22
        if self.rs_filt is None:
            self.rs_filt = rs
        self.rs_filt = (1.0 - alpha) * self.rs_filt + alpha * rs

        if self.rs_min is None or self.rs_max is None:
            self.rs_min = self.rs_filt
            self.rs_max = self.rs_filt
        else:
            # Fast expand, slow shrink for drift stability.
            if self.rs_filt < self.rs_min:
                self.rs_min = self.rs_filt
            else:
                self.rs_min += 0.001 * (self.rs_filt - self.rs_min)
            if self.rs_filt > self.rs_max:
                self.rs_max = self.rs_filt
            else:
                self.rs_max += 0.001 * (self.rs_filt - self.rs_max)

        span = max(6.0, self.rs_max - self.rs_min)
        b = max(0.0, min(1.0, (self.rs_filt - self.rs_min) / span))
        prev = b if self.prev_norm is None else self.prev_norm
        slope = b - prev
        self.prev_norm = b

        if phase_hint in (0, 1, 2):
            phase = phase_hint
        elif slope > 0.004:
            phase = 1
        elif slope < -0.004:
            phase = 0
        else:
            phase = 2

        self.latest_breath = b
        self.latest_phase = phase
        self.last_ok_time = time.time()

    def is_alive(self, max_age_s: float = 0.5) -> bool:
        return (time.time() - self.last_ok_time) < max_age_s


@dataclass
class BreathState:
    breath: float = 0.0
    phase: int = 2  # 1 inhale, 2 hold, 0 exhale
    using_serial: bool = False
    slope: float = 0.0


class BreathingCoach:
    def __init__(self, inhale_s=4.0, hold_s=2.0, exhale_s=6.0):
        self.inhale_s = inhale_s
        self.hold_s = hold_s
        self.exhale_s = exhale_s
        self.period = inhale_s + hold_s + exhale_s
        self.t0 = time.time()

    def target_phase(self) -> int:
        t = (time.time() - self.t0) % self.period
        if t < self.inhale_s:
            return 1
        if t < self.inhale_s + self.hold_s:
            return 2
        return 0

    def progress(self) -> float:
        t = (time.time() - self.t0) % self.period
        return t / self.period


@dataclass
class LevelConfig:
    name: str
    desc: str
    inhale_s: float
    hold_s: float
    exhale_s: float
    goal_distance: float
    scroll_speed: float
    obstacle_interval: float
    energy_interval: float
    hp: int


@dataclass
class RunState:
    mode: str
    level_index: int = 0
    level_name: str = ""
    level_desc: str = ""
    goal_distance: float = 0.0
    scroll_speed: float = 220.0
    obstacle_interval: float = 1.2
    energy_interval: float = 0.85
    coach: BreathingCoach = None
    player_x: float = 220.0
    player_y: float = 288.0
    player_vy: float = 0.0
    player_r: int = 22
    hp: int = 3
    score: int = 0
    streak: int = 0
    distance: float = 0.0
    calm: float = 0.0
    hit_invul: float = 0.0
    tick_timer: float = 0.0
    obstacle_timer: float = 0.0
    energy_timer: float = 0.0
    intro_timer: float = 1.8
    session_time: float = 0.0
    obstacles: list = field(default_factory=list)
    energies: list = field(default_factory=list)


LEVELS = [
    LevelConfig("Level 1", "Abdominal breathing", 4.0, 2.0, 6.0, 1200.0, 185.0, 1.45, 0.95, 4),
    LevelConfig("Level 2", "Deep breathing", 5.0, 2.0, 7.0, 1500.0, 210.0, 1.20, 0.90, 3),
    LevelConfig("Level 3", "Small breaths", 2.5, 1.0, 3.5, 1700.0, 240.0, 1.00, 0.82, 3),
    LevelConfig("Level 4", "Hold focus", 4.0, 4.0, 6.0, 1900.0, 255.0, 0.90, 0.80, 2),
]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def circle_rect_hit(cx, cy, cr, rx, ry, rw, rh):
    closest_x = clamp(cx, rx, rx + rw)
    closest_y = clamp(cy, ry, ry + rh)
    dx = cx - closest_x
    dy = cy - closest_y
    return dx * dx + dy * dy <= cr * cr


def phase_name(phase: int):
    if phase == 1:
        return "INHALE"
    if phase == 2:
        return "HOLD"
    return "EXHALE"


def phase_hint(phase: int):
    if phase == 1:
        return "IN~"
    if phase == 2:
        return "HOLD~"
    return "EX~"


def lerp_color(c1, c2, t):
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def draw_gradient(screen, c_top, c_bottom):
    w, h = screen.get_width(), screen.get_height()
    for y in range(h):
        t = y / max(1, h - 1)
        c = lerp_color(c_top, c_bottom, t)
        pygame.draw.line(screen, c, (0, y), (w, y))


def draw_ocean_layers(screen, t_now, floor_y):
    w, h = screen.get_width(), screen.get_height()
    for band in range(3):
        base_y = floor_y + band * 18
        amp = 14 + 5 * band
        color = [(84, 200, 196), (66, 177, 188), (57, 154, 176)][band]
        points = [(0, h)]
        for x in range(0, w + 40, 20):
            y = base_y + math.sin(t_now * (0.9 + 0.12 * band) + x * 0.013 + band) * amp
            points.append((x, y))
        points.append((w, h))
        pygame.draw.polygon(screen, color, points)


def draw_rain_streaks(screen, t_now):
    w, h = screen.get_width(), screen.get_height()
    for i in range(28):
        x = (i * 71 + int(t_now * 90)) % (w + 200) - 100
        y = (i * 53 + int(t_now * 40)) % (h + 160) - 80
        pygame.draw.line(screen, (180, 225, 236), (x, y), (x + 28, y + 42), 1)


def draw_player(screen, x, y, r, t_now):
    glow_r = int(r + 10 + 4 * math.sin(t_now * 3.0))
    pygame.draw.circle(screen, (67, 232, 210), (int(x), int(y)), glow_r)
    pygame.draw.circle(screen, (120, 255, 180), (int(x), int(y)), r + 2)
    pygame.draw.circle(screen, (168, 255, 155), (int(x), int(y)), r - 6)
    eye_y = int(y - 4)
    pygame.draw.circle(screen, (255, 255, 255), (int(x - 6), eye_y), 4)
    pygame.draw.circle(screen, (255, 255, 255), (int(x + 6), eye_y), 4)
    pygame.draw.circle(screen, (30, 30, 40), (int(x - 6), eye_y), 2)
    pygame.draw.circle(screen, (30, 30, 40), (int(x + 6), eye_y), 2)
    pygame.draw.arc(screen, (255, 120, 120), (x - 7, y + 1, 14, 10), 0.2, 2.9, 2)


def draw_energy(screen, x, y, r):
    pygame.draw.circle(screen, (188, 255, 96), (int(x), int(y)), r + 4)
    pygame.draw.circle(screen, (130, 232, 76), (int(x), int(y)), r)


def draw_obstacle(screen, rect):
    x, y, w, h = rect
    pygame.draw.rect(screen, (56, 83, 168), (int(x), int(y), int(w), int(h)), border_radius=14)
    eye_y = int(y + h * 0.35)
    pygame.draw.circle(screen, (255, 255, 255), (int(x + w * 0.35), eye_y), 7)
    pygame.draw.circle(screen, (255, 255, 255), (int(x + w * 0.60), eye_y + 2), 7)
    pygame.draw.circle(screen, (20, 28, 52), (int(x + w * 0.35), eye_y), 4)
    pygame.draw.circle(screen, (20, 28, 52), (int(x + w * 0.60), eye_y + 2), 4)


def draw_bubble_hint(screen, font, x, y, text):
    txt = font.render(text, True, (66, 58, 42))
    pad_x = 14
    pad_y = 10
    bw = txt.get_width() + pad_x * 2
    bh = txt.get_height() + pad_y * 2
    rect = pygame.Rect(int(x), int(y), bw, bh)
    pygame.draw.rect(screen, (253, 244, 220), rect, border_radius=18)
    pygame.draw.polygon(
        screen,
        (253, 244, 220),
        [(rect.left + 24, rect.bottom - 2), (rect.left + 38, rect.bottom - 2), (rect.left + 22, rect.bottom + 12)],
    )
    screen.blit(txt, (rect.x + pad_x, rect.y + pad_y))


def build_challenge_run(level_idx, w, h):
    cfg = LEVELS[level_idx]
    return RunState(
        mode="challenge",
        level_index=level_idx,
        level_name=cfg.name,
        level_desc=cfg.desc,
        goal_distance=cfg.goal_distance,
        scroll_speed=cfg.scroll_speed,
        obstacle_interval=cfg.obstacle_interval,
        energy_interval=cfg.energy_interval,
        coach=BreathingCoach(cfg.inhale_s, cfg.hold_s, cfg.exhale_s),
        player_x=w * 0.22,
        player_y=h * 0.52,
        hp=cfg.hp,
        intro_timer=2.2,
    )


def build_zen_run(w, h):
    return RunState(
        mode="zen",
        level_name="Zen Mode",
        level_desc="Breathe freely and collect calm points",
        goal_distance=999999.0,
        scroll_speed=120.0,
        obstacle_interval=999.0,
        energy_interval=0.50,
        coach=BreathingCoach(4.0, 4.0, 6.0),
        player_x=w * 0.22,
        player_y=h * 0.52,
        hp=99,
        intro_timer=1.2,
    )


def update_breath_input(state, sr, keys, dt, breath_ema, prev_breath_ema):
    if sr is not None:
        sr.poll()
        if sr.is_alive():
            state.using_serial = True
            if sr.latest_breath is not None:
                breath_ema = (1 - 0.2) * breath_ema + 0.2 * sr.latest_breath
            if sr.latest_phase in (0, 1, 2):
                state.phase = sr.latest_phase
            else:
                slope = breath_ema - prev_breath_ema
                if abs(slope) < 0.002:
                    state.phase = 2
                elif slope > 0:
                    state.phase = 1
                else:
                    state.phase = 0
        else:
            state.using_serial = False

    if not state.using_serial:
        if keys[pygame.K_SPACE] or keys[pygame.K_w] or keys[pygame.K_UP]:
            state.phase = 1
            breath_ema = min(1.0, breath_ema + 0.9 * dt)
        elif keys[pygame.K_LSHIFT] or keys[pygame.K_s]:
            state.phase = 2
            breath_ema += (0.5 - breath_ema) * min(1.0, 1.8 * dt)
        else:
            state.phase = 0
            breath_ema = max(0.0, breath_ema - 0.9 * dt)

    state.slope = breath_ema - prev_breath_ema
    state.breath = breath_ema
    return breath_ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=str, default=None, help="Serial port, e.g. COM3")
    ap.add_argument("--baud", type=int, default=115200)
    args = ap.parse_args()

    pygame.init()
    pygame.display.set_caption("Breath Adventure")
    w, h = 1024, 576
    screen = pygame.display.set_mode((w, h))
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("trebuchetms", 24)
    font_small = pygame.font.SysFont("trebuchetms", 20)
    font_big = pygame.font.SysFont("trebuchetms", 44, bold=True)
    font_title = pygame.font.SysFont("trebuchetms", 58, bold=True)

    sr = None
    if args.port:
        try:
            sr = SerialReader(args.port, baud=args.baud)
        except Exception as e:
            print(f"[WARN] Serial disabled: {e}", file=sys.stderr)
            sr = None

    state = BreathState()
    breath_ema = 0.0
    prev_breath_ema = 0.0

    floor_y = h - 62
    ceiling_y = 62

    app_state = "menu"  # menu, challenge, zen, challenge_done, challenge_fail
    run = None
    final_score = 0
    final_text = ""

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        now = time.time()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if app_state == "menu":
                    if event.key == pygame.K_1:
                        run = build_challenge_run(0, w, h)
                        app_state = "challenge"
                    elif event.key == pygame.K_2:
                        run = build_zen_run(w, h)
                        app_state = "zen"
                    elif event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                elif app_state in ("challenge_done", "challenge_fail"):
                    if event.key == pygame.K_r:
                        app_state = "menu"
                        run = None
                    if event.key == pygame.K_1:
                        run = build_challenge_run(0, w, h)
                        app_state = "challenge"
                    if event.key == pygame.K_2:
                        run = build_zen_run(w, h)
                        app_state = "zen"

        keys = pygame.key.get_pressed()
        if app_state in ("challenge", "zen") and keys[pygame.K_ESCAPE]:
            app_state = "menu"
            run = None

        # Always update breath so menu can preview serial signal availability
        breath_ema = update_breath_input(state, sr, keys, dt, breath_ema, prev_breath_ema)
        prev_breath_ema = breath_ema

        # ---------------- Update gameplay ----------------
        if app_state in ("challenge", "zen") and run is not None:
            run.session_time += dt
            if run.intro_timer > 0:
                run.intro_timer = max(0.0, run.intro_timer - dt)
            else:
                inhale_acc = -820.0 * (0.35 + state.breath)
                exhale_acc = 790.0 * (0.35 + state.breath)
                hold_acc = -run.player_vy * 8.8

                if state.phase == 1:
                    ay = inhale_acc
                elif state.phase == 2:
                    ay = hold_acc
                else:
                    ay = exhale_acc

                run.player_vy += ay * dt
                run.player_vy *= 0.96
                run.player_y += run.player_vy * dt
                run.player_y = clamp(run.player_y, ceiling_y + run.player_r, floor_y - run.player_r)

                run.distance += run.scroll_speed * dt
                run.tick_timer += dt
                run.obstacle_timer += dt
                run.energy_timer += dt

                if app_state == "challenge":
                    if run.obstacle_timer >= run.obstacle_interval:
                        run.obstacle_timer = 0.0
                        rw = random.randint(65, 115)
                        if random.random() < 0.72:
                            rh = random.randint(120, 230)
                            ry = floor_y - rh
                        else:
                            rh = random.randint(90, 170)
                            ry = ceiling_y
                        run.obstacles.append({"x": w + 40, "y": ry, "w": rw, "h": rh})

                if run.energy_timer >= run.energy_interval:
                    run.energy_timer = 0.0
                    if app_state == "zen":
                        ey = h * 0.5 + math.sin(now * 1.7 + run.distance * 0.014) * 145 + random.randint(-18, 18)
                    else:
                        ey = random.randint(ceiling_y + 42, floor_y - 42)
                    run.energies.append({"x": w + 24, "y": int(clamp(ey, ceiling_y + 36, floor_y - 36)), "r": 10})

                for ob in run.obstacles:
                    ob["x"] -= run.scroll_speed * dt
                run.obstacles = [ob for ob in run.obstacles if ob["x"] + ob["w"] > -30]

                for e in run.energies:
                    e["x"] -= run.scroll_speed * dt
                run.energies = [e for e in run.energies if e["x"] + e["r"] > -30]

                if run.hit_invul > 0:
                    run.hit_invul = max(0.0, run.hit_invul - dt)

                if app_state == "challenge":
                    for ob in run.obstacles:
                        if circle_rect_hit(run.player_x, run.player_y, run.player_r, ob["x"], ob["y"], ob["w"], ob["h"]):
                            if run.hit_invul <= 0:
                                run.hp -= 1
                                run.streak = 0
                                run.hit_invul = 1.1
                            break

                remaining = []
                for e in run.energies:
                    dx = run.player_x - e["x"]
                    dy = run.player_y - e["y"]
                    rr = run.player_r + e["r"]
                    if dx * dx + dy * dy <= rr * rr:
                        run.score += 30 if app_state == "zen" else 22
                    else:
                        remaining.append(e)
                run.energies = remaining

                if run.tick_timer >= 0.12:
                    run.tick_timer = 0.0
                    target = run.coach.target_phase()
                    if app_state == "challenge":
                        run.score += 1
                        if state.phase == target:
                            run.streak += 1
                            run.score += 2
                        else:
                            run.streak = 0
                    else:
                        smoothness = clamp(1.0 - abs(state.slope) * 95.0, 0.0, 1.0)
                        phase_bonus = 1.0 if state.phase == 2 else 0.45
                        run.calm = clamp(run.calm * 0.93 + 0.07 * (0.65 * smoothness + 0.35 * phase_bonus), 0.0, 1.0)
                        run.score += 1 + int(run.calm * 4)

                if app_state == "challenge":
                    if run.hp <= 0:
                        final_score = run.score
                        final_text = "Challenge failed"
                        app_state = "challenge_fail"
                    elif run.distance >= run.goal_distance:
                        if run.level_index + 1 < len(LEVELS):
                            carry_score = run.score
                            next_run = build_challenge_run(run.level_index + 1, w, h)
                            next_run.score = carry_score
                            run = next_run
                        else:
                            final_score = run.score
                            final_text = "Challenge complete"
                            app_state = "challenge_done"

        # ---------------- Render ----------------
        t_now = pygame.time.get_ticks() / 1000.0
        if app_state == "zen":
            draw_gradient(screen, (240, 196, 94), (96, 154, 232))
        else:
            draw_gradient(screen, (50, 180, 192), (67, 111, 200))
        draw_rain_streaks(screen, t_now)
        draw_ocean_layers(screen, t_now, floor_y - 4)

        if app_state == "menu":
            title = font_title.render("Breath Journey", True, (255, 244, 210))
            screen.blit(title, (w // 2 - title.get_width() // 2, 70))

            sub = font.render("Breath-controlled side-scrolling training game", True, (235, 240, 250))
            screen.blit(sub, (w // 2 - sub.get_width() // 2, 140))

            card_w, card_h = 410, 165
            left = pygame.Rect(70, 220, card_w, card_h)
            right = pygame.Rect(w - 70 - card_w, 220, card_w, card_h)
            pygame.draw.rect(screen, (245, 228, 178), left, border_radius=24)
            pygame.draw.rect(screen, (252, 238, 202), right, border_radius=24)

            t1 = font_big.render("1. Challenge Mode", True, (72, 62, 44))
            t2 = font_big.render("2. Zen Mode", True, (72, 62, 44))
            d1 = font_small.render("Progressive breath drills with obstacles", True, (92, 76, 52))
            d2 = font_small.render("Free meditation flow, collect calm points", True, (92, 76, 52))
            screen.blit(t1, (left.x + 24, left.y + 28))
            screen.blit(d1, (left.x + 24, left.y + 88))
            screen.blit(t2, (right.x + 24, right.y + 28))
            screen.blit(d2, (right.x + 24, right.y + 88))

            control = font.render("Input: Inhale=Up  Hold=Stay  Exhale=Down", True, (235, 242, 252))
            mode_text = "SERIAL" if state.using_serial else "KEYBOARD"
            input_state = font.render(f"Source: {mode_text}    Q / Esc to Quit", True, (235, 242, 252))
            screen.blit(control, (w // 2 - control.get_width() // 2, 430))
            screen.blit(input_state, (w // 2 - input_state.get_width() // 2, 462))
        else:
            if run is not None:
                # Entities
                for ob in run.obstacles:
                    draw_obstacle(screen, (ob["x"], ob["y"], ob["w"], ob["h"]))
                for e in run.energies:
                    draw_energy(screen, e["x"], e["y"], e["r"])

                if run.hit_invul <= 0 or int(run.hit_invul * 10) % 2 == 0:
                    draw_player(screen, run.player_x, run.player_y, run.player_r, t_now)

                # Top bars
                if app_state == "challenge":
                    progress = clamp(run.distance / max(1.0, run.goal_distance), 0.0, 1.0)
                    bar_x, bar_y, bar_w, bar_h = 26, 16, 620, 18
                    pygame.draw.rect(screen, (241, 231, 195), (bar_x, bar_y, bar_w, bar_h), border_radius=9)
                    pygame.draw.rect(screen, (124, 227, 178), (bar_x, bar_y, int(bar_w * progress), bar_h), border_radius=9)
                    pct = font.render(f"{int(progress * 100)}%", True, (255, 234, 175))
                    screen.blit(pct, (bar_x + bar_w + 12, bar_y - 2))
                else:
                    calm_x, calm_y, calm_w, calm_h = 26, 16, 360, 18
                    pygame.draw.rect(screen, (255, 243, 219), (calm_x, calm_y, calm_w, calm_h), border_radius=9)
                    pygame.draw.rect(screen, (255, 191, 119), (calm_x, calm_y, int(calm_w * run.calm), calm_h), border_radius=9)
                    calm_txt = font_small.render("Calm", True, (255, 245, 220))
                    screen.blit(calm_txt, (calm_x + calm_w + 10, calm_y - 1))

                # Score and stats
                score_txt = font_big.render(f"Score {run.score}", True, (255, 232, 172))
                screen.blit(score_txt, (w - score_txt.get_width() - 34, 14))

                coach_prog = run.coach.progress()
                coach_x, coach_y, coach_w, coach_h = 26, h - 42, 340, 14
                pygame.draw.rect(screen, (237, 225, 196), (coach_x, coach_y, coach_w, coach_h), border_radius=7)
                pygame.draw.rect(screen, (255, 208, 106), (coach_x, coach_y, int(coach_w * coach_prog), coach_h), border_radius=7)

                target = run.coach.target_phase()
                hint_text = phase_hint(target)
                draw_bubble_hint(screen, font, run.player_x + 36, run.player_y - 82, hint_text)

                source = "SERIAL" if state.using_serial else "KEYBOARD"
                head = font_small.render(
                    f"{run.level_name} - {run.level_desc}   Source:{source}   You:{phase_name(state.phase)}",
                    True,
                    (234, 244, 250),
                )
                screen.blit(head, (24, 46))

                if app_state == "challenge":
                    hp_txt = font.render(f"HP {run.hp}", True, (239, 248, 255))
                    streak_txt = font.render(f"Streak {run.streak}", True, (239, 248, 255))
                    dist_txt = font.render(f"Distance {int(run.distance)}/{int(run.goal_distance)}", True, (239, 248, 255))
                    screen.blit(hp_txt, (24, 74))
                    screen.blit(streak_txt, (120, 74))
                    screen.blit(dist_txt, (250, 74))
                else:
                    zen_txt = font.render("Zen mode: no fail condition, press Esc to menu", True, (239, 248, 255))
                    time_txt = font.render(f"Session {int(run.session_time)}s", True, (239, 248, 255))
                    screen.blit(zen_txt, (24, 74))
                    screen.blit(time_txt, (24, 102))

                if run.intro_timer > 0:
                    intro_box = pygame.Rect(w // 2 - 250, h // 2 - 70, 500, 130)
                    pygame.draw.rect(screen, (253, 242, 216), intro_box, border_radius=22)
                    t1 = font_big.render(run.level_name if app_state == "challenge" else "Zen Mode", True, (82, 64, 44))
                    t2 = font.render(run.level_desc, True, (90, 70, 50))
                    t3 = font_small.render("Breathe naturally and follow the bubble cue", True, (102, 79, 57))
                    screen.blit(t1, (intro_box.centerx - t1.get_width() // 2, intro_box.y + 20))
                    screen.blit(t2, (intro_box.centerx - t2.get_width() // 2, intro_box.y + 66))
                    screen.blit(t3, (intro_box.centerx - t3.get_width() // 2, intro_box.y + 94))

        if app_state in ("challenge_done", "challenge_fail"):
            panel = pygame.Rect(w // 2 - 260, h // 2 - 110, 520, 220)
            pygame.draw.rect(screen, (250, 240, 213), panel, border_radius=24)
            title = font_big.render(final_text, True, (88, 68, 50))
            score = font_big.render(f"Final Score {final_score}", True, (88, 68, 50))
            hint = font.render("Press 1 for Challenge, 2 for Zen, R for Menu", True, (88, 68, 50))
            screen.blit(title, (panel.centerx - title.get_width() // 2, panel.y + 38))
            screen.blit(score, (panel.centerx - score.get_width() // 2, panel.y + 90))
            screen.blit(hint, (panel.centerx - hint.get_width() // 2, panel.y + 152))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

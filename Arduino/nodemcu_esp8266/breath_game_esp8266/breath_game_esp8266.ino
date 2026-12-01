/*
  BreathRing NodeMCU ESP8266 game-compatible path.

  This first port uses raw A0 counts only. It does not calculate voltage or
  absolute resistance because the clone's A0 front end and physical divider
  have not been verified.

  Output after calibration:
    ms=<device uptime>,raw=<count>,filtered=<count>,amp=0.xxx,phase=IN|HOLD|EX
*/

const int SENSOR_PIN = A0;
const unsigned long SERIAL_BAUD = 9600;
const unsigned long SAMPLE_MS = 100;   // 10 Hz starting point
// The worn-belt test measured a roughly 12.5 s breathing period.  Use a full
// cycle for startup calibration so both inhale and exhale are represented.
const unsigned long CALIB_MS = 15000;
const int OVERSAMPLE_N = 8;

const float LP_ALPHA = 0.22f;
const float ADAPT_RATE = 0.0005f;
const float MIN_RAW_SPAN = 12.0f;
const float PHASE_SLOPE_THRESHOLD = 0.015f;
const int PHASE_CONFIRM_SAMPLES = 2;

// Verified on the worn belt with the 3V3 -> 1 kOhm -> A0 -> belt -> GND
// divider: exhale raises the ADC value and inhale lowers it.
const bool RAW_INCREASE_IS_INHALE = false;

unsigned long calibrationStartMs = 0;
unsigned long lastSampleMs = 0;

bool calibrated = false;
float rawFiltered = 0.0f;
float rawMin = 1023.0f;
float rawMax = 0.0f;
float previousAmp = 0.0f;
int phaseState = 2;  // 1 IN, 2 HOLD, 0 EX
int phaseCandidate = 2;
int phaseCandidateCount = 0;

int readRawAveraged() {
  unsigned long sum = 0;
  for (int i = 0; i < OVERSAMPLE_N; ++i) {
    sum += analogRead(SENSOR_PIN);
    delayMicroseconds(250);
  }
  return (int)(sum / OVERSAMPLE_N);
}

const char* phaseText(int phase) {
  if (phase == 1) return "IN";
  if (phase == 0) return "EX";
  return "HOLD";
}

int classifyPhase(float slope) {
  int desired = 2;
  if (slope > PHASE_SLOPE_THRESHOLD) {
    desired = RAW_INCREASE_IS_INHALE ? 1 : 0;
  } else if (slope < -PHASE_SLOPE_THRESHOLD) {
    desired = RAW_INCREASE_IS_INHALE ? 0 : 1;
  }

  if (desired == phaseState) {
    phaseCandidate = desired;
    phaseCandidateCount = 0;
  } else if (desired == phaseCandidate) {
    phaseCandidateCount++;
  } else {
    phaseCandidate = desired;
    phaseCandidateCount = 1;
  }

  if (phaseCandidateCount >= PHASE_CONFIRM_SAMPLES) {
    phaseState = phaseCandidate;
    phaseCandidateCount = 0;
  }
  return phaseState;
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(50);
  analogRead(SENSOR_PIN);
  calibrationStartMs = millis();
  Serial.println("status=CALIBRATING");
}

void loop() {
  unsigned long now = millis();
  if (now - lastSampleMs < SAMPLE_MS) {
    yield();
    return;
  }
  lastSampleMs = now;

  int raw = readRawAveraged();
  if (rawFiltered == 0.0f) rawFiltered = (float)raw;
  rawFiltered = (1.0f - LP_ALPHA) * rawFiltered + LP_ALPHA * (float)raw;

  if (!calibrated) {
    if (rawFiltered < rawMin) rawMin = rawFiltered;
    if (rawFiltered > rawMax) rawMax = rawFiltered;

    Serial.print("raw=");
    Serial.print(raw);
    Serial.print(",status=CALIBRATING,ms=");
    Serial.println(now - calibrationStartMs);

    if (now - calibrationStartMs >= CALIB_MS) {
      calibrated = true;
      if (rawMax - rawMin < MIN_RAW_SPAN) rawMax = rawMin + MIN_RAW_SPAN;
      previousAmp = (rawFiltered - rawMin) / (rawMax - rawMin);
      Serial.println("status=CAL_DONE");
    }
    yield();
    return;
  }

  if (rawFiltered < rawMin) rawMin = rawFiltered;
  else rawMin += ADAPT_RATE * (rawFiltered - rawMin);

  if (rawFiltered > rawMax) rawMax = rawFiltered;
  else rawMax += ADAPT_RATE * (rawFiltered - rawMax);

  float span = rawMax - rawMin;
  if (span < MIN_RAW_SPAN) span = MIN_RAW_SPAN;
  float amp = (rawFiltered - rawMin) / span;
  if (amp < 0.0f) amp = 0.0f;
  if (amp > 1.0f) amp = 1.0f;

  float slope = amp - previousAmp;
  previousAmp = amp;
  int phase = classifyPhase(slope);

  Serial.print("ms=");
  Serial.print(now);
  Serial.print(",raw=");
  Serial.print(raw);
  Serial.print(",filtered=");
  Serial.print(rawFiltered, 3);
  Serial.print(",amp=");
  Serial.print(amp, 3);
  Serial.print(",phase=");
  Serial.println(phaseText(phase));
  yield();
}

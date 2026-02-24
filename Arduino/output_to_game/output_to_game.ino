/*
  BreathRing test5.ino

  Designed from the verified "it_is_working.ino" logic.
  Output is simplified for game integration.

  Default wiring (matches it_is_working formula):
    5V ---- R_sensor(breath belt) ---- A0 ---- R_fixed ---- GND

  For this wiring:
    Vout = Vin * R_fixed / (R_sensor + R_fixed)
    R_sensor = R_fixed * (Vin / Vout - 1)

  Recommended fixed resistor with your verified setup:
    R_fixed = 470 + 470 = 940 ohm
*/

const int PIN_SENSOR = A0;

// Electrical constants
const float VIN = 5.0f;
const float VREF_ADC = 5.0f;       // analogReference(DEFAULT)
const float R_FIXED = 940.0f;      // 470 + 470

// Divider mode switch (keep default = 0)
// 0: 5V -> R_sensor -> A0 -> R_fixed -> GND  (it_is_working mode)
//    R_sensor = R_FIXED * (VIN / Vout - 1)
// 1: 5V -> R_fixed -> A0 -> R_sensor -> GND
//    R_sensor = R_FIXED * Vout / (VIN - Vout)
const int DIVIDER_MODE = 0;

// Runtime settings
const unsigned long SAMPLE_MS = 100;     // 10 Hz (same as it_is_working.ino)
const unsigned long CALIB_MS = 5000;    // startup calibration
const int OVERSAMPLE_N = 8;             // average N ADC samples

// Signal parameters
const float LP_ALPHA = 0.22f;           // low-pass filter alpha
const float MIN_SPAN_OHM = 6.0f;        // minimum normalization span
const float ADAPT_RATE = 0.0005f;       // drift adaptation
const float SLOPE_TH_MIN_OHM = 0.30f;   // minimum slope threshold (ohm/sample)
const float NOISE_ALPHA = 0.08f;        // slope-noise estimator speed
const float NOISE_MULT = 2.2f;          // dynamic threshold multiplier
const int PHASE_CONFIRM_SAMPLES = 3;    // debounce for phase switch

unsigned long t0 = 0;
unsigned long tLast = 0;

bool calibrated = false;
float rFilt = 0.0f;
float rMin = 1e9f;
float rMax = 0.0f;
float prevRFilt = 0.0f;
float slopeNoise = 0.0f;
int phaseState = 2;       // 1 IN, 2 HOLD, 0 EX
int phaseCandidate = 2;
int phaseCandidateCount = 0;

float readVout() {
  long sum = 0;
  for (int i = 0; i < OVERSAMPLE_N; i++) {
    sum += analogRead(PIN_SENSOR);
  }
  float adc = (float)sum / (float)OVERSAMPLE_N;
  return adc * (VREF_ADC / 1023.0f);
}

float voutToRs(float vout) {
  if (DIVIDER_MODE == 0) {
    // 5V -> R_sensor -> A0 -> R_fixed -> GND
    if (vout < 0.02f) vout = 0.02f;
    return R_FIXED * (VIN / vout - 1.0f);
  } else {
    // 5V -> R_fixed -> A0 -> R_sensor -> GND
    float denom = VIN - vout;
    if (denom < 0.02f) denom = 0.02f;
    return R_FIXED * vout / denom;
  }
}

const char* phaseToText(int p) {
  if (p == 1) return "IN";
  if (p == 0) return "EX";
  return "HOLD";
}

const char* detectPhase(float slopeOhm) {
  float absSlope = abs(slopeOhm);
  // Estimate noise floor from small-slope samples only,
  // so transition edges do not inflate HOLD threshold.
  float noiseGate = max(SLOPE_TH_MIN_OHM * 2.0f, slopeNoise * 2.0f);
  if (slopeNoise < 1e-3f || absSlope < noiseGate) {
    slopeNoise = (1.0f - NOISE_ALPHA) * slopeNoise + NOISE_ALPHA * absSlope;
  }

  // Simple rule (given your sensor direction):
  // resistance up   -> EX
  // resistance down -> IN
  // small change    -> HOLD
  float th = max(SLOPE_TH_MIN_OHM, slopeNoise * NOISE_MULT);
  int desired = 2;
  if (slopeOhm >= th) desired = 0;       // EX
  else if (slopeOhm <= -th) desired = 1; // IN

  // Debounce to suppress one-sample jitter.
  if (desired == phaseState) {
    phaseCandidate = desired;
    phaseCandidateCount = 0;
  } else {
    if (desired == phaseCandidate) phaseCandidateCount++;
    else {
      phaseCandidate = desired;
      phaseCandidateCount = 1;
    }
    if (phaseCandidateCount >= PHASE_CONFIRM_SAMPLES) {
      phaseState = phaseCandidate;
      phaseCandidateCount = 0;
    }
  }

  return phaseToText(phaseState);
}

void setup() {
  Serial.begin(115200);
  analogReference(DEFAULT);
  delay(50);
  analogRead(PIN_SENSOR);  // discard first read
  t0 = millis();
}

void loop() {
  unsigned long now = millis();
  if (now - tLast < SAMPLE_MS) return;
  tLast = now;

  float vout = readVout();
  if (vout <= 0.01f || vout >= (VIN - 0.01f)) {
    return;
  }
  float rs = voutToRs(vout);

  if (rFilt == 0.0f) rFilt = rs;
  rFilt = (1.0f - LP_ALPHA) * rFilt + LP_ALPHA * rs;

  if (!calibrated) {
    if (rFilt < rMin) rMin = rFilt;
    if (rFilt > rMax) rMax = rFilt;

    if (now - t0 >= CALIB_MS) {
      calibrated = true;
      if (rMax - rMin < MIN_SPAN_OHM) rMax = rMin + MIN_SPAN_OHM;
      prevRFilt = rFilt;  // avoid first-step fake spike
    }
    return;
  }

  // adaptive range tracking for slow drift
  if (rFilt < rMin) rMin = rFilt;
  else rMin += ADAPT_RATE * (rFilt - rMin);

  if (rFilt > rMax) rMax = rFilt;
  else rMax += ADAPT_RATE * (rFilt - rMax);

  float span = rMax - rMin;
  if (span < MIN_SPAN_OHM) span = MIN_SPAN_OHM;
  float amp = (rFilt - rMin) / span;
  if (amp < 0.0f) amp = 0.0f;
  if (amp > 1.0f) amp = 1.0f;

  float slopeOhm = rFilt - prevRFilt;
  prevRFilt = rFilt;
  const char* phase = detectPhase(slopeOhm);

  // Game-facing packet (compatible with current parsers):
  // rs + phase are the required fields; amp is optional extension.
  Serial.print("rs=");
  Serial.print(rFilt, 3);
  Serial.print(",phase=");
  Serial.print(phase);
  Serial.print(",amp=");
  Serial.println(amp, 3);
}

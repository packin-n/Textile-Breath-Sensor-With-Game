const int sensorPin = A0;

const float Vin = 5.0;
const float Rfixed = 470.0 + 470.0 ;   // sabit direnç (ohm)

const unsigned long periodMs = 100; // 10 Hz
unsigned long lastMeasure = 0;

void setup() {
  Serial.begin(115200);
}

void loop() {
  unsigned long now = millis();

  if (now - lastMeasure >= periodMs) {
    lastMeasure = now;

    int sensorValue = analogRead(sensorPin);
    float Vout = sensorValue * (Vin / 1023.0);

    // sıfıra bölme koruması
    if (Vout < 0.01) {
      Serial.println("Vout cok dusuk");
      return;
    }

    float Rsensor = Rfixed * (Vin / Vout - 1.0);

    //Serial.print("Rsensor: ");
    Serial.println(Rsensor);
    //Serial.println(" ohm");
  }
}

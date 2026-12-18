/*
 * DGA_ESP32_Test.ino - on-device test of the hybrid DGA edge model (version 2)
 *
 * TWO MODES - choose with AUTO_POWER_LOOP below, then upload.
 *
 * AUTO_POWER_LOOP 0  (board on USB, Serial Monitor at 115200 baud)
 *   1. Correctness: the 116 IEC TC 10 cases against the Python reference.
 *   2. Speed of the model and of the Duval Triangle alone, at 240, 160 and 80 MHz.
 *   3. Exact stack used by one diagnosis, measured in its own task.
 *   4. Flash and heap.
 *
 * AUTO_POWER_LOOP 1  (board on a 5 V supply through a multimeter, no USB)
 *   Repeats for ever, with no computer needed:
 *     240 MHz idle 15 s -> 240 MHz inference 15 s ->
 *     160 MHz idle 15 s -> 160 MHz inference 15 s ->
 *      80 MHz idle 15 s ->  80 MHz inference 15 s -> again
 *   The onboard LED (GPIO 2) blinks before each phase so you know where you are:
 *     3 blinks = 240 MHz, 2 blinks = 160 MHz, 1 blink = 80 MHz  -> IDLE starts
 *     one long 1 s flash                                        -> INFERENCE starts
 *   The LED is off during every 15 s measurement window.
 *
 * Board: classic ESP32 (ESP32-WROOM-32 DevKit) or ESP32-S3. Keep all files in this folder.
 */

#include <Arduino.h>
#include "esp_timer.h"
#include "esp_heap_caps.h"

extern "C" {
#include "dga_infer.h"
}
#include "test_vectors.h"

#define AUTO_POWER_LOOP 0              // 0 = tests over USB, 1 = power measurement on 5 V supply

static const int      LED_PIN        = 2;      // onboard LED on most ESP32 DevKits
static const int      TIMING_RUNS    = 1000;
static const float    PROB_TOLERANCE = 1e-4f;
static const uint32_t PHASE_MS       = 15000;  // length of each power phase
static const uint32_t CLOCKS[3]      = {240, 160, 80};

volatile float g_sink = 0.0f;                  // keeps the compiler from removing calls

static const char *className(int c) { return c >= 0 ? DGA_CLASS_NAMES[c] : "LAB"; }

static inline void runOne(int i) {
  const test_vector_t &v = TEST_VECTORS[i % N_VECTORS];
  g_sink += dga_diagnose(v.gas[0], v.gas[1], v.gas[2], v.gas[3], v.gas[4]).confidence;
}
static inline void runDuval(int i) {
  const test_vector_t &v = TEST_VECTORS[i % N_VECTORS];
  char z[3];
  dga_duval_only(v.gas[1], v.gas[3], v.gas[2], z);   // CH4, C2H4, C2H2
  g_sink += (float)z[0];
}

// ---------------------------------------------------------------- 1. correctness
static void testCorrectness() {
  int labelAgree = 0, sourceAgree = 0, correct = 0, deferred = 0;
  float maxDiff = 0.0f;
  Serial.println("\n== 1. Correctness on 116 IEC TC 10 cases ==");
  for (int i = 0; i < N_VECTORS; i++) {
    const test_vector_t &v = TEST_VECTORS[i];
    dga_result_t r = dga_diagnose(v.gas[0], v.gas[1], v.gas[2], v.gas[3], v.gas[4]);
    float d = 0.0f;
    for (int k = 0; k < DGA_N_CLASSES; k++) d = fmaxf(d, fabsf(r.prob[k] - v.py_prob[k]));
    if (d > maxDiff) maxDiff = d;
    bool labelOk = (r.cls == v.py_cls), srcOk = (r.source == v.py_src);
    labelAgree += labelOk; sourceAgree += srcOk;
    correct += (r.cls == v.true_cls); deferred += (r.source == DGA_SRC_DUVAL);
    if (!labelOk || !srcOk || d > PROB_TOLERANCE)
      Serial.printf("  MISMATCH case %d: ESP32 %s, Python %s, prob diff %.2e\n", i, className(r.cls), className(v.py_cls), d);
  }
  Serial.printf("  Label agreement with Python   : %d / %d\n", labelAgree, N_VECTORS);
  Serial.printf("  Source agreement (model/Duval): %d / %d\n", sourceAgree, N_VECTORS);
  Serial.printf("  Largest probability difference: %.2e\n", maxDiff);
  Serial.printf("  Accuracy vs inspected fault   : %d / %d (paper: 94)\n", correct, N_VECTORS);
  Serial.printf("  Deferred to Duval Triangle    : %d / %d (paper: 8)\n", deferred, N_VECTORS);
  Serial.printf("  RESULT: %s\n", (labelAgree == N_VECTORS && sourceAgree == N_VECTORS && maxDiff <= PROB_TOLERANCE) ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------- 2. speed at three clocks
static void timeIt(void (*fn)(int), double *meanUs, double *meanCycles, int64_t *minUs, int64_t *maxUs) {
  for (int i = 0; i < N_VECTORS; i++) fn(i);            // warm-up (flash cache)
  int64_t tot = 0, mn = INT64_MAX, mx = 0; uint64_t cyc = 0;
  for (int n = 0; n < TIMING_RUNS; n++) {
    uint32_t c0 = ESP.getCycleCount(); int64_t t0 = esp_timer_get_time();
    fn(n);
    int64_t dt = esp_timer_get_time() - t0; uint32_t dc = ESP.getCycleCount() - c0;
    tot += dt; cyc += dc; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
  }
  *meanUs = (double)tot / TIMING_RUNS; *meanCycles = (double)cyc / TIMING_RUNS; *minUs = mn; *maxUs = mx;
}

static void testSpeed() {
  Serial.println("\n== 2. Speed (1000 calls each) ==");
  Serial.println("  Clock | Model mean us | cycles | min-max us | Duval alone mean us | cycles");
  for (int k = 0; k < 3; k++) {
    Serial.flush();
    setCpuFrequencyMhz(CLOCKS[k]);
    delay(50);
    double mU, mC, dU, dC; int64_t a, b, c, d;
    timeIt(runOne, &mU, &mC, &a, &b);
    timeIt(runDuval, &dU, &dC, &c, &d);
    Serial.printf("  %3lu MHz | %8.1f | %7.0f | %lld-%lld | %8.2f | %6.0f\n",
                  (unsigned long)getCpuFrequencyMhz(), mU, mC, (long long)a, (long long)b, dU, dC);
  }
  setCpuFrequencyMhz(240);
  delay(50);
}

// ---------------------------------------------------------------- 3. exact stack in its own task
static const uint32_t TASK_STACK = 6144;
static volatile UBaseType_t g_taskFree = 0;
static volatile bool g_taskDone = false;

static void stackTask(void *) {
  for (int i = 0; i < N_VECTORS; i++) runOne(i);      // every path through the trees
  g_taskFree = uxTaskGetStackHighWaterMark(NULL);
  g_taskDone = true;
  vTaskDelete(NULL);
}

static void testMemory() {
  Serial.println("\n== 3. Memory ==");
  size_t heapBefore = heap_caps_get_free_size(MALLOC_CAP_8BIT);
  g_taskDone = false;
  xTaskCreate(stackTask, "dga_stack", TASK_STACK, NULL, 1, NULL);
  while (!g_taskDone) delay(5);
  delay(20);
  size_t heapAfter = heap_caps_get_free_size(MALLOC_CAP_8BIT);
  Serial.printf("  Stack of a task that only runs diagnoses: %lu of %lu bytes used\n",
                (unsigned long)(TASK_STACK - g_taskFree), (unsigned long)TASK_STACK);
  Serial.println("  (includes the task's own start-up overhead)");
  Serial.printf("  Sketch size (flash): %lu bytes\n", (unsigned long)ESP.getSketchSize());
  Serial.printf("  Free heap          : %u bytes (change: %d)\n", (unsigned)heapAfter, (int)heapAfter - (int)heapBefore);
}

// ---------------------------------------------------------------- power mode (no computer)
static void blink(int n, int onMs, int offMs) {
  for (int i = 0; i < n; i++) { digitalWrite(LED_PIN, HIGH); delay(onMs); digitalWrite(LED_PIN, LOW); delay(offMs); }
}

static void powerLoop() {
  for (;;) {
    for (int k = 0; k < 3; k++) {
      setCpuFrequencyMhz(CLOCKS[k]);
      blink(3 - k, 200, 300);                          // 3, 2 or 1 blinks = 240, 160 or 80 MHz
      delay(1000);                                     // LED off, let the meter settle
      delay(PHASE_MS);                                 // IDLE window: read the meter
      blink(1, 1000, 1000);                            // long flash = inference starts
      int64_t t0 = esp_timer_get_time(); int n = 0;
      while (esp_timer_get_time() - t0 < (int64_t)PHASE_MS * 1000) runOne(n++);   // INFERENCE window
      delay(500);
    }
  }
}

static void runAll() {
  Serial.println("\n========== DGA edge model on ESP32 (v2) ==========");
  Serial.printf("Chip: %s rev %d, %d core(s), flash %lu bytes\n", ESP.getChipModel(), ESP.getChipRevision(),
                ESP.getChipCores(), (unsigned long)ESP.getFlashChipSize());
  testCorrectness();
  testSpeed();
  testMemory();
  Serial.printf("\n(checksum %.3f)  Send 'r' to run again.\n", g_sink);
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
#if AUTO_POWER_LOOP
  delay(2000);
  powerLoop();                                         // never returns
#else
  Serial.begin(115200);
  delay(1500);
  runAll();
#endif
}

void loop() {
#if !AUTO_POWER_LOOP
  if (Serial.available() && Serial.read() == 'r') runAll();
#endif
  delay(10);
}

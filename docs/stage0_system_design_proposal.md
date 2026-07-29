# System Design: Detecting Intent-to-Speak Extracted from Low-Density EEG

**Problem Statement:** Design a system to detect when a person is about to speak using Electroencephalography (EEG) signals limited to a highly constrained sensor array of 2 to 4 electrodes. The critical threshold for intent-to-speak is explicitly defined as the **-500 ms to 0 ms window** relative to speech onset.

This is a binary classification problem:
*   **Class 0:** No intent to speak
*   **Class 1:** Intent to speak 

This report critically examines the feasibility of this architecture, blending practical constraints with state-of-the-art modeling (Riemannian geometry) and critically evaluating prevailing community assumptions on low-density Brain-Computer Interfaces (BCIs).

---

## 1. Problem Setup

### 1.1 Defining Positive and Negative Samples
In BCI research, defining the baseline (Class 0) is often more difficult than defining the active task (Class 1). Community forums frequently debate whether "No Intent" should be an active control state or a passive resting state. 
*   **Positive Sample (Class 1 - Intent to Speak):** The `-500 ms to 0 ms` window directly preceding the acoustic onset of speech. This window captures the Contingent Negative Variation (CNV), motor planning in the Supplementary Motor Area (SMA), and phonological encoding, stopping precisely at `0 ms` to avoid aggressive contamination by overt articulatory muscle movements (EMG).
*   **Negative Sample (Class 0 - No Intent):** If we define Class 0 as purely "resting state" (eyes open, relaxing), the classification becomes trivially easy but unusable in reality, as the classifier merely detects "attention vs inattention." We define Class 0 robustly by recording windows where the subject is actively listening, performing a cognitive delay task, or performing non-speech facial movements (like swallowing or blinking). 

### 1.2 Obtaining Ground Truth (Speech Onset)
A common critique of EEG speech literature is the poor alignment between the neural signal and the acoustic ground truth. Manual annotation is subjective and lacks millisecond precision.
**Our Approach:** 
We eschew manual marking in favor of a high-fidelity lapel microphone synchronized aggressively with the EEG amplifier via an LSL (Lab Streaming Layer) clock. 
1.  **Acoustic Recording:** We apply a rigorous Voice Activity Detector (VAD)—specifically a fast algorithmic approach like Silero VAD—to detect the exact acoustic onset at $T=0$.
2.  **Back-projection:** The exact $T=0$ timestamp is projected onto the neuro-timeseries. The epochs from $T_{-500}$ to $T_0$ are subsequently sliced as Class 1. 

---

## 2. Data Collection Plan

### 2.1 Experimental Protocol
A naive "speak when you want" continuous recording introduces devastating non-stationarity into the data. Instead, we propose a heavily structured **Cue-Delay-Action** paradigm.
1.  **Rest (2s):** Baseline recording.
2.  **Cue (1s):** Subject reads a word or short phrase on a screen.
3.  **Delay (1.5s - 2.5s jittered):** The subject prepares to say the word but must hold execution until the "Go" cue. This suppresses sensory ERPs (like the visual P300) from leaking into the motor execution window.
4.  **Action / No-Action:** A green cross (Go) or red circle (No-Go) appears. If green, the subject speaks. If red, they remain silent.
*   **Class 1 Extraction:** The 500 ms entirely *preceding* the acoustic onset during the "Go" state.
*   **Class 0 Extraction:** The equivalent 500 ms window following a "No-Go" cue. 

### 2.2 Sample Size and Assumptions
*   **Subjects:** Due to extraordinary inter-subject variability in BCI, we require **20 healthy subjects**.
*   **Trials:** 250 "Go" trials and 250 "No-Go" trials per subject (500 total). This yields roughly 10,000 viable epochs globally.
*   **Crucial Assumption:** We assume that the user's motor-planning latency is relatively consistent and that the -500 ms window captures the true neural initiation rather than preemptive micro-muscle movements.

---

## 3. Hardware & Electrode Choice

### 3.1 Device Parameters
*   **Device Type:** We require a consumer-grade, semi-dry or gel-based EEG system (e.g., OpenBCI Cyton or a modified Emotiv EPOC). Dry electrodes, while desirable, often suffer from impedance irregularities that destroy the signal in an already heavily constrained 4-channel environment.
*   **Sampling Rate:** Minimum **250 Hz**, ideally **500 Hz**. A higher sampling rate gives algorithms like Tangent Space mapping more temporal data points to estimate stable covariance matrices.

### 3.2 Exact Electrode Placement (Maximum 4 electrodes)
The traditional BCI community often advocates for distributed 10-20 system placements to maximize topographical variety. However, for a 4-channel constraint isolating *intent to speak*, spatial focus is mandatory.

1.  **FCz (Midline Frontocentral):** Covers the Supplementary Motor Area (SMA). The SMA is heavily involved in the sequencing and initiation of voluntary movements, including speech. This is the primary source of the Readiness Potential (Bereitschaftspotential).
2.  **C3 (Left Central):** Positioned over the primary motor cortex (M1). Because speech articulation relies heavily on complex, lateralized motor planning (lips, tongue, jaw), capturing left-hemisphere motor activation is vital prior to execution.
3.  **F7 (Left Frontal):** Proximal to Broca's area (inferior frontal gyrus), the epicenter of speech production and phonological planning. 
4.  **Cz / C4 (Optional depending on 3 vs 4 channel limits):** Cz reinforces the SMA signal, or C4 bridges right-hemisphere motor coordination arrays. Assuming 4 channels, we select Cz.

*Reference:* M1 (Left mastoid) or Earlobes will serve as the reference/ground. 

---

## 4. Preprocessing

The preprocessing stage for low-density EEG is heavily debated. Researchers using 64-channel rigs rely entirely on Independent Component Analysis (ICA) or Artifact Subspace Reconstruction (ASR) to mathematically subtract eye-blinks and muscle noise. **With only 4 channels, ICA is completely mathematically unviable.** You cannot separate 15 independent artifact components using only 4 spatial mixtures. Doing so removes actual neural variance.

### 4.1 Heuristic Filtering and Artifact Rejection
*   **Bandpass Filtering:** Apply a zero-phase Butterworth bandpass filter from **0.5 Hz to 45 Hz**. 
    *   The 0.5 Hz highpass removes baseline drift and slow sweat potentials.
    *   The 45 Hz lowpass cuts off line noise (50/60Hz) while leaving the vital high-Beta band intact, which desynchronizes heavily prior to motor execution. 
*   **Artifact Rejection via Thresholding:** Instead of trying to mathematically "clean" eyeblinks with 4 channels, we use an aggressive **Amplitude Thresholding Filter**. Any epoch where the signal exceeds `±75 µV` across any channel is simply dropped. With a robust experimental design (250 trials), dropping 15% of trials to facial movement is far safer than corrupting the data with pseudo-ICA.

### 4.2 Window Extraction
The continuous filtered data streams are sliced into isolated matrices covering `-500 ms` to `0 ms` using the LSL timestamps mapped from the audio onset. Assuming a 250 Hz sampling rate, each trial becomes a matrix of shape `[4 channels x 125 timeframes]`.

---

## 5. Modeling

We propose evaluating two contrasting methodologies: **Riemannian geometry-based classification** (traditional, robust ML) versus **Compact Deep Learning** (specifically EEGNet). 

### 5.1 Primary Approach: Riemannian Geometry (Tangent Space Mapping)
The BCI community generally agrees that spatial covariance matrices hold the most robust representations of EEG intention because they inherently capture the interactions *between* diverse brain regions. 

1.  **Input Representation:** The `[4 x 125]` EEG matrix is converted into a `4 x 4` Spatial Covariance Matrix (SCM). The SCM is Symmetric Positive Definite (SPD). 
2.  **Why it works on 4 channels:** Even though 4 channels is tiny, the relationship (variance and covariance) between F7 (language planning), C3 (motor), and FCz (initiation) is highly distinct during speech vs non-speech. 
3.  **Tangent Space Mapping:** Because SCMs exist on a non-Euclidean Riemannian manifold, classical algorithms (like SVMs) fail to separate them linearly. We project these `4 x 4` matrices into a local Euclidean "Tangent Space" around the Frechet Mean of the dataset.
4.  **Classification:** Once in Tangent Space, the data becomes a simple flat vector of 6 features (for 4 channels). A robust `scikit-learn` Logistic Regression or Support Vector Machine (SVM) evaluates the vector.

*Critique:* This approach is vastly superior to Convolutional Neural Networks when data is scarce and spatial resolution is heavily constrained. It provides immense robustness against non-stationarities.

### 5.2 Secondary Approach: EEGNet (Compact DL)
While DL frequently overfits low-channel BCI data, **EEGNet** (Lawhern et al.) is an exception.
1.  **Input:** The raw `[4 x 125]` time-series matrix.
2.  **Mechanics:** EEGNet uses depth-wise and separable convolutions. This dramatically reduces the number of parameters to train, preventing the model from merely memorizing noise.
3.  **Why it works:** It autonomously learns to replicate both temporal frequency filters (like finding the Beta-band desynchronization curve) and spatial filters in parallel. 

---

## 6. Training & Loss

### 6.1 Training Setup
*   **Inter-subject Variability limits generalization.** Relying purely on Cross-Subject modeling with 4 channels is mathematically perilous because individual motor cortex folding (sulci/gyri) misaligns the 4 electrodes across different skulls.
*   **Evaluation splits:** 
    1.  **Within-Subject Analysis (Primary):** For a given subject, we employ 5-Fold Stratified Cross-Validation on their 500 trials. 
    2.  **Cross-Subject Analysis (Leave-One-Subject-Out - LOSO):** We train on 19 subjects and test on the 1 entirely unseen subject to evaluate zero-shot BCI potential. Transfer Learning via Riemann Alignment can be applied here to force the unseen subject's covariance manifold to center over the training group's mean.

### 6.2 Loss Function and Evaluation Metrics
*   **Loss Function:** For the EEGNet model, we utilize **Binary Cross-Entropy (BCE)** loss. If Class 0 instances vastly outnumber Class 1 instances in real-world deployment, we apply a weighted Focal Loss to penalize confident misclassifications of intent.
*   **Evaluation Metrics:**
    *   **Accuracy** is misleading in imbalanced scenarios. 
    *   **F1-Score** is the primary metric, evaluating the harmonic mean of precision and recall.
    *   **False Positive Rate (FPR):** In a consumer BCI, accidental speech triggering (false positives) is a catastrophic user experience flaw. We will actively limit FPR at the expense of sensitivity.

---

## 7. Expected Performance (Critical Appraisal)

### 7.1 Realistic Accuracy 
*   **Within-Subject:** With 4 optimally placed electrodes mapping F7/C3/FCz, and using Tangent Space classification, we realistically expect **72% – 78% accuracy**. This is well above the chance level (50%) but acknowledges the immense loss of spatial resolution compared to 64-channel rigs (which often hit 85-90%).
*   **Cross-Subject (Zero-Shot):** Without calibration, performance will crater to **55% – 62%**. Skulls differ in thickness, shifting signal phase, and 4 electrodes cannot triangulate disparate anatomical structures gracefully. Applying Riemannian Procrustes alignment can partially recover this to ~65%. 

### 7.2 Detection Latency
The specified window is `-500 ms` to `0ms`. Realistically, the "readiness" signal (SMA activation at FCz) begins weakly around `-800 ms`, while primary motor cortex (C3) spikes intensely around `-200 ms` as articulate commands are fired downward to the brainstem.
Therefore, the model is likely only making high-confidence predictions in the `-250 ms to -50 ms` latency envelope. If a real-time sliding window passes over this data, the trigger to a software application would fire ~150 ms *before* the physical voice breaks the silence. 

### Conclusion
Building an intent-to-speak BCI with 2 to 4 electrodes is mechanically constrained by extreme signal attenuation and spatial aliasing. However, through hyper-targeted spatial placement prioritizing Broca's area and the SMA, coupled with the artifact-resistant mathematical framework of Riemannian spatial covariance mapping, a functional within-subject prototype is highly feasible and capable of demonstrating actionable pre-speech latency.

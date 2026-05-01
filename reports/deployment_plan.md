# Malaria Model Deployment Plan

## 1. Scalability
To deploy this diagnostic model at scale across health clinics with varying internet connectivity, we will rely on **TFLite edge deployment**. The base Keras model will be quantized into an 8-bit `model_quantized.tflite` file. This reduces the memory footprint significantly while maintaining predictive accuracy, enabling it to run directly on smartphones and local IoT microscope attachments without requiring expensive cloud GPU infrastructure.

## 2. API Design
For centralized cloud deployments or connected clinics, we designed a **FastAPI REST API**. 
The API is containerized using Docker to ensure environment consistency. It receives image payloads via `multipart/form-data`, applies the exact preprocessing pipeline used in training, and runs MC Dropout for 20 inference passes. The response returns a JSON object containing the prediction, raw confidence, uncertainty variance, and triage classification. Using an async framework ensures high throughput capable of handling simultaneous slide batch requests from multiple network nodes.

## 3. Ethical Considerations
The model is strictly designed as a **Decision Support System**, not an autonomous diagnostic replacement. Malaria diagnosis involves significant nuance depending on patient history and endemic regional strains. False negatives here can be fatal, while false positives waste antimalarial supplies. We mitigate these risks by outputting an Uncertainty estimate. High-uncertainty cases are automatically flagged for human review, ensuring the algorithm augments rather than replaces pathologist expertise.

## 4. Real-world Integration
The hardware integration envisions a digital camera mounted on a standard light microscope. 
1. The microscopist prepares a blood smear slide.
2. The camera captures raw microscopic viewfields.
3. A local edge device applies a bounding-box step (or simply extracts centered cell crops) and sends the standardized 64x64 cell patches to the deployment tool.
4. The Graduation App or Edge App runs inference. 
5. The UI displays the Triage color (GREEN/YELLOW/RED) overlaying the cell with a Grad-CAM interpretation to build user trust.

## 5. Limitations
- **Distribution Shift:** The model was trained heavily on the NIH dataset. Performance could degrade significantly if deploying in clinics using different staining protocols (e.g., Leishman vs Giemsa) or differing illumination settings. Continuous calibration is necessary.
- **Parasite Life Stage:** The model is an aggregated binary classifier and might struggle to differentiate between different Plasmodium species or accurately flag extremely early ring stages.
- **Hardware Variation:** Variability in camera noise and resolution must be accounted for via rigorous affine and spatial augmentations before full deployment. 

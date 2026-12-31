# Abdulaziz Arab | AI portfolio

Final-year Artificial Intelligence student at the University of Jeddah. I work on conversational memory and computer vision, with a focus on how models behave under tighter budgets or lower image quality.

[LinkedIn](https://www.linkedin.com/in/abdulaziz-arab-473a32459/) · Seeking a summer co-op from 20 June to 12 August 2027

## Selected projects

### 1. [Memtalist · Conversational memory](memtalist/)

I co-designed FactReveal to check people, dates and sources before merging repeated facts. In a team pilot, stored text tokens fell by **70.5% on one LoCoMo excerpt** and **89.9% on one PersonaMem excerpt**. At a 220-token evidence budget, the system answered 18 of 45 questions correctly versus 26 for Raw RAG. The project notes explain this trade-off.

### 2. [Saudi license plate recognition](saudi-plates/)

I compared EasyOCR and a character CNN after YOLOv8n detection across **35 image conditions**. A simulation on 331 matched samples routed uncertain readings to Gemini. Requests fell by **30.5%**, while exact plate accuracy went from 68.0% to 66.2%.

[Inspect the threshold sweep](saudi-plates/hybrid_cv_llm_sim.csv)

### 3. [Aerial image super-resolution and segmentation](potsdam/)

I trained a PyTorch autoencoder to upscale aerial images by **4×** and predict six land-cover classes. On 480 validation patches it reached **28.34 dB PSNR** and **0.7543 SSIM**. The team’s multi-model pipeline performed better on segmentation.

## Robotics

- **Third place with Team Falcore** in the Saqr Drone Competition at Robocon 2025.
- Completed 20 hours of hands-on drone assembly, soldering and programming at Drones Academy.
- [Fly Rover](fly_rover/) is a separate Python and ESP32-S3 obstacle avoidance experiment tested in simulation. Hardware validation is pending.

The academic projects are team efforts. Raw datasets, credentials, individual plate strings and model weights are excluded. Check team permissions before redistributing materials.

---
title: NSL Sign Recognition Prototype
emoji: 🤟
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
short_description: Isolated Nigerian Sign Language recognition with YOLO26
---

# Nigerian Sign Language Sign Recognition Prototype

This Space demonstrates a YOLO26 model for **supported isolated NSL signs**.
Upload an image or capture one webcam frame to receive an annotated detection,
predicted label, and confidence score.

## Model file

Upload the selected model checkpoint as:

```text
model/best.pt
```

Use the valid A1 baseline checkpoint until corrected C2 training and evaluation
are complete. Do not deploy C1 as the final model because its external X/Y
label-mapping defect was identified during evaluation.

## Safety and scope

- The demo is not a continuous-sign or sentence translator.
- It does not store a user image, raw dataset, or API key in this repository.
- A prediction should be treated as assistive output, not as a definitive
  interpretation of a signer.

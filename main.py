import cv2
import numpy as np
from fer import FER
from PIL import Image, ImageDraw, ImageFont
import argparse
from PIL import Image

def load_persona(emotion, target_size=(200, 200)):
    import os
    path = f"assets/{emotion}.png"
    if not os.path.exists(path):
        # fallback if image missing
        print(f"[WARN] Missing image for {emotion}, using blank placeholder")
        return Image.new("RGBA", target_size, (255, 255, 255, 0))

    img = Image.open(path).convert("RGBA")
    return img.resize(target_size)






# ============================================
# Paste PIL image (emoji) onto OpenCV frame
# ============================================
def paste_pil_on_cv2(cv2_img, pil_img, x, y):
    cv2_rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    pil_bg = Image.fromarray(cv2_rgb)
    pil_bg.paste(pil_img, (x, y), pil_img)
    return cv2.cvtColor(np.array(pil_bg), cv2.COLOR_RGB2BGR)


# =============================
# Main emotion detection logic
# =============================
def main(source=0, scale=0.75, display=True):
    cap = cv2.VideoCapture(source)
    detector = FER(mtcnn=True)  # Faster face detection

    persona_cache = {}
    prev_dominant = None
    stable_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for speed
        if scale != 1.0:
            frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)

        # Convert to RGB for FER
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            faces = detector.detect_emotions(rgb)
        except Exception as e:
            print("Detection error:", e)
            faces = []

        for face in faces:
            box = face.get("box", None)
            emotions = face.get("emotions", {})
            if box is None or not emotions:
                continue

            x, y, w, h = box
            dominant = max(emotions.items(), key=lambda kv: kv[1])[0]

            # Stability check (avoid flicker)
            if dominant != prev_dominant:
                stable_counter += 1
                if stable_counter < 3:
                    continue
                prev_dominant = dominant
                stable_counter = 0

            # Persona overlay setup
            persona_w = int(w * 1.0)
            persona_h = int(persona_w * 1.0)
            key = (dominant, persona_w, persona_h)
            if key not in persona_cache:
                persona_cache[key] = load_persona(dominant, target_size=(persona_w, persona_h))
            persona_img = persona_cache[key]

            # Overlay above face
            overlay_x = x + int((w - persona_w) / 2)
            overlay_y = y - int(persona_h * 1.2)
            frame = paste_pil_on_cv2(frame, persona_img, overlay_x, overlay_y)

            # Draw face box and emotion text
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{dominant} {int(emotions[dominant] * 100)}%"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if display:
            cv2.imshow("AI Emotion Persona Overlay", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# =============================
# Run from command line
# =============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Face Emotion Persona Overlay")
    parser.add_argument("--source", type=int, default=0, help="Video source (0 webcam, or path to file)")
    parser.add_argument("--scale", type=float, default=0.75, help="Resize scale for input frames")
    args = parser.parse_args()
    main(source=args.source, scale=args.scale)

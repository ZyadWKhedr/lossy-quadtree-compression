# Dataset Documentation (Member 1)

- **Total images:** 20 personal photos (5 per category)
- **Raw location:** `data/raw/<category>/`
- **Processed target:** `data/processed/<category>/` (8-bit grayscale, longest side <= 512 px)

## Categories & Image Inventory

### 1. `category_1_outdoor` (5 photos)
- `outdoor_01.heic` — Cloudy sunset over the sea and city skyline
- `outdoor_02.heic` — Overcast highway / city road
- `outdoor_03.heic` — Dog standing by the sea / pier
- `outdoor_04.heic` — Outdoor street and mosque at night *(note: nighttime outdoor)*
- `outdoor_05.jpg` — Rainy palm trees and Corniche street

### 2. `category_2_indoor` (5 photos)
- `indoor_01.heic` — Wooden restaurant table with three pizzas
- `indoor_02.heic` — Seafood meal spread on indoor table
- `indoor_03.heic` — Pen drawing on a wooden indoor bench/desk
- `indoor_04.jpg` — Cat indoors *(note: contains Snapchat emoji overlay bar at bottom)*
- `indoor_05.png` — Warm-lit desk and wall indoors *(note: contains top/bottom black letterbox bars)*

### 3. `category_3_text_documents` (5 photos)
- `text_01.heic` — College lecture whiteboard (Predictive Coding notes)
- `text_02.jpg` — Handwritten Data Compression notebook page
- `text_03.jpg` — Handwritten SVM / optimization math notes
- `text_04.jpg` — Handwritten graph theory / network notes
- `text_05.jpg` — Handwritten constrained optimization notes

### 4. `category_4_low_light` (5 photos)
- `lowlight_01.heic` — Dark cinema screen during movie
- `lowlight_02.jpg` — Bibliotheca Alexandrina roof and night sky
- `lowlight_03.jpeg` — Dimly lit street at night
- `lowlight_04.jpeg` — Night street with person smiling at camera *(verify person's consent per project rules)*
- `lowlight_05.jpg` — Night cityscape / road *(note: rotated 90 degrees)*

## Notes for Member 1 Preprocessing
- **HEIC files (9 images):** `cv2.imread` and default `PIL.Image.open` cannot read `.heic` directly without `pillow-heif` (or converting/decoding to `.png`/`.jpg` during preprocessing into `data/processed/`).
- **Privacy / quality checks:** Confirm consent for the person visible in `lowlight_04.jpeg` (or swap it if needed), and optionally crop the black letterbox bars on `indoor_05.png` / emoji bar on `indoor_04.jpg` if you want cleaner grayscale inputs.

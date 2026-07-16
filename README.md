# Ingredient Scanner 🧾

Upload a photo of a dish and an AI vision model itemizes the ingredients it
recognizes — printed out like a grocery receipt, with a confidence score on
every line.

**Stack:** Python (Vercel Serverless Functions) + Hugging Face Inference API
for the AI/ML, vanilla HTML/CSS/JS for the frontend. No build step, no
heavy ML libraries bundled — deploys to Vercel's free tier in minutes.

## How it works

1. The browser reads your photo and base64-encodes it (`public/script.js`).
2. It's POSTed to `/api/detect`, a Python serverless function
   (`api/detect.py`).
3. That function calls two models on the **Hugging Face Inference API**:
   - `openai/clip-vit-base-patch32` — zero-shot image classification against
     a curated list of ~90 common ingredients. This produces the itemized
     ingredient list with confidence scores.
   - `nateraw/food` — a Food-101 fine-tuned classifier that guesses the dish
     name shown at the top of the receipt.
4. The results come back as JSON and get rendered into the receipt UI.

Because the actual model inference happens on Hugging Face's servers, the
Vercel function itself only needs the `requests` library — no PyTorch/
TensorFlow to bundle, no cold-start pain, well within Vercel's function size
limits.

## Project structure

```
food-ingredient-detector/
├── api/
│   └── detect.py        # Python serverless function (the AI/ML logic)
├── public/
│   ├── index.html        # Page markup
│   ├── style.css          # Kraft-paper receipt design system
│   └── script.js           # Upload, drag & drop, API call, rendering
├── requirements.txt      # Python deps for the Vercel function
├── vercel.json             # Function config (timeout)
├── .env.example
└── README.md
```

## 1. Get a free Hugging Face token

The AI models are called through Hugging Face's free Inference API.

1. Create a free account at [huggingface.co](https://huggingface.co/join).
2. Go to **Settings → Access Tokens** →
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Create a new token with **read** access (no need for write/fine-grained
   write permissions).
4. Copy it — you'll need it in the next step.

> Free tier notes: Hugging Face's free Inference API has rate limits and
> models "cold start" (spin up on first use), so the very first scan after
> a period of inactivity can take 15–25 seconds and occasionally needs a
> retry. This is expected — the UI tells the user this while it waits.

## 2. Run it locally

```bash
npm install -g vercel      # if you don't already have the Vercel CLI
cd food-ingredient-detector
cp .env.example .env       # then paste your real token into .env
vercel dev
```

`vercel dev` runs both the static frontend and the Python function locally,
exactly like production. Open the printed `localhost` URL, upload a food
photo, and hit **Scan ingredients**.

## 3. Deploy to Vercel

**Option A — CLI:**

```bash
vercel login
vercel                     # first deploy, follow the prompts
vercel env add HF_API_TOKEN production   # paste your token when prompted
vercel --prod
```

**Option B — GitHub + Vercel dashboard:**

1. Push this folder to a GitHub repo.
2. Go to [vercel.com/new](https://vercel.com/new) and import the repo.
3. Vercel auto-detects the Python function in `api/` and the static site in
   `public/` — no extra config needed.
4. Before the first deploy (or right after), go to **Project → Settings →
   Environment Variables** and add:
   - `HF_API_TOKEN` = your Hugging Face token
5. Deploy. Your scanner is live at `your-project.vercel.app`.

## Customizing

- **Ingredient vocabulary** — edit the `INGREDIENT_VOCAB` list at the top of
  `api/detect.py`. This is what the zero-shot model matches against, so
  add/remove ingredients relevant to your use case (e.g. add regional
  ingredients, allergens, or brand-name products).
- **Confidence threshold** — tweak `threshold = 0.045` in
  `_detect_ingredients()` to make the receipt stricter or more generous.
- **Dish classifier** — swap `DISH_MODEL` for any other food classification
  model on the Hugging Face Hub (search "food" under Image Classification).
- **Design** — all styling is in `public/style.css` via CSS variables at the
  top of the file (`--paper`, `--ink`, `--stamp-red`, etc).

## Troubleshooting

**`Failed to execute 'json' on 'Response': Unexpected end of JSON input`**
This means `/api/detect` returned an empty body — almost always a function
timeout, not a code error. Vercel kills a function that runs past its
duration limit and returns an empty `504`, which breaks `res.json()` on the
client. The two Hugging Face calls in `api/detect.py` already run in
parallel and use conservative per-call timeouts to avoid this, but if you
still see it:
- Check **Vercel dashboard → your project → Functions → Logs** (or run
  `vercel logs`) for the actual error/timeout.
- Confirm `HF_API_TOKEN` is set for the environment you're testing
  (Production vs Preview have separate env vars in Vercel).
- The very first request to a cold Hugging Face model can be slow — wait
  ~20s and try again; subsequent requests are much faster.
- If you've customized `vercel.json`'s `maxDuration`, make sure it's within
  what your Vercel plan allows (Hobby is capped lower than Pro; see
  [Vercel's function duration docs](https://vercel.com/docs/functions/configuring-functions/duration)).

**404 on `/api/detect`**
Means the Python function isn't being picked up. Make sure `api/detect.py`
is at the project root's `api/` folder (not nested inside `public/`) and
that `requirements.txt` is at the project root.

## Limitations

- This is a demo-grade ingredient *guesser*, not a nutrition or allergen
  authority — never use it to make safety decisions (allergies, medical
  diets). Always verify ingredients with the actual source/packaging.
- Zero-shot classification against a fixed vocabulary means it can only
  ever name ingredients that are in `INGREDIENT_VOCAB` — it won't invent
  labels outside that list.
- Accuracy depends heavily on photo quality, lighting, and how visually
  distinct the ingredients are (e.g. "salt" or "sugar" are essentially
  impossible to see in a photo and will rarely score high).
- Hugging Face's free Inference API has request-rate limits; for production
  use with real traffic, consider a paid HF Inference Endpoint or another
  hosted model provider.

## License

MIT — do whatever you'd like with this.

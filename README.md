# EcoSort: ML waste classification website

Upload a photo of waste, and the website tells you what it is (cardboard, glass, metal,
paper, plastic or trash) and how to dispose of it.

Everything runs on **your own computer** at **http://localhost:8000**.

```
waste-classifier/
├── start.bat              double-click to run (Windows)
├── start.sh               run in a terminal (Mac / Linux)
├── frontend/              the website (HTML, CSS, JavaScript)
├── backend/               FastAPI server: serves the website + POST /predict
│   └── models/            your trained model goes here
└── ml/
    ├── train.py           training script
    └── train_colab.ipynb  same training, ready to run on free Google Colab
```

---

## Step 1: Install Python (one time)

1. Go to https://www.python.org/downloads/ and install **Python 3.11** (3.10 and 3.12 also work).
2. **Windows:** on the first installer screen, tick **"Add python.exe to PATH"**, then click Install Now.
3. To check it worked, open a new Command Prompt (Windows) or Terminal (Mac) and type:

   ```
   python --version
   ```

   On Mac, use `python3 --version`. You should see something like `Python 3.11.9`.

## Step 2: Unzip the project

Extract `waste-classifier.zip` somewhere easy to find, such as your Desktop or Documents.
On Windows, use right-click → **Extract All**. Don't run it from inside the zip.

## Step 3: Train the model on Google Colab (one time, about 20 minutes, free)

The website needs a trained model to make predictions. Training on Colab's free GPU is much
faster than on a laptop.

1. Go to https://colab.research.google.com and sign in with a Google account.
2. Click **File → Upload notebook** and choose `ml/train_colab.ipynb` from the project.
3. Click **Runtime → Change runtime type**, select **T4 GPU**, and click **Save**.
4. Click **Runtime → Run all**. If Colab warns that the notebook wasn't authored by Google,
   click **Run anyway**.
5. Wait for it to finish, about 15–25 minutes. The last cell downloads two files to your computer:
   `waste_model.keras` and `labels.json`.
6. Move **both files** into the project's `backend/models/` folder. Replace the existing
   `labels.json` if asked.

Your accuracy and confusion matrix appear in step 5 of the notebook. Screenshot them for your report.

## Step 4: Start the website

**Windows**

- Double-click **`start.bat`** in the project folder.
- If Windows shows "Windows protected your PC", click **More info → Run anyway**.

**Mac / Linux**

1. Open Terminal in the project folder. On Mac, right-click the folder → **New Terminal at Folder**.
2. Run:

   ```
   chmod +x start.sh
   ./start.sh
   ```

**The first start takes 5–10 minutes**, because it downloads TensorFlow (about 500 MB) into a
private `.venv` folder. Later starts take about 15 seconds.

When you see `Website ready at http://localhost:8000`, your browser opens the site automatically.
If it doesn't, open **http://localhost:8000** yourself.

**Keep the black window / terminal open** while you use the site. Closing it stops the server.
To stop it on purpose, press **Ctrl+C** in that window.

## Step 5: Use it

1. Drag a photo of an item onto the upload box, or click **choose a file**.
2. Click **Classify waste**.
3. The result shows the material, which bin it goes in, the model's confidence, and disposal tips.

For the best results, photograph one item on a plain background in good light.

---

## Useful addresses while it's running

| Address | What it is |
|---|---|
| http://localhost:8000 | The website |
| http://localhost:8000/docs | Interactive API page. Upload images to `/predict` here, which is good for demos and vivas. |
| http://localhost:8000/health | Shows whether the model loaded |

## Troubleshooting

**The site says "No trained model found"**
You haven't done Step 3 yet, or the files are in the wrong place. `backend/models/` must contain
`waste_model.keras` and `labels.json`. Restart the server after adding them.

**"Python was not found"**
Reinstall Python and tick "Add python.exe to PATH" (Step 1). Then close and reopen the window.

**TensorFlow fails to install**
TensorFlow needs a 64-bit Python between 3.10 and 3.12. Install Python 3.11, delete the `.venv`
folder in the project, and run the start script again.

**"Address already in use" / port 8000 busy**
The server is probably already running in another window. Close that window and try again.

**Predictions look random**
Make sure `labels.json` came from the same training run as `waste_model.keras`. The class order
must match.

## Running without the start scripts (manual)

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
pip install -r backend/requirements.txt
cd backend
uvicorn main:app --port 8000
```

Then open http://localhost:8000.

## Training on your own computer instead of Colab

Download the dataset from https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification,
unzip it, then:

```
pip install tensorflow matplotlib scikit-learn
python ml/train.py --data_dir "path/to/folder/containing/cardboard,glass,..."
```

The output goes to `models/`. Copy `waste_model.keras` and `labels.json` into `backend/models/`.
Without a GPU this can take an hour or more.

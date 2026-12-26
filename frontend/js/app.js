/* ==========================================================================
   EcoSort — frontend logic
   Talks to the FastAPI backend: POST {API_BASE_URL}/predict with form field "file".
   ========================================================================== */

// Where the backend runs.
// - If this page is served by the backend itself (http://localhost:8000), use the same address.
// - Otherwise (Live Server, opening the file directly) fall back to http://localhost:8000.
// - Override without editing code: index.html?api=https://your-api.example.com
const SERVED_BY_BACKEND = window.location.protocol.startsWith("http") && window.location.port === "8000";
const API_BASE_URL =
  new URLSearchParams(window.location.search).get("api") ||
  (SERVED_BY_BACKEND ? window.location.origin : "http://localhost:8000");

const MAX_FILE_BYTES = 10 * 1024 * 1024; // must match the backend limit
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const REQUEST_TIMEOUT_MS = 30000;

/* --------------------------------------------------------------------------
   Disposal guide
   The model returns only a category, so the advice lives here. Keys are the
   class names from labels.json (lowercase). Add entries if you train on more classes.
   bin: "wet" | "dry" | "hazard" | "reject" (controls the badge colour)
   -------------------------------------------------------------------------- */
const DISPOSAL_GUIDE = {
  cardboard: {
    label: "Cardboard",
    bin: "dry",
    binName: "Dry waste (blue bin), recyclable",
    tips: [
      "Flatten boxes so they take up less space.",
      "Remove plastic tape, bubble wrap and polystyrene inserts.",
      "Keep it dry. Wet or greasy cardboard, like a used pizza box, can’t be recycled and goes in general waste.",
    ],
    fact: "Recycling one tonne of cardboard saves roughly 17 trees’ worth of fibre.",
  },
  paper: {
    label: "Paper",
    bin: "dry",
    binName: "Dry waste (blue bin), recyclable",
    tips: [
      "Newspapers, notebooks, office paper and envelopes can all be recycled.",
      "Keep paper clean and dry. Tissues and paper towels can’t be recycled.",
      "Remove plastic covers and spiral bindings first.",
    ],
    fact: "Paper can be recycled 5 to 7 times before its fibres become too short to use.",
  },
  plastic: {
    label: "Plastic",
    bin: "dry",
    binName: "Dry waste (blue bin), recyclable",
    tips: [
      "Rinse out food and drink residue before binning.",
      "Squash bottles and put the caps back on.",
      "Look for the resin code (1 to 7) on the bottom. Codes 1 (PET) and 2 (HDPE) are the most widely recycled.",
      "Thin carry bags and multilayer wrappers are often not accepted, so check locally.",
    ],
    fact: "A plastic bottle can take over 400 years to break down in a landfill.",
  },
  glass: {
    label: "Glass",
    bin: "dry",
    binName: "Dry waste (blue bin), recyclable",
    tips: [
      "Rinse jars and bottles and remove the lids.",
      "Broken glass should be wrapped in newspaper and labelled so waste workers don’t get hurt.",
      "Mirrors, window glass and light bulbs are not recycled with bottles and jars.",
    ],
    fact: "Glass can be recycled endlessly without losing quality.",
  },
  metal: {
    label: "Metal",
    bin: "dry",
    binName: "Dry waste (blue bin), recyclable",
    tips: [
      "Rinse food and drink cans.",
      "Clean aluminium foil can be scrunched into a ball and recycled.",
      "Aerosol cans must be completely empty. Never pierce or crush them.",
      "Scrap metal dealers (kabadiwalas) often buy larger metal items.",
    ],
    fact: "Recycling aluminium uses about 95% less energy than making it from raw ore.",
  },
  trash: {
    label: "General trash",
    bin: "reject",
    binName: "Non-recyclable waste",
    tips: [
      "Items like chip packets, dirty wrappers and used tissues usually can’t be recycled.",
      "Keep them separate from your recyclables so they don’t contaminate them.",
      "Sanitary waste, like diapers and pads, should be wrapped in paper and marked before disposal.",
    ],
    fact: "Contamination from non-recyclable items is one of the main reasons recyclables end up in landfill.",
  },
  biological: {
    label: "Organic",
    bin: "wet",
    binName: "Wet waste (green bin), compostable",
    tips: [
      "Food scraps, fruit and vegetable peels, tea leaves and garden waste go here.",
      "Don’t include plastic bags, even ones labelled “biodegradable”, unless your municipality accepts them.",
      "Consider home composting. It turns this waste into fertiliser in 6 to 8 weeks.",
    ],
    fact: "Organic waste in landfills produces methane, a greenhouse gas far more potent than CO₂.",
  },
  battery: {
    label: "Battery",
    bin: "hazard",
    binName: "Domestic hazardous waste",
    tips: [
      "Never put batteries in regular bins. They can leak toxic chemicals or start fires.",
      "Tape over the terminals of lithium batteries before storing them.",
      "Drop them at an e-waste collection point or an electronics store take-back bin.",
    ],
    fact: "A single button cell battery can contaminate thousands of litres of water.",
  },
  clothes: {
    label: "Clothes",
    bin: "dry",
    binName: "Donate or textile recycling",
    tips: [
      "Wearable clothes can be donated to charities or clothing banks.",
      "Worn-out fabric can be reused as cleaning rags or given to textile recyclers.",
    ],
    fact: "The fashion industry produces around 10% of global carbon emissions.",
  },
  shoes: {
    label: "Shoes",
    bin: "dry",
    binName: "Donate or textile recycling",
    tips: [
      "Donate pairs that are still wearable, tied together so they stay matched.",
      "Some sports brands run take-back programmes for old trainers.",
    ],
    fact: "Most shoes mix many materials, which makes them hard to recycle, so reuse is the better option.",
  },
};
// Different datasets use different names for the same thing.
DISPOSAL_GUIDE.organic = DISPOSAL_GUIDE.biological;
DISPOSAL_GUIDE.food = DISPOSAL_GUIDE.biological;
DISPOSAL_GUIDE.compost = DISPOSAL_GUIDE.biological;
DISPOSAL_GUIDE["brown-glass"] = DISPOSAL_GUIDE.glass;
DISPOSAL_GUIDE["green-glass"] = DISPOSAL_GUIDE.glass;
DISPOSAL_GUIDE["white-glass"] = DISPOSAL_GUIDE.glass;

const FALLBACK_GUIDE = {
  bin: "reject",
  binName: "Check local guidelines",
  tips: [
    "We don’t have specific advice for this category yet.",
    "Check your municipality’s segregation guidelines for how to dispose of it.",
  ],
  fact: "",
};

/* --------------------------------------------------------------------------
   Elements
   -------------------------------------------------------------------------- */
const $ = (id) => document.getElementById(id);

const els = {
  dropzone: $("dropzone"),
  fileInput: $("file-input"),
  dropzoneEmpty: $("dropzone-empty"),
  preview: $("preview"),
  fileMeta: $("file-meta"),
  fileName: $("file-name"),
  clearButton: $("clear-button"),
  formError: $("form-error"),
  classifyButton: $("classify-button"),
  classifyLabel: document.querySelector(".classify-label"),

  resultEmpty: $("result-empty"),
  resultLoading: $("result-loading"),
  resultError: $("result-error"),
  resultErrorTitle: $("result-error-title"),
  resultErrorDetail: $("result-error-detail"),
  result: $("result"),
  resultCategory: $("result-category"),
  binBadge: $("bin-badge"),
  binName: $("bin-name"),
  confidenceValue: $("confidence-value"),
  confidenceFill: $("confidence-fill"),
  lowConfidenceNote: $("low-confidence-note"),
  tips: $("tips"),
  didYouKnow: $("did-you-know"),
  alternatives: $("alternatives"),
};

let selectedFile = null;
let previewUrl = null;
let isClassifying = false;

/* --------------------------------------------------------------------------
   File selection: picker, drag-and-drop, paste
   -------------------------------------------------------------------------- */
els.fileInput.addEventListener("change", () => {
  if (els.fileInput.files.length) handleFile(els.fileInput.files[0]);
});

["dragenter", "dragover"].forEach((type) =>
  els.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    els.dropzone.classList.add("is-dragging");
  })
);

["dragleave", "dragend"].forEach((type) =>
  els.dropzone.addEventListener(type, (event) => {
    // Only clear when the pointer actually leaves the zone, not a child element
    if (!els.dropzone.contains(event.relatedTarget)) {
      els.dropzone.classList.remove("is-dragging");
    }
  })
);

els.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  els.dropzone.classList.remove("is-dragging");
  const file = event.dataTransfer?.files?.[0];
  if (file) handleFile(file);
});

// Stop the browser from opening an image dropped just outside the zone
["dragover", "drop"].forEach((type) =>
  window.addEventListener(type, (event) => event.preventDefault())
);

document.addEventListener("paste", (event) => {
  const item = [...(event.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) handleFile(item.getAsFile());
});

els.clearButton.addEventListener("click", () => {
  resetSelection();
  els.fileInput.click();
});

function handleFile(file) {
  hideFormError();

  if (!ACCEPTED_TYPES.includes(file.type)) {
    showFormError("That file isn’t a supported image. Choose a JPG, PNG, WebP or BMP file.");
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    showFormError(`That image is ${(file.size / 1024 / 1024).toFixed(1)} MB. Choose one under 10 MB.`);
    return;
  }

  selectedFile = file;

  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  els.preview.src = previewUrl;
  els.preview.alt = `Preview of ${file.name || "your image"}`;
  els.preview.hidden = false;
  els.dropzoneEmpty.hidden = true;
  els.dropzone.classList.add("has-image");

  els.fileName.textContent = file.name || "Pasted image";
  els.fileMeta.hidden = false;

  els.classifyButton.disabled = false;
  showResultState("empty");
}

function resetSelection() {
  selectedFile = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  els.fileInput.value = "";
  els.preview.hidden = true;
  els.preview.removeAttribute("src");
  els.dropzoneEmpty.hidden = false;
  els.dropzone.classList.remove("has-image");
  els.fileMeta.hidden = true;
  els.classifyButton.disabled = true;
  hideFormError();
  showResultState("empty");
}

/* --------------------------------------------------------------------------
   Classification
   -------------------------------------------------------------------------- */
els.classifyButton.addEventListener("click", classify);

async function classify() {
  if (!selectedFile || isClassifying) return;

  setLoading(true);
  showResultState("loading");

  const formData = new FormData();
  formData.append("file", selectedFile, selectedFile.name || "upload.png");

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      // FastAPI sends errors as { "detail": "..." }
      const detail = typeof data.detail === "string" ? data.detail : `The server responded with status ${response.status}.`;
      const title = response.status === 503 ? "The classifier isn’t ready yet." : "The image couldn’t be classified.";
      showError(title, detail);
      return;
    }

    if (!data.category) {
      showError("The server sent an unexpected response.", "Check that the backend’s /predict endpoint returns a “category” field.");
      return;
    }

    renderResult(data);
  } catch (error) {
    if (error.name === "AbortError") {
      showError("The classifier took too long to respond.", "The server may be starting up. Wait a few seconds and try again.");
    } else {
      showError(
        `Can’t reach the classifier at ${API_BASE_URL}.`,
        "Make sure the server is running (double-click start.bat on Windows, or run ./start.sh on Mac/Linux), then try again. Or start it manually from the backend folder:",
        "uvicorn main:app --port 8000"
      );
    }
  } finally {
    clearTimeout(timeout);
    setLoading(false);
  }
}

function renderResult(data) {
  const key = String(data.category).toLowerCase().trim();
  const guide = DISPOSAL_GUIDE[key] || FALLBACK_GUIDE;
  const confidence = Math.max(0, Math.min(1, Number(data.confidence) || 0));
  const lowConfidence = data.low_confidence ?? confidence < 0.6;

  els.resultCategory.textContent = guide.label || toTitle(data.category);

  els.binBadge.dataset.bin = guide.bin;
  els.binName.textContent = guide.binName;

  const percent = Math.round(confidence * 100);
  els.confidenceValue.textContent = `${percent}%`;
  els.confidenceFill.classList.toggle("is-low", lowConfidence);
  els.confidenceFill.style.width = "0";

  els.lowConfidenceNote.hidden = !lowConfidence;

  els.tips.replaceChildren(
    ...guide.tips.map((tip) => {
      const li = document.createElement("li");
      li.textContent = tip;
      return li;
    })
  );

  if (guide.fact) {
    els.didYouKnow.innerHTML = "";
    const strong = document.createElement("strong");
    strong.textContent = "Did you know? ";
    els.didYouKnow.append(strong, guide.fact);
    els.didYouKnow.hidden = false;
  } else {
    els.didYouKnow.hidden = true;
  }

  // Show runner-up guesses so users can sanity-check the result
  const others = (data.top_predictions || [])
    .filter((p) => p.category !== data.category && p.confidence >= 0.05)
    .map((p) => `${(DISPOSAL_GUIDE[String(p.category).toLowerCase()]?.label || toTitle(p.category)).toLowerCase()} (${Math.round(p.confidence * 100)}%)`);
  els.alternatives.textContent = others.length ? `Other possibilities: ${others.join(", ")}.` : "";
  els.alternatives.hidden = others.length === 0;

  showResultState("result");
  bringResultIntoView();

  // Restart the reveal animation and grow the confidence bar
  els.result.classList.remove("is-revealed");
  void els.result.offsetWidth;
  els.result.classList.add("is-revealed");
  requestAnimationFrame(() => {
    els.confidenceFill.style.width = `${percent}%`;
  });
}

/* --------------------------------------------------------------------------
   UI helpers
   -------------------------------------------------------------------------- */
function showResultState(state) {
  els.resultEmpty.hidden = state !== "empty";
  els.resultLoading.hidden = state !== "loading";
  els.resultError.hidden = state !== "error";
  els.result.hidden = state !== "result";
}

function showError(title, detail, command) {
  els.resultErrorTitle.textContent = title;
  els.resultErrorDetail.textContent = detail;
  if (command) {
    const code = document.createElement("code");
    code.textContent = command;
    els.resultErrorDetail.append(" ", code);
  }
  showResultState("error");
  bringResultIntoView();
}

// On phones the result panel sits below the upload panel, so scroll to it
function bringResultIntoView() {
  const panel = els.result.closest(".result-panel");
  const rect = panel.getBoundingClientRect();
  if (rect.top > window.innerHeight * 0.6) {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    panel.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  }
}

function setLoading(loading) {
  isClassifying = loading;
  els.classifyButton.classList.toggle("is-loading", loading);
  els.classifyButton.disabled = loading || !selectedFile;
  els.classifyButton.setAttribute("aria-busy", String(loading));
  els.classifyLabel.textContent = loading ? "Classifying…" : "Classify waste";
}

function showFormError(message) {
  els.formError.textContent = message;
  els.formError.hidden = false;
}

function hideFormError() {
  els.formError.hidden = true;
  els.formError.textContent = "";
}

function toTitle(text) {
  return String(text)
    .replace(/[-_]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

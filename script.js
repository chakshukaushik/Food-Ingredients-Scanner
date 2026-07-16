(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const dzEmpty = document.getElementById("dz-empty");
  const previewImg = document.getElementById("preview-img");
  const scanBtn = document.getElementById("scan-btn");
  const resetBtn = document.getElementById("reset-btn");
  const statusLine = document.getElementById("status-line");
  const receipt = document.getElementById("receipt");

  let currentBase64 = null;
  let receiptCounter = 0;

  const EMPTY_RECEIPT_HTML = `
    <div class="receipt-empty-state">
      <p class="re-num">00</p>
      <p>Your itemized ingredient list<br>will print out right here.</p>
    </div>
  `;

  function setStatus(msg, isError = false) {
    statusLine.textContent = msg || "";
    statusLine.classList.toggle("is-error", Boolean(isError));
  }

  function fileToBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("Could not read the file."));
      reader.readAsDataURL(file);
    });
  }

  async function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Please choose a JPG, PNG, or WEBP image.", true);
      return;
    }
    if (file.size > 6 * 1024 * 1024) {
      setStatus("That photo is over 6MB — try a smaller one.", true);
      return;
    }

    setStatus("");
    const dataUrl = await fileToBase64(file);
    currentBase64 = dataUrl;

    previewImg.src = dataUrl;
    previewImg.hidden = false;
    dzEmpty.hidden = true;
    scanBtn.disabled = false;
    resetBtn.hidden = false;

    receipt.className = "receipt receipt--empty";
    receipt.innerHTML = EMPTY_RECEIPT_HTML;
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) handleFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  resetBtn.addEventListener("click", () => {
    currentBase64 = null;
    fileInput.value = "";
    previewImg.hidden = true;
    previewImg.src = "";
    dzEmpty.hidden = false;
    scanBtn.disabled = true;
    resetBtn.hidden = true;
    setStatus("");
    receipt.className = "receipt receipt--empty";
    receipt.innerHTML = EMPTY_RECEIPT_HTML;
  });

  scanBtn.addEventListener("click", async () => {
    if (!currentBase64) return;

    scanBtn.disabled = true;
    scanBtn.textContent = "Scanning…";
    setStatus("Sending the photo to the vision model — first request can take ~20s while it wakes up.");

    try {
      const res = await fetch("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: currentBase64 }),
      });

      const rawText = await res.text();
      let data = {};
      try {
        data = rawText ? JSON.parse(rawText) : {};
      } catch {
        // The server returned a non-JSON or empty body — usually means the
        // function timed out or crashed before it could respond.
        throw new Error(
          res.status === 504
            ? "The scanner timed out waiting on the AI model. Please try again."
            : `Server returned an unexpected response (status ${res.status}). Please try again.`
        );
      }

      if (!res.ok) {
        throw new Error(data.error || "Something went wrong while scanning.");
      }

      renderReceipt(data);
      setStatus("Done. Not perfectly reliable — treat it as a well-informed guess.");
    } catch (err) {
      setStatus(err.message || "Could not reach the scanner. Try again.", true);
    } finally {
      scanBtn.disabled = false;
      scanBtn.textContent = "Scan ingredients";
    }
  });

  function renderReceipt(data) {
    receiptCounter += 1;
    const orderNo = String(receiptCounter).padStart(3, "0");
    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const dateStr = now.toLocaleDateString();

    const dishTitle = data.dish && data.dish.label ? data.dish.label : "Unidentified Dish";
    const items = Array.isArray(data.ingredients) ? data.ingredients : [];

    const itemsHtml = items
      .map((item) => {
        const pct = Math.round(item.confidence * 100);
        return `
          <div class="re-item">
            <span class="re-item-name">${escapeHtml(item.ingredient)}</span>
            <span class="re-item-leader"></span>
            <span class="re-item-score">${pct}%</span>
          </div>
        `;
      })
      .join("");

    receipt.className = "receipt";
    receipt.innerHTML = `
      <div class="stamp">Scanned<br>✓ OK</div>
      <p class="re-eyebrow">ORDER NO. ${orderNo} · ${dateStr} ${timeStr}</p>
      <p class="re-title">${escapeHtml(dishTitle)}</p>
      <p class="re-sub">CLIP zero-shot ingredient scan</p>
      <hr class="re-divider" />
      ${itemsHtml || '<p style="text-align:center;font-size:12px;color:var(--ink-soft);">No ingredients cleared the confidence threshold.</p>'}
      <hr class="re-divider" />
      <div class="re-footer">
        <span>${items.length} ITEM${items.length === 1 ? "" : "S"}</span>
        <span>THANK YOU</span>
      </div>
    `;
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }
})();

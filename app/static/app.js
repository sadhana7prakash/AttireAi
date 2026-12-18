(() => {
  const occasionGrid = document.getElementById("occasionGrid");
  const tabUpload = document.getElementById("tabUpload");
  const tabWebcam = document.getElementById("tabWebcam");
  const uploadView = document.getElementById("uploadView");
  const webcamView = document.getElementById("webcamView");
  const fileInput = document.getElementById("fileInput");
  const dropZone = document.getElementById("dropZone");
  const previewCard = document.getElementById("previewCard");
  const previewImg = document.getElementById("previewImg");
  const btnClear = document.getElementById("btnClear");
  const btnAnalyze = document.getElementById("btnAnalyze");
  const statusMsg = document.getElementById("statusMsg");

  // Webcam controls
  const webcamVideo = document.getElementById("webcamVideo");
  const webcamCanvas = document.getElementById("webcamCanvas");
  const btnStartCam = document.getElementById("btnStartCam");
  const btnCapture = document.getElementById("btnCapture");
  const liveCheckToggle = document.getElementById("liveCheckToggle");

  // Results elements
  const emptyState = document.getElementById("emptyState");
  const resultsContent = document.getElementById("resultsContent");

  let selectedOccasion = "Formal Meeting";
  let currentBlob = null;
  let mediaStream = null;
  let liveIntervalId = null;
  let isAnalyzing = false;

  // Occasion selection
  occasionGrid.addEventListener("click", (e) => {
    const btn = e.target.closest(".occasion-btn");
    if (!btn) return;
    document.querySelectorAll(".occasion-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedOccasion = btn.dataset.occasion;
    if (currentBlob && !isAnalyzing) {
      analyzeCurrentBlob();
    }
  });

  // Mode switching
  tabUpload.addEventListener("click", () => {
    tabUpload.classList.add("active");
    tabWebcam.classList.remove("active");
    uploadView.classList.remove("hidden");
    webcamView.classList.add("hidden");
    stopLiveCheck();
  });

  tabWebcam.addEventListener("click", () => {
    tabWebcam.classList.add("active");
    tabUpload.classList.remove("active");
    webcamView.classList.remove("hidden");
    uploadView.classList.add("hidden");
  });

  function setSelectedBlob(blob, previewUrl) {
    currentBlob = blob;
    previewImg.src = previewUrl;
    previewCard.classList.remove("hidden");
    btnAnalyze.disabled = false;
    statusMsg.textContent = "Ready to analyze.";
  }

  btnClear.addEventListener("click", () => {
    currentBlob = null;
    previewImg.removeAttribute("src");
    previewCard.classList.add("hidden");
    btnAnalyze.disabled = true;
    fileInput.value = "";
    statusMsg.textContent = "";
  });

  // File upload & drag-drop
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setSelectedBlob(file, url);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      const url = URL.createObjectURL(file);
      setSelectedBlob(file, url);
    }
  });

  // Quick sample outfit presets
  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const preset = btn.dataset.preset;
      statusMsg.textContent = "Loading sample outfit...";
      try {
        const res = await fetch(`/api/sample/${preset}`);
        if (!res.ok) throw new Error("Failed to load sample");
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        setSelectedBlob(blob, url);
        await analyzeCurrentBlob();
      } catch (err) {
        statusMsg.textContent = err.message;
      }
    });
  });

  // Webcam management
  async function startCamera() {
    if (mediaStream) {
      stopCamera();
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      webcamVideo.srcObject = mediaStream;
      btnStartCam.textContent = "Stop Camera";
      btnCapture.disabled = false;
      liveCheckToggle.disabled = false;
      statusMsg.textContent = "Camera live. Step back so your outfit is framed.";
    } catch (err) {
      statusMsg.textContent = "Camera permission denied or unavailable: " + err.message;
    }
  }

  function stopCamera() {
    stopLiveCheck();
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    webcamVideo.srcObject = null;
    btnStartCam.textContent = "Start Camera";
    btnCapture.disabled = true;
    liveCheckToggle.disabled = true;
  }

  function captureFrameAndAnalyze() {
    if (!mediaStream || webcamVideo.readyState < 2) return;
    const w = webcamVideo.videoWidth || 640;
    const h = webcamVideo.videoHeight || 480;
    webcamCanvas.width = w;
    webcamCanvas.height = h;
    const ctx = webcamCanvas.getContext("2d");
    // Mirror horizontally to match preview
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(webcamVideo, 0, 0, w, h);
    ctx.setTransform(1, 0, 0, 1, 0, 0);

    webcamCanvas.toBlob(
      async (blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        setSelectedBlob(blob, url);
        await analyzeCurrentBlob();
      },
      "image/png",
      0.92
    );
  }

  function stopLiveCheck() {
    if (liveIntervalId) {
      clearInterval(liveIntervalId);
      liveIntervalId = null;
    }
    liveCheckToggle.checked = false;
  }

  btnStartCam.addEventListener("click", startCamera);
  btnCapture.addEventListener("click", captureFrameAndAnalyze);
  liveCheckToggle.addEventListener("change", () => {
    if (liveCheckToggle.checked) {
      captureFrameAndAnalyze();
      liveIntervalId = setInterval(() => {
        if (!isAnalyzing) captureFrameAndAnalyze();
      }, 3500);
    } else {
      stopLiveCheck();
    }
  });

  btnAnalyze.addEventListener("click", analyzeCurrentBlob);

  async function analyzeCurrentBlob() {
    if (!currentBlob || isAnalyzing) return;
    isAnalyzing = true;
    btnAnalyze.disabled = true;
    statusMsg.textContent = "Segmenting outfit & running Random Forest + Linear Regression...";

    const formData = new FormData();
    formData.append("file", currentBlob, "outfit.png");
    formData.append("occasion", selectedOccasion);

    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Analysis failed.");
      }
      renderResults(data);
      statusMsg.textContent = `Analyzed for ${data.target_occasion}.`;
    } catch (err) {
      statusMsg.textContent = "Error: " + err.message;
    } finally {
      isAnalyzing = false;
      btnAnalyze.disabled = !currentBlob;
    }
  }

  function renderResults(data) {
    emptyState.classList.add("hidden");
    resultsContent.classList.remove("hidden");

    // 1. Linear Regression Rating Gauge
    const rating = Number(data.outfit_rating || 0);
    const circumference = 2 * Math.PI * 50; // 314.16
    const offset = circumference * (1 - Math.min(10, Math.max(0, rating)) / 10);
    const gaugeFill = document.getElementById("gaugeFill");
    gaugeFill.style.strokeDashoffset = offset.toFixed(2);
    gaugeFill.style.stroke = rating >= 7.8 ? "#10b981" : rating >= 5.8 ? "#22d3ee" : "#f59e0b";

    document.getElementById("ratingValue").textContent = rating.toFixed(1);
    document.getElementById("ratingTier").textContent = data.rating_tier;

    // Drivers breakdown
    const driversList = document.getElementById("driversList");
    const drivers = data.linear_regression.key_drivers;
    const driverLabels = {
      color_harmony: "Color Harmony",
      occasion_alignment: "Event Match",
      contrast_balance: "Contrast",
      pattern_neatness: "Neatness",
    };
    driversList.innerHTML = Object.entries(drivers)
      .map(([k, val]) => {
        const pct = Math.min(100, Math.max(0, val * 10));
        return `
          <div class="driver-row">
            <span>${driverLabels[k] || k}</span>
            <div class="mini-bar"><div style="width:${pct.toFixed(0)}%"></div></div>
            <span>${val.toFixed(1)}</span>
          </div>`;
      })
      .join("");

    // 2. Random Forest Style Probabilities
    const rf = data.random_forest;
    document.getElementById("detectedStyle").textContent = `${rf.detected_occasion} (${rf.detected_confidence}%)`;
    document.getElementById("targetOccLabel").textContent = data.target_occasion;
    document.getElementById("targetFitPct").textContent = `${rf.target_occasion_match}%`;

    const probBars = document.getElementById("rfProbBars");
    probBars.innerHTML = Object.entries(rf.probabilities)
      .map(([occ, pct]) => {
        const isTarget = occ === data.target_occasion;
        return `
          <div class="prob-row">
            <span>${occ}</span>
            <div class="prob-track">
              <div class="prob-fill ${isTarget ? "target" : ""}" style="width:${pct}%"></div>
            </div>
            <span>${pct.toFixed(1)}%</span>
          </div>`;
      })
      .join("");

    // 3. Segmentation & Color Swatches
    const seg = data.segmentation;
    document.getElementById("segMethod").textContent = seg.method;
    document.getElementById("coveragePill").textContent = `Foreground: ${(seg.foreground_coverage * 100).toFixed(0)}%`;
    document.getElementById("segOverlayImg").src = seg.overlay_data_uri;

    const u = data.garments.upper;
    const l = data.garments.lower;
    document.getElementById("upperSwatch").style.backgroundColor = u.hex;
    document.getElementById("upperColorName").textContent = `${u.color_name} (${u.hex})`;
    document.getElementById("upperMeta").textContent = `Sat ${u.saturation}% · Bright ${u.brightness}% · Texture ${u.texture}`;

    document.getElementById("lowerSwatch").style.backgroundColor = l.hex;
    document.getElementById("lowerColorName").textContent = `${l.color_name} (${l.hex})`;
    document.getElementById("lowerMeta").textContent = `Sat ${l.saturation}% · Bright ${l.brightness}% · Texture ${l.texture}`;

    const ca = data.color_analysis;
    document.getElementById("colorStatus").textContent = `${ca.status} (${ca.harmony_label})`;
    document.getElementById("colorMessage").textContent = ca.message;
    document.getElementById("colorTip").textContent = "Tip: " + ca.improvement_tip;

    // 4. Occasion Styling Advice
    const oa = data.occasion_analysis;
    const verdictBadge = document.getElementById("occasionVerdict");
    verdictBadge.textContent = oa.verdict;
    verdictBadge.className = "verdict-badge " + (
      oa.verdict.includes("Great") ? "good" : oa.verdict.includes("Borderline") ? "warn" : "bad"
    );
    document.getElementById("occasionHeadline").textContent = oa.headline;
    document.getElementById("shouldAvoid").textContent = oa.should_avoid;
    document.getElementById("wearInstead").textContent = oa.wear_instead;

    const paletteEl = document.getElementById("recommendedPalette");
    paletteEl.innerHTML = oa.recommended_palette
      .map(
        (c) => `
          <span class="palette-chip">
            <span class="palette-dot" style="background:${c.hex}"></span>
            ${c.name}
          </span>`
      )
      .join("");
  }
})();

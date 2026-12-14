/**
 * CurrencyGuard AI — Client-Side Application Controller
 * Handles tab navigation, specimen loading, drag-and-drop, webcam capture,
 * forensic image analysis rendering, interactive ML sliders, and benchmark analytics.
 */

document.addEventListener('DOMContentLoaded', () => {
  // Global App State
  const state = {
    currentImageFile: null,
    currentImageBase64: null,
    currentSampleFilename: null,
    originalImageUrl: null,
    annotatedImageUrl: null,
    lastVerificationData: null,
    audioEnabled: true,
    currentSpectrum: 'annotated',
    webcamStream: null,
    samples: [],
    modelMetadata: null,
    currencySpecs: null,
    activeTab: 'tab-scanner'
  };

  // Web Audio API Synthesizer & Speech Voice Announcer
  const audioManager = {
    ctx: null,
    init() {
      if (!this.ctx && (window.AudioContext || window.webkitAudioContext)) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        this.ctx = new AudioCtx();
      }
      if (this.ctx && this.ctx.state === 'suspended') {
        this.ctx.resume();
      }
    },
    play(type) {
      if (!state.audioEnabled) return;
      try {
        this.init();
        if (!this.ctx) return;
        const now = this.ctx.currentTime;

        if (type === 'scan') {
          // Futuristic radar chirp (240Hz -> 820Hz sweep)
          const osc = this.ctx.createOscillator();
          const gain = this.ctx.createGain();
          osc.type = 'sine';
          osc.frequency.setValueAtTime(240, now);
          osc.frequency.exponentialRampToValueAtTime(820, now + 0.28);
          gain.gain.setValueAtTime(0.08, now);
          gain.gain.exponentialRampToValueAtTime(0.001, now + 0.32);
          osc.connect(gain);
          gain.connect(this.ctx.destination);
          osc.start(now);
          osc.stop(now + 0.32);
        } else if (type === 'authentic') {
          // Royal major chord harmonic chime: C5, E5, G5, C6
          [523.25, 659.25, 783.99, 1046.50].forEach((freq, idx) => {
            const osc = this.ctx.createOscillator();
            const gain = this.ctx.createGain();
            osc.type = 'triangle';
            osc.frequency.setValueAtTime(freq, now + idx * 0.07);
            gain.gain.setValueAtTime(0.07, now + idx * 0.07);
            gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.07 + 0.65);
            osc.connect(gain);
            gain.connect(this.ctx.destination);
            osc.start(now + idx * 0.07);
            osc.stop(now + idx * 0.07 + 0.65);
          });
        } else if (type === 'counterfeit') {
          // Double buzz alert alarm
          [0, 0.16].forEach(delay => {
            const osc = this.ctx.createOscillator();
            const gain = this.ctx.createGain();
            osc.type = 'sawtooth';
            osc.frequency.setValueAtTime(340, now + delay);
            osc.frequency.exponentialRampToValueAtTime(130, now + delay + 0.15);
            gain.gain.setValueAtTime(0.09, now + delay);
            gain.gain.exponentialRampToValueAtTime(0.001, now + delay + 0.15);
            osc.connect(gain);
            gain.connect(this.ctx.destination);
            osc.start(now + delay);
            osc.stop(now + delay + 0.15);
          });
        }
      } catch (e) {
        console.warn('Audio synthesis note:', e);
      }
    },
    speakVerdict(data) {
      if (!state.audioEnabled || !('speechSynthesis' in window)) return;
      try {
        window.speechSynthesis.cancel();
        const isAuth = data.verdict_code === 'AUTHENTIC';
        const denomName = data.denomination ? data.denomination.name : 'Banknote';
        const text = isAuth 
          ? `Verified genuine ${denomName}. Authenticity score is ${data.composite_authenticity_score} percent.`
          : `Warning! Potential counterfeit detected for ${denomName}. Risk score is ${data.counterfeit_risk_score} percent. Security features failed tolerance checks.`;
        
        const utter = new SpeechSynthesisUtterance(text);
        utter.rate = 1.0;
        utter.pitch = isAuth ? 1.05 : 0.95;
        
        const replayBtn = document.getElementById('btn-replay-voice');
        if (replayBtn) replayBtn.classList.add('speaking');
        utter.onend = () => {
          if (replayBtn) replayBtn.classList.remove('speaking');
        };
        utter.onerror = () => {
          if (replayBtn) replayBtn.classList.remove('speaking');
        };

        window.speechSynthesis.speak(utter);
      } catch (e) {
        console.warn('Speech synthesis note:', e);
      }
    }
  };

  // DOM Elements Cache
  const elements = {
    // Nav Tabs
    tabButtons: document.querySelectorAll('.nav-tab-btn'),
    tabPanes: document.querySelectorAll('.tab-pane'),

    // Tab 1 Elements
    specimensGrid: document.getElementById('specimens-grid'),
    dropzone: document.getElementById('dropzone'),
    fileInput: document.getElementById('file-input'),
    dropzoneContent: document.getElementById('dropzone-content'),
    previewContainer: document.getElementById('preview-container'),
    previewImg: document.getElementById('preview-img'),
    btnRemoveImg: document.getElementById('btn-remove-img'),
    selectDenom: document.getElementById('select-denomination'),
    btnAnalyze: document.getElementById('btn-analyze'),
    analyzeBtnText: document.getElementById('analyze-btn-text'),
    
    // Webcam Elements
    btnOpenWebcam: document.getElementById('btn-open-webcam'),
    webcamContainer: document.getElementById('webcam-container'),
    webcamVideo: document.getElementById('webcam-video'),
    btnCaptureWebcam: document.getElementById('btn-capture-webcam'),
    btnCloseWebcam: document.getElementById('btn-close-webcam'),

    quickPresetSelect: document.getElementById('quick-preset-select'),
    btnQuickFake: document.getElementById('btn-quick-fake'),
    btnQuickGenuine: document.getElementById('btn-quick-genuine'),
    filterPills: document.querySelectorAll('.filter-pill'),

    // Results Elements
    emptyState: document.getElementById('empty-state'),
    resultsContent: document.getElementById('results-content'),
    verdictBanner: document.getElementById('verdict-banner'),
    verdictHeading: document.getElementById('verdict-heading'),
    verdictDenom: document.getElementById('verdict-denom'),
    verdictScorePct: document.getElementById('verdict-score-pct'),
    verdictScoreLabel: document.getElementById('verdict-score-label'),
    counterfeitAlertBox: document.getElementById('counterfeit-alert-box'),
    counterfeitFlawsList: document.getElementById('counterfeit-flaws-list'),
    diagnosticImg: document.getElementById('diagnostic-img'),
    btnShowAnnotated: document.getElementById('btn-show-annotated'),
    btnShowOriginal: document.getElementById('btn-show-original'),
    securityFeaturesGrid: document.getElementById('security-features-grid'),
    paperAuditContainer: document.getElementById('paper-audit-container'),
    paperAuditVerdictBadge: document.getElementById('paper-audit-verdict-badge'),
    paperTechniquesGrid: document.getElementById('paper-techniques-grid'),
    mlEnsembleBadge: document.getElementById('ml-ensemble-badge'),
    mlValVar: document.getElementById('ml-val-var'),
    mlValSkew: document.getElementById('ml-val-skew'),
    mlValKurt: document.getElementById('ml-val-kurt'),
    mlValEnt: document.getElementById('ml-val-ent'),

    // Tab 2 Elements (Simulator)
    sliderVar: document.getElementById('slider-var'),
    sliderSkew: document.getElementById('slider-skew'),
    sliderKurt: document.getElementById('slider-kurt'),
    sliderEnt: document.getElementById('slider-ent'),
    badgeValVar: document.getElementById('badge-val-var'),
    badgeValSkew: document.getElementById('badge-val-skew'),
    badgeValKurt: document.getElementById('badge-val-kurt'),
    badgeValEnt: document.getElementById('badge-val-ent'),
    simConsensusBox: document.getElementById('sim-consensus-box'),
    simEnsembleVerdict: document.getElementById('sim-ensemble-verdict'),
    simConsensusDesc: document.getElementById('sim-consensus-desc'),
    simAuthPct: document.getElementById('sim-auth-pct'),
    modelsListContainer: document.getElementById('models-list-container'),
    presetGenuine: document.getElementById('preset-genuine'),
    presetCounterfeit: document.getElementById('preset-counterfeit'),
    presetRandom: document.getElementById('preset-random'),

    // Tab 3 Elements (Analytics)
    benchmarkTableBody: document.getElementById('benchmark-table-body'),
    featureImpContainer: document.getElementById('feature-imp-container'),

    // Tab 4 Elements (Standards)
    standardsGridContainer: document.getElementById('standards-grid-container')
  };

  /* ==========================================================================
     1. Tab Navigation Controller
     ========================================================================== */
  elements.tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetTab = btn.getAttribute('data-tab');
      if (!targetTab || targetTab === state.activeTab) return;

      // Update active button state
      elements.tabButtons.forEach(b => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');

      // Update active pane
      elements.tabPanes.forEach(pane => {
        pane.classList.remove('active');
      });
      const activePane = document.getElementById(targetTab);
      if (activePane) {
        activePane.classList.add('active');
      }
      state.activeTab = targetTab;

      // Lazy load tab data if needed
      if (targetTab === 'tab-simulator' && (!elements.modelsListContainer.children.length)) {
        triggerSimulatorInference();
      }
    });
  });

  /* ==========================================================================
     2. Sample Banknote Specimens & Quick Hero Buttons
     ========================================================================== */
  async function loadSamples() {
    try {
      const res = await fetch('/api/samples');
      const data = await res.json();
      if (data.status === 'success' && data.samples) {
        state.samples = data.samples;
        populateQuickPresetDropdown(data.samples);
        if (elements.specimensGrid) {
          renderSpecimensChips(data.samples);
        }
        initQuickHeroButtons();
        initFilterPills();
      }
    } catch (err) {
      console.error('Error fetching samples:', err);
    }
  }

  function populateQuickPresetDropdown(samples) {
    if (!elements.quickPresetSelect) return;
    elements.quickPresetSelect.innerHTML = '<option value="">🎯 Test Another Specimen Preset...</option>';

    const optAuth = document.createElement('optgroup');
    optAuth.label = '🟢 Genuine Banknotes (RBI Specs)';

    const optFake = document.createElement('optgroup');
    optFake.label = '🔴 Counterfeit / Forged Banknotes';

    const optAllDenom = document.createElement('optgroup');
    optAllDenom.label = '🇮🇳 Multi-Denomination Banknotes (₹10 - ₹2000 Archive 1)';

    const optIndian = document.createElement('optgroup');
    optIndian.label = '🇮🇳 Indian ₹500 Archive 2 Specimens';

    const optReal = document.createElement('optgroup');
    optReal.label = '📸 Real Camera Smartphone Photos';

    samples.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.filename;
      const isAllDenom = s.filename.includes('all_denominations');
      const isIndian = s.filename.includes('indian_500_dataset');
      const isReal = s.filename.includes('real_dataset');
      const badge = s.badge || (s.is_authentic ? 'Genuine' : 'Counterfeit');
      opt.textContent = `${s.name} [${badge}]`;

      if (isAllDenom) {
        optAllDenom.appendChild(opt);
      } else if (isIndian) {
        optIndian.appendChild(opt);
      } else if (isReal) {
        optReal.appendChild(opt);
      } else if (s.is_authentic) {
        optAuth.appendChild(opt);
      } else {
        optFake.appendChild(opt);
      }
    });

    if (optAllDenom.children.length) elements.quickPresetSelect.appendChild(optAllDenom);
    if (optIndian.children.length) elements.quickPresetSelect.appendChild(optIndian);
    if (optAuth.children.length) elements.quickPresetSelect.appendChild(optAuth);
    if (optFake.children.length) elements.quickPresetSelect.appendChild(optFake);
    if (optReal.children.length) elements.quickPresetSelect.appendChild(optReal);

    elements.quickPresetSelect.addEventListener('change', () => {
      const val = elements.quickPresetSelect.value;
      if (!val) return;
      const found = state.samples.find(s => s.filename === val);
      if (found) {
        selectSampleSpecimen(found);
      }
    });
  }

  function initQuickHeroButtons() {
    if (elements.btnQuickFake) {
      elements.btnQuickFake.addEventListener('click', () => {
        const fakeSample = state.samples.find(s => !s.is_authentic) || state.samples[1];
        if (fakeSample) {
          selectSampleSpecimen(fakeSample);
        }
      });
    }

    if (elements.btnQuickGenuine) {
      elements.btnQuickGenuine.addEventListener('click', () => {
        const authSample = state.samples.find(s => s.is_authentic) || state.samples[0];
        if (authSample) {
          selectSampleSpecimen(authSample);
        }
      });
    }
  }

  function initFilterPills() {
    if (!elements.filterPills) return;
    elements.filterPills.forEach(pill => {
      pill.addEventListener('click', () => {
        elements.filterPills.forEach(p => p.classList.remove('active'));
        pill.classList.add('active');

        const filter = pill.getAttribute('data-filter');
        let filtered = state.samples;

        if (filter === 'fake') {
          filtered = state.samples.filter(s => !s.is_authentic);
        } else if (filter === 'real') {
          filtered = state.samples.filter(s => s.filename.includes('real_dataset'));
        } else if (filter === '500') {
          filtered = state.samples.filter(s => s.denomination === '500');
        } else if (filter === '2000') {
          filtered = state.samples.filter(s => s.denomination === '2000');
        }

        renderSpecimensChips(filtered);
      });
    });
  }

  function renderSpecimensChips(samples) {
    if (!elements.specimensGrid) return;
    elements.specimensGrid.innerHTML = '';
    samples.forEach(sample => {
      const chip = document.createElement('div');
      chip.className = 'sample-chip';
      chip.setAttribute('data-filename', sample.filename);

      const isAuth = sample.is_authentic;
      const badgeClass = isAuth ? 'badge-genuine' : 'badge-fake';
      const badgeText = isAuth ? 'Genuine' : 'Counterfeit';

      chip.innerHTML = `
        <img src="${sample.url}" alt="${sample.name}" class="sample-chip-img" loading="lazy">
        <div class="sample-chip-title" title="${sample.name}">${sample.name}</div>
        <span class="sample-chip-badge ${badgeClass}">${badgeText}</span>
      `;

      chip.addEventListener('click', () => {
        document.querySelectorAll('.sample-chip').forEach(c => c.classList.remove('selected'));
        chip.classList.add('selected');
        selectSampleSpecimen(sample);
      });

      elements.specimensGrid.appendChild(chip);
    });
  }

  function selectSampleSpecimen(sample) {
    state.currentImageFile = null;
    state.currentImageBase64 = null;
    state.currentSampleFilename = sample.filename;
    state.originalImageUrl = sample.url;

    // Show preview
    elements.dropzoneContent.style.display = 'none';
    elements.previewContainer.style.display = 'block';
    elements.dropzone.classList.add('has-preview');
    elements.previewImg.src = sample.url;
    elements.selectDenom.value = sample.denomination || 'auto';

    elements.btnAnalyze.disabled = false;

    // Automatically trigger verification on specimen click for instant delight
    runAnalysis();
  }

  /* ==========================================================================
     3. Dropzone & File Upload Handling
     ========================================================================== */
  elements.dropzone.addEventListener('click', (e) => {
    // Only trigger if click wasn't on remove button or webcam
    if (e.target.closest('#btn-remove-img') || e.target.closest('#webcam-container')) return;
    if (elements.previewContainer.style.display === 'block') return;
    elements.fileInput.click();
  });

  elements.fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleImageFile(file);
  });

  // Drag and Drop
  ['dragenter', 'dragover'].forEach(eventName => {
    elements.dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      elements.dropzone.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach(eventName => {
    elements.dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      elements.dropzone.classList.remove('drag-over');
    });
  });

  elements.dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const file = dt.files[0];
    if (file && file.type.startsWith('image/')) {
      handleImageFile(file);
    }
  });

  function handleImageFile(file) {
    state.currentImageFile = file;
    state.currentSampleFilename = null;
    state.currentImageBase64 = null;
    if (elements.selectDenom) elements.selectDenom.value = 'auto';

    const reader = new FileReader();
    reader.onload = (e) => {
      state.originalImageUrl = e.target.result;
      elements.dropzoneContent.style.display = 'none';
      elements.previewContainer.style.display = 'block';
      elements.dropzone.classList.add('has-preview');
      elements.previewImg.src = e.target.result;
      elements.btnAnalyze.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  elements.btnRemoveImg.addEventListener('click', (e) => {
    e.stopPropagation();
    resetImageInput();
  });

  function resetImageInput() {
    state.currentImageFile = null;
    state.currentImageBase64 = null;
    state.currentSampleFilename = null;
    state.originalImageUrl = null;
    state.annotatedImageUrl = null;

    elements.fileInput.value = '';
    elements.previewContainer.style.display = 'none';
    elements.previewImg.src = '';
    elements.dropzoneContent.style.display = 'flex';
    elements.dropzone.classList.remove('has-preview');
    elements.btnAnalyze.disabled = true;

    document.querySelectorAll('.sample-chip').forEach(c => c.classList.remove('selected'));
  }

  /* ==========================================================================
     4. Webcam Capture
     ========================================================================== */
  elements.btnOpenWebcam.addEventListener('click', async () => {
    try {
      resetImageInput();
      elements.dropzoneContent.style.display = 'none';
      elements.webcamContainer.style.display = 'flex';
      elements.dropzone.classList.add('has-preview');

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }
      });
      state.webcamStream = stream;
      elements.webcamVideo.srcObject = stream;
    } catch (err) {
      alert('Unable to access webcam: ' + err.message);
      closeWebcam();
    }
  });

  elements.btnCaptureWebcam.addEventListener('click', () => {
    if (!state.webcamStream) return;

    const video = elements.webcamVideo;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 900;
    canvas.height = video.videoHeight || 400;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    state.currentImageBase64 = dataUrl;
    state.originalImageUrl = dataUrl;
    state.currentImageFile = null;
    state.currentSampleFilename = null;
    if (elements.selectDenom) elements.selectDenom.value = 'auto';

    closeWebcam();

    elements.dropzoneContent.style.display = 'none';
    elements.previewContainer.style.display = 'block';
    elements.dropzone.classList.add('has-preview');
    elements.previewImg.src = dataUrl;
    elements.btnAnalyze.disabled = false;

    // Trigger analysis
    runAnalysis();
  });

  elements.btnCloseWebcam.addEventListener('click', () => {
    closeWebcam();
  });

  function closeWebcam() {
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach(track => track.stop());
      state.webcamStream = null;
    }
    elements.webcamContainer.style.display = 'none';
    if (!state.currentImageFile && !state.currentSampleFilename && !state.currentImageBase64) {
      elements.dropzoneContent.style.display = 'flex';
      elements.dropzone.classList.remove('has-preview');
    }
  }

  /* ==========================================================================
     5. Forensic Analysis Request & Result Rendering
     ========================================================================== */
  elements.btnAnalyze.addEventListener('click', () => {
    runAnalysis();
  });

  async function runAnalysis() {
    if (elements.btnAnalyze.disabled) return;

    // UI Loading state & Laser Beam activation
    elements.btnAnalyze.disabled = true;
    elements.analyzeBtnText.innerHTML = '<span class="spinner"></span> Scanning RBI Features...';
    elements.dropzone.classList.add('scanning');

    // Trigger futuristic radar sweep audio effect
    audioManager.play('scan');

    const denom = elements.selectDenom.value;

    try {
      let response;
      if (state.currentSampleFilename) {
        response = await fetch('/api/verify/image', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sample_filename: state.currentSampleFilename, denomination: denom })
        });
      } else if (state.currentImageBase64) {
        response = await fetch('/api/verify/image', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image_base64: state.currentImageBase64, denomination: denom })
        });
      } else if (state.currentImageFile) {
        const formData = new FormData();
        formData.append('image', state.currentImageFile);
        formData.append('denomination', denom);
        response = await fetch('/api/verify/image', {
          method: 'POST',
          body: formData
        });
      } else {
        throw new Error('No image loaded.');
      }

      const result = await response.json();
      if (result.status === 'success' && result.data) {
        renderForensicResults(result.data);
      } else {
        alert('Verification error: ' + (result.message || 'Unknown error'));
      }
    } catch (err) {
      console.error('Analysis failed:', err);
      alert('Analysis request failed: ' + err.message);
    } finally {
      elements.btnAnalyze.disabled = false;
      elements.analyzeBtnText.innerHTML = 'Run Security Verification';
      elements.dropzone.classList.remove('scanning');
    }
  }

  function renderForensicResults(data) {
    state.lastVerificationData = data;
    if (window.updateChatbotScanContext) {
      window.updateChatbotScanContext();
    }
    elements.emptyState.style.display = 'none';
    elements.resultsContent.style.display = 'flex';

    // 1. Verdict Banner & Status
    const isAuthentic = data.verdict_code === 'AUTHENTIC';
    const isCounterfeit = data.verdict_code === 'COUNTERFEIT';
    
    // Play celebratory chime or alert buzzer
    audioManager.play(isCounterfeit ? 'counterfeit' : 'authentic');
    // Articulate verbal result via SpeechSynthesis
    audioManager.speakVerdict(data);

    elements.verdictBanner.className = 'verdict-banner ' + 
      (isAuthentic ? 'authentic' : (isCounterfeit ? 'counterfeit' : 'suspicious'));
    
    elements.verdictHeading.className = 'verdict-heading ' + 
      (isAuthentic ? 'authentic' : (isCounterfeit ? 'counterfeit' : 'suspicious'));
    elements.verdictHeading.textContent = data.verdict;

    // Dynamic Hologram Seal of Authenticity
    const seal = document.getElementById('verdict-seal');
    const sealText = document.getElementById('verdict-seal-text');
    if (seal && sealText) {
      if (isAuthentic) {
        seal.className = 'verdict-seal-badge authentic';
        sealText.innerHTML = '<i class="fa-solid fa-certificate"></i> VERIFIED AUTHENTIC';
      } else if (isCounterfeit) {
        seal.className = 'verdict-seal-badge counterfeit';
        sealText.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> COUNTERFEIT DETECTED';
      } else {
        seal.className = 'verdict-seal-badge suspicious';
        sealText.innerHTML = '<i class="fa-solid fa-circle-question"></i> SUSPICIOUS VARIANCE';
      }
    }

    const denomInfo = data.denomination;
    if (denomInfo && denomInfo.key && elements.selectDenom) {
      elements.selectDenom.value = denomInfo.key;
    }
    elements.verdictDenom.textContent = `${denomInfo.name} (${denomInfo.color_theme}) • MobileNetV3: ${denomInfo.confidence}%`;
    
    const displayScore = isCounterfeit ? data.counterfeit_risk_score : data.composite_authenticity_score;
    if (isCounterfeit) {
      if (elements.verdictScoreLabel) elements.verdictScoreLabel.textContent = 'Counterfeit Risk';
      elements.verdictScorePct.textContent = `${displayScore}%`;
      elements.verdictScorePct.style.color = '#dc2626';
    } else {
      if (elements.verdictScoreLabel) elements.verdictScoreLabel.textContent = 'Authenticity Score';
      elements.verdictScorePct.textContent = `${displayScore}%`;
      elements.verdictScorePct.style.color = '#059669';
    }

    // Dynamic SVG Hologram Gauge Animation
    const gaugeFill = document.getElementById('gauge-circle-fill');
    if (gaugeFill) {
      const circumference = 238.76;
      const offset = circumference - (circumference * displayScore / 100);
      gaugeFill.style.strokeDashoffset = offset;
    }

    // 2. Counterfeit Flaws Alert Box
    if (elements.counterfeitAlertBox && elements.counterfeitFlawsList) {
      if (isCounterfeit || data.verdict_code === 'SUSPICIOUS') {
        const flaws = [];
        const checks = data.security_checks;
        
        if (checks.security_thread && checks.security_thread.status === 'FAIL') {
          flaws.push(`<strong>Security Thread:</strong> ${checks.security_thread.details}`);
        }
        if (checks.watermark && checks.watermark.status === 'FAIL') {
          flaws.push(`<strong>Mahatma Gandhi Watermark:</strong> ${checks.watermark.details}`);
        }
        if (checks.print_sharpness && checks.print_sharpness.status === 'FAIL') {
          flaws.push(`<strong>Intaglio Print Sharpness:</strong> ${checks.print_sharpness.details}`);
        }
        if (checks.bleed_lines && checks.bleed_lines.status === 'FAIL') {
          flaws.push(`<strong>Tactile Bleed Lines:</strong> ${checks.bleed_lines.details}`);
        }
        if (checks.aspect_ratio && checks.aspect_ratio.status === 'FAIL') {
          flaws.push(`<strong>Dimensions:</strong> ${checks.aspect_ratio.details}`);
        }
        if (data.wavelet_ml_analysis && data.wavelet_ml_analysis.ml_prediction.is_counterfeit) {
          flaws.push(`<strong>Wavelet ML Decomposition:</strong> Counterfeit texture confirmed by 5-model ensemble (${data.wavelet_ml_analysis.ml_prediction.counterfeit_risk_score}% risk score).`);
        }

        
        if (flaws.length === 0) {
          flaws.push("Dimensional or texture variance detected outside genuine RBI tolerance limits.");
        }

        elements.counterfeitFlawsList.innerHTML = flaws.map(f => `<li>${f}</li>`).join('');
        elements.counterfeitAlertBox.style.display = 'flex';
      } else {
        elements.counterfeitAlertBox.style.display = 'none';
      }
    }

    // 2b. Mini Summary Quick Badges (Instant at-a-glance check without scrolling)
    const miniStrip = document.getElementById('mini-checks-summary');
    if (miniStrip) {
      const checks = data.security_checks || {};
      const pills = [];

      if (checks.security_thread) {
        const st = checks.security_thread.status;
        pills.push(`<span class="mini-sec-pill ${st.toLowerCase()}"><i class="fa-solid fa-barcode"></i> Thread: ${st}</span>`);
      }
      if (checks.watermark) {
        const st = checks.watermark.status;
        pills.push(`<span class="mini-sec-pill ${st.toLowerCase()}"><i class="fa-solid fa-user"></i> Watermark: ${st}</span>`);
      }
      if (checks.print_sharpness) {
        const st = checks.print_sharpness.status;
        pills.push(`<span class="mini-sec-pill ${st.toLowerCase()}"><i class="fa-solid fa-fingerprint"></i> Sharpness: ${checks.print_sharpness.score}%</span>`);
      }
      if (data.predicted_dimensions) {
        const pdim = data.predicted_dimensions;
        const devPct = Math.round(Math.abs((pdim.rectified_aspect_ratio - pdim.target_aspect_ratio) / (pdim.target_aspect_ratio || 1)) * 100);
        const st = devPct <= 6 ? 'pass' : (devPct <= 12 ? 'warning' : 'fail');
        pills.push(`<span class="mini-sec-pill ${st}"><i class="fa-solid fa-ruler-combined"></i> ${pdim.physical_dimensions}</span>`);
      }
      if (data.wavelet_ml_analysis && data.wavelet_ml_analysis.ml_prediction) {
        const ml = data.wavelet_ml_analysis.ml_prediction;
        const st = ml.is_counterfeit ? 'fail' : 'pass';
        pills.push(`<span class="mini-sec-pill ${st}"><i class="fa-solid fa-wave-pulse"></i> ML: ${ml.overall_authenticity_score}%</span>`);
      }

      miniStrip.innerHTML = pills.join('');
    }

    // 3. Diagnostic Image
    state.annotatedImageUrl = data.annotated_image_base64;
    elements.diagnosticImg.src = data.annotated_image_base64;
    elements.btnShowAnnotated.classList.add('active');
    elements.btnShowOriginal.classList.remove('active');

    // 4. Security Feature Checks Grid
    renderSecurityFeatureCards(data.security_checks);

    // 4b. SIMCA / FCRIT (NCI2TM: 2014) 5-Point Forensic Audit
    if (data.research_paper_audit) {
      renderPaperAuditCards(data.research_paper_audit);
    }

    // 5. Wavelet ML Analysis Breakdown
    const waveML = data.wavelet_ml_analysis;
    if (waveML) {
      const mlPred = waveML.ml_prediction;
      const mlFeatures = waveML.features;

      const isMlAuth = !mlPred.is_counterfeit;
      elements.mlEnsembleBadge.className = 'sec-badge ' + (isMlAuth ? 'pass' : 'fail');
      elements.mlEnsembleBadge.textContent = `Ensemble: ${mlPred.ensemble_verdict} (${mlPred.overall_authenticity_score}%)`;

      elements.mlValVar.textContent = (mlFeatures.variance >= 0 ? '+' : '') + mlFeatures.variance.toFixed(2);
      elements.mlValSkew.textContent = (mlFeatures.skewness >= 0 ? '+' : '') + mlFeatures.skewness.toFixed(2);
      elements.mlValKurt.textContent = (mlFeatures.kurtosis >= 0 ? '+' : '') + mlFeatures.kurtosis.toFixed(2);
      elements.mlValEnt.textContent = (mlFeatures.entropy >= 0 ? '+' : '') + mlFeatures.entropy.toFixed(2);
    }

    // 6. Banknote Dimension & Physical Geometry Prediction
    if (data.predicted_dimensions) {
      renderDimensionPrediction(data.predicted_dimensions, data.denomination);
    }
  }

  function renderPaperAuditCards(audit) {
    if (!elements.paperTechniquesGrid || !audit) return;

    const verdictBadge = elements.paperAuditVerdictBadge;
    if (verdictBadge) {
      const isAuth = audit.verdict_code === 'GENUINE';
      const isFake = audit.verdict_code === 'COUNTERFEIT';
      verdictBadge.className = 'sec-badge ' + (isAuth ? 'pass' : (isFake ? 'fail' : 'warning'));
      verdictBadge.textContent = audit.paper_verdict;
    }

    elements.paperTechniquesGrid.innerHTML = '';
    const breakdown = audit.techniques_breakdown || {};

    const iconMap = {
      'watermark_detection': 'fa-id-badge',
      'security_thread': 'fa-barcode',
      'currency_number_series': 'fa-arrow-down-9-1',
      'identification_mark': 'fa-shapes',
      'see_through_register': 'fa-clover'
    };

    for (const [key, t] of Object.entries(breakdown)) {
      const status = (t.status || 'PASS').toLowerCase();
      const card = document.createElement('div');
      card.className = `paper-tech-card status-${status}`;

      const icon = iconMap[key] || 'fa-check';

      card.innerHTML = `
        <div class="paper-tech-header">
          <span class="paper-tech-tag">${t.paper_section || 'Sec IV.B'}</span>
          <span class="sec-badge ${status}">${t.status} (${t.score}%)</span>
        </div>
        <div class="paper-tech-title">
          <i class="fa-solid ${icon}" style="color: var(--gold); margin-right: 4px;"></i>
          ${t.technique}
        </div>
        <div class="paper-tech-details">${t.details || ''}</div>
        <div class="paper-tech-meter">
          <div class="paper-tech-meter-fill" style="width: ${Math.min(100, Math.max(5, t.score))}%; background: ${status === 'pass' ? '#059669' : (status === 'fail' ? '#dc2626' : '#d97706')};"></div>
        </div>
      `;
      elements.paperTechniquesGrid.appendChild(card);
    }
  }

  function renderSecurityFeatureCards(checks) {
    elements.securityFeaturesGrid.innerHTML = '';

    const featureConfigs = [
      { key: 'security_thread', title: 'Windowed Security Thread', icon: 'fa-barcode' },
      { key: 'watermark', title: 'Mahatma Gandhi Watermark', icon: 'fa-user' },
      { key: 'print_sharpness', title: 'Intaglio Print Sharpness', icon: 'fa-fingerprint' },
      { key: 'bleed_lines', title: 'Tactile Bleed Lines', icon: 'fa-lines-leaning' },
      { key: 'serial_font_progression', title: 'Ascending Serial Font Progression', icon: 'fa-arrow-up-right-dots' },
      { key: 'color_fidelity', title: 'Color Palette Fidelity', icon: 'fa-palette' },
      { key: 'aspect_ratio', title: 'Geometric Dimensions', icon: 'fa-ruler-combined' }
    ];

    featureConfigs.forEach(cfg => {
      const check = checks[cfg.key];
      if (!check) return;

      const status = check.status || (check.score >= 75 ? 'PASS' : (check.score >= 50 ? 'WARNING' : 'FAIL'));
      const badgeClass = status.toLowerCase();
      const score = check.score !== undefined ? check.score : 80;

      const card = document.createElement('div');
      card.className = 'sec-card';

      card.innerHTML = `
        <div class="sec-card-header">
          <span class="sec-title">
            <i class="fa-solid ${cfg.icon}" style="color: var(--gold); margin-right: 6px;"></i>
            ${cfg.title}
          </span>
          <span class="sec-badge ${badgeClass}">${status}</span>
        </div>
        <p class="sec-desc">${check.details || 'Check completed according to RBI specifications.'}</p>
        <div class="sec-progress">
          <div class="sec-progress-bar" style="width: ${Math.min(100, Math.max(10, score))}%; background: ${
            status === 'PASS' ? '#10b981' : (status === 'WARNING' ? '#f59e0b' : '#ef4444')
          };"></div>
        </div>
      `;

      elements.securityFeaturesGrid.appendChild(card);
    });
  }

  function renderDimensionPrediction(dimData, denomSpec) {
    if (!dimData) return;
    const card = document.getElementById('dimension-prediction-card');
    if (!card) return;

    const framingBadge = document.getElementById('dim-framing-badge');
    const predSize = document.getElementById('dim-predicted-size');
    const targetSize = document.getElementById('dim-target-size');
    const closestMatch = document.getElementById('dim-closest-match');
    const matchFit = document.getElementById('dim-match-fit');
    const sensorRes = document.getElementById('dim-sensor-res');
    const sensorRatio = document.getElementById('dim-sensor-ratio');
    const rectifiedRatio = document.getElementById('dim-rectified-ratio');
    const ratioDev = document.getElementById('dim-ratio-dev');
    const fitsList = document.getElementById('dim-fits-list');

    // Framing Badge
    if (framingBadge) {
      const framing = dimData.framing_type || 'STANDARD';
      let framingLabel = 'Standard Framing';
      let framingClass = 'pass';
      if (framing.includes('EDGE_RECTIFIED') || framing.includes('SMARTPHONE_DESK_PHOTO')) {
        framingLabel = 'Desk Photo (Edge-Rectified)';
        framingClass = 'pass';
      } else if (framing.includes('ROTATED_CONTOUR')) {
        framingLabel = 'Contour Perspective Rectified';
        framingClass = 'pass';
      } else if (framing.includes('SMARTPHONE_CAMERA_NORMALIZED')) {
        framingLabel = 'Phone Sensor Auto-Calibrated';
        framingClass = 'pass';
      } else if (framing.includes('TIGHTLY_CROPPED')) {
        framingLabel = 'Tightly Cropped Note';
        framingClass = 'pass';
      }
      framingBadge.className = `sec-badge ${framingClass}`;
      framingBadge.textContent = framingLabel;
    }

    if (predSize) predSize.textContent = dimData.physical_dimensions || '150.0 × 66.0 mm';
    if (targetSize) targetSize.textContent = `RBI Target: ${dimData.target_rbi_dimensions || '150 × 66 mm'}`;
    
    if (closestMatch) {
      closestMatch.textContent = dimData.closest_denomination_by_geometry || 'Indian Rupee';
    }
    
    const fits = dimData.all_denomination_fits || [];
    const topFit = fits.length > 0 ? fits[0].geometric_fit_pct : 98.0;
    if (matchFit) {
      matchFit.textContent = `${topFit}% Geometric Alignment`;
    }

    if (sensorRes) sensorRes.textContent = dimData.raw_camera_frame || '—';
    if (sensorRatio) {
      sensorRatio.textContent = `Rectified: ${dimData.rectified_aspect_ratio || 2.27} (RBI: ${dimData.target_aspect_ratio || 2.27})`;
    }

    if (rectifiedRatio) rectifiedRatio.textContent = dimData.rectified_aspect_ratio || '2.27';
    if (ratioDev) {
      const devPct = Math.round(Math.abs((dimData.rectified_aspect_ratio - dimData.target_aspect_ratio) / (dimData.target_aspect_ratio || 1)) * 1000) / 10;
      ratioDev.textContent = `Deviation: ±${devPct}% (RBI Limit: ±6%)`;
      ratioDev.style.color = devPct <= 6 ? '#10b981' : (devPct <= 12 ? '#f59e0b' : '#ef4444');
    }

    // Render All Denomination Fits
    if (fitsList && fits.length > 0) {
      fitsList.innerHTML = fits.map((item, idx) => {
        const isTop = idx === 0;
        const color = item.geometric_fit_pct >= 95 ? '#10b981' : (item.geometric_fit_pct >= 88 ? '#f5d060' : '#ef4444');
        return `
          <div class="dim-fit-item ${isTop ? 'matched-specimen' : ''}">
            <div class="dim-fit-name">
              ${isTop ? '<i class="fa-solid fa-crown" style="color: #f5d060; margin-right: 5px;"></i>' : ''}₹${item.denomination}
            </div>
            <div class="dim-fit-size">${item.target_dimensions}</div>
            <div class="dim-fit-bar-wrap">
              <div class="dim-fit-bar-fill" style="width: ${item.geometric_fit_pct}%; background: ${color};"></div>
            </div>
            <div class="dim-fit-score" style="color: ${color};">${item.geometric_fit_pct}%</div>
          </div>
        `;
      }).join('');
    }
  }

  /* ==========================================================================
     Forensic Spectrum Modes & Interactive 2.5x Loupe / 3D Tilt / Comparator
     ========================================================================== */
  function initForensicSpectrumAndLoupe() {
    const imgWrapper = document.getElementById('diagnostic-img-wrapper');
    const diagImg = document.getElementById('diagnostic-img');
    const loupe = document.getElementById('magnifying-loupe');
    const oviSheen = document.getElementById('ovi-color-sheen');
    const loupeHint = document.getElementById('loupe-hint');
    const spectrumButtons = document.querySelectorAll('#spectrum-controls .toggle-pill-btn');
    const splitBox = document.getElementById('split-comparator-box');
    const compRefImg = document.getElementById('comparator-ref-img');
    const compInspectImg = document.getElementById('comparator-inspect-img');

    spectrumButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        spectrumButtons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        const mode = btn.getAttribute('data-filter');
        state.currentSpectrum = mode;

        // Reset visual filters & transforms
        if (diagImg) {
          diagImg.classList.remove('spectrum-backlight', 'spectrum-uv');
          diagImg.style.transform = '';
          diagImg.style.display = 'block';
        }
        if (splitBox) {
          splitBox.style.display = 'none';
        }
        if (imgWrapper) {
          imgWrapper.classList.remove('tilt-mode');
        }
        if (loupe) loupe.style.display = 'none';

        const data = state.lastVerificationData;
        const specs = data ? data.spectral_forensics : null;

        if (mode === 'annotated') {
          if (diagImg && state.annotatedImageUrl) diagImg.src = state.annotatedImageUrl;
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-magnifying-glass"></i> Hover to Magnify Details (2.5x Loupe)';
        } else if (mode === 'uv') {
          if (specs && specs.uv_luminescence_base64) {
            diagImg.src = specs.uv_luminescence_base64;
          } else if (diagImg && (state.originalImageUrl || state.annotatedImageUrl)) {
            diagImg.src = state.originalImageUrl || state.annotatedImageUrl;
            diagImg.classList.add('spectrum-uv');
          }
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-sun"></i> 365nm UV Darkfield: Revealing Phosphorescent Thread, Fibers & OBA Paper Dullness';
        } else if (mode === 'backlight') {
          if (specs && specs.transmitted_backlight_base64) {
            diagImg.src = specs.transmitted_backlight_base64;
          } else if (diagImg && (state.originalImageUrl || state.annotatedImageUrl)) {
            diagImg.src = state.originalImageUrl || state.annotatedImageUrl;
            diagImg.classList.add('spectrum-backlight');
          }
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-lightbulb"></i> Transmitted Backlight (Infrared): Watermark Density & See-Through Register Alignment';
        } else if (mode === 'relief') {
          if (specs && specs.intaglio_relief_base64) {
            diagImg.src = specs.intaglio_relief_base64;
          } else if (diagImg && (state.annotatedImageUrl || state.originalImageUrl)) {
            diagImg.src = state.annotatedImageUrl || state.originalImageUrl;
          }
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-mountain"></i> 3D Intaglio Relief Map: Directional Surface Normal Reconstruction & Plate Embossing';
        } else if (mode === 'fft') {
          if (specs && specs.fft_spectrum_base64) {
            diagImg.src = specs.fft_spectrum_base64;
          } else if (diagImg && (state.annotatedImageUrl || state.originalImageUrl)) {
            diagImg.src = state.annotatedImageUrl || state.originalImageUrl;
          }
          const fftScore = specs && specs.fft_metrics ? `(Halftone Score: ${specs.fft_metrics.intaglio_fidelity_score}%)` : '';
          if (loupeHint) loupeHint.innerHTML = `<i class="fa-solid fa-wave-pulse"></i> 2D FFT Frequency Spectrum: Detecting Inkjet/Laser Periodic Dot Screen Halftones ${fftScore}`;
        } else if (mode === 'xai') {
          if (specs && specs.xai_saliency_base64) {
            diagImg.src = specs.xai_saliency_base64;
          } else if (diagImg && (state.annotatedImageUrl || state.originalImageUrl)) {
            diagImg.src = state.annotatedImageUrl || state.originalImageUrl;
          }
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-fire-flame-curved"></i> Explainable AI (XAI) Saliency Map: Spatial Anomaly & Confidence Thermal Overlay';
        } else if (mode === 'comparator') {
          if (diagImg) diagImg.style.display = 'none';
          if (splitBox) {
            splitBox.style.display = 'block';
            if (compRefImg) compRefImg.src = (data && data.reference_specimen_url) ? data.reference_specimen_url : '/static/samples/sample_500_authentic.png';
            if (compInspectImg) compInspectImg.src = state.originalImageUrl || state.annotatedImageUrl;
          }
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-code-compare"></i> Drag Split Divider left/right to compare Inspected Banknote against Official RBI Master Specimen';
        } else if (mode === 'tilt') {
          if (diagImg && (state.annotatedImageUrl || state.originalImageUrl)) {
            diagImg.src = state.annotatedImageUrl || state.originalImageUrl;
          }
          if (imgWrapper) imgWrapper.classList.add('tilt-mode');
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-cube"></i> 3D Tilt: Move Cursor to Inspect Optical Variable Ink (OVI)';
        } else if (mode === 'original') {
          if (diagImg && state.originalImageUrl) diagImg.src = state.originalImageUrl;
          if (loupeHint) loupeHint.innerHTML = '<i class="fa-solid fa-image"></i> Raw Original Specimen (No Diagnostic Overlay)';
        }
      });
    });

    if (imgWrapper && diagImg && loupe) {
      imgWrapper.addEventListener('mouseenter', () => {
        if (state.currentSpectrum !== 'tilt' && state.currentSpectrum !== 'comparator' && diagImg.src) {
          loupe.style.display = 'block';
          loupe.style.backgroundImage = `url("${diagImg.src}")`;
          loupe.style.backgroundSize = `${imgWrapper.offsetWidth * 2.5}px ${imgWrapper.offsetHeight * 2.5}px`;
        }
      });

      imgWrapper.addEventListener('mouseleave', () => {
        loupe.style.display = 'none';
        if (state.currentSpectrum === 'tilt') {
          diagImg.style.transform = 'perspective(1000px) rotateX(0deg) rotateY(0deg) scale3d(1, 1, 1)';
        }
      });

      imgWrapper.addEventListener('mousemove', (e) => {
        const rect = imgWrapper.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const xPct = Math.max(0, Math.min(100, (x / rect.width) * 100));
        const yPct = Math.max(0, Math.min(100, (y / rect.height) * 100));

        if (state.currentSpectrum === 'tilt') {
          const rotY = ((x / rect.width) - 0.5) * 22;
          const rotX = -((y / rect.height) - 0.5) * 22;
          diagImg.style.transform = `perspective(1000px) rotateX(${rotX.toFixed(1)}deg) rotateY(${rotY.toFixed(1)}deg) scale3d(1.02, 1.02, 1.02)`;

          if (oviSheen) {
            oviSheen.style.background = `radial-gradient(circle at ${xPct}% ${yPct}%, rgba(5, 150, 105, 0.65) 0%, rgba(37, 99, 235, 0.55) 35%, transparent 70%)`;
          }
        } else if (state.currentSpectrum !== 'comparator') {
          loupe.style.left = `${x}px`;
          loupe.style.top = `${y}px`;
          loupe.style.backgroundPosition = `${xPct}% ${yPct}%`;
        }
      });
    }
  }

  function initComparatorSlider() {
    const box = document.getElementById('split-comparator-box');
    const handle = document.getElementById('comparator-handle');
    const inspectedLayer = document.getElementById('comparator-inspected-layer');
    if (!box || !handle || !inspectedLayer) return;

    let isDragging = false;
    const updateSlider = (clientX) => {
      const rect = box.getBoundingClientRect();
      let pos = (clientX - rect.left) / rect.width;
      pos = Math.max(0.04, Math.min(0.96, pos));
      const pct = (pos * 100).toFixed(1) + '%';
      handle.style.left = pct;
      inspectedLayer.style.width = pct;
    };

    handle.addEventListener('mousedown', () => isDragging = true);
    window.addEventListener('mouseup', () => isDragging = false);
    window.addEventListener('mousemove', (e) => {
      if (isDragging) updateSlider(e.clientX);
    });

    handle.addEventListener('touchstart', () => isDragging = true);
    window.addEventListener('touchend', () => isDragging = false);
    window.addEventListener('touchmove', (e) => {
      if (isDragging && e.touches[0]) updateSlider(e.touches[0].clientX);
    });
  }

  /* ==========================================================================
     Audio Toggle & Voice Readout Replay Controller
     ========================================================================== */
  function initAudioToggle() {
    const btnSound = document.getElementById('btn-sound-toggle');
    const txtSound = document.getElementById('sound-toggle-text');
    const btnReplay = document.getElementById('btn-replay-voice');

    if (btnSound) {
      btnSound.addEventListener('click', () => {
        state.audioEnabled = !state.audioEnabled;
        if (state.audioEnabled) {
          btnSound.className = 'sound-toggle-btn active';
          if (txtSound) txtSound.textContent = 'Audio: ON';
          const icon = btnSound.querySelector('i');
          if (icon) icon.className = 'fa-solid fa-volume-high';
          audioManager.play('scan');
        } else {
          btnSound.className = 'sound-toggle-btn muted';
          if (txtSound) txtSound.textContent = 'Audio: MUTED';
          const icon = btnSound.querySelector('i');
          if (icon) icon.className = 'fa-solid fa-volume-xmark';
          if (window.speechSynthesis) window.speechSynthesis.cancel();
        }
      });
    }

    if (btnReplay) {
      btnReplay.addEventListener('click', () => {
        if (state.lastVerificationData) {
          audioManager.speakVerdict(state.lastVerificationData);
        } else {
          audioManager.speakVerdict({
            verdict_code: 'AUTHENTIC',
            denomination: { name: 'Indian Rupee Banknote' },
            composite_authenticity_score: 90
          });
        }
      });
    }
  }

  /* ==========================================================================
     Official Forensic Certificate Modal Controller
     ========================================================================== */
  function initCertificateModal() {
    const modal = document.getElementById('certificate-modal');
    const btnOpen = document.getElementById('btn-open-certificate');
    const btnClose = document.getElementById('btn-close-cert');
    const btnCloseBottom = document.getElementById('btn-close-cert-bottom');
    const btnPrint = document.getElementById('btn-print-certificate');

    if (btnOpen) {
      btnOpen.addEventListener('click', () => {
        const data = state.lastVerificationData;
        if (!data) {
          alert('Please run a banknote scan first before generating an audit certificate.');
          return;
        }

        // Fill certificate metadata
        const now = new Date();
        const timestampEl = document.getElementById('cert-timestamp');
        if (timestampEl) {
          timestampEl.textContent = now.toLocaleDateString('en-US', {
            year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit'
          }) + ' IST';
        }

        const certIdEl = document.getElementById('cert-id');
        if (certIdEl) {
          certIdEl.textContent = `RBI-CG-${Math.floor(1000 + Math.random() * 9000)}-${Math.floor(10 + Math.random() * 90)}`;
        }

        const denomEl = document.getElementById('cert-denom-name');
        if (denomEl) {
          denomEl.textContent = `${data.denomination.name} (${data.denomination.color_theme}) • MobileNetV3: ${data.denomination.confidence}%`;
        }

        const isAuth = data.verdict_code === 'AUTHENTIC';
        const isCounterfeit = data.verdict_code === 'COUNTERFEIT';

        const certVerdictBox = document.getElementById('cert-verdict-box');
        if (certVerdictBox) {
          certVerdictBox.className = 'cert-verdict-box ' + (isAuth ? 'authentic' : (isCounterfeit ? 'counterfeit' : ''));
        }

        const certStamp = document.getElementById('cert-stamp');
        if (certStamp) {
          certStamp.textContent = isAuth ? 'VERIFIED GENUINE' : 'COUNTERFEIT DETECTED';
        }

        const certVerdictHeading = document.getElementById('cert-verdict-heading');
        if (certVerdictHeading) {
          certVerdictHeading.textContent = data.verdict;
        }

        const certScoreVal = document.getElementById('cert-score-val');
        if (certScoreVal) {
          certScoreVal.textContent = isCounterfeit 
            ? `${data.counterfeit_risk_score}% Risk`
            : `${data.composite_authenticity_score}%`;
        }

        // Populate 7 security checks
        const tbody = document.getElementById('cert-features-body');
        if (tbody && data.security_checks) {
          tbody.innerHTML = '';
          const checks = data.security_checks;
          const rows = [
            { name: 'Security Thread', rule: 'Windowed metallic with "RBI" inscription & color shift', key: 'security_thread' },
            { name: 'Mahatma Gandhi Watermark', rule: 'Electrotype watermark & continuous portrait gradient', key: 'watermark' },
            { name: 'Intaglio Print Sharpness', rule: 'Raised tactile relief & high microprint variance', key: 'print_sharpness' },
            { name: 'Tactile Bleed Lines', rule: 'Angular bleed marks on note borders', key: 'bleed_lines' },
            { name: 'Ascending Serial Font Progression', rule: 'Mechanical numbering box monotonically ascending digits', key: 'serial_font_progression' },
            { name: 'Color Palette Fidelity', rule: 'RGB / HSV color consistency with RBI master spec', key: 'color_fidelity' },
            { name: 'Geometric Dimensions', rule: 'Physical millimeter aspect ratio tolerance', key: 'aspect_ratio' }
          ];

          rows.forEach(r => {
            const check = checks[r.key];
            if (!check) return;
            const status = (check.status || 'PASS').toUpperCase();
            const score = check.score !== undefined ? `${check.score}%` : 'Normal';
            const tr = document.createElement('tr');
            tr.innerHTML = `
              <td><strong>${r.name}</strong></td>
              <td style="color: var(--text-muted);">${r.rule}</td>
              <td><span class="sec-badge ${status.toLowerCase()}">${status}</span></td>
              <td style="font-family: var(--font-mono); font-weight: 700;">${score}</td>
            `;
            tbody.appendChild(tr);
          });
        }

        // Fetch cryptographic SHA-256 report dossier
        fetch('/api/report/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ verification_data: data })
        }).then(res => res.json()).then(resJson => {
          if (resJson.status === 'success' && resJson.dossier) {
            const qrText = document.querySelector('.cert-qr-text');
            if (qrText) {
              const hash = resJson.dossier.sha256_fingerprint;
              qrText.innerHTML = `CRYPTOGRAPHIC VERIFIED HASH<br>SHA-256: ${hash.slice(0, 16)}...${hash.slice(-8)}`;
            }
            if (certIdEl) {
              certIdEl.textContent = resJson.dossier.certificate_id;
            }
          }
        }).catch(e => console.warn('Certificate hash fetch note:', e));

        if (modal) modal.style.display = 'flex';
      });
    }

    const closeModal = () => {
      if (modal) modal.style.display = 'none';
    };

    if (btnClose) btnClose.addEventListener('click', closeModal);
    if (btnCloseBottom) btnCloseBottom.addEventListener('click', closeModal);
    if (modal) {
      modal.addEventListener('click', (e) => {
        if (e.target === modal) closeModal();
      });
    }

    if (btnPrint) {
      btnPrint.addEventListener('click', () => {
        window.print();
      });
    }
  }

  /* ==========================================================================
     High-Throughput Batch Scanner & Financial Vault Controller
     ========================================================================== */
  function initBatchScanner() {
    const dropzone = document.getElementById('batch-dropzone');
    const fileInput = document.getElementById('batch-file-input');
    const btnBrowse = document.getElementById('btn-browse-batch');
    const btnDemo = document.getElementById('btn-load-demo-batch');
    const btnExport = document.getElementById('btn-export-batch-csv');
    const progressContainer = document.getElementById('batch-progress-container');
    const progressLabel = document.getElementById('batch-progress-label');
    const progressPct = document.getElementById('batch-progress-pct');
    const progressFill = document.getElementById('batch-progress-fill');
    const tableBody = document.getElementById('batch-table-body');
    const statusSub = document.getElementById('batch-status-sub');

    // KPI Elements
    const kpiTotal = document.getElementById('kpi-total-notes');
    const kpiGenuine = document.getElementById('kpi-genuine-count');
    const kpiFake = document.getElementById('kpi-counterfeit-count');
    const kpiValue = document.getElementById('kpi-genuine-value');
    const kpiLoss = document.getElementById('kpi-loss-prevented');

    let lastBatchResults = [];

    if (btnBrowse && fileInput) {
      btnBrowse.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
      });
    }

    if (dropzone && fileInput) {
      dropzone.addEventListener('click', () => fileInput.click());
      dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
      });
      dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
      dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
          processBatchFiles(e.dataTransfer.files);
        }
      });

      fileInput.addEventListener('change', () => {
        if (fileInput.files && fileInput.files.length > 0) {
          processBatchFiles(fileInput.files);
        }
      });
    }

    if (btnDemo) {
      btnDemo.addEventListener('click', () => {
        const demoSamples = [
          'all_denominations/specimen_inr_500_real_1.jpg',
          'all_denominations/specimen_inr_500_fake_1.jpg',
          'all_denominations/specimen_inr_2000_real_1.jpg',
          'all_denominations/specimen_inr_2000_fake_1.jpg',
          'all_denominations/specimen_inr_200_real_2.jpg',
          'all_denominations/specimen_inr_200_fake_1.jpg',
          'all_denominations/specimen_inr_100_real_1.jpg',
          'all_denominations/specimen_inr_100_fake_1.jpg'
        ];
        processBatchSampleFilenames(demoSamples);
      });
    }

    async function processBatchSampleFilenames(sampleFilenames) {
      if (!sampleFilenames.length) return;
      startProgressUI(sampleFilenames.length);

      try {
        const response = await fetch('/api/verify/batch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sample_filenames: sampleFilenames })
        });
        const json = await response.json();
        if (json.status === 'success') {
          renderBatchResults(json.summary, json.results);
        } else {
          alert('Batch error: ' + json.message);
        }
      } catch (err) {
        console.error('Batch scan error:', err);
        alert('Batch scan failed: ' + err.message);
      } finally {
        endProgressUI();
      }
    }

    async function processBatchFiles(fileList) {
      const files = Array.from(fileList);
      if (!files.length) return;
      startProgressUI(files.length);

      const formData = new FormData();
      files.forEach(f => formData.append('images', f));

      try {
        const response = await fetch('/api/verify/batch', {
          method: 'POST',
          body: formData
        });
        const json = await response.json();
        if (json.status === 'success') {
          renderBatchResults(json.summary, json.results);
        } else {
          alert('Batch error: ' + json.message);
        }
      } catch (err) {
        console.error('Batch upload error:', err);
        alert('Batch verification failed: ' + err.message);
      } finally {
        endProgressUI();
      }
    }

    function startProgressUI(count) {
      if (progressContainer) {
        progressContainer.style.display = 'block';
        if (progressFill) progressFill.style.width = '65%';
        if (progressPct) progressPct.textContent = 'Analyzing...';
        if (progressLabel) progressLabel.textContent = `Running Forensic Neural Pipeline on ${count} Banknotes...`;
      }
      if (btnDemo) btnDemo.disabled = true;
      if (btnExport) btnExport.disabled = true;
      if (statusSub) statusSub.textContent = `Processing ${count} notes in parallel...`;
    }

    function endProgressUI() {
      if (progressContainer) {
        if (progressFill) progressFill.style.width = '100%';
        if (progressPct) progressPct.textContent = '100%';
        setTimeout(() => {
          progressContainer.style.display = 'none';
        }, 600);
      }
      if (btnDemo) btnDemo.disabled = false;
      if (btnExport) btnExport.disabled = false;
    }

    function renderBatchResults(summary, results) {
      lastBatchResults = results;
      if (kpiTotal) kpiTotal.textContent = summary.total_notes;
      if (kpiGenuine) kpiGenuine.textContent = summary.genuine_count;
      if (kpiFake) kpiFake.textContent = summary.counterfeit_count;
      if (kpiValue) kpiValue.textContent = '₹' + summary.genuine_face_value.toLocaleString();
      if (kpiLoss) kpiLoss.textContent = '₹' + summary.counterfeit_loss_prevented.toLocaleString();
      if (statusSub) {
        statusSub.textContent = `Completed ${summary.total_notes} notes • ${summary.authenticity_rate_pct}% Authenticity Rate`;
      }

      if (!tableBody) return;
      tableBody.innerHTML = '';

      results.forEach((item, idx) => {
        const tr = document.createElement('tr');
        if (!item.success || !item.data) {
          tr.innerHTML = `
            <td>${idx + 1}</td>
            <td><span style="font-size: 0.8rem; color: var(--text-dim);">${item.filename}</span></td>
            <td colspan="6" style="color: #ef4444;">Verification Failed: ${item.error || 'Error'}</td>
            <td>-</td>
          `;
          tableBody.appendChild(tr);
          return;
        }

        const d = item.data;
        const isAuth = d.verdict_code === 'AUTHENTIC';
        const isFake = d.verdict_code === 'COUNTERFEIT';
        const badgeCol = isAuth ? '#059669' : (isFake ? '#dc2626' : '#d97706');
        const badgeBg = isAuth ? 'rgba(5, 150, 105, 0.15)' : (isFake ? 'rgba(220, 38, 38, 0.15)' : 'rgba(217, 119, 6, 0.15)');

        const checks = d.security_checks || {};
        const thStatus = checks.security_thread ? checks.security_thread.status : 'N/A';
        const wmStatus = checks.watermark ? checks.watermark.status : 'N/A';
        const serialStatus = checks.serial_font_progression ? checks.serial_font_progression.status : 'PASS';

        const thumbUrl = d.annotated_image_base64 || (item.filename ? `/static/samples/${item.filename}` : '');

        tr.innerHTML = `
          <td><strong>${idx + 1}</strong></td>
          <td>
            <div style="display: flex; align-items: center; gap: 8px;">
              ${thumbUrl ? `<img src="${thumbUrl}" class="batch-thumb-img" alt="Note">` : ''}
              <span style="font-size: 0.76rem; color: var(--text-dim); max-width: 110px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${item.filename}">${item.filename.split('/').pop()}</span>
            </div>
          </td>
          <td><strong>₹${d.denomination ? d.denomination.key : '500'}</strong></td>
          <td><span class="sec-badge ${thStatus.toLowerCase()}">${thStatus}</span></td>
          <td><span class="sec-badge ${wmStatus.toLowerCase()}">${wmStatus}</span></td>
          <td><span class="sec-badge ${serialStatus.toLowerCase()}">${serialStatus}</span></td>
          <td><strong>${d.composite_authenticity_score}%</strong></td>
          <td>
            <span style="font-size: 0.74rem; font-weight: 700; padding: 4px 10px; border-radius: 999px; background: ${badgeBg}; color: ${badgeCol}; border: 1px solid ${badgeCol}40;">
              ${isAuth ? 'GENUINE' : (isFake ? 'COUNTERFEIT' : 'SUSPICIOUS')}
            </span>
          </td>
          <td>
            <button class="btn-inspect-mini" data-index="${idx}">
              <i class="fa-solid fa-magnifying-glass"></i> Inspect
            </button>
          </td>
        `;

        tableBody.appendChild(tr);
      });

      // Bind inspect buttons
      document.querySelectorAll('.btn-inspect-mini').forEach(btn => {
        btn.addEventListener('click', (e) => {
          const index = parseInt(btn.getAttribute('data-index'), 10);
          const target = results[index];
          if (target && target.data) {
            const tabBtn = document.querySelector('.nav-tab-btn[data-tab="tab-scanner"]');
            if (tabBtn) tabBtn.click();
            renderForensicResults(target.data);
            if (target.data.annotated_image_base64) {
              state.annotatedImageUrl = target.data.annotated_image_base64;
              state.originalImageUrl = target.data.annotated_image_base64;
              if (elements.previewContainer) elements.previewContainer.style.display = 'block';
              if (elements.previewImg) elements.previewImg.src = target.data.annotated_image_base64;
              if (elements.dropzoneContent) elements.dropzoneContent.style.display = 'none';
            }
          }
        });
      });
    }

    if (btnExport) {
      btnExport.addEventListener('click', () => {
        if (!lastBatchResults.length) return;
        const rows = [
          ['Index', 'Filename', 'Denomination', 'Verdict', 'AuthenticityScore', 'ThreadStatus', 'WatermarkStatus', 'SerialFontStatus']
        ];
        lastBatchResults.forEach((r, i) => {
          if (r.success && r.data) {
            const d = r.data;
            const c = d.security_checks || {};
            rows.push([
              i + 1,
              `"${r.filename}"`,
              d.denomination ? d.denomination.key : '500',
              `"${d.verdict}"`,
              d.composite_authenticity_score,
              c.security_thread ? c.security_thread.status : 'N/A',
              c.watermark ? c.watermark.status : 'N/A',
              c.serial_font_progression ? c.serial_font_progression.status : 'N/A'
            ]);
          }
        });
        const csvContent = 'data:text/csv;charset=utf-8,' + rows.map(e => e.join(',')).join('\n');
        const encodedUri = encodeURI(csvContent);
        const link = document.createElement('a');
        link.setAttribute('href', encodedUri);
        link.setAttribute('download', `CurrencyGuard_Batch_Audit_${new Date().toISOString().slice(0, 10)}.csv`);
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      });
    }
  }

  /* ==========================================================================
     6. Tab 2: Interactive ML Wavelet Simulator & Arena
     ========================================================================== */
  let simDebounceTimer = null;

  function onSliderInput() {
    elements.badgeValVar.textContent = parseFloat(elements.sliderVar.value).toFixed(2);
    elements.badgeValSkew.textContent = parseFloat(elements.sliderSkew.value).toFixed(2);
    elements.badgeValKurt.textContent = parseFloat(elements.sliderKurt.value).toFixed(2);
    elements.badgeValEnt.textContent = parseFloat(elements.sliderEnt.value).toFixed(2);

    clearTimeout(simDebounceTimer);
    simDebounceTimer = setTimeout(triggerSimulatorInference, 120);
  }

  [elements.sliderVar, elements.sliderSkew, elements.sliderKurt, elements.sliderEnt].forEach(slider => {
    slider.addEventListener('input', onSliderInput);
  });

  async function triggerSimulatorInference() {
    const payload = {
      variance: parseFloat(elements.sliderVar.value),
      skewness: parseFloat(elements.sliderSkew.value),
      kurtosis: parseFloat(elements.sliderKurt.value),
      entropy: parseFloat(elements.sliderEnt.value)
    };

    try {
      const res = await fetch('/api/predict/ml', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (data.status === 'success' && data.data) {
        renderSimulatorResults(data.data);
      }
    } catch (err) {
      console.error('Simulator prediction failed:', err);
    }
  }

  function renderSimulatorResults(data) {
    const isAuthentic = !data.is_counterfeit;
    
    // Consensus Banner
    elements.simEnsembleVerdict.textContent = isAuthentic ? 'GENUINE BANKNOTE' : 'COUNTERFEIT SPECIMEN';
    elements.simEnsembleVerdict.style.color = isAuthentic ? '#059669' : '#dc2626';
    elements.simAuthPct.textContent = `${data.overall_authenticity_score}%`;
    elements.simConsensusDesc.textContent = isAuthentic ? 
      'High confidence authentic banknote structure' : 'Anomalous wavelet profile matching counterfeit notes';

    // Model Rows
    elements.modelsListContainer.innerHTML = '';
    const models = data.models_breakdown;

    for (const [key, m] of Object.entries(models)) {
      const card = document.createElement('div');
      card.className = 'model-row-card';

      const isMAuth = !m.is_counterfeit;
      const badgeClass = isMAuth ? 'badge-genuine' : 'badge-fake';
      const probValue = isMAuth ? m.authentic_probability : m.counterfeit_probability;
      const barColor = isMAuth ? '#059669' : '#dc2626';

      card.innerHTML = `
        <div>
          <div class="model-info-name">${m.name}</div>
          <div class="model-info-type">${key.toUpperCase()} ARCHITECTURE</div>
        </div>
        <div class="model-pred-badge ${badgeClass}">
          ${m.prediction}
        </div>
        <div class="model-prob-bar-container">
          <div class="model-prob-text">
            <span>Certainty</span>
            <span>${probValue}%</span>
          </div>
          <div class="model-prob-track">
            <div class="model-prob-fill" style="width: ${probValue}%; background: ${barColor};"></div>
          </div>
        </div>
      `;

      elements.modelsListContainer.appendChild(card);
    }
  }

  // Presets
  elements.presetGenuine.addEventListener('click', () => {
    elements.sliderVar.value = 3.62;
    elements.sliderSkew.value = 8.66;
    elements.sliderKurt.value = -2.80;
    elements.sliderEnt.value = -0.45;
    onSliderInput();
  });

  elements.presetCounterfeit.addEventListener('click', () => {
    elements.sliderVar.value = -2.15;
    elements.sliderSkew.value = -6.40;
    elements.sliderKurt.value = 6.20;
    elements.sliderEnt.value = -1.85;
    onSliderInput();
  });

  elements.presetRandom.addEventListener('click', () => {
    elements.sliderVar.value = (Math.random() * 12 - 6).toFixed(2);
    elements.sliderSkew.value = (Math.random() * 20 - 10).toFixed(2);
    elements.sliderKurt.value = (Math.random() * 16 - 4).toFixed(2);
    elements.sliderEnt.value = (Math.random() * 8 - 6).toFixed(2);
    onSliderInput();
  });

  /* ==========================================================================
     7. Tab 3: Model Performance & Benchmark Analytics
     ========================================================================== */
  async function loadModelAnalytics(dataset = 'uci') {
    try {
      const endpoint = dataset === 'indian' ? '/api/dataset/indian-500/metadata' : '/api/models/metadata';
      const res = await fetch(endpoint);
      const data = await res.json();
      if (data.status === 'success' && data.metadata) {
        if (dataset === 'indian') {
          state.indianMetadata = data.metadata;
        } else {
          state.modelMetadata = data.metadata;
        }
        renderBenchmarkTable(data.metadata.models);

        const descEl = document.getElementById('analytics-dataset-desc');
        if (descEl) {
          if (dataset === 'indian') {
            descEl.innerHTML = `Trained comprehensively on <strong>All 7 Indian Denominations (₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000)</strong> with <strong>${Number(data.metadata.total_samples).toLocaleString()}</strong> physical banknotes (${Number(data.metadata.real_count).toLocaleString()} Authentic & ${Number(data.metadata.fake_count).toLocaleString()} Counterfeit).`;
          } else {
            descEl.innerHTML = `Detailed metrics from 5-fold cross-validation and test holdout on the <strong>UCI Banknote Authentication dataset (1,372 physical specimens)</strong>.`;
          }
        }
      }
    } catch (err) {
      console.error('Failed to load metadata:', err);
    }
  }

  function initDatasetSwitcher() {
    const btnUci = document.getElementById('btn-dataset-uci');
    const btnIndian = document.getElementById('btn-dataset-indian');
    if (btnUci && btnIndian) {
      btnUci.addEventListener('click', () => {
        btnUci.classList.add('active');
        btnIndian.classList.remove('active');
        loadModelAnalytics('uci');
      });
      btnIndian.addEventListener('click', () => {
        btnIndian.classList.add('active');
        btnUci.classList.remove('active');
        loadModelAnalytics('indian');
      });
    }
  }

  function renderBenchmarkTable(models) {
    elements.benchmarkTableBody.innerHTML = '';
    elements.featureImpContainer.innerHTML = '';

    for (const [key, m] of Object.entries(models)) {
      const row = document.createElement('tr');
      row.innerHTML = `
        <td style="font-weight: 700; color: var(--text-main);">${m.name}</td>
        <td class="metric-highlight">${m.accuracy}%</td>
        <td>${m.precision}%</td>
        <td>${m.recall}%</td>
        <td>${m.f1_score}%</td>
        <td class="metric-highlight">${m.roc_auc}%</td>
        <td style="color: var(--text-dim);">${m.use_scaled ? 'StandardScaler (Z-Score)' : 'Native Matrix'}</td>
      `;
      elements.benchmarkTableBody.appendChild(row);

      // Feature importance for Random Forest
      if (key === 'random_forest' && m.feature_importance) {
        renderFeatureImportances(m.feature_importance);
      }
    }
  }

  function renderFeatureImportances(importances) {
    elements.featureImpContainer.innerHTML = '';

    const featureNames = {
      variance: 'Wavelet Transform Variance',
      skewness: 'Wavelet Transform Skewness',
      kurtosis: 'Wavelet Transform Kurtosis',
      entropy: 'Shannon Image Entropy'
    };

    for (const [fName, imp] of Object.entries(importances)) {
      const pct = (imp * 100).toFixed(1);
      const card = document.createElement('div');
      card.className = 'imp-card';

      card.innerHTML = `
        <div class="imp-header">
          <span class="imp-title">${featureNames[fName] || fName}</span>
          <span class="imp-pct">${pct}%</span>
        </div>
        <div class="sec-progress">
          <div class="sec-progress-bar" style="width: ${pct}%; background: var(--gold-gradient);"></div>
        </div>
      `;
      elements.featureImpContainer.appendChild(card);
    }
  }

  /* ==========================================================================
     8. Tab 4: RBI Standards Reference
     ========================================================================== */
  async function loadCurrencySpecs() {
    try {
      const res = await fetch('/api/currency/specs');
      const data = await res.json();
      if (data.status === 'success' && data.denominations) {
        state.currencySpecs = data.denominations;
        renderStandardsCards(data.denominations);
      }
    } catch (err) {
      console.error('Failed to load currency specs:', err);
    }
  }

  function renderStandardsCards(denominations) {
    elements.standardsGridContainer.innerHTML = '';

    for (const [key, spec] of Object.entries(denominations)) {
      const card = document.createElement('div');
      card.className = 'glass-panel standard-note-card';

      card.innerHTML = `
        <span class="note-banner-tag" style="background: var(--gold-100); color: #7a5a0f; border: 1px solid rgba(212, 175, 55, 0.45); font-weight: 700;">
          ${spec.base_color}
        </span>
        <h3 style="font-size: 1.25rem; font-weight: 800; color: var(--text-main);">
          ${spec.name} <span style="font-size: 0.9rem; color: var(--text-dim);">(${spec.devanagari})</span>
        </h3>
        <p style="font-size: 0.82rem; color: var(--text-muted);">
          Physical Size: <strong>${spec.dimensions_mm.width} mm × ${spec.dimensions_mm.height} mm</strong> (Aspect Ratio: ${spec.aspect_ratio.toFixed(2)})
        </p>

        <ul class="standard-feature-list">
          <li class="standard-feature-item">
            <i class="fa-solid fa-check check-icon"></i>
            <div><strong>Security Thread:</strong> Windowed green-to-blue metallic thread with 'RBI' and '${spec.symbol.replace('₹', '')}'</div>
          </li>
          <li class="standard-feature-item">
            <i class="fa-solid fa-check check-icon"></i>
            <div><strong>Watermark:</strong> Mahatma Gandhi portrait & electrotype (${spec.symbol.replace('₹', '')}) watermark window</div>
          </li>
          <li class="standard-feature-item">
            <i class="fa-solid fa-check check-icon"></i>
            <div><strong>Bleed Lines:</strong> ${spec.bleed_lines.pattern}</div>
          </li>
          <li class="standard-feature-item">
            <i class="fa-solid fa-check check-icon"></i>
            <div><strong>Identification Mark:</strong> ${spec.identification_mark} for visually impaired</div>
          </li>
          <li class="standard-feature-item">
            <i class="fa-solid fa-check check-icon"></i>
            <div><strong>Print Sharpness:</strong> Intaglio raised tactile print & microprinting (Min variance > ${spec.min_sharpness_score})</div>
          </li>
        </ul>
      `;

      elements.standardsGridContainer.appendChild(card);
    }
  }

  /* ==========================================================================
     Handy Quick Test Chips Controller
     ========================================================================== */
  function initHandyChips() {
    document.querySelectorAll('.handy-chip[data-sample]').forEach(chip => {
      chip.addEventListener('click', () => {
        const sampleFile = chip.getAttribute('data-sample');
        const found = state.samples.find(s => s.filename === sampleFile);
        if (found) {
          selectSampleSpecimen(found);
        } else {
          // If samples not yet finished loading, fetch and select directly
          selectSampleSpecimen({
            filename: sampleFile,
            url: `/static/samples/${sampleFile}`,
            denomination: sampleFile.includes('2000') ? '2000' : '500'
          });
        }
      });
    });

    const btnHandyCam = document.getElementById('btn-handy-cam');
    if (btnHandyCam && elements.btnOpenWebcam) {
      btnHandyCam.addEventListener('click', () => {
        elements.btnOpenWebcam.click();
      });
    }
  }

  /* ==========================================================================
     AI Assistant Chatbot Controller (Interactive RupeeBot with Voice)
     ========================================================================== */
  function initChatbotController() {
    const chatState = {
      history: [],
      contextDetached: false,
      isOpen: false,
      isRecording: false,
      autoSpeak: true,
      currentlySpeakingBtn: null,
      lang: 'english'
    };

    // Elements
    const tabMessages = document.getElementById('tab-chat-messages');
    const tabInput = document.getElementById('tab-chat-input');
    const btnTabSend = document.getElementById('btn-tab-chat-send');
    const btnTabMic = document.getElementById('btn-tab-mic');
    const btnToggleAutoSpeak = document.getElementById('btn-toggle-auto-speak');
    const autoSpeakIcon = document.getElementById('auto-speak-icon');
    const autoSpeakLabel = document.getElementById('auto-speak-label');
    const tabQuickChips = document.getElementById('tab-quick-chips');
    const tabContextBanner = document.getElementById('tab-context-banner');
    const tabContextLabel = document.getElementById('tab-context-label');
    const btnTabClearContext = document.getElementById('btn-tab-clear-context');
    const btnTabReset = document.getElementById('btn-tab-chat-reset');
    const btnChatLangEn = document.getElementById('btn-chat-lang-en');
    const btnChatLangTa = document.getElementById('btn-chat-lang-ta');
    const btnQuickComplaint = document.getElementById('btn-quick-complaint');
    const complaintBannerText = document.getElementById('complaint-banner-text');
    const complaintBtnLabel = document.getElementById('complaint-btn-label');

    // Floating elements
    const floatingWindow = document.getElementById('floating-chat-window');
    const btnFloatingLauncher = document.getElementById('btn-floating-chat');
    const btnFloatLangEn = document.getElementById('btn-float-lang-en');
    const btnFloatLangTa = document.getElementById('btn-float-lang-ta');
    const btnFloatMic = document.getElementById('btn-float-mic');
    const btnFloatToggleVoice = document.getElementById('btn-float-toggle-voice');
    const floatVoiceIcon = document.getElementById('float-voice-icon');
    const btnFloatClose = document.getElementById('btn-float-close');
    const btnFloatReset = document.getElementById('btn-float-reset');
    const btnFloatExpand = document.getElementById('btn-float-expand');
    const floatMessages = document.getElementById('float-messages-body');
    const floatChips = document.getElementById('float-chips-row');
    const floatInput = document.getElementById('float-chat-input');
    const btnFloatSend = document.getElementById('btn-float-send');
    const floatContextStrip = document.getElementById('float-context-strip');
    const floatContextText = document.getElementById('float-context-text');
    const btnFloatClearContext = document.getElementById('btn-float-clear-context');

    // Speech Synthesis Setup (AI Voice Readout)
    function stripMarkdownForSpeech(md) {
      if (!md) return '';
      return md
        .replace(/#{1,6}\s+/g, '')
        .replace(/\*\*(.*?)\*\*/g, '$1')
        .replace(/\*(.*?)\*/g, '$1')
        .replace(/`{1,3}(.*?)`{1,3}/g, '$1')
        .replace(/\[(.*?)\]\(.*?\)/g, '$1')
        .replace(/\|.*\|/g, '')
        .replace(/[•\*\-]\s+/g, ', ')
        .replace(/\n+/g, '. ')
        .replace(/₹/g, 'Rupees ')
        .replace(/&amp;/g, 'and')
        .replace(/&lt;/g, 'less than')
        .replace(/&gt;/g, 'greater than')
        .trim();
    }

    function speakText(text, btnElement = null) {
      if (!window.speechSynthesis) return;

      if (window.speechSynthesis.speaking) {
        window.speechSynthesis.cancel();
        if (chatState.currentlySpeakingBtn) {
          chatState.currentlySpeakingBtn.classList.remove('speaking');
          chatState.currentlySpeakingBtn.innerHTML = '<i class="fa-solid fa-volume-high"></i> Listen';
        }
        if (chatState.currentlySpeakingBtn === btnElement) {
          chatState.currentlySpeakingBtn = null;
          return;
        }
      }

      const cleanText = stripMarkdownForSpeech(text);
      if (!cleanText) return;

      const utterance = new SpeechSynthesisUtterance(cleanText);
      utterance.rate = 1.0;
      utterance.pitch = 1.02;

      // Select Indian English / Tamil voice if present
      const voices = window.speechSynthesis.getVoices();
      const inVoice = voices.find(v => v.lang.includes('en-IN') || v.lang.includes('ta-IN') || v.name.includes('India'));
      if (inVoice) {
        utterance.voice = inVoice;
      }

      if (btnElement) {
        chatState.currentlySpeakingBtn = btnElement;
        btnElement.classList.add('speaking');
        btnElement.innerHTML = `
          <span class="sound-bars">
            <span class="sound-bar"></span>
            <span class="sound-bar"></span>
            <span class="sound-bar"></span>
          </span> Stop
        `;
      }

      utterance.onend = () => {
        if (btnElement) {
          btnElement.classList.remove('speaking');
          btnElement.innerHTML = '<i class="fa-solid fa-volume-high"></i> Listen';
        }
        chatState.currentlySpeakingBtn = null;
      };

      utterance.onerror = () => {
        if (btnElement) {
          btnElement.classList.remove('speaking');
          btnElement.innerHTML = '<i class="fa-solid fa-volume-high"></i> Listen';
        }
        chatState.currentlySpeakingBtn = null;
      };

      window.speechSynthesis.speak(utterance);
    }

    // Speech Recognition Setup (Voice Input Mic)
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    let recognition = null;
    if (SpeechRecognition) {
      try {
        recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = true;
        recognition.lang = 'en-IN'; // Accepts English, Indian English, and Tanglish

        recognition.onstart = () => {
          chatState.isRecording = true;
          if (btnTabMic) btnTabMic.classList.add('listening');
          if (btnFloatMic) btnFloatMic.classList.add('listening');
          audioManager.play('scan');
        };

        recognition.onresult = (e) => {
          const transcript = Array.from(e.results)
            .map(r => r[0].transcript)
            .join('');
          if (tabInput) tabInput.value = transcript;
          if (floatInput) floatInput.value = transcript;
        };

        recognition.onerror = (e) => {
          console.warn('Speech recognition error:', e.error);
          stopRecording();
        };

        recognition.onend = () => {
          stopRecording();
          const query = (tabInput ? tabInput.value : '') || (floatInput ? floatInput.value : '');
          if (query.trim().length > 1) {
            sendMessage(query.trim());
          }
        };
      } catch (err) {
        console.warn('SpeechRecognition setup error:', err);
      }
    }

    function startRecording() {
      if (!recognition) {
        alert('Voice input (Speech-to-Text) requires Google Chrome or Microsoft Edge with microphone permission.');
        return;
      }
      try {
        recognition.start();
      } catch (err) {
        console.warn('Recognition start exception:', err);
        stopRecording();
      }
    }

    function stopRecording() {
      chatState.isRecording = false;
      if (btnTabMic) btnTabMic.classList.remove('listening');
      if (btnFloatMic) btnFloatMic.classList.remove('listening');
    }

    function toggleRecording() {
      if (chatState.isRecording) {
        if (recognition) recognition.stop();
        stopRecording();
      } else {
        startRecording();
      }
    }

    function updateAutoSpeakUI() {
      if (autoSpeakIcon && autoSpeakLabel) {
        if (chatState.autoSpeak) {
          autoSpeakIcon.className = 'fa-solid fa-volume-high';
          autoSpeakLabel.textContent = 'Voice: ON';
          if (btnToggleAutoSpeak) btnToggleAutoSpeak.classList.add('active');
        } else {
          autoSpeakIcon.className = 'fa-solid fa-volume-xmark';
          autoSpeakLabel.textContent = 'Voice: OFF';
          if (btnToggleAutoSpeak) btnToggleAutoSpeak.classList.remove('active');
        }
      }
      if (floatVoiceIcon) {
        floatVoiceIcon.className = chatState.autoSpeak ? 'fa-solid fa-volume-high' : 'fa-solid fa-volume-xmark';
      }
    }

    function toggleAutoSpeak() {
      chatState.autoSpeak = !chatState.autoSpeak;
      if (!chatState.autoSpeak && window.speechSynthesis) {
        window.speechSynthesis.cancel();
        if (chatState.currentlySpeakingBtn) {
          chatState.currentlySpeakingBtn.classList.remove('speaking');
          chatState.currentlySpeakingBtn.innerHTML = '<i class="fa-solid fa-volume-high"></i> Listen';
          chatState.currentlySpeakingBtn = null;
        }
      }
      updateAutoSpeakUI();
    }

    // Markdown Parser
    function markdownToHtml(raw) {
      if (!raw) return '';
      let text = raw;

      text = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

      // Tables
      text = text.replace(/\|(.+)\|/g, (match) => {
        const cells = match.split('|').filter(c => c.trim() !== '');
        if (match.includes('---')) return '';
        const rowContent = cells.map(c => `<td>${c.trim()}</td>`).join('');
        return `<tr>${rowContent}</tr>`;
      });
      text = text.replace(/(<tr>.+<\/tr>)+/gs, '<div class="table-wrap"><table>$1</table></div>');

      // Headers
      text = text.replace(/^#### (.*$)/gim, '<h4>$1</h4>');
      text = text.replace(/^### (.*$)/gim, '<h3>$1</h3>');
      text = text.replace(/^## (.*$)/gim, '<h3>$1</h3>');

      // Bold & Italic
      text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
      text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');

      // Inline Code
      text = text.replace(/`(.*?)`/g, '<code>$1</code>');

      // Lists
      text = text.replace(/^\* (.*$)/gim, '<li>$1</li>');
      text = text.replace(/^- (.*$)/gim, '<li>$1</li>');
      text = text.replace(/(<li>.+<\/li>)+/gs, '<ul>$1</ul>');

      // Paragraphs
      text = text.split(/\n\n+/).map(p => {
        p = p.trim();
        if (p.startsWith('<h3>') || p.startsWith('<h4>') || p.startsWith('<ul>') || p.startsWith('<div')) {
          return p;
        }
        return `<p>${p.replace(/\n/g, '<br>')}</p>`;
      }).join('');

      return text;
    }

    function updateContextUI() {
      if (state.lastVerificationData && !chatState.contextDetached) {
        const v = state.lastVerificationData;
        const denom = v.denomination ? v.denomination.symbol : 'Banknote';
        const score = v.composite_authenticity_score || 0;
        const verdict = v.verdict_code === 'AUTHENTIC' ? 'Authentic' : (v.verdict_code === 'COUNTERFEIT' ? 'Counterfeit' : 'Review');
        const text = `${denom} — ${verdict} (${score}%)`;

        if (tabContextBanner) {
          tabContextBanner.style.display = 'flex';
          if (tabContextLabel) tabContextLabel.textContent = text;
        }
        if (floatContextStrip) {
          floatContextStrip.style.display = 'flex';
          if (floatContextText) floatContextText.textContent = `Context: ${text}`;
        }
      } else {
        if (tabContextBanner) tabContextBanner.style.display = 'none';
        if (floatContextStrip) floatContextStrip.style.display = 'none';
      }
    }

    function appendMessage(sender, text, badge, time, shouldAutoSpeak = false) {
      const now = time || new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const isUser = sender === 'user';
      const senderName = isUser ? 'You' : 'CurrencyGuard AI';
      const badgeClass = (badge && badge.includes('Gemini')) ? 'bubble-badge gemini-badge' : 'bubble-badge';
      const badgeHtml = (!isUser && badge) ? `<span class="${badgeClass}">${badge}</span>` : '';
      const contentHtml = isUser ? `<p>${text.replace(/</g, '&lt;').replace(/>/g, '&gt;')}</p>` : markdownToHtml(text);

      const msgId = 'msg-' + Math.random().toString(36).substring(2, 9);

      const actionsHtml = !isUser ? `
        <div class="bubble-actions-row">
          <button class="btn-msg-action btn-speak-msg" data-msg-id="${msgId}" title="Listen to AI Voice">
            <i class="fa-solid fa-volume-high"></i> Listen
          </button>
          <button class="btn-msg-action btn-copy-msg" data-msg-id="${msgId}" title="Copy response text">
            <i class="fa-regular fa-copy"></i> Copy
          </button>
        </div>
      ` : '';

      const html = `
        <div class="chat-bubble-row ${isUser ? 'user' : 'assistant'}" id="${msgId}">
          ${!isUser ? `<div class="bubble-avatar bot"><i class="fa-solid fa-shield-halved"></i></div>` : ''}
          <div class="bubble-content">
            <div class="bubble-header">
              <span class="bubble-sender">${senderName}</span>
              ${badgeHtml}
              <span class="bubble-time">${now}</span>
            </div>
            <div class="bubble-text">
              ${contentHtml}
              ${actionsHtml}
            </div>
          </div>
          ${isUser ? `<div class="bubble-avatar user"><i class="fa-solid fa-user"></i></div>` : ''}
        </div>
      `;

      if (tabMessages) {
        tabMessages.insertAdjacentHTML('beforeend', html);
        tabMessages.scrollTop = tabMessages.scrollHeight;
      }
      if (floatMessages) {
        floatMessages.insertAdjacentHTML('beforeend', html);
        floatMessages.scrollTop = floatMessages.scrollHeight;
      }

      // Bind Listen & Copy handlers on newly added message
      if (!isUser) {
        const bindActions = (container) => {
          if (!container) return;
          const row = container.querySelector(`#${msgId}`);
          if (!row) return;

          const btnSpeak = row.querySelector('.btn-speak-msg');
          if (btnSpeak) {
            btnSpeak.addEventListener('click', () => speakText(text, btnSpeak));
          }

          const btnCopy = row.querySelector('.btn-copy-msg');
          if (btnCopy) {
            btnCopy.addEventListener('click', () => {
              navigator.clipboard.writeText(text);
              btnCopy.innerHTML = '<i class="fa-solid fa-check" style="color: #10b981;"></i> Copied!';
              setTimeout(() => {
                btnCopy.innerHTML = '<i class="fa-regular fa-copy"></i> Copy';
              }, 2000);
            });
          }

          // Auto-speak if enabled
          if (shouldAutoSpeak && chatState.autoSpeak && btnSpeak) {
            speakText(text, btnSpeak);
          }
        };

        bindActions(tabMessages);
        bindActions(floatMessages);
      }

      chatState.history.push({ role: isUser ? 'user' : 'assistant', text });
    }

    function showTypingIndicator() {
      const html = `
        <div class="chat-bubble-row assistant" id="chat-typing-indicator">
          <div class="bubble-avatar bot"><i class="fa-solid fa-robot"></i></div>
          <div class="bubble-content">
            <div class="typing-indicator">
              <span class="typing-dot"></span>
              <span class="typing-dot"></span>
              <span class="typing-dot"></span>
            </div>
          </div>
        </div>
      `;
      if (tabMessages && !tabMessages.querySelector('#chat-typing-indicator')) {
        tabMessages.insertAdjacentHTML('beforeend', html);
        tabMessages.scrollTop = tabMessages.scrollHeight;
      }
      if (floatMessages && !floatMessages.querySelector('#chat-typing-indicator')) {
        floatMessages.insertAdjacentHTML('beforeend', html);
        floatMessages.scrollTop = floatMessages.scrollHeight;
      }
    }

    function hideTypingIndicator() {
      if (tabMessages) {
        const elTab = tabMessages.querySelector('#chat-typing-indicator');
        if (elTab) elTab.remove();
      }
      if (floatMessages) {
        const elFloat = floatMessages.querySelector('#chat-typing-indicator');
        if (elFloat) elFloat.remove();
      }
    }

    function renderQuickChips(prompts) {
      if (!prompts || !prompts.length) return;
      const chipsHtml = prompts.map(p => `
        <button class="chip-btn" data-prompt="${p}">${p}</button>
      `).join('');

      if (tabQuickChips) {
        tabQuickChips.innerHTML = `<span class="chips-label">Suggested:</span>` + chipsHtml;
        tabQuickChips.querySelectorAll('.chip-btn').forEach(btn => {
          btn.addEventListener('click', () => {
            const prompt = btn.getAttribute('data-prompt');
            sendMessage(prompt);
          });
        });
      }

      if (floatChips) {
        floatChips.innerHTML = chipsHtml;
        floatChips.querySelectorAll('.chip-btn').forEach(btn => {
          btn.addEventListener('click', () => {
            const prompt = btn.getAttribute('data-prompt');
            sendMessage(prompt);
          });
        });
      }
    }

    async function sendMessage(text) {
      const query = (text || '').trim();
      if (!query) return;

      if (tabInput) tabInput.value = '';
      if (floatInput) floatInput.value = '';

      appendMessage('user', query);
      audioManager.play('scan');
      showTypingIndicator();

      const contextPayload = (!chatState.contextDetached && state.lastVerificationData) 
        ? state.lastVerificationData 
        : null;

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: query,
            context: contextPayload,
            history: chatState.history.slice(-8),
            lang: chatState.lang || 'auto'
          })
        });

        const json = await res.json();
        hideTypingIndicator();

        if (json.status === 'success' && json.data) {
          appendMessage('assistant', json.data.reply, json.data.badge, json.data.timestamp, true);
          renderQuickChips(json.data.suggested_prompts);
        } else {
          appendMessage('assistant', "I'm sorry, I encountered an issue processing your query. Please try again.", "Error");
        }
      } catch (err) {
        hideTypingIndicator();
        appendMessage('assistant', `Connection error: ${err.message}. Please check if the local server is online.`, "Offline Error");
      }
    }

    async function resetChat() {
      if (window.speechSynthesis) window.speechSynthesis.cancel();
      if (tabMessages) tabMessages.innerHTML = '';
      if (floatMessages) floatMessages.innerHTML = '';
      chatState.history = [];
      showTypingIndicator();

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: '', lang: chatState.lang })
        });
        const json = await res.json();
        hideTypingIndicator();
        if (json.status === 'success' && json.data) {
          appendMessage('assistant', json.data.reply, json.data.badge, null, false);
          renderQuickChips(json.data.suggested_prompts);
        }
      } catch (e) {
        hideTypingIndicator();
      }
    }

    // Attach Context Clears
    if (btnTabClearContext) {
      btnTabClearContext.addEventListener('click', () => {
        chatState.contextDetached = true;
        updateContextUI();
      });
    }
    if (btnFloatClearContext) {
      btnFloatClearContext.addEventListener('click', () => {
        chatState.contextDetached = true;
        updateContextUI();
      });
    }

    // Language Selector Buttons
    function updateChatLanguage(lang, triggerReset = true) {
      chatState.lang = lang;
      const isEn = (lang === 'english');

      // Update Tab Pill styles
      if (btnChatLangEn) {
        btnChatLangEn.classList.toggle('active', isEn);
        btnChatLangEn.style.background = isEn ? '#d4af37' : 'transparent';
        btnChatLangEn.style.color = isEn ? '#000' : '#f5d060';
      }
      if (btnChatLangTa) {
        btnChatLangTa.classList.toggle('active', !isEn);
        btnChatLangTa.style.background = !isEn ? '#d4af37' : 'transparent';
        btnChatLangTa.style.color = !isEn ? '#000' : '#f5d060';
      }

      // Update Float Pill styles
      if (btnFloatLangEn) {
        btnFloatLangEn.classList.toggle('active', isEn);
        btnFloatLangEn.style.background = isEn ? '#d4af37' : 'transparent';
        btnFloatLangEn.style.color = isEn ? '#000' : '#f5d060';
      }
      if (btnFloatLangTa) {
        btnFloatLangTa.classList.toggle('active', !isEn);
        btnFloatLangTa.style.background = !isEn ? '#d4af37' : 'transparent';
        btnFloatLangTa.style.color = !isEn ? '#000' : '#f5d060';
      }

      // Update Banner Text
      if (complaintBannerText) {
        complaintBannerText.innerHTML = isEn
          ? '<strong>Fake note received? Whom to complain?</strong> (Police, Bank & Cyber Crime 1930)'
          : '<strong>போலி நோட்டு வந்தால் யாரிடம் புகார் செய்வது?</strong> (காவல் துறை, வங்கி & சைபர் க்ரைம் 1930)';
      }
      if (complaintBtnLabel) {
        complaintBtnLabel.textContent = isEn ? 'View Reporting Steps' : 'புகார் விபரம் காண்க';
      }

      // Update Placeholders
      if (tabInput) {
        tabInput.placeholder = isEn
          ? "Ask about complaints, pen marks, washed notes, torn calculator, or ATM fake notes..."
          : "புகார் யாரிடம் செய்வது, பேனா கிறுக்கல், நனைந்த நோட்டு, கிழிந்த நோட்டு பற்றி கேட்கவும்...";
      }
      if (floatInput) {
        floatInput.placeholder = isEn
          ? "Ask CurrencyGuard in English..."
          : "தமிழில் கேள்வி கேட்கவும்...";
      }

      // Immediately reload chatbot content matching the selected language button
      if (triggerReset) {
        resetChat();
      }
    }

    if (btnChatLangEn) btnChatLangEn.addEventListener('click', () => updateChatLanguage('english', true));
    if (btnChatLangTa) btnChatLangTa.addEventListener('click', () => updateChatLanguage('tamil', true));
    if (btnFloatLangEn) btnFloatLangEn.addEventListener('click', () => updateChatLanguage('english', true));
    if (btnFloatLangTa) btnFloatLangTa.addEventListener('click', () => updateChatLanguage('tamil', true));
    if (btnQuickComplaint) {
      btnQuickComplaint.addEventListener('click', () => {
        const q = (chatState.lang === 'tamil') 
          ? 'fake note vandha yaar kitta complaint pannanum' 
          : 'who to complain if fake note received rbi police reporting';
        sendMessage(q);
      });
    }

    // Attach Reset Buttons
    if (btnTabReset) btnTabReset.addEventListener('click', resetChat);
    if (btnFloatReset) btnFloatReset.addEventListener('click', resetChat);

    // Attach Voice Readout Toggles
    if (btnToggleAutoSpeak) btnToggleAutoSpeak.addEventListener('click', toggleAutoSpeak);
    if (btnFloatToggleVoice) btnFloatToggleVoice.addEventListener('click', toggleAutoSpeak);

    // Attach Voice Mic Buttons
    if (btnTabMic) btnTabMic.addEventListener('click', toggleRecording);
    if (btnFloatMic) btnFloatMic.addEventListener('click', toggleRecording);

    // Send Handlers for Tab
    if (btnTabSend && tabInput) {
      btnTabSend.addEventListener('click', () => sendMessage(tabInput.value));
      tabInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendMessage(tabInput.value);
        }
      });
    }

    // Floating Window Toggle
    if (btnFloatingLauncher && floatingWindow) {
      btnFloatingLauncher.addEventListener('click', () => {
        chatState.isOpen = !chatState.isOpen;
        floatingWindow.style.display = chatState.isOpen ? 'flex' : 'none';
        if (chatState.isOpen && floatInput) {
          floatInput.focus();
        }
      });
    }

    if (btnFloatClose && floatingWindow) {
      btnFloatClose.addEventListener('click', () => {
        chatState.isOpen = false;
        floatingWindow.style.display = 'none';
      });
    }

    if (btnFloatExpand) {
      btnFloatExpand.addEventListener('click', () => {
        chatState.isOpen = false;
        floatingWindow.style.display = 'none';
        const tabBtn = document.querySelector('.nav-tab-btn[data-tab="tab-chatbot"]');
        if (tabBtn) tabBtn.click();
      });
    }

    if (btnFloatSend && floatInput) {
      btnFloatSend.addEventListener('click', () => sendMessage(floatInput.value));
      floatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          sendMessage(floatInput.value);
        }
      });
    }

    // Hook into forensic results to update context
    window.updateChatbotScanContext = () => {
      chatState.contextDetached = false;
      updateContextUI();
    };

    /* ========================================================================
       Google Gemini API Key Modal & Dynamic Status Controller
       ======================================================================== */
    const geminiModal = document.getElementById('gemini-modal');
    const btnCloseGeminiModal = document.getElementById('btn-close-gemini-modal');
    const btnSidebarGemini = document.getElementById('btn-sidebar-gemini');
    const sidebarGeminiText = document.getElementById('sidebar-gemini-text');
    const btnTabGeminiSettings = document.getElementById('btn-tab-gemini-settings');
    const tabGeminiStatusLabel = document.getElementById('tab-gemini-status-label');
    const btnFloatGemini = document.getElementById('btn-float-gemini');
    const inputGeminiKey = document.getElementById('input-gemini-api-key');
    const btnToggleKeyVisibility = document.getElementById('btn-toggle-key-visibility');
    const iconKeyEye = document.getElementById('icon-key-eye');
    const btnSaveGeminiKey = document.getElementById('btn-save-gemini-key');
    const btnTestGeminiKey = document.getElementById('btn-test-gemini-key');
    const geminiModalFeedback = document.getElementById('gemini-modal-feedback');
    const geminiModalDot = document.getElementById('gemini-modal-dot');
    const geminiModalStatusMsg = document.getElementById('gemini-modal-status-msg');
    const geminiModalStatusBox = document.getElementById('gemini-modal-status-box');

    async function fetchGeminiStatus() {
      try {
        const res = await fetch('/api/gemini/status');
        const json = await res.json();
        if (json.status === 'success' && json.data) {
          const d = json.data;
          const isOnline = d.configured;
          const modelName = d.active_model || 'Gemini 1.5 Flash';

          if (btnSidebarGemini) {
            btnSidebarGemini.classList.toggle('online', isOnline);
            if (sidebarGeminiText) {
              sidebarGeminiText.textContent = isOnline ? `Gemini: ${modelName}` : 'Gemini AI';
            }
          }
          if (tabGeminiStatusLabel) {
            tabGeminiStatusLabel.textContent = isOnline ? `Gemini (${modelName})` : 'Configure Gemini';
          }
          if (geminiModalDot && geminiModalStatusMsg && geminiModalStatusBox) {
            geminiModalStatusBox.className = isOnline ? 'gemini-status-box online' : 'gemini-status-box offline';
            geminiModalDot.style.background = isOnline ? '#10b981' : '#fbbf24';
            geminiModalStatusMsg.textContent = isOnline 
              ? `Connected: ${modelName} (${d.masked_key || 'Active'})`
              : 'Status: Offline Rule Engine (No API Key Configured)';
          }
          if (isOnline && inputGeminiKey && !inputGeminiKey.value) {
            inputGeminiKey.placeholder = `Configured: ${d.masked_key || 'Key Active'}`;
          }
        }
      } catch (err) {
        console.warn('Could not fetch Gemini status:', err);
      }
    }

    function openGeminiModal() {
      if (geminiModal) {
        geminiModal.style.display = 'flex';
        fetchGeminiStatus();
      }
    }

    function closeGeminiModal() {
      if (geminiModal) geminiModal.style.display = 'none';
      if (geminiModalFeedback) geminiModalFeedback.style.display = 'none';
    }

    if (btnSidebarGemini) btnSidebarGemini.addEventListener('click', openGeminiModal);
    if (btnTabGeminiSettings) btnTabGeminiSettings.addEventListener('click', openGeminiModal);
    if (btnFloatGemini) btnFloatGemini.addEventListener('click', openGeminiModal);
    if (btnCloseGeminiModal) btnCloseGeminiModal.addEventListener('click', closeGeminiModal);
    if (geminiModal) {
      geminiModal.addEventListener('click', (e) => {
        if (e.target === geminiModal) closeGeminiModal();
      });
    }

    if (btnToggleKeyVisibility && inputGeminiKey && iconKeyEye) {
      btnToggleKeyVisibility.addEventListener('click', () => {
        const isPwd = inputGeminiKey.type === 'password';
        inputGeminiKey.type = isPwd ? 'text' : 'password';
        iconKeyEye.className = isPwd ? 'fa-regular fa-eye-slash' : 'fa-regular fa-eye';
      });
    }

    if (btnTestGeminiKey) {
      btnTestGeminiKey.addEventListener('click', async () => {
        const key = inputGeminiKey ? inputGeminiKey.value.trim() : '';
        if (geminiModalFeedback) {
          geminiModalFeedback.style.display = 'block';
          geminiModalFeedback.style.background = 'rgba(212, 175, 55, 0.15)';
          geminiModalFeedback.style.color = '#f5d060';
          geminiModalFeedback.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Testing Gemini connection...';
        }
        try {
          const res = await fetch('/api/gemini/test', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ api_key: key || null })
          });
          const json = await res.json();
          if (json.status === 'success') {
            geminiModalFeedback.style.background = 'rgba(16, 185, 129, 0.15)';
            geminiModalFeedback.style.color = '#34d399';
            geminiModalFeedback.innerHTML = `<i class="fa-solid fa-circle-check"></i> ${json.data.message}`;
          } else {
            geminiModalFeedback.style.background = 'rgba(239, 68, 68, 0.15)';
            geminiModalFeedback.style.color = '#fca5a5';
            geminiModalFeedback.innerHTML = `<i class="fa-solid fa-circle-xmark"></i> ${json.message || 'Connection failed'}`;
          }
        } catch (e) {
          geminiModalFeedback.style.background = 'rgba(239, 68, 68, 0.15)';
          geminiModalFeedback.style.color = '#fca5a5';
          geminiModalFeedback.innerHTML = `<i class="fa-solid fa-circle-xmark"></i> ${e.message}`;
        }
      });
    }

    if (btnSaveGeminiKey) {
      btnSaveGeminiKey.addEventListener('click', async () => {
        const key = inputGeminiKey ? inputGeminiKey.value.trim() : '';
        if (!key) {
          alert('Please paste a valid Google Gemini API key.');
          return;
        }
        if (geminiModalFeedback) {
          geminiModalFeedback.style.display = 'block';
          geminiModalFeedback.style.background = 'rgba(212, 175, 55, 0.15)';
          geminiModalFeedback.style.color = '#f5d060';
          geminiModalFeedback.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Validating and saving key to .env...';
        }
        try {
          const res = await fetch('/api/gemini/key', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ api_key: key })
          });
          const json = await res.json();
          if (json.status === 'success') {
            geminiModalFeedback.style.background = 'rgba(16, 185, 129, 0.15)';
            geminiModalFeedback.style.color = '#34d399';
            geminiModalFeedback.innerHTML = `<i class="fa-solid fa-circle-check"></i> ${json.data.message}`;
            await fetchGeminiStatus();
            setTimeout(() => {
              closeGeminiModal();
              resetChat();
            }, 1200);
          } else {
            geminiModalFeedback.style.background = 'rgba(239, 68, 68, 0.15)';
            geminiModalFeedback.style.color = '#fca5a5';
            geminiModalFeedback.innerHTML = `<i class="fa-solid fa-circle-xmark"></i> ${json.message || 'Save failed'}`;
          }
        } catch (e) {
          geminiModalFeedback.style.background = 'rgba(239, 68, 68, 0.15)';
          geminiModalFeedback.style.color = '#fca5a5';
          geminiModalFeedback.innerHTML = `<i class="fa-solid fa-circle-xmark"></i> ${e.message}`;
        }
      });
    }

    updateAutoSpeakUI();
    updateChatLanguage('english', false);
    resetChat();
    fetchGeminiStatus();
  }

  /* ==========================================================================
     Initialization
     ========================================================================== */
  initHandyChips();
  initAudioToggle();
  initForensicSpectrumAndLoupe();
  initComparatorSlider();
  initBatchScanner();
  initCertificateModal();
  initDatasetSwitcher();
  initChatbotController();
  loadSamples();
  loadModelAnalytics();
  loadCurrencySpecs();
  triggerSimulatorInference();
});


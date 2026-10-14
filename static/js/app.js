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
    webcamStream: null,
    samples: [],
    modelMetadata: null,
    currencySpecs: null,
    activeTab: 'tab-scanner'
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
      if (targetTab === state.activeTab) return;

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

    const optReal = document.createElement('optgroup');
    optReal.label = '📸 Real Camera Smartphone Photos';

    samples.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.filename;
      const isReal = s.filename.includes('real_dataset');
      const badge = s.badge || (s.is_authentic ? 'Genuine' : 'Counterfeit');
      opt.textContent = `${s.name} [${badge}]`;

      if (isReal) {
        optReal.appendChild(opt);
      } else if (s.is_authentic) {
        optAuth.appendChild(opt);
      } else {
        optFake.appendChild(opt);
      }
    });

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

    const reader = new FileReader();
    reader.onload = (e) => {
      state.originalImageUrl = e.target.result;
      elements.dropzoneContent.style.display = 'none';
      elements.previewContainer.style.display = 'block';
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

    closeWebcam();

    elements.dropzoneContent.style.display = 'none';
    elements.previewContainer.style.display = 'block';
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
    elements.emptyState.style.display = 'none';
    elements.resultsContent.style.display = 'flex';

    // 1. Verdict Banner
    const isAuthentic = data.verdict_code === 'AUTHENTIC';
    const isCounterfeit = data.verdict_code === 'COUNTERFEIT';
    
    elements.verdictBanner.className = 'verdict-banner ' + 
      (isAuthentic ? 'authentic' : (isCounterfeit ? 'counterfeit' : 'suspicious'));
    
    elements.verdictHeading.className = 'verdict-heading ' + 
      (isAuthentic ? 'authentic' : (isCounterfeit ? 'counterfeit' : 'suspicious'));
    elements.verdictHeading.textContent = data.verdict;

    const denomInfo = data.denomination;
    elements.verdictDenom.textContent = `${denomInfo.name} (${denomInfo.color_theme}) • MobileNetV3: ${denomInfo.confidence}%`;
    
    if (isCounterfeit) {
      if (elements.verdictScoreLabel) elements.verdictScoreLabel.textContent = 'Counterfeit Risk';
      elements.verdictScorePct.textContent = `${data.counterfeit_risk_score}%`;
      elements.verdictScorePct.style.color = '#f87171';
    } else {
      if (elements.verdictScoreLabel) elements.verdictScoreLabel.textContent = 'Authenticity Score';
      elements.verdictScorePct.textContent = `${data.composite_authenticity_score}%`;
      elements.verdictScorePct.style.color = '#34d399';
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
        
        if (data.research_paper_audit && data.research_paper_audit.failed_techniques && data.research_paper_audit.failed_techniques.length > 0) {
          flaws.push(`<strong>SIMCA/FCRIT Research Audit:</strong> Failed <em>${data.research_paper_audit.failed_techniques.join(', ')}</em>.`);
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
          <i class="fa-solid ${icon}" style="color: #60a5fa; margin-right: 4px;"></i>
          ${t.technique}
        </div>
        <div class="paper-tech-details">${t.details || ''}</div>
        <div class="paper-tech-meter">
          <div class="paper-tech-meter-fill" style="width: ${Math.min(100, Math.max(5, t.score))}%; background: ${status === 'pass' ? '#34d399' : (status === 'fail' ? '#f87171' : '#fbbf24')};"></div>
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
            <i class="fa-solid ${cfg.icon}" style="color: #60a5fa;"></i>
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

  // Toggle between Annotated and Original Image
  elements.btnShowAnnotated.addEventListener('click', () => {
    if (state.annotatedImageUrl) {
      elements.diagnosticImg.src = state.annotatedImageUrl;
      elements.btnShowAnnotated.classList.add('active');
      elements.btnShowOriginal.classList.remove('active');
    }
  });

  elements.btnShowOriginal.addEventListener('click', () => {
    if (state.originalImageUrl) {
      elements.diagnosticImg.src = state.originalImageUrl;
      elements.btnShowOriginal.classList.add('active');
      elements.btnShowAnnotated.classList.remove('active');
    }
  });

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
    elements.simEnsembleVerdict.style.color = isAuthentic ? '#34d399' : '#f87171';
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
      const barColor = isMAuth ? '#10b981' : '#ef4444';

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
  async function loadModelAnalytics() {
    try {
      const res = await fetch('/api/models/metadata');
      const data = await res.json();
      if (data.status === 'success' && data.metadata) {
        state.modelMetadata = data.metadata;
        renderBenchmarkTable(data.metadata.models);
      }
    } catch (err) {
      console.error('Failed to load metadata:', err);
    }
  }

  function renderBenchmarkTable(models) {
    elements.benchmarkTableBody.innerHTML = '';
    elements.featureImpContainer.innerHTML = '';

    for (const [key, m] of Object.entries(models)) {
      const row = document.createElement('tr');
      row.innerHTML = `
        <td style="font-weight: 700; color: #fff;">${m.name}</td>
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
          <div class="sec-progress-bar" style="width: ${pct}%; background: linear-gradient(90deg, #3b82f6, #06b6d4);"></div>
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
        <span class="note-banner-tag" style="background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3);">
          ${spec.base_color}
        </span>
        <h3 style="font-size: 1.25rem; font-weight: 800; color: #fff;">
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
     Initialization
     ========================================================================== */
  loadSamples();
  loadModelAnalytics();
  loadCurrencySpecs();
  triggerSimulatorInference();
});

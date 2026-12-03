const form = document.querySelector('#pipelineForm');
const runButton = document.querySelector('#runButton');
const stopButton = document.querySelector('#stopButton');
const resetButton = document.querySelector('#resetButton');
const downloadButton = document.querySelector('#downloadButton');
const formMessage = document.querySelector('#formMessage');
const connectionText = document.querySelector('#connectionText');
const pipelineTrack = document.querySelector('#pipelineTrack');
const progressBar = document.querySelector('#progressBar');
const progressFill = document.querySelector('#progressFill');
const progressLabel = document.querySelector('#progressLabel');
const progressValue = document.querySelector('#progressValue');
const progressSteps = document.querySelector('#progressSteps');
const progressDetail = document.querySelector('#progressDetail');
const etaLabel = document.querySelector('#etaLabel');
const fileList = document.querySelector('#fileList');
const fileCount = document.querySelector('#fileCount');
const preview = document.querySelector('#preview');
const logOutput = document.querySelector('#logOutput');
const logState = document.querySelector('#logState');
const copyLogButton = document.querySelector('#copyLogButton');
const copyLogFeedback = document.querySelector('#copyLogFeedback');
const validationPanel = document.querySelector('#validationPanel');
const validationMessage = document.querySelector('#validationMessage');
const validationDetails = document.querySelector('#validationDetails');
const statusWarning = document.querySelector('#statusWarning');
const hardwareDefaultsButton = document.querySelector('#hardwareDefaultsButton');
const hardwareDefaultsMessage = document.querySelector('#hardwareDefaultsMessage');
const modelJob = document.querySelector('#modelJob');
const helpModal = document.querySelector('#helpModal');
const helpModalTitle = document.querySelector('#helpModalTitle');
const helpModalText = document.querySelector('#helpModalText');
const modelFilePicker = document.querySelector('#modelFilePicker');
const modelFileStatus = document.querySelector('#modelFileStatus');
const deleteModelJobButton = document.querySelector('#deleteModelJobButton');

const stepIcons = { segmentation: '◩', features: '1', validate: '✓', models: '2', reports: '▧', inference: '3' };
let uploadJobId = '';
let featureFileName = '';
let additionalFeatureFileName = '';
const featureUploadErrors = { primary: '', additional: '' };
let trainingUploadCount = 0;
let inferenceUploadCount = 0;
let maskUploadCount = 0;
let pendingUploads = 0;
let inputUploadQueue = Promise.resolve();
let latestState = null;
let pollTimer = null;
let runStartedAt = null;
let previousRunStatus = null;
let copyLogResetTimer = null;
let cleanupBeforeRun = true;

function value(id) { return document.querySelector(`#${id}`).value.trim(); }

function decimalValue(id) { return Number(value(id).replace(',', '.')); }

document.querySelectorAll('[data-size-delta]').forEach((button) => {
  button.addEventListener('click', () => {
    const input = document.querySelector(`#${button.dataset.sizeInput}`);
    const current = decimalValue(input.id);
    if (!Number.isFinite(current)) { input.focus(); return; }
    input.value = String(Math.max(0, Math.round((current + Number(button.dataset.sizeDelta)) * 1e10) / 1e10));
  });
});

function updateSegmentation() {
  const approach = value('segmentationApproach');
  const method = value('thresholdMethod');
  const is2d = value('imageDimension') === '2d';
  const show = (id, visible) => document.querySelector(`#${id}`).classList.toggle('hidden', !visible);
  show('automaticThresholdFields', approach === 'automatic');
  show('manualThresholdFields', approach === 'manual');
  show('maskUploadFields', approach === 'import');
  show('conversionFields', approach !== 'import');
  show('dimClassField', method === 'multi_otsu');
  show('thresholdSourceField', method === 'otsu');
  show('substratumSlicesField', method === 'otsu' && value('thresholdFrom') === 'substratum');
  show('tuneOtsuButton', method === 'otsu');
  show('featureGroups3d', !is2d);
  show('features2dHelp', is2d);
  show('connectivity3dField', !is2d);
  show('minimumObjectAreaField', is2d);
  show('minimumObjectVolumeField', !is2d);
  show('localDensityField', !is2d && document.querySelector('input[value="advanced"]').checked);
  const threshold = document.querySelector('#thresholdValue');
  threshold.required = approach === 'manual';
  threshold.disabled = approach !== 'manual';
  threshold.max = value('thresholdScale') === 'uint8' ? 255 : 1;
}

['segmentationApproach', 'thresholdMethod', 'thresholdScale', 'imageDimension', 'thresholdFrom'].forEach((id) => document.querySelector(`#${id}`).addEventListener('change', updateSegmentation));
document.querySelector('#tuneOtsuButton').addEventListener('click', () => {
  document.querySelector('#segmentationApproach').value = 'manual';
  updateSegmentation();
  document.querySelector('#thresholdValue').focus();
});
document.querySelector('#allFeatureGroups').addEventListener('change', (event) => {
  document.querySelectorAll('input[name="feature_group"]').forEach((input) => { input.checked = event.target.checked; });
  updateSegmentation();
});
document.querySelectorAll('input[name="feature_group"]').forEach((input) => input.addEventListener('change', () => {
  document.querySelector('#allFeatureGroups').checked = [...document.querySelectorAll('input[name="feature_group"]')].every((field) => field.checked);
  updateSegmentation();
}));
function escapeHtml(text) { return String(text).replace(/[&<>'"]/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[char])); }
function setFormMessage(message = '', tone = '') {
  formMessage.textContent = message;
  formMessage.classList.toggle('is-error', tone === 'error');
  formMessage.classList.toggle('is-success', tone === 'success');
  formMessage.classList.toggle('is-info', tone === 'info');
}

function fallbackCopyText(text) {
  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  textarea.select();
  let copied = false;
  try {
    copied = document.execCommand('copy');
  } finally {
    textarea.remove();
  }
  if (!copied) throw new Error('The browser blocked clipboard access');
}

async function copyJobLog() {
  const text = logOutput.textContent || '';
  try {
    if (navigator.clipboard?.writeText && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
      } catch (_error) {
        fallbackCopyText(text);
      }
    } else {
      fallbackCopyText(text);
    }
    clearTimeout(copyLogResetTimer);
    copyLogButton.classList.add('is-copied');
    copyLogButton.setAttribute('aria-label', 'Job log copied');
    copyLogButton.title = 'Job log copied';
    copyLogFeedback.textContent = 'Copied';
    copyLogResetTimer = setTimeout(() => {
      copyLogButton.classList.remove('is-copied');
      copyLogButton.setAttribute('aria-label', 'Copy job log');
      copyLogButton.title = 'Copy job log';
      copyLogFeedback.textContent = '';
    }, 1600);
  } catch (error) {
    clearTimeout(copyLogResetTimer);
    copyLogFeedback.textContent = 'Copy failed';
    copyLogButton.title = error.message;
    copyLogResetTimer = setTimeout(() => {
      copyLogButton.title = 'Copy job log';
      copyLogFeedback.textContent = '';
    }, 2400);
  }
}

copyLogButton.addEventListener('click', (event) => {
  event.preventDefault();
  event.stopPropagation();
  copyJobLog();
});

function setWorkflow(workflow) {
  const trainsModels = ['train', 'full'].includes(workflow);
  document.querySelector('#correlationField').classList.toggle('hidden', !trainsModels);
  document.querySelector('#topFeaturesField').classList.toggle('hidden', !trainsModels);
  document.querySelectorAll('.workflow-option').forEach((option) => option.classList.toggle('active', option.dataset.workflow === workflow));
  document.querySelector('#trainingImagesField').classList.toggle('hidden', !['features_labelled', 'full'].includes(workflow));
  document.querySelector('#inferenceImagesField').classList.toggle('hidden', !['features_unlabelled', 'inference', 'full'].includes(workflow));
  document.querySelector('#featureFileField').classList.toggle('hidden', !['train', 'inference', 'full'].includes(workflow));
  document.querySelector('#additionalFeatureField').classList.toggle('hidden', workflow !== 'train');
  document.querySelector('#modelJobField').classList.toggle('hidden', workflow !== 'inference');
  document.querySelector('#inheritedSettingsHelp').classList.toggle('hidden', workflow !== 'inference');
  document.querySelector('#modelFields').classList.toggle('hidden', !['train', 'full'].includes(workflow));
  document.querySelector('#voxelFields').classList.toggle('hidden', workflow === 'train');
  document.querySelector('#featurePackageFields').classList.toggle('hidden', workflow === 'train');
  document.querySelector('#segmentationFields').classList.toggle('hidden', workflow === 'train');
  document.querySelector('#qcOnlyField').classList.toggle('hidden', !['features_labelled', 'features_unlabelled', 'full'].includes(workflow));

  // Only 'inference' lets users choose images OR a feature table; other workflows require one specific input.
  const inferenceStatus = document.querySelector('#inferenceFileStatus');
  const featureStatus = document.querySelector('#featureFileStatus');
  if (!inferenceUploadCount && inferenceStatus) {
    inferenceStatus.textContent = workflow === 'inference' ? 'No inference images uploaded. Optional if you upload a feature table below.' : 'No inference images uploaded.';
  }
  if (!featureFileName && featureStatus) {
    featureStatus.textContent = workflow === 'inference' ? 'No feature table uploaded. Optional if you upload inference images above.' : 'No feature table uploaded.';
  }
}

document.querySelectorAll('input[name="workflow"]').forEach((input) => input.addEventListener('change', (event) => {
  setWorkflow(event.target.value);
}));

const LEARNER_LABELS = { rf: 'Random Forest', dummy: 'Majority baseline', decisiontree: 'Decision tree', logistic: 'Logistic regression', xgb: 'XGBoost', gridsearch: 'KNN grid search', tabicl: 'TabICLv2 (CPU)' };

function formatJobTimestamp(isoString) {
  if (!isoString) return 'unknown time';
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return 'unknown time';
  return parsed.toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

function describeModelJob(job) {
  const modelCount = job.model_count || 0;
  const learnerLabel = job.all_learners
    ? `All learners (${modelCount} model${modelCount === 1 ? '' : 's'})`
    : (LEARNER_LABELS[job.learner] || job.learner || `${modelCount} model${modelCount === 1 ? '' : 's'}`);
  return `${formatJobTimestamp(job.created_at)} · ${learnerLabel}`;
}

function renderModelJobs(jobs) {
  const selected = modelJob.value;
  if (!jobs?.length) {
    modelJob.innerHTML = '<option value="">No trained model jobs available</option>';
    return;
  }
  modelJob.innerHTML = `<option value="">Select a training job</option>${jobs.map((job) => `<option value="${escapeHtml(job.job_id)}" title="${escapeHtml(job.job_id)}">${escapeHtml(describeModelJob(job))} · ${escapeHtml(job.job_id.slice(0, 8))}</option>`).join('')}`;
  if ([...modelJob.options].some((option) => option.value === selected)) modelJob.value = selected;
  deleteModelJobButton.disabled = !modelJob.value;
}

modelJob.addEventListener('change', () => { deleteModelJobButton.disabled = !modelJob.value; });

modelFilePicker.addEventListener('change', async () => {
  const files = [...modelFilePicker.files];
  if (!files.length) return;
  try {
    let payload = null;
    for (const [index, file] of files.entries()) {
      modelFileStatus.textContent = `Importing ${index + 1} of ${files.length}: ${file.name}…`;
      const headers = {'Content-Type': file.type || 'application/octet-stream', 'X-Upload-Name': file.name, 'X-Upload-Kind': 'model'};
      if (payload?.job_id) headers['X-Job-ID'] = payload.job_id;
      const response = await fetch('/api/upload', { method: 'POST', headers, body: file });
      payload = await response.json();
      if (!response.ok) throw new Error(payload.error || 'Model import failed');
    }
    const defaults = await fetch('/api/defaults', {cache: 'no-store'}).then((result) => result.json());
    renderModelJobs(defaults.model_jobs);
    modelJob.value = payload.job_id;
    deleteModelJobButton.disabled = false;
    modelFileStatus.textContent = `Imported ${payload.file}. Select this job for inference.`;
  } catch (error) { modelFileStatus.textContent = error.message; }
  finally { modelFilePicker.value = ''; }
});

deleteModelJobButton.addEventListener('click', async () => {
  const jobId = modelJob.value;
  if (!jobId || !window.confirm('Delete this saved model job and all its results?')) return;
  try {
    const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {method: 'DELETE'});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Could not delete model job');
    const defaults = await fetch('/api/defaults', {cache: 'no-store'}).then((result) => result.json());
    renderModelJobs(defaults.model_jobs);
    setFormMessage('Saved model job deleted.', 'success');
  } catch (error) { setFormMessage(error.message, 'error'); }
});

async function loadDefaults() {
  const response = await fetch('/api/defaults', { cache: 'no-store' });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Could not load defaults');
  const config = payload.config;
  document.querySelector('#versionLabel').textContent = `v${payload.version}`;
  document.querySelector('#workers').value = config.workers;
  document.querySelector('#topFeatures').value = config.top_features;
  document.querySelector('#correlationThreshold').value = config.correlation_threshold;
  document.querySelector('#voxelSizeX').value = config.voxel_size_x;
  document.querySelector('#voxelSizeY').value = config.voxel_size_y;
  document.querySelector('#voxelSizeZ').value = config.voxel_size_z;
  document.querySelector('#learner option[value="tabicl"]').disabled = !config.tabicl_available;
  document.querySelector('#learner').value = config.learner;
  document.querySelector('#tabiclSvd').checked = config.tabicl_svd;
  document.querySelector('#allLearnersSummary').textContent = config.tabicl_available ? 'Includes TabICLv2 (CPU)' : 'TabICLv2 runtime unavailable';
  syncLearnerMode();
  document.querySelector('#replicationUnit').value = config.replication_unit || '';
  document.querySelector('#thresholdMethod').value = config.threshold_method;
  document.querySelector('#segmentationApproach').value = config.segmentation_approach || 'automatic';
  document.querySelector('#thresholdSensitivity').value = config.threshold_sensitivity;
  document.querySelector('#thresholdFrom').value = config.threshold_from;
  document.querySelector('#substratumSlices').value = config.substratum_slices;
  document.querySelector('#conversionMax').value = config.conversion_max ?? '';
  document.querySelector('#imageDimension').value = config.image_dimension === '2d' ? '2d' : '3d';
  document.querySelector('#qcOnly').checked = config.qc_only;
  document.querySelector('#thresholdScale').value = config.threshold_scale;
  document.querySelector('#thresholdValue').value = config.threshold_value ?? '';
  document.querySelector('#dimClassAssignment').value = config.dim_class_assignment;
  document.querySelector('#localDensityRadius').value = config.local_density_radius_um;
  document.querySelector('#connectivity3d').value = config.connectivity_3d;
  document.querySelector('#minimumObjectArea').value = config.minimum_object_area_um2;
  document.querySelector('#minimumObjectVolume').value = config.minimum_object_volume_um3;
  renderModelJobs(payload.model_jobs);
  updateSegmentation();
}

function uploadInJob(endpoint, headers, file) {
  const request = inputUploadQueue.then(async () => {
    if (uploadJobId) headers['X-Job-ID'] = uploadJobId;
    const response = await fetch(endpoint, { method: 'POST', headers, body: file });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Upload failed');
    uploadJobId = payload.job_id;
    return payload;
  });
  inputUploadQueue = request.catch(() => {});
  return request;
}

async function uploadFiles(input, kind, statusElement) {
  const files = [...input.files];
  if (!files.length) return;
  pendingUploads += 1;
  try {
    for (let index = 0; index < files.length; index += 1) {
      statusElement.textContent = `Uploading ${index + 1} of ${files.length}: ${files[index].name}`;
      const headers = {
        'Content-Type': files[index].type || 'application/octet-stream',
        'X-Upload-Name': files[index].name,
        'X-Upload-Kind': kind,
      };
      await uploadInJob('/api/upload', headers, files[index]);
    }
    if (kind === 'training') trainingUploadCount += files.length;
    else if (kind === 'mask') maskUploadCount += files.length;
    else inferenceUploadCount += files.length;
    const total = kind === 'training' ? trainingUploadCount : (kind === 'mask' ? maskUploadCount : inferenceUploadCount);
    statusElement.textContent = `${total} image${total === 1 ? '' : 's'} uploaded to job ${uploadJobId.slice(0, 8)}.`;
  } catch (error) {
    statusElement.textContent = error.message;
  } finally {
    pendingUploads -= 1;
    input.value = '';
  }
}

async function uploadFeatureFile(input, additional = false) {
  const file = input.files[0];
  if (!file) return;
  const slot = additional ? 'additional' : 'primary';
  featureUploadErrors[slot] = '';
  if (additional) additionalFeatureFileName = '';
  else featureFileName = '';
  pendingUploads += 1;
  const statusElement = document.querySelector(additional ? '#additionalFeatureFileStatus' : '#featureFileStatus');
  statusElement.textContent = `Uploading ${file.name}…`;
  try {
    const headers = { 'Content-Type': file.type || 'application/octet-stream', 'X-Upload-Name': file.name };
    const payload = await uploadInJob('/api/upload-feature', headers, file);
    featureUploadErrors[slot] = '';
    if (additional) additionalFeatureFileName = payload.file;
    else featureFileName = payload.file;
    statusElement.textContent = `${payload.file} uploaded to job ${uploadJobId.slice(0, 8)}.`;
  } catch (error) {
    featureUploadErrors[slot] = error.message;
    if (additional) additionalFeatureFileName = '';
    else featureFileName = '';
    statusElement.textContent = error.message;
  } finally {
    pendingUploads -= 1;
    input.value = '';
  }
}

document.querySelector('#trainingFilePicker').addEventListener('change', (event) => uploadFiles(event.target, 'training', document.querySelector('#trainingFileStatus')));
document.querySelector('#inferenceFilePicker').addEventListener('change', (event) => uploadFiles(event.target, 'inference', document.querySelector('#inferenceFileStatus')));
document.querySelector('#maskFilePicker').addEventListener('change', (event) => uploadFiles(event.target, 'mask', document.querySelector('#maskFileStatus')));
document.querySelector('#additionalFeatureFilePicker').addEventListener('change', (event) => uploadFeatureFile(event.target, true));
document.querySelector('#clearAdditionalFeatures').addEventListener('click', () => {
  if (pendingUploads) return;
  featureUploadErrors.additional = '';
  additionalFeatureFileName = '';
  document.querySelector('#additionalFeatureFileStatus').textContent = 'No additional table uploaded.';
});
document.querySelector('#featureFilePicker').addEventListener('change', (event) => uploadFeatureFile(event.target));

function configFromForm() {
  const workflow = document.querySelector('input[name="workflow"]:checked').value;
  if (['train', 'inference', 'full'].includes(workflow) && featureUploadErrors.primary) {
    throw new Error('Resolve the failed primary table upload before starting.');
  }
  if (workflow === 'train' && featureUploadErrors.additional) {
    throw new Error('Retry or clear the failed additional table upload.');
  }
  return {
    workflow: document.querySelector('input[name="workflow"]:checked').value,
    job_id: uploadJobId,
    feature_file: featureFileName,
    additional_feature_file: document.querySelector('input[name="workflow"]:checked').value === 'train' ? additionalFeatureFileName : '',
    model_job_id: modelJob.value,
    workers: Number(value('workers')),
    top_features: Number(value('topFeatures')),
    correlation_threshold: Number(value('correlationThreshold')),
    replication_unit: value('replicationUnit'),
    voxel_size_x: Number(value('voxelSizeX')),
    voxel_size_y: Number(value('voxelSizeY')),
    voxel_size_z: Number(value('voxelSizeZ')),
    threshold_method: value('thresholdMethod'),
    segmentation_approach: value('segmentationApproach'),
    threshold_sensitivity: Number(value('thresholdSensitivity')),
    threshold_from: value('thresholdMethod') === 'otsu' ? value('thresholdFrom') : 'whole_stack',
    substratum_slices: Number(value('substratumSlices')),
    conversion_max: value('conversionMax'),
    image_dimension: value('imageDimension'),
    feature_groups: value('imageDimension') === '2d' || document.querySelector('#allFeatureGroups').checked ? ['all'] : [...document.querySelectorAll('input[name="feature_group"]:checked')].map((input) => input.value),
    qc_only: document.querySelector('#qcOnly').checked && ['features_labelled', 'features_unlabelled', 'full'].includes(document.querySelector('input[name="workflow"]:checked').value),
    threshold_scale: value('thresholdScale'),
    threshold_value: value('segmentationApproach') === 'manual' ? value('thresholdValue') : '',
    dim_class_assignment: value('dimClassAssignment'),
    local_density_radius_um: Number(value('localDensityRadius')),
    connectivity_3d: Number(value('connectivity3d')),
    minimum_object_area_um2: decimalValue('minimumObjectArea'),
    minimum_object_volume_um3: decimalValue('minimumObjectVolume'),
    all_learners: document.querySelector('input[name="learner_mode"]:checked').value === 'all',
    tabicl_svd: !document.querySelector('#tabiclSvd').disabled && document.querySelector('#tabiclSvd').checked,
    learner: value('learner'),
  };
}

function renderValidation(report) {
  if (!report) {
    validationPanel.classList.remove('is-invalid', 'is-valid');
    validationMessage.textContent = 'Input validation runs before processing.';
    validationDetails.innerHTML = '';
    return;
  }
  validationPanel.classList.toggle('is-invalid', report.ok === false);
  validationPanel.classList.toggle('is-valid', report.ok === true);
  validationMessage.textContent = report.ok ? 'All uploaded inputs passed preflight.' : 'Preflight needs attention.';
  const sections = Object.entries(report).filter(([, section]) => section && typeof section === 'object').map(([name, section]) => {
    if (section.features_read !== undefined) {
      const errors = (section.errors || []).map((error) => `<li>${escapeHtml(error)}</li>`).join('');
      const warnings = (section.warnings || []).map((warning) => `<li>${escapeHtml(warning)}</li>`).join('');
      return `<section class="validation-section"><strong>${escapeHtml(name.replace('_', ' '))}</strong><p>${section.rows} rows · ${section.features_read} features</p>${errors ? `<ul class="validation-errors">${errors}</ul>` : ''}${warnings ? `<ul>${warnings}</ul>` : ''}</section>`;
    }
    if (section.errors?.length) {
      return `<section class="validation-section"><strong>${escapeHtml(name.replace('_', ' '))}</strong><ul class="validation-errors">${section.errors.map((error) => `<li>${escapeHtml(error)}</li>`).join('')}</ul></section>`;
    }
    const labels = Object.entries(section.images_per_label || {}).map(([label, count]) => `<li>${escapeHtml(label)}: ${count}</li>`).join('');
    return `<section class="validation-section"><strong>${escapeHtml(name.replace('_', ' '))}</strong><p>${section.total_images || 0} image(s)</p>${labels ? `<ul>${labels}</ul>` : ''}</section>`;
  });
  validationDetails.innerHTML = sections.join('');
}

async function post(path, body = {}) {
  const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Request failed');
  return payload;
}

hardwareDefaultsButton.addEventListener('click', async () => {
  try {
    const response = await fetch('/api/hardware-defaults', { cache: 'no-store' });
    const payload = await response.json();
    document.querySelector('#workers').value = payload.workers;
    hardwareDefaultsMessage.textContent = `Using ${payload.workers} of ${payload.cpu_count} CPUs visible to this container.`;
  } catch (error) {
    hardwareDefaultsMessage.textContent = error.message;
  }
});

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDuration(seconds) {
  const rounded = Math.max(1, Math.round(seconds));
  if (rounded < 60) return `${rounded}s`;
  return `${Math.floor(rounded / 60)}m ${rounded % 60}s`;
}

function renderEta(status, progress) {
  if (!['starting', 'running'].includes(status)) {
    runStartedAt = null;
    etaLabel.textContent = status === 'completed' ? 'Complete' : 'ETA —';
    return;
  }
  if (!runStartedAt || !['starting', 'running'].includes(previousRunStatus)) runStartedAt = performance.now();
  const percent = Number(progress?.percent) || 0;
  if (percent < 1) { etaLabel.textContent = 'ETA calculating…'; return; }
  const elapsed = (performance.now() - runStartedAt) / 1000;
  etaLabel.textContent = `ETA ${formatDuration(elapsed * ((100 - percent) / percent))}`;
}

function renderProgress(progress, steps, status) {
  const percent = Math.max(0, Math.min(100, Number(progress?.percent) || 0));
  const indeterminate = Boolean(progress?.indeterminate) && ['starting', 'running'].includes(status);
  progressFill.style.width = `${percent}%`;
  progressBar.classList.toggle('is-running', indeterminate);
  progressBar.classList.toggle('is-indeterminate', indeterminate);
  progressBar.setAttribute('aria-valuenow', percent);
  progressBar.setAttribute('aria-valuetext', indeterminate ? (progress?.label || 'Working') : `${percent}%`);
  progressLabel.textContent = progress?.label || 'Ready';
  progressValue.textContent = indeterminate ? 'Checking…' : `${percent}%`;
  progressSteps.textContent = progress?.total
    ? `${progress.completed} of ${progress.total} stages complete`
    : indeterminate ? 'Preflight check in progress' : 'No stages started';
  const current = (steps || []).find((step) => step.status === 'running');
  progressDetail.textContent = current?.detail || progress?.detail || 'The active stage will appear here.';
}

function renderSteps(steps) {
  if (!steps?.length) {
    pipelineTrack.innerHTML = '<div class="empty-state"><span class="empty-mark">◌</span><p>Your pipeline is ready.</p><small>Upload input files and start a job.</small></div>';
    return;
  }
  pipelineTrack.innerHTML = steps.map((step) => {
    const icon = step.status === 'completed' ? '✓' : step.status === 'failed' ? '!' : step.status === 'cancelled' ? '−' : (stepIcons[step.id] || '·');
    return `<article class="pipeline-step is-${step.status}"><div class="step-mark">${icon}</div><h3>${escapeHtml(step.label)}</h3><p>${escapeHtml(step.detail || '')}</p></article>`;
  }).join('');
}

function renderFiles(artifacts, jobId) {
  const files = artifacts || [];
  fileCount.textContent = `${files.length}${files.length >= 450 ? '+' : ''} file${files.length === 1 ? '' : 's'}`;
  if (!files.length) {
    fileList.innerHTML = '<div class="empty-state compact"><span class="empty-mark">⌁</span><p>No output yet.</p></div>';
    return;
  }
  fileList.innerHTML = files.map((file) => `<button class="file-row" data-path="${escapeHtml(file.path)}" type="button"><span class="file-icon">${file.kind === 'image' ? '▧' : file.kind === 'text' ? '≡' : '·'}</span><span class="file-name">${escapeHtml(file.name)}<small class="file-meta">${escapeHtml(file.path)} · ${formatBytes(file.size)}</small></span></button>`).join('');
  fileList.querySelectorAll('.file-row').forEach((row) => row.addEventListener('click', () => inspectFile(row, jobId)));
}

async function inspectFile(row, jobId) {
  const path = row.dataset.path;
  const file = (latestState.artifacts || []).find((item) => item.path === path);
  if (!file) return;
  const encoded = `job=${encodeURIComponent(jobId)}&path=${encodeURIComponent(path)}`;
  if (file.kind === 'image') preview.innerHTML = `<div class="preview-title">${escapeHtml(path)}</div><img src="/api/artifact?${encoded}" alt="${escapeHtml(file.name)}">`;
  else if (file.kind === 'html') preview.innerHTML = `<div class="preview-title">${escapeHtml(path)}</div><iframe src="/api/artifact?${encoded}"></iframe>`;
  else if (file.kind === 'text') {
    const response = await fetch(`/api/preview?${encoded}`);
    const payload = await response.json();
    preview.innerHTML = `<div class="preview-title">${escapeHtml(payload.name)}</div><pre>${escapeHtml(payload.content)}</pre>`;
  } else preview.innerHTML = `<div class="preview-placeholder"><p>${escapeHtml(file.name)}</p><small>Use Download results ZIP to retrieve this file.</small></div>`;
}

function updateDocumentTitle(status, progress) {
  document.title = ['starting', 'running'].includes(status) ? `${progress?.percent || 0}% · MicroICS` : status === 'completed' ? 'Analysis complete · MicroICS' : 'MicroICS · Ready';
}

function renderState(nextState) {
  latestState = nextState;
  updateDocumentTitle(nextState.status, nextState.progress);
  renderEta(nextState.status, nextState.progress);
  renderModelJobs(nextState.model_jobs);
  connectionText.textContent = nextState.status === 'running' ? 'Processing' : nextState.status === 'starting' ? 'Starting' : nextState.status === 'completed' ? 'Complete' : nextState.status === 'failed' ? 'Needs attention' : nextState.status === 'cancelled' ? 'Stopped' : 'Ready';
  renderSteps(nextState.steps);
  renderProgress(nextState.progress, nextState.steps, nextState.status);
  renderValidation(nextState.validation);
  renderFiles(nextState.artifacts, nextState.job_id);
  logOutput.textContent = (nextState.logs || []).join('\n') || 'No job started.';
  logOutput.scrollTop = logOutput.scrollHeight;
  logState.textContent = nextState.status[0].toUpperCase() + nextState.status.slice(1);
  copyLogButton.disabled = !(nextState.logs || []).length;
  const running = ['starting', 'running'].includes(nextState.status);
  runButton.classList.toggle('hidden', running);
  stopButton.classList.toggle('hidden', !running);
  resetButton.classList.toggle('hidden', nextState.status === 'idle');
  statusWarning.classList.toggle('hidden', !['failed', 'cancelled'].includes(nextState.status));
  downloadButton.classList.toggle('hidden', !nextState.download_url);
  if (nextState.download_url) downloadButton.href = nextState.download_url;
  if (nextState.status === 'completed') setFormMessage(`Job ${nextState.job_id.slice(0, 8)} completed. Inspect the files on the right or download the results ZIP.`, 'success');
  if (nextState.status === 'failed') setFormMessage(nextState.error || 'The job failed. Review its log.', 'error');
  previousRunStatus = nextState.status;
}

async function poll(refresh = false) {
  try {
    const response = await fetch(`/api/state${refresh ? '?refresh=1' : ''}`, { cache: 'no-store' });
    renderState(await response.json());
  } catch (error) {
    connectionText.textContent = 'Offline';
  }
  clearTimeout(pollTimer);
  pollTimer = setTimeout(() => poll(false), 900);
}

async function reviewPreviousJobs(protectedIds = []) {
  const response = await fetch('/api/jobs', {cache: 'no-store'});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Could not list previous jobs');
  const jobs = payload.jobs.filter((job) => job.job_id !== uploadJobId || !protectedIds.includes(uploadJobId));
  if (!jobs.length) return true;
  const dialog = document.querySelector('#cleanupDialog');
  const list = document.querySelector('#cleanupJobs');
  const message = document.querySelector('#cleanupMessage');
  const remove = document.querySelector('#deleteJobs');
  const keep = document.querySelector('#keepJobs');
  const cancel = document.querySelector('#cancelCleanup');
  let busy = false;
  list.innerHTML = '';
  message.textContent = '';
  for (const job of jobs) {
    const protectedJob = job.is_active || protectedIds.includes(job.job_id);
    const date = job.created_at ? new Date(job.created_at).toLocaleString() : 'Date unavailable';
    const size = job.size_bytes == null ? 'Size unavailable' : formatBytes(job.size_bytes);
    const models = job.has_models ? ` · ${job.model_count} saved model(s)` : '';
    const reason = job.is_active ? ' · Running job: cannot delete' : protectedJob ? ' · Selected for this run: cannot delete' : '';
    const row = document.createElement('label');
    row.className = 'cleanup-job-row';
    row.innerHTML = `<input type="checkbox" value="${escapeHtml(job.job_id)}" ${protectedJob ? 'disabled' : ''}><span><strong>${escapeHtml(date)} · ${escapeHtml(job.workflow.replaceAll('_', ' '))}</strong><small>${escapeHtml(job.job_id)}</small><small>${escapeHtml(size)} · ${escapeHtml(job.status)}${escapeHtml(models + reason)}</small></span>`;
    list.append(row);
  }
  const selected = () => [...list.querySelectorAll('input:checked:not(:disabled)')];
  const update = () => {
    remove.disabled = busy || !selected().length;
    message.textContent = selected().length ? `${selected().length} job(s) selected for permanent deletion.` : 'No jobs selected. Keep all to continue.';
  };
  list.onchange = update;
  update();
  return new Promise((resolve) => {
    dialog.returnValue = '';
    dialog.onclose = () => resolve(dialog.returnValue === 'continue');
    dialog.oncancel = (event) => { if (busy) event.preventDefault(); };
    cancel.onclick = () => dialog.close();
    keep.onclick = () => dialog.close('continue');
    remove.onclick = async () => {
      const rows = selected();
      if (!rows.length || !window.confirm(`Permanently delete ${rows.length} selected job(s), including uploads, results, and models?`)) return;
      busy = true;
      remove.disabled = keep.disabled = cancel.disabled = true;
      list.querySelectorAll('input').forEach((input) => { input.disabled = true; });
      try {
        for (const input of rows) {
          const deleted = await fetch(`/api/jobs/${encodeURIComponent(input.value)}`, {method: 'DELETE'});
          const result = await deleted.json();
          if (!deleted.ok) throw new Error(result.error || 'Could not delete job');
          input.closest('label').remove();
        }
        dialog.close('continue');
      } catch (error) {
        message.textContent = `Deletion stopped: ${error.message} Already deleted jobs stay deleted.`;
      } finally {
        busy = false;
        keep.disabled = cancel.disabled = false;
        for (const input of list.querySelectorAll('input')) {
          const job = jobs.find((item) => item.job_id === input.value);
          input.disabled = job.is_active || protectedIds.includes(job.job_id);
        }
        remove.disabled = !selected().length;
      }
    };
    dialog.showModal();
  });
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  try {
    if (pendingUploads) throw new Error('Please wait for uploads to finish.');
    if (!uploadJobId) throw new Error('Upload the required input files first.');
    const config = configFromForm();
    runButton.disabled = true;
    if (cleanupBeforeRun) {
      if (!await reviewPreviousJobs([uploadJobId, config.workflow === 'inference' ? config.model_job_id : ''].filter(Boolean))) return;
      cleanupBeforeRun = false;
    }
    const inputDescription = config.feature_file ? 'Validating the uploaded feature table' : 'Validating uploaded images';
    renderState({
      ...(latestState || {}),
      status: 'starting',
      job_id: config.job_id,
      current_step: null,
      error: null,
      steps: [],
      progress: {
        completed: 0,
        total: 0,
        percent: 0,
        label: 'Validating inputs',
        detail: inputDescription,
        indeterminate: true,
      },
      logs: [inputDescription],
      artifacts: [],
      download_url: null,
    });
    setFormMessage('Preflight validation is running…', 'info');
    runButton.disabled = true;
    renderState(await post('/api/run', config));
    setFormMessage('Pipeline started. Validating uploaded inputs…', 'info');
    await poll();
  } catch (error) {
    await poll();
    setFormMessage(error.message, 'error');
  } finally {
    runButton.disabled = false;
  }
});

stopButton.addEventListener('click', async () => { try { await post('/api/stop'); } catch (error) { setFormMessage(error.message, 'error'); } });
resetButton.addEventListener('click', async () => {
  try {
    if (pendingUploads) throw new Error('Please wait for uploads to finish.');
    resetButton.disabled = true;
    if (!await reviewPreviousJobs()) return;
    renderState(await post('/api/reset'));
    cleanupBeforeRun = false;
    uploadJobId = '';
    featureFileName = '';
    additionalFeatureFileName = '';
    featureUploadErrors.primary = '';
    featureUploadErrors.additional = '';
    trainingUploadCount = 0;
    inferenceUploadCount = 0;
    maskUploadCount = 0;
    document.querySelector('#trainingFileStatus').textContent = 'No training images uploaded.';
    document.querySelector('#inferenceFileStatus').textContent = 'No inference images uploaded.';
    document.querySelector('#featureFileStatus').textContent = 'No feature table uploaded.';
    document.querySelector('#additionalFeatureFileStatus').textContent = 'No additional table uploaded.';
    setFormMessage('Ready for a new isolated job.', 'info');
  } catch (error) { setFormMessage(error.message, 'error'); }
  finally { resetButton.disabled = false; }
});
document.querySelector('#refreshButton').addEventListener('click', () => poll(true));

function syncLearnerMode() {
  const mode = document.querySelector('input[name="learner_mode"]:checked').value;
  const learner = document.querySelector('#learner');
  learner.disabled = mode === 'all';
  const tabiclEnabled = !learner.querySelector('option[value="tabicl"]').disabled && (mode === 'all' || learner.value === 'tabicl');
  document.querySelector('#tabiclSvdField').classList.toggle('hidden', !tabiclEnabled);
  document.querySelector('#tabiclSvd').disabled = !tabiclEnabled;
  document.querySelectorAll('.learner-option').forEach((option) => option.classList.toggle('active', option.dataset.learnerMode === mode));
}
document.querySelectorAll('input[name="learner_mode"]').forEach((input) => input.addEventListener('change', () => {
  syncLearnerMode();
}));

document.querySelector('#learner').addEventListener('change', syncLearnerMode);

function closeHelpModal() { helpModal.classList.add('hidden'); }
document.querySelectorAll('[data-help-title]').forEach((button) => button.addEventListener('click', () => {
  helpModalTitle.textContent = button.dataset.helpTitle;
  helpModalText.textContent = button.dataset.helpText;
  helpModal.classList.remove('hidden');
}));
document.querySelector('#closeHelpModal').addEventListener('click', closeHelpModal);
document.querySelector('#dismissHelpModal').addEventListener('click', closeHelpModal);
document.querySelector('[data-close-help-modal]').addEventListener('click', closeHelpModal);

async function boot() {
  try {
    await loadDefaults();
    syncLearnerMode();
    setWorkflow('features_labelled');
    await poll();
  } catch (error) {
    connectionText.textContent = 'Offline';
    setFormMessage(error.message, 'error');
  }
}

boot();

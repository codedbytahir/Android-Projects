document.addEventListener('DOMContentLoaded', () => {

    // --- Element References ---
    const conversionForm = document.getElementById('conversion-form');
    const submitButton = document.getElementById('submit-button');

    // Tabs
    const tabUpload = document.getElementById('tab-upload');
    const tabHf = document.getElementById('tab-hf');
    const panelUpload = document.getElementById('panel-upload');
    const panelHf = document.getElementById('panel-hf');

    // File Upload & Drop Zone
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-upload');
    const fileNameDisplay = document.getElementById('file-name');

    // Hugging Face Input
    const hfRepoInput = document.getElementById('hf-repo-id');

    // Status & Result Sections
    const statusSection = document.getElementById('status-section');
    const statusText = document.getElementById('status-text');
    const errorSection = document.getElementById('error-section');
    const errorMessage = document.getElementById('error-message');
    const resultSection = document.getElementById('result-section');
    const downloadButton = document.getElementById('download-button');
    const resultFilename = document.getElementById('result-filename');

    // --- State ---
    let currentMode = 'upload'; // 'upload' or 'hf'
    let selectedFile = null;

    const API_BASE_URL = 'http://localhost:8000';

    // --- UI Update Functions ---

    function showStatus(message) {
        hideError();
        hideResult();
        statusText.textContent = message;
        statusSection.classList.remove('hidden');
        submitButton.disabled = true;
        submitButton.classList.add('opacity-50', 'cursor-not-allowed');
    }

    function hideStatus() {
        statusSection.classList.add('hidden');
        submitButton.disabled = false;
        submitButton.classList.remove('opacity-50', 'cursor-not-allowed');
    }


    function showError(message) {
        hideStatus();
        hideResult();
        errorMessage.textContent = message;
        errorSection.classList.remove('hidden');
    }

    function hideError() {
        errorSection.classList.add('hidden');
    }

    function showResult(file, filename) {
        hideStatus();
        hideError();
        const url = URL.createObjectURL(file);
        downloadButton.href = url;
        downloadButton.download = filename;
        resultFilename.textContent = `Converted File: ${filename}`;
        resultSection.classList.remove('hidden');
    }

    function hideResult() {
        resultSection.classList.add('hidden');
        const oldUrl = downloadButton.href;
        if (oldUrl) {
            URL.revokeObjectURL(oldUrl);
        }
    }

    function resetUI() {
        hideStatus();
        hideError();
        hideResult();
        fileNameDisplay.textContent = 'No file selected';
        conversionForm.reset();
        selectedFile = null;
    }

    // --- Event Listeners ---

    // Tab Switching
    tabUpload.addEventListener('click', () => {
        currentMode = 'upload';
        tabUpload.classList.add('active-tab');
        tabHf.classList.remove('active-tab');
        panelUpload.classList.remove('hidden');
        panelHf.classList.add('hidden');
        hideError();
    });

    tabHf.addEventListener('click', () => {
        currentMode = 'hf';
        tabHf.classList.add('active-tab');
        tabUpload.classList.remove('active-tab');
        panelHf.classList.remove('hidden');
        panelUpload.classList.add('hidden');
        hideError();
    });

    // File Drag and Drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-over');
    });

    dropZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelect(files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    function handleFileSelect(file) {
        selectedFile = file;
        fileNameDisplay.textContent = file.name;
        hideError(); // Clear previous errors
    }

    // Form Submission
    conversionForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        // 1. Get common form data
        const formData = new FormData(conversionForm);
        let endpoint = '';
        let body = new FormData();

        // Append shared fields
        body.append('model_type', formData.get('model_type'));
        body.append('quantization', formData.get('quantization'));
        body.append('target_device', formData.get('target_device'));

        // 2. Validate and prepare mode-specific data
        if (currentMode === 'upload') {
            if (!selectedFile) {
                showError('Please select a file to upload.');
                return;
            }
            endpoint = `${API_BASE_URL}/convert/upload`;
            body.append('model_file', selectedFile, selectedFile.name);
        } else { // currentMode === 'hf'
            const repoId = hfRepoInput.value.trim();
            if (!repoId) {
                showError('Please enter a Hugging Face repository ID.');
                return;
            }
            endpoint = `${API_BASE_URL}/convert/hf`;
            body.append('repo_id', repoId);
            const hfFilename = formData.get('filename');
            if(hfFilename) {
                body.append('filename', hfFilename);
            }
        }

        showStatus('Starting conversion process...');

        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                body: body,
            });

            if (!response.ok) {
                // Try to get error message from backend
                const errorData = await response.json();
                throw new Error(errorData.detail || `HTTP error! Status: ${response.status}`);
            }

            // Handle successful file download
            const blob = await response.blob();
            const contentDisposition = response.headers.get('content-disposition');
            let filename = 'converted.task';
            if (contentDisposition) {
                const filenameMatch = contentDisposition.match(/filename="?(.+)"?/);
                if (filenameMatch.length > 1) {
                    filename = filenameMatch[1];
                }
            }
            showResult(blob, filename);

        } catch (error) {
            console.error('Conversion failed:', error);
            showError(`Conversion failed: ${error.message}`);
        } finally {
            // Hide status only if there wasn't a success
            if (resultSection.classList.contains('hidden')) {
               hideStatus();
            }
        }
    });
});

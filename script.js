const grid = document.getElementById('inputGrid');

// Generate 60 input fields
for (let i = 0; i < 60; i++) {
    const div = document.createElement('div');
    div.className = 'input-field';
    div.innerHTML = `
        <label>F${i + 1}</label>
        <input type="number" step="0.0001" placeholder="0.00" value="0.0" data-idx="${i}" required>
    `;
    grid.appendChild(div);
}

function fillRandom() {
    const inputs = document.querySelectorAll('input');
    inputs.forEach(input => {
        input.value = (Math.random() * 0.1).toFixed(4); // Sonar values are typically small floats
    });
}

document.getElementById('predictionForm').onsubmit = async (e) => {
    e.preventDefault();

    const btnText = document.getElementById('btnText');
    const loader = document.getElementById('loader');
    const resultPanel = document.getElementById('resultPanel');
    const predictionResult = document.getElementById('predictionResult');
    const confidenceVal = document.getElementById('confidenceVal');

    btnText.style.display = 'none';
    loader.style.display = 'block';

    const features = Array.from(document.querySelectorAll('input')).map(i => parseFloat(i.value));

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features })
        });

        const data = await response.json();

        if (data.error) throw new Error(data.error);

        predictionResult.innerText = data.prediction;
        predictionResult.className = 'prediction-text ' + data.prediction.toLowerCase();
        confidenceVal.innerText = (data.confidence * 100).toFixed(2) + '%';

        resultPanel.style.display = 'block';
    } catch (err) {
        alert("Error: " + err.message);
    } finally {
        btnText.style.display = 'block';
        loader.style.display = 'none';
    }
};
// Tab Switching
function switchTab(type) {
    console.log("Switching tab to:", type);

    const singleTab = document.getElementById('singleTab');
    const batchTab = document.getElementById('batchTab');
    const singleSection = document.getElementById('singleSection');
    const batchSection = document.getElementById('batchSection');
    const resultPanel = document.getElementById('resultPanel');

    // Reset all
    singleTab.classList.remove('active');
    batchTab.classList.remove('active');
    singleSection.style.display = 'none';
    batchSection.style.display = 'none';
    resultPanel.style.display = 'none';

    if (type === 'single') {
        singleTab.classList.add('active');
        singleSection.style.display = 'block';
    } else {
        batchTab.classList.add('active');
        batchSection.style.display = 'block';
    }
}

// File Upload Logic
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const fileNameDisplay = document.getElementById('fileName');
const fileInfo = document.getElementById('fileInfo');

dropZone.onclick = () => fileInput.click();

fileInput.onchange = (e) => {
    const file = e.target.files[0];
    if (file) handleFileSelection(file);
};

dropZone.ondragover = (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
};

dropZone.ondragleave = () => dropZone.classList.remove('dragover');

dropZone.ondrop = (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
    }
};

function handleFileSelection(file) {
    if (file.name.endsWith('.csv')) {
        fileNameDisplay.innerText = file.name;
        fileInfo.style.display = 'block';
        uploadBtn.disabled = false;
    } else {
        alert("Please select a valid CSV file.");
    }
}

async function handleFileUpload() {
    const file = fileInput.files[0];
    if (!file) return;

    const loader = document.getElementById('uploadLoader');
    const btnText = document.getElementById('uploadBtnText');
    const resultPanel = document.getElementById('resultPanel');
    const predictionResult = document.getElementById('predictionResult');
    const confidenceVal = document.getElementById('confidenceVal');

    btnText.style.display = 'none';
    loader.style.display = 'block';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/predict_file', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        if (data.error) throw new Error(data.error);

        // Display results
        predictionResult.innerHTML = `
            <div style="font-size: 1.2rem; letter-spacing: 0;">
                FOUND ${data.mines} MINES & ${data.rocks} ROCKS
                <br>
                <a href="/download_results" style="color: var(--primary); font-size: 0.9rem; text-decoration: underline;">
                    Download Full Results CSV
                </a>
            </div>
        `;
        predictionResult.className = 'prediction-text';
        confidenceVal.innerText = `Total: ${data.total}`;

        resultPanel.style.display = 'block';
    } catch (err) {
        alert("Sync Error: " + err.message);
    } finally {
        btnText.style.display = 'block';
        loader.style.display = 'none';
    }
}

// Heartbeat system... (keep existing)
function sendHeartbeat() {
    fetch('/heartbeat', { method: 'POST' })
        .catch(err => console.debug("Heartbeat lost"));
}
setInterval(sendHeartbeat, 5000);

// Global Variables
let currentECGData = null;
const API_BASE_URL = 'http://localhost:5000/api';

// Real-time simulator variables
let simulatorInterval = null;
let simulatorData = [];
let canvas = null;
let ctx = null;
const SIMULATOR_BUFFER_SIZE = 1000;

// Arrhythmia Information
const ARRHYTHMIA_INFO = {
    0: {
        name: 'Normal Sinus Rhythm (N)',
        icon: '✓',
        color: '#06a77d',
        description: 'Normal heart rhythm. Regular heartbeat with consistent rate and pattern. No intervention needed.'
    },
    1: {
        name: 'Atrial Fibrillation (AF)',
        icon: '⚠',
        color: '#f4a261',
        description: 'Irregular atrial contractions. Risk of blood clots and stroke. Requires medical attention and possibly anticoagulation therapy.'
    },
    2: {
        name: 'Supraventricular Tachycardia (SVT)',
        icon: '↑',
        color: '#e63946',
        description: 'Fast heart rate originating above the ventricles. May present with palpitations. Treatment depends on severity and symptoms.'
    },
    3: {
        name: 'Ventricular Tachycardia (VT)',
        icon: '‼',
        color: '#d62828',
        description: 'Fast, dangerous rhythm from the ventricles. Life-threatening condition. Requires immediate medical attention.'
    },
    4: {
        name: 'Bradycardia (BR)',
        icon: '↓',
        color: '#457b9d',
        description: 'Abnormally slow heart rate (< 60 BPM). May cause dizziness or fatigue. May require pacemaker if severe.'
    }
};

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    console.log('Initializing application...');
    setupEventListeners();
    checkAPIStatus();
});

// Setup Event Listeners
function setupEventListeners() {
    // Tab switching
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', switchTab);
    });

    // Upload
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleFileDrop);
    fileInput.addEventListener('change', handleFileSelect);

    // Paste parsing
    document.getElementById('parseBtn').addEventListener('click', () => {
        const data = document.getElementById('pasteInput').value;
        parseInputData(data);
    });

    // Generate test data
    document.getElementById('generateBtn').addEventListener('click', generateTestData);

    // Analysis
    document.getElementById('analyzeBtn').addEventListener('click', analyzeECG);
    document.getElementById('clearBtn').addEventListener('click', clearData);

    // Q&A
    document.getElementById('askBtn').addEventListener('click', askQuestion);

    // Treatment Suggestions
    document.getElementById('getTreatmentBtn').addEventListener('click', getTreatmentSuggestions);
}


// ============ Tab Switching ============
function switchTab(e) {
    const tabName = e.target.dataset.tab;
    
    // Update buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    e.target.classList.add('active');
    
    // Update content
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.getElementById(`${tabName}-tab`).classList.add('active');
}

// ============ File Handling ============
function handleDragOver(e) {
    e.preventDefault();
    document.getElementById('uploadArea').classList.add('dragging');
}

function handleDragLeave(e) {
    e.preventDefault();
    document.getElementById('uploadArea').classList.remove('dragging');
}

function handleFileDrop(e) {
    e.preventDefault();
    document.getElementById('uploadArea').classList.remove('dragging');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect({ target: { files } });
    }
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (!file) return;
    
    const reader = new FileReader();
    reader.onload = (event) => {
        const content = event.target.result;
        parseInputData(content);
    };
    reader.readAsText(file);
}

// ============ Data Parsing ============
function parseInputData(dataString) {
    try {
        let parsedData;
        
        // Try JSON first
        try {
            parsedData = JSON.parse(dataString);
        } catch {
            // Try CSV
            parsedData = parseCSV(dataString);
        }
        
        // Validate and format data
        if (Array.isArray(parsedData)) {
            currentECGData = parsedData;
        } else if (parsedData && parsedData.ecg_data) {
            currentECGData = [parsedData.ecg_data];
        } else {
            throw new Error('Invalid data format. Expected array or object with ecg_data field.');
        }
        
        // Show preview
        showDataPreview();
        
        // Enable analyze button
        document.getElementById('analyzeBtn').disabled = false;
        
        showSuccess('Data loaded successfully!');
        
    } catch (error) {
        showError(`Error parsing data: ${error.message}`);
    }
}

function parseCSV(csvString) {
    const lines = csvString.trim().split('\n');
    const data = [];
    
    for (const line of lines) {
        const values = line.split(',').map(v => parseFloat(v.trim()));
        if (values.some(v => !isNaN(v))) {
            data.push(values);
        }
    }
    
    if (data.length === 0) {
        throw new Error('No valid data found in CSV.');
    }
    
    return data;
}

// ============ Data Preview ============
function showDataPreview() {
    const previewSection = document.getElementById('previewSection');
    const previewDiv = document.getElementById('dataPreview');
    
    if (!currentECGData || currentECGData.length === 0) {
        previewSection.style.display = 'none';
        return;
    }
    
    previewSection.style.display = 'block';
    
    let preview = '<table class="results-table"><thead><tr>';
    preview += '<th>Lead</th><th>Samples</th><th>Min Value</th><th>Max Value</th><th>Mean</th></tr></thead><tbody>';
    
    for (let i = 0; i < Math.min(currentECGData[0].length, 12); i++) {
        const lead = currentECGData[0][i];
        const values = Array.isArray(lead) ? lead : [lead];
        
        const min = Math.min(...values);
        const max = Math.max(...values);
        const mean = (values.reduce((a, b) => a + b) / values.length).toFixed(2);
        
        preview += `<tr>
            <td>Lead ${i + 1}</td>
            <td>${values.length}</td>
            <td>${min.toFixed(2)}</td>
            <td>${max.toFixed(2)}</td>
            <td>${mean}</td>
        </tr>`;
    }
    
    preview += '</tbody></table>';
    previewDiv.innerHTML = preview;
}

// ============ Generate Test Data ============
function generateTestData() {
    try {
        const sampleCount = parseInt(document.getElementById('sampleCount').value);
        const arrhythmiaType = document.getElementById('arrhythmiaType').value;
        
        const testData = [];
        
        for (let s = 0; s < sampleCount; s++) {
            const sample = [];
            const selectedType = arrhythmiaType ? parseInt(arrhythmiaType) : Math.floor(Math.random() * 5);
            
            for (let i = 0; i < 12; i++) {
                const lead = generateECGLead(selectedType, 5000);
                sample.push(lead);
            }
            
            testData.push(sample);
        }
        
        currentECGData = testData;
        showDataPreview();
        document.getElementById('analyzeBtn').disabled = false;
        showSuccess(`Generated ${sampleCount} test sample(s)`);
        
    } catch (error) {
        showError(`Error generating test data: ${error.message}`);
    }
}

function generateECGLead(arrhythmiaType, samples) {
    const lead = [];
    const baseFreq = 1.2; // ~72 BPM
    let amplitude = 1.0;
    
    // Adjust characteristics based on arrhythmia type
    let frequency = baseFreq;
    let irregularity = 0;
    
    switch (arrhythmiaType) {
        case 0: // Normal
            frequency = baseFreq;
            irregularity = 0.05;
            break;
        case 1: // Atrial Fibrillation (AF)
            frequency = 2.0;
            irregularity = 0.3;
            amplitude = 0.5;
            break;
        case 2: // SVT
            frequency = 2.5;
            irregularity = 0.1;
            break;
        case 3: // VT
            frequency = 3.0;
            irregularity = 0.2;
            amplitude = 1.5;
            break;
        case 4: // Bradycardia
            frequency = 0.6;
            irregularity = 0.05;
            break;
    }
    
    for (let i = 0; i < samples; i++) {
        const t = i / 1000;
        
        // Base signal
        let signal = amplitude * Math.sin(2 * Math.PI * frequency * t);
        
        // Add harmonics
        signal += 0.3 * amplitude * Math.sin(4 * Math.PI * frequency * t);
        signal += 0.1 * amplitude * Math.sin(6 * Math.PI * frequency * t);
        
        // Add noise
        signal += (Math.random() - 0.5) * 0.1;
        
        // Add irregularity
        if (Math.random() < irregularity) {
            signal += (Math.random() - 0.5) * 0.5;
        }
        
        lead.push(signal);
    }
    
    return lead;
}

// ============ API Communication ============
async function checkAPIStatus() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        
        const statusBadge = document.getElementById('api-status');
        if (response.ok) {
            statusBadge.textContent = '● Connected';
            statusBadge.classList.remove('disconnected');
            statusBadge.classList.add('connected');
        } else {
            throw new Error('API not responding');
        }
    } catch (error) {
        const statusBadge = document.getElementById('api-status');
        statusBadge.innerHTML = '<i class="fas fa-circle"></i> Disconnected';
        statusBadge.classList.remove('connected');
        statusBadge.classList.add('disconnected');
        console.log('API Status:', error.message);
    }
}

// ============ Analysis ============
async function analyzeECG() {
    if (!currentECGData || currentECGData.length === 0) {
        showError('Please load ECG data first');
        return;
    }
    
    document.getElementById('loadingSpinner').style.display = 'flex';
    
    try {
        // Prepare request
        const samples = [];
        
        for (const sample of currentECGData) {
            samples.push({ ecg_data: sample });
        }
        
        // Make API call
        const response = await fetch(`${API_BASE_URL}/predict-batch`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            },
            body: JSON.stringify({ samples })
        });
        
        if (!response.ok) {
            throw new Error(`API Error: ${response.statusText}`);
        }
        
        const result = await response.json();
        
        if (result.results && result.results.length > 0) {
            displayResults(result.results);
            showSuccess('Analysis completed successfully!');
        } else {
            throw new Error('No results returned');
        }
        
    } catch (error) {
        showError(`Analysis failed: ${error.message}`);
        console.error('Analysis error:', error);
    } finally {
        document.getElementById('loadingSpinner').style.display = 'none';
    }
}

// ============ Display Results ============
function displayResults(results) {
    const resultsSection = document.getElementById('resultsSection');
    resultsSection.style.display = 'block';
    
    // Use first result for main prediction
    const mainResult = results[0];
    const predictionClass = mainResult.predicted_class;

    console.log("Predicted class:", predictionClass);
    console.log("Main result:", mainResult);

    // Safe fallback if class not found
    const info = ARRHYTHMIA_INFO[predictionClass] || {
        icon: "❓",
        name: "Unknown Prediction",
        color: "#888",
        description: "Prediction class not found in ARRHYTHMIA_INFO"
    };
    
    // Update prediction card
    document.getElementById('predictionIcon').innerHTML = `
        <div style="font-size: 3rem;">${info.icon}</div>
    `;
    document.getElementById('predictionIcon').style.color = info.color;
    
    document.getElementById('arrhythmiaName').textContent = info.name;
    document.getElementById('arrhythmiaName').style.color = info.color;
    
    const confidence = ((mainResult.confidence || 0) * 100).toFixed(1);
    document.getElementById('confidenceValue').textContent = `${confidence}%`;
    document.getElementById('confidenceValue').style.color = info.color;
    
    // Confidence chart
    if (mainResult.all_predictions) {
        displayConfidenceChart(mainResult.all_predictions, predictionClass);
        displayDetailedResults(mainResult.all_predictions);
    }
    
    // Diagnosis info
    document.getElementById('diagnosisInfo').innerHTML = `
        <p><strong>${info.name}</strong></p>
        <p>${info.description}</p>
    `;

    // AI Explanation
    if (mainResult.ai_explanation) {
        document.getElementById('aiExplanation').innerHTML = `
            <h3>AI Analysis & Recommendations</h3>
            <div class="ai-explanation-content">${mainResult.ai_explanation.replace(/\n/g, '<br>')}</div>
        `;
        document.getElementById('aiExplanation').style.display = 'block';
    } else {
        document.getElementById('aiExplanation').style.display = 'none';
    }

    // Anomaly Detection
    if (mainResult.anomaly_detected !== undefined) {
        const anomalyDiv = document.getElementById('anomalyDetection');

        if (mainResult.anomaly_detected) {
            anomalyDiv.innerHTML = `
                <h3>⚠ Anomaly Detected</h3>
                <p>The ECG signal shows unusual patterns that may indicate potential issues. 
                Anomaly score: ${((mainResult.anomaly_score || 0) * 100).toFixed(2)}%</p>
                <p><strong>Recommendation:</strong> Consult with a healthcare professional for further evaluation.</p>
            `;
            anomalyDiv.className = 'anomaly-alert warning';
        } else {
            anomalyDiv.innerHTML = `
                <h3>✓ Normal Signal Pattern</h3>
                <p>No significant anomalies detected in the ECG signal. 
                Anomaly score: ${((mainResult.anomaly_score || 0) * 100).toFixed(2)}%</p>
            `;
            anomalyDiv.className = 'anomaly-alert normal';
        }

        anomalyDiv.style.display = 'block';
    } else {
        document.getElementById('anomalyDetection').style.display = 'none';
    }
    
    // Scroll to results
    setTimeout(() => {
        resultsSection.scrollIntoView({ behavior: 'smooth' });
    }, 100);
}

function displayConfidenceChart(predictions, selectedClass) {
    const chartContainer = document.getElementById('confidenceChart');
    let chart = '';
    
    for (const [name, confidence] of Object.entries(predictions)) {
        const percentage = (confidence * 100).toFixed(1);
        const isSelected = Object.values(predictions).indexOf(confidence) === selectedClass;
        const width = percentage;
        
        chart += `
            <div class="chart-bar">
                <div class="chart-label">${name}</div>
                <div class="chart-bar-fill" style="width: 100%; background: ${isSelected ? 'linear-gradient(90deg, #667eea, #764ba2)' : 'linear-gradient(90deg, #ccc, #999)'}">
                    <div class="chart-bar-value">${percentage}%</div>
                </div>
            </div>
        `;
    }
    
    chartContainer.innerHTML = chart;
}

function displayDetailedResults(predictions) {
    const detailedResults = document.getElementById('detailedResults');
    let html = `
        <table class="results-table">
            <thead>
                <tr>
                    <th>Arrhythmia Type</th>
                    <th>Confidence</th>
                    <th>Percentage</th>
                </tr>
            </thead>
            <tbody>
    `;
    
    // Sort by confidence
    const sorted = Object.entries(predictions).sort((a, b) => b[1] - a[1]);
    
    for (const [name, confidence] of sorted) {
        const percentage = (confidence * 100).toFixed(1);
        const width = percentage;
        
        html += `
            <tr>
                <td><strong>${name}</strong></td>
                <td>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: ${width}px;"></div>
                    </div>
                </td>
                <td>${percentage}%</td>
            </tr>
        `;
    }
    
    html += `
            </tbody>
        </table>
    `;
    
    detailedResults.innerHTML = html;
    // Ask question
    document.getElementById('askBtn').addEventListener('click', askQuestion);
    document.getElementById('questionInput').addEventListener('keypress', (e) => {
        if (e.key === 'Enter') askQuestion();
    });

    // Real-time simulator
    document.getElementById('startSimulator').addEventListener('click', startRealtimeSimulator);
    document.getElementById('stopSimulator').addEventListener('click', stopRealtimeSimulator);
    document.getElementById('analyzeRealtime').addEventListener('click', analyzeRealtimeData);

    // Initialize canvas
    canvas = document.getElementById('ecgCanvas');
    ctx = canvas.getContext('2d');
}


// ============ Q&A Functionality ============
async function askQuestion() {
    const questionInput = document.getElementById('questionInput');
    const question = questionInput.value.trim();
    
    if (!question) {
        showError('Please enter a question');
        return;
    }
    
    const askBtn = document.getElementById('askBtn');
    const originalText = askBtn.innerHTML;
    askBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Thinking...';
    askBtn.disabled = true;
    
    try {
        const response = await fetch(`${API_BASE_URL}/ask`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            },
            body: JSON.stringify({ question })
        });
        
        if (!response.ok) {
            throw new Error(`API Error: ${response.statusText}`);
        }
        
        const result = await response.json();
        
        displayQA(result.question, result.answer);
        questionInput.value = '';
        
    } catch (error) {
        showError(`Failed to get answer: ${error.message}`);
        console.error('Q&A error:', error);
    } finally {
        askBtn.innerHTML = originalText;
        askBtn.disabled = false;
    }
}

function displayQA(question, answer) {
    const qaResponse = document.getElementById('qaResponse');
    qaResponse.innerHTML = `
        <div class="qa-item">
            <div class="qa-question">
                <strong>You:</strong> ${question}
            </div>
            <div class="qa-answer">
                <strong>AI Assistant:</strong> ${answer.replace(/\n/g, '<br>')}
            </div>
        </div>
    `;
    
    qaResponse.style.display = 'block';
    
    // Scroll to response
    setTimeout(() => {
        qaResponse.scrollIntoView({ behavior: 'smooth' });
    }, 100);
}

// ============ Treatment Suggestions ============
async function getTreatmentSuggestions() {
    const treatmentType = document.getElementById('treatmentType').value;
    
    if (!treatmentType) {
        showError('Please select an arrhythmia type');
        return;
    }
    
    const getTreatmentBtn = document.getElementById('getTreatmentBtn');
    const originalText = getTreatmentBtn.innerHTML;
    getTreatmentBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Loading...';
    getTreatmentBtn.disabled = true;
    
    try {
        const response = await fetch(`${API_BASE_URL}/treatment-suggestions`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            },
            body: JSON.stringify({ arrhythmia_type: treatmentType })
        });
        
        if (!response.ok) {
            throw new Error(`API Error: ${response.statusText}`);
        }
        
        const result = await response.json();
        
        displayTreatment(result.arrhythmia_type, result.treatment_suggestions, result.disclaimer);
        
    } catch (error) {
        showError(`Failed to get treatment suggestions: ${error.message}`);
        console.error('Treatment suggestions error:', error);
    } finally {
        getTreatmentBtn.innerHTML = originalText;
        getTreatmentBtn.disabled = false;
    }
}

function displayTreatment(arrhythmiaType, suggestions, disclaimer) {
    const treatmentResponse = document.getElementById('treatmentResponse');
    treatmentResponse.innerHTML = `
        <div class="treatment-item">
            <div class="treatment-header">
                <strong>Treatment Recommendations for ${arrhythmiaType}</strong>
            </div>
            <div class="treatment-content">
                ${suggestions.replace(/\n/g, '<br>')}
            </div>
            <div class="treatment-disclaimer">
                <em>${disclaimer}</em>
            </div>
        </div>
    `;
    
    treatmentResponse.style.display = 'block';
    
    // Scroll to response
    setTimeout(() => {
        treatmentResponse.scrollIntoView({ behavior: 'smooth' });
    }, 100);
}

// ============ Real-time ECG Simulator ============
function startRealtimeSimulator() {
    if (simulatorInterval) return;
    
    const type = parseInt(document.getElementById('simulatorType').value);
    simulatorData = [];
    
    document.getElementById('startSimulator').disabled = true;
    document.getElementById('stopSimulator').disabled = false;
    
    simulatorInterval = setInterval(() => {
        // Generate new ECG sample
        const sample = generateRealtimeSample(type);
        simulatorData.push(sample);
        
        // Keep buffer size
        if (simulatorData.length > SIMULATOR_BUFFER_SIZE) {
            simulatorData.shift();
        }
        
        // Update display
        drawECGWaveform();
    }, 10); // 100 Hz sampling
    
    showSuccess('Real-time ECG simulation started');
}

function stopRealtimeSimulator() {
    if (simulatorInterval) {
        clearInterval(simulatorInterval);
        simulatorInterval = null;
    }
    
    document.getElementById('startSimulator').disabled = false;
    document.getElementById('stopSimulator').disabled = true;
    
    showSuccess('Real-time ECG simulation stopped');
}

function generateRealtimeSample(arrhythmiaType) {
    const time = Date.now() / 1000; // seconds
    const baseFreq = 1.2; // ~72 BPM
    
    let frequency = baseFreq;
    let amplitude = 1.0;
    let irregularity = 0;
    
    // Adjust for arrhythmia type
    switch (arrhythmiaType) {
        case 0: frequency = baseFreq; irregularity = 0.05; break;
        case 1: frequency = 2.0; irregularity = 0.3; amplitude = 0.5; break;
        case 2: frequency = 2.5; irregularity = 0.1; break;
        case 3: frequency = 3.0; irregularity = 0.2; amplitude = 1.5; break;
        case 4: frequency = 0.6; irregularity = 0.05; break;
    }
    
    // Generate signal for all 12 leads (simplified)
    const leads = [];
    for (let i = 0; i < 12; i++) {
        let signal = amplitude * Math.sin(2 * Math.PI * frequency * time);
        signal += 0.3 * amplitude * Math.sin(4 * Math.PI * frequency * time);
        signal += (Math.random() - 0.5) * 0.1; // noise
        
        if (Math.random() < irregularity) {
            signal += (Math.random() - 0.5) * 0.5; // irregularity
        }
        
        leads.push(signal);
    }
    
    return leads;
}

function drawECGWaveform() {
    if (!ctx || simulatorData.length === 0) return;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Draw grid
    ctx.strokeStyle = '#e0e0e0';
    ctx.lineWidth = 1;
    for (let x = 0; x < canvas.width; x += 40) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, canvas.height);
        ctx.stroke();
    }
    for (let y = 0; y < canvas.height; y += 40) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(canvas.width, y);
        ctx.stroke();
    }
    
    // Draw ECG waveform (using lead 0 for simplicity)
    ctx.strokeStyle = '#0066cc';
    ctx.lineWidth = 2;
    ctx.beginPath();
    
    const scaleX = canvas.width / SIMULATOR_BUFFER_SIZE;
    const scaleY = canvas.height / 4; // amplitude scaling
    const offsetY = canvas.height / 2;
    
    for (let i = 0; i < simulatorData.length; i++) {
        const x = i * scaleX;
        const y = offsetY - simulatorData[i][0] * scaleY; // lead 0
        
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    }
    
    ctx.stroke();
}

async function analyzeRealtimeData() {
    if (simulatorData.length < 100) {
        showError('Not enough data for analysis. Generate more samples.');
        return;
    }
    
    // Prepare data for analysis (take last 1000 samples)
    const analysisData = simulatorData.slice(-1000);
    const formattedData = analysisData[0].map((_, leadIndex) => 
        analysisData.map(sample => sample[leadIndex])
    );
    
    currentECGData = [formattedData];
    
    // Analyze
    await analyzeECG();
    
    // Show results in realtime section
    const results = document.getElementById('realtimeResults');
    results.innerHTML = `
        <h3>Real-time Analysis Results</h3>
        <div class="realtime-prediction">
            <div class="prediction-icon" id="rtPredictionIcon">
                <i class="fas fa-heartbeat"></i>
            </div>
            <div class="prediction-info">
                <div class="arrhythmia-name" id="rtArrhythmiaName">--</div>
                <div class="confidence-display">
                    <span>Confidence:</span>
                    <span class="confidence-value" id="rtConfidenceValue">--</span>
                </div>
            </div>
        </div>
    `;
    results.style.display = 'block';
    
    // Update with latest results
    setTimeout(() => {
        const mainResult = document.querySelector('#resultsSection .prediction-card');
        if (mainResult) {
            const icon = mainResult.querySelector('#predictionIcon').innerHTML;
            const name = mainResult.querySelector('#arrhythmiaName').textContent;
            const confidence = mainResult.querySelector('#confidenceValue').textContent;
            
            document.getElementById('rtPredictionIcon').innerHTML = icon;
            document.getElementById('rtArrhythmiaName').textContent = name;
            document.getElementById('rtConfidenceValue').textContent = confidence;
        }
    }, 1000);
}

// ============ Clear Data ============
function clearData() {
    currentECGData = null;
    document.getElementById('fileInput').value = '';
    document.getElementById('pasteInput').value = '';
    document.getElementById('sampleCount').value = '1';
    document.getElementById('analyzeBtn').disabled = true;
    document.getElementById('previewSection').style.display = 'none';
    document.getElementById('resultsSection').style.display = 'none';
    document.getElementById('dataPreview').innerHTML = '';
    showSuccess('Data cleared');
}

// ============ Notifications ============
function showError(message) {
    const alert = document.getElementById('errorAlert');
    document.getElementById('errorMessage').textContent = message;
    alert.style.display = 'flex';
    
    setTimeout(() => {
        alert.style.display = 'none';
    }, 5000);
}

function showSuccess(message) {
    const alert = document.getElementById('successAlert');
    document.getElementById('successMessage').textContent = message;
    alert.style.display = 'flex';
    
    setTimeout(() => {
        alert.style.display = 'none';
    }, 3000);
}

function closeAlert() {
    document.getElementById('errorAlert').style.display = 'none';
    document.getElementById('successAlert').style.display = 'none';
}

// ============ Utilities ============
function formatNumber(num) {
    return num.toLocaleString('en-US', { maximumFractionDigits: 2 });
}

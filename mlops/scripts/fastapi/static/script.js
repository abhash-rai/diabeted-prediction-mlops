/**
 * Generates a random number between min and max.
 * Handles integer vs float steps, and defaults 'any' to 2 decimal places.
 */
function getRandomNumber(min, max, stepVal) {
    const randomVal = Math.random() * (max - min) + min;
    
    if (Number.isInteger(stepVal)) {
        // Integer step (e.g. 1)
        return Math.floor(randomVal);
    } else {
        // Float step (e.g. 0.1 or 0.01)
        // Determine precision based on step size
        // If step is 0.1, we want 1 decimal. If 0.01, we want 2.
        const stepString = stepVal.toString();
        const decimals = stepString.includes(".") ? stepString.split(".")[1].length : 2;
        return parseFloat(randomVal.toFixed(decimals));
    }
}

/**
 * Fills all inputs with valid random data.
 */
function fillRandomValues() {
    const inputs = document.querySelectorAll('input, select');
    
    inputs.forEach(input => {
        if (input.hasAttribute('readonly')) return;

        if (input.tagName === 'SELECT') {
            const options = input.options;
            const startIndex = options[0].disabled ? 1 : 0;
            const randomIndex = Math.floor(Math.random() * (options.length - startIndex)) + startIndex;
            input.selectedIndex = randomIndex;
        } 
        else if (input.type === 'number') {
            const min = parseFloat(input.min);
            const max = parseFloat(input.max);
            
            // Handle 'any' step or missing step
            let step = 1; // Default to integer
            if (input.step === 'any') {
                step = 0.01; // Default float precision
            } else if (input.step) {
                step = parseFloat(input.step);
            }
            
            if (!isNaN(min) && !isNaN(max)) {
                input.value = getRandomNumber(min, max, step);
            }
        }
    });

    document.getElementById('resultArea').classList.add('hidden');
}

// ---------------------------
// Submission Logic
// ---------------------------
document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    const submitBtn = document.getElementById('submitBtn');
    const resultArea = document.getElementById('resultArea');
    const output = document.getElementById('predictionOutput');

    submitBtn.disabled = true;
    submitBtn.textContent = "Processing...";
    resultArea.classList.add('hidden');

    const formData = new FormData(e.target);
    const payload = {};

    for (let [key, value] of formData.entries()) {
        const numValue = parseFloat(value);
        if (!isNaN(numValue)) {
            payload[key] = numValue;
        } else {
            payload[key] = value;
        }
    }

    try {
        const response = await fetch('/predict/single', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail ? JSON.stringify(data.detail) : 'Unknown error');
        }

        output.textContent = data.prediction;
        resultArea.classList.remove('hidden');
        resultArea.scrollIntoView({ behavior: 'smooth' });

    } catch (error) {
        alert(`Error: ${error.message}`);
        console.error(error);
    } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Predict Risk";
    }
});
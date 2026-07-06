let hideTimeout;

document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const resultContainer = document.getElementById('resultContainer');
    const riskBadge = document.getElementById('riskBadge');
    const probValue = document.getElementById('probValue');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // UI Loading state
        submitBtn.classList.add('loading');
        submitBtn.disabled = true;
        
        // Hide previous result if any
        clearTimeout(hideTimeout);
        resultContainer.classList.remove('show');
        hideTimeout = setTimeout(() => {
            resultContainer.classList.add('hidden');
        }, 300); // match css transition

        const formData = new FormData(form);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                // Update UI with results
                riskBadge.textContent = data.risk_level;
                probValue.textContent = data.probability;

                // Style badge based on risk
                riskBadge.className = 'risk-badge'; // reset
                if (data.prediction_code === 1) {
                    riskBadge.classList.add('high');
                } else {
                    riskBadge.classList.add('low');
                }

                // Show results with animation
                clearTimeout(hideTimeout); // Prevent it from hiding
                resultContainer.classList.remove('hidden');
                // Small delay to ensure display:block applies before opacity transition
                setTimeout(() => {
                    resultContainer.classList.add('show');
                }, 50);
            } else {
                alert(data.error || 'An error occurred during prediction.');
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the prediction server.');
        } finally {
            // Remove loading state
            submitBtn.classList.remove('loading');
            submitBtn.disabled = false;
        }
    });
});
